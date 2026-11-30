"""Measure label-efficiency curves on fixed validation and audit groups."""

import argparse
import json
import time
from pathlib import Path
from random import Random
from statistics import mean

import torch
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

from .diagnosis import credit
from .stage_ii_b_bank import digest
from .stage_ii_b_task_eval import fit_candidates, load_panel, score, transfer_groups


VARIANTS = ('full', 'candidate-only', 'wiring-ablated')


def partitions(groups, split_seed):
    order = sorted(groups)
    Random(split_seed).shuffle(order)
    fit_end = len(order) // 2
    validation_end = 3 * len(order) // 4
    return (order[:fit_end], [row for key in order[fit_end:validation_end] for row in groups[key]],
            [row for key in order[validation_end:] for row in groups[key]])


def draws_for(groups, fitting, max_labels, draw_seeds):
    output = {}
    for seed in draw_seeds:
        rng = Random(seed)
        order = rng.sample(fitting, max_labels)
        output[seed] = [rng.choice(groups[group]) for group in order]
    return output


def curves(panel, features, budgets, draw_seeds, *, split_seed=8221, target=None, variants=VARIANTS):
    if not budgets or list(budgets) != sorted(set(budgets)) or min(budgets) < 1:
        raise ValueError('label budgets must be positive, unique and ascending')
    if not draw_seeds or len(set(draw_seeds)) != len(draw_seeds):
        raise ValueError('label draws need independent seed IDs')
    all_families = transfer_groups(panel)
    if not all_families or target is not None and not 0 < target <= 1:
        raise ValueError('the curve requires transfer cases and a valid accuracy target')

    result = {}
    for family, groups in sorted(all_families.items()):
        fitting, validation, audit = partitions(groups, split_seed)
        if len(fitting) < max(budgets) or not validation or not audit:
            raise ValueError(f'family {family} cannot supply the declared label curve')
        selections = draws_for(groups, fitting, max(budgets), draw_seeds)
        validation_labels = torch.tensor([r['label'] for r in validation])
        audit_labels = torch.tensor([r['label'] for r in audit])
        record = {'validation_ids': [r['id'] for r in validation], 'audit_ids': [r['id'] for r in audit],
                  'validation_label_cost': len(validation), 'fitting_group_pool': fitting, 'draws': {}}
        for seed, rows in selections.items():
            labels = torch.tensor([r['label'] for r in rows])
            draw = {'ordered_fitting_ids': [r['id'] for r in rows], 'variants': {}}
            for variant in variants:
                def tensor(items):
                    return torch.stack([torch.stack([value for _, value in sorted(features[r['id'], variant])])
                                        for r in items])

                x_fit, x_val, x_audit = map(tensor, (rows, validation, audit))
                data = []
                for budget in budgets:
                    penalty, weight = fit_candidates(x_fit[:budget], labels[:budget], x_val, validation_labels)
                    scores = x_audit @ weight
                    data.append({'labels': budget, 'regularization': penalty,
                                 'accuracy': float(credit(scores, audit_labels).mean()), 'scores': scores.tolist()})
                draw['variants'][variant] = {'curve': data}
            record['draws'][seed] = draw
        result[family] = record
    aggregate = {}
    for variant in variants:
        values = {}
        for seed in draw_seeds:
            path = [mean(family['draws'][seed]['variants'][variant]['curve'][i]['accuracy']
                         for family in result.values()) for i in range(len(budgets))]
            row = {'family_macro_accuracy': path}
            if target is not None:
                crossing = next((k for k, value in zip(budgets, path, strict=True) if value >= target), None)
                row.update(first_crossing=crossing, right_censored=crossing is None)
            values[seed] = row
        aggregate[variant] = values
    return {'label_caps': list(budgets), 'split_seed': split_seed, 'draw_seeds': list(draw_seeds),
            'accuracy_target': target, 'families': result, 'family_macro_by_draw': aggregate,
            'search_fits': len(result) * len(variants) * len(draw_seeds) * len(budgets) * 3}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('panel', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--budgets', nargs='+', type=int, required=True)
    parser.add_argument('--draws', nargs='+', type=int, required=True)
    parser.add_argument('--split-seed', type=int, default=8221)
    parser.add_argument('--target', type=float)
    parser.add_argument('--groups', type=int, default=64)
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--backend', choices=('causal', 'masked'), default='causal')
    args = parser.parse_args()
    if min(args.groups, args.batch) < 1 or args.output.exists():
        parser.error('positive packing sizes and a fresh output path are required')
    started = time.perf_counter()
    panel, manifest = load_panel(args.panel, args.groups)
    cases = [case for case in panel if case['kind'] == 'transfer']
    device = torch.device(args.device)
    model_class = AutoModelForMaskedLM if args.backend == 'masked' else AutoModelForCausalLM
    model = model_class.from_pretrained(args.model, local_files_only=True).eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    _, features = score(model, tokenizer, cases, VARIANTS, device=device, batch_size=args.batch,
                        readout=True, backend=args.backend, score_likelihood=False)
    del model
    extracted = time.perf_counter()
    report = curves(cases, features, args.budgets, args.draws, split_seed=args.split_seed, target=args.target)
    result = {'scope': 'Development label-efficiency curves on independently sampled readout labels from a fixed backbone',
              'panel_sha256': manifest['sha256'], 'model_sha256': digest(args.model / 'model.safetensors'),
              'backend': args.backend, 'device': args.device, 'groups_per_family': args.groups,
              'feature_preparation_seconds': extracted - started, 'readout_seconds': time.perf_counter() - extracted,
              **report}
    with args.output.open('x') as file:
        json.dump(result, file, indent=2)
        file.write('\n')


if __name__ == '__main__':
    main()
