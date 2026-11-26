"""Registered factual, shortcut, and gated interchange evaluation."""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from random import Random

import torch

from .corpus import file_hash, write_json
from .diagnosis import _model, frozen_features, label_curve, load_panel, simple_features
from .final_evaluation import audit_environment, load_reserved
from .interchange import Interchange, balanced_panel, factual
from .lexicon import SyntheticTokenizer
from .natural import PhysicsTokenizer
from .physics import observation
from .physics_eval import generate, parse_text, split_observation, summarize
from .study import ENVIRONMENTS


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def physics_cases(corpus: Path, held, config: dict) -> dict:
    rng = Random(config['ordinary_factual_sampling_seed'])
    recall = [row['source'] for line in (corpus / 'pretraining.jsonl').open()
              if (row := json.loads(line))['id'].startswith('physics-')]
    groups = defaultdict(list)
    for case in held.cases:
        groups[case.apparatus.family].append(observation(case.apparatus, case.style))
    out = {'train_recall': rng.sample(recall, config['ordinary_factual_training_count'])}
    out.update({'reserved_' + '_'.join(name): rng.sample(rows, config['ordinary_factual_test_per_family'])
                for name, rows in sorted(groups.items())})
    return out


def ordinary_factual(model, tokenizer, groups, device, batch) -> dict:
    output = {}
    for name, texts in groups.items():
        prompts, tails = zip(*(split_observation(text) for text in texts), strict=True)
        targets = [parse_text(text, tokenizer) for text in tails]
        output[name] = summarize(targets, generate(model, prompts, tokenizer, device, batch=batch))
    return output


def shortcut_curves(panels, features, details, config) -> dict:
    return label_curve(panels, features, budgets=(config['shortcut_primary_labels'],),
                       draws=tuple(details['draws']), penalties=tuple(details['regularization_grid']),
                       target=None, raw=False)


def synthetic_factual(model, tokenizer, library, label, validation, reserved, config, device, projection: Path):
    batch = config['inference_batch']
    development = factual(model, tokenizer, list(validation), library, batch=batch, device=device)
    test = factual(model, tokenizer, list(reserved), library, batch=batch, device=device)
    metrics = ('held_out_composition', 'swap_prompt_factual')
    eligible = all(development[name]['accuracy'] >= config['factual_gate'] for name in metrics)
    output = {'development': development, 'reserved': test, 'eligible_for_swaps': eligible, 'attained': False}
    if eligible:
        seed = config['alignment_seed']
        align_panel = balanced_panel(label, library, seed)
        test_panel = balanced_panel(reserved, library, seed + 1)
        learner = Interchange(model, tokenizer, align_panel, library, config['alignment_layer'], device)
        basis = learner.align(rank=config['alignment_rank'], epochs=config['alignment_epochs'], batch=batch, seed=seed)
        torch.save(basis.cpu(), projection)
        tester = Interchange(model, tokenizer, test_panel, library, config['alignment_layer'], device)
        result = tester.score(basis, batch=batch, seed=seed + 2)
        joint = result['joint_factual_and_interchange_controls']
        output['interchange'] = result
        output['attained'] = (test['swap_prompt_factual']['accuracy'] >= config['factual_gate']
                              and joint['aligned'] >= config['joint_interchange_threshold']
                              and joint['aligned'] - joint['random'] >= config['selective_gain_threshold'])
    return output


def evaluate(name, details, config, corpus, runs, release, panel_metadata, output, device):
    physics = name == 'ordinary-language'
    texts = read(corpus / 'tokenizer.json')['vocabulary']
    tokenizer = (PhysicsTokenizer if physics else SyntheticTokenizer)(tuple(texts))
    labels, validation = (load_panel(corpus / f'development-{part}.jsonl', physics=physics)
                          for part in ('labels', 'validation'))
    held = load_reserved(release, panel_metadata['files_sha256'], physics=physics)
    panels = (labels, validation, held)
    exclusions = {other for _, other in held.pairs}
    groups = physics_cases(corpus, held, config) if physics else None
    library = None if physics else read(corpus / 'training-world.json')['rule_tables']
    summary = {}
    for mode, options in (('candidate-only', {'candidate_only': True}), ('wiring-ablated', {'hide_wiring': True}), ('full', {})):
        features = tuple(simple_features(panel, **options) for panel in panels)
        summary[mode] = shortcut_curves(panels, features, details, config)
    write_json(output / 'simple-shortcuts.json', summary)
    primary = details['checkpoint_step']
    results = {}
    primary_by_arm = defaultdict(list)
    for seed in details['seeds']:
        attainment = {}
        for arm in details['training_arm_names']:
            run = runs / f'{seed}-{arm}'
            # The interchange trajectory applies to the paired order arms. Other arms are
            # evaluated at the primary checkpoint for factual sensitivity and shortcut controls.
            steps = details['checkpoints'] if not physics and arm in ('tree', 'level') else [primary]
            at_cap = details['emitted_tokens_by_checkpoint'][str(primary)][arm]
            milestone = None
            for step in steps:
                checkpoint = run / f'checkpoint-{step:06d}.pt'
                model, state = _model(run, checkpoint, device)
                factual_result = (ordinary_factual(model, tokenizer, groups, device, config['inference_batch']) if physics else
                                  synthetic_factual(model, tokenizer, library,
                                                    tuple(case.device for case in labels.cases),
                                                    tuple(case.device for case in validation.cases),
                                                    tuple(case.device for index, case in enumerate(held.cases) if index not in exclusions),
                                                    config, device, output / f'{seed}-{arm}-{step}-projection.pt'))
                shortcuts = {}
                if step == primary:
                    for mode, options in (('candidate-only', {'candidate_only': True}), ('wiring-ablated', {'hide_wiring': True})):
                        features = tuple(frozen_features(model, panel, tokenizer, device=device,
                                                         batch=config['inference_batch'], **options) for panel in panels)
                        shortcuts[mode] = shortcut_curves(panels, features, details, config)
                if step == primary:
                    if physics:
                        summary = {f'{group}/{metric}': value for group, rows in factual_result.items()
                                   for metric, value in rows['rates'].items()}
                    else:
                        summary = {f'{split}/{task}': value['accuracy'] for split in ('development', 'reserved')
                                   for task, value in factual_result[split].items()}
                        summary['development_gate_attained'] = float(factual_result['eligible_for_swaps'])
                    summary.update({f'shortcut/{mode}': point['mean_accuracy'][config['shortcut_primary_labels']]
                                    for mode, point in shortcuts.items()})
                    primary_by_arm[arm].append(summary)
                if not physics and factual_result['attained'] and milestone is None:
                    milestone = state['emitted_tokens']
                write_json(output / f'{seed}-{arm}-{step}.json', {'factual': factual_result, 'shortcuts': shortcuts,
                                                                'checkpoint_sha256': file_hash(checkpoint)})
            if not physics and arm in ('tree', 'level'):
                attainment[arm] = {'attained': milestone is not None,
                                   'capped_tokens': at_cap if milestone is None else milestone}
        if attainment:
            results[str(seed)] = attainment
    write_json(output / 'primary-checkpoint-secondary-summary.json',
               {'checkpoint_step': primary, 'blocks': len(details['seeds']),
                'arm_means': {arm: {metric: statistics.mean(row[metric] for row in rows) for metric in rows[0]}
                              for arm, rows in primary_by_arm.items()}})
    if results:
        gaps = [row['level']['capped_tokens'] - row['tree']['capped_tokens'] for row in results.values()]
        write_json(output / 'interchange-milestone-summary.json',
                   {'paired_blocks': results, 'mean_capped_gap': statistics.mean(gaps),
                    'blocks_with_either_attained': sum(any(arm['attained'] for arm in row.values()) for row in results.values())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('registration', 'protocol', 'held-out', 'output'):
        parser.add_argument(f'--{argument}', type=Path, required=True)
    args = parser.parse_args()
    config, registration = read(args.protocol), read(args.registration)
    registration_sha = file_hash(args.registration)
    if (config['registration_sha256'] != registration_sha or
            registration['held_out_release_sha256'] != file_hash(args.held_out / 'manifest.json')):
        parser.error('secondary protocol registration or held-out release changed')
    if args.output.exists():
        parser.error('output already exists')
    root = args.registration.parent
    torch.set_num_threads(1)
    for name, plan in registration['environments'].items():
        audit_environment(plan, root, args.held_out, registration_sha, physics=name == 'ordinary-language')
    args.output.mkdir()
    write_json(args.output / 'protocol.json', config)
    release = read(args.held_out / 'manifest.json')
    for name, key in ENVIRONMENTS.items():
        plan = registration['environments'][name]
        destination = args.output / key
        destination.mkdir()
        evaluate(name, plan, config, root / plan['training_corpus'], root / plan['training_runs'],
                 args.held_out / key, release['datasets'][key], destination, torch.device('cuda'))


if __name__ == '__main__':
    main()
