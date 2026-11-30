"""Score independent Stage II-B development questions with candidate-isolated inputs."""

import argparse
import json
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

from .diagnosis import credit, fit
from .stage_ii_b_bank import digest
from .stage_ii_b_routing_tasks import describe, simulate_signal
from .stage_ii_b_tasks import verify_item


def load_panel(panel: Path, group_cap: int | None) -> tuple[list[dict], dict]:
    source = panel / 'development.jsonl'
    manifest = json.loads((panel / 'manifest.json').read_text())
    if digest(source) != manifest['sha256']:
        raise ValueError('development task panel hash mismatch')
    included = defaultdict(set)
    rows = []
    with source.open() as file:
        for line in file:
            item = json.loads(line)
            verify_item(item)
            groups = included[item['family']]
            if group_cap is not None and len(groups) >= group_cap and item['group'] not in groups:
                continue
            groups.add(item['group'])
            rows.append(item)
    return rows, manifest


def context_for(row: dict, variant: str) -> str:
    if variant == 'candidate-only':
        return ''
    if variant == 'wiring-ablated':
        if 'routing_edges' in row['reference']:
            return describe(row['family'], row['reference']['routing_edges'][:3])
        return row['context'].replace(' The output of the first stage is the input of the second stage.', '')
    return row['context']


def encode_candidate(tokenizer, row: dict, option: str, variant: str) -> tuple[list[int], int]:
    text = f'{context_for(row, variant)}\n{row["question"]}\nAnswer:'
    full = tokenizer(text + ' ' + option, add_special_tokens=False, return_offsets_mapping=True)
    indices = [i for i, (_, end) in enumerate(full['offset_mapping']) if end > len(text)]
    if not indices:
        raise ValueError('candidate has no scored tokens')
    cut = indices[0] + 1
    ids = [tokenizer.bos_token_id, *full['input_ids']]
    return ids, cut


def masked_scores(model, tokenizer, inputs, batch_size: int, device: torch.device) -> dict:
    if tokenizer.mask_token_id is None:
        raise ValueError('masked scoring requires the pinned mask token')
    requests = [(key, candidate, seq, position) for key, candidate, seq, cut in inputs
                for position in range(cut, len(seq))]
    generative = defaultdict(list)
    for offset in range(0, len(requests), batch_size):
        batch = requests[offset:offset + batch_size]
        width = max(len(seq) for _, _, seq, _ in batch)
        rows, attention, targets, positions = [], [], [], []
        for _, _, seq, position in batch:
            masked = seq.copy()
            targets.append(masked[position])
            masked[position] = tokenizer.mask_token_id
            rows.append(masked + [tokenizer.pad_token_id] * (width - len(seq)))
            attention.append([1] * len(seq) + [0] * (width - len(seq)))
            positions.append(position)
        output = model(input_ids=torch.tensor(rows, device=device),
                       attention_mask=torch.tensor(attention, device=device))
        selected = output.logits[torch.arange(len(batch), device=device), positions].float()
        lp = -F.cross_entropy(selected, torch.tensor(targets, device=device), reduction='none')
        for (key, candidate, _, _), value in zip(batch, lp.tolist(), strict=True):
            generative[key, candidate].append(value)
    by_context = defaultdict(list)
    for (key, candidate), values in generative.items():
        by_context[key].append((candidate, sum(values) / len(values)))
    return by_context


def score(model, tokenizer, panel: list[dict], variants: tuple[str, ...], *,
          device: torch.device, batch_size: int, readout: bool, backend: str,
          score_likelihood: bool = True) -> tuple[dict, dict]:
    if not (readout or score_likelihood):
        raise ValueError('request likelihood scores or readout features')
    inputs = []
    scores = {}
    features = defaultdict(list)
    for row in panel:
        for variant in variants:
            if variant == 'wiring-ablated' and row['kind'] == 'primitive':
                continue
            key = (row['id'], variant)
            if score_likelihood:
                scores[key] = []
            for i, option in enumerate(row['options']):
                seq, cut = encode_candidate(tokenizer, row, option, variant)
                if len(seq) > model.config.max_position_embeddings:
                    raise ValueError('task input exceeds model context')
                inputs.append((key, i, seq, cut))
    inputs.sort(key=lambda row: len(row[2]))
    with torch.inference_mode():
        if backend == 'masked' and score_likelihood:
            scores = masked_scores(model, tokenizer, inputs, batch_size, device)
            if not readout:
                return scores, features
        for offset in range(0, len(inputs), batch_size):
            rows = inputs[offset:offset + batch_size]
            width = max(len(seq) for _, _, seq, _ in rows)
            ids = torch.tensor([seq + [tokenizer.eos_token_id] * (width - len(seq))
                                for _, _, seq, _ in rows], device=device)
            if backend == 'masked':
                mask = torch.tensor([[1] * len(seq) + [0] * (width - len(seq))
                                     for _, _, seq, _ in rows], device=device)
                model_inputs = {'input_ids': ids, 'attention_mask': mask}
            else:
                model_inputs = {'input_ids': ids if readout else ids[:, :-1], 'use_cache': False}
            if score_likelihood:
                output = model(**model_inputs, output_hidden_states=readout)
                hidden = output.hidden_states[-1] if readout else None
            else:
                hidden = model.base_model(**model_inputs).last_hidden_state
            for i, (key, candidate, seq, cut) in enumerate(rows):
                if backend == 'causal' and score_likelihood:
                    logits = output.logits[i, cut-1:len(seq)-1]
                    targets = ids[i, cut:len(seq)]
                    log_prob = -F.cross_entropy(logits.float(), targets).item()
                    scores[key].append((candidate, log_prob))
                if readout:
                    features[key].append((candidate, hidden[i, len(seq)-1].float().cpu()))
    return scores, features


def metrics(panel: list[dict], scores: dict) -> tuple[dict, list]:
    totals = defaultdict(Counter)
    record = []
    rows = {row['id']: row for row in panel}
    for (key, variant), candidates in scores.items():
        row = rows[key]
        predicted = min(candidates, key=lambda pair: (-pair[1], pair[0]))[0]
        correct = predicted == row['label']
        counter = totals[(variant, row['family'], row['kind'])]
        counter['tested'] += 1
        counter['correct'] += correct
        record.append({'id': key, 'variant': variant, 'correct': correct, 'predicted': predicted,
                       'expected': row['label'], 'candidate_scores': [value for _, value in sorted(candidates)]})
    report = {}
    for (variant, family, kind), count in sorted(totals.items()):
        group = report.setdefault(variant, {}).setdefault(family, {})
        group[kind] = {'tested': count['tested'], 'correct': count['correct'],
                       'accuracy': count['correct'] / count['tested']}
    return report, record


def transfer_groups(panel: list[dict]) -> dict:
    by_family = defaultdict(lambda: defaultdict(list))
    for row in panel:
        if row['kind'] == 'transfer':
            by_family[row['family']][row['group']].append(row)
    return by_family


def fit_candidates(x_fit, y_fit, x_validation, y_validation):
    candidates = [(penalty, fit(x_fit, y_fit, penalty)) for penalty in (.001, .01, .1)]
    return min(candidates, key=lambda item: (F.cross_entropy(x_validation @ item[1], y_validation).item(), item[0]))


def frozen_readout(panel: list[dict], features: dict, labels_per_family: int, *, seed: int = 8221,
                   variants: tuple[str, ...] = ('full', 'candidate-only', 'wiring-ablated')) -> dict:
    by_family = transfer_groups(panel)
    variant_results = {}
    for family, groups in sorted(by_family.items()):
        order = sorted(groups)
        rng = Random(seed)
        rng.shuffle(order)
        fit_end = len(order) // 2
        validation_end = (3 * len(order)) // 4
        if not (labels_per_family <= fit_end < validation_end < len(order)):
            raise ValueError('too few disjoint development groups for the requested label budget')
        fit_rows = [rng.choice(groups[key]) for key in order[:labels_per_family]]
        validation = [row for key in order[fit_end:validation_end] for row in groups[key]]
        audit = [row for key in order[validation_end:] for row in groups[key]]
        record = {'fit_ids': [r['id'] for r in fit_rows],
                  'validation_ids': [r['id'] for r in validation], 'audit_ids': [r['id'] for r in audit],
                  'variants': {}}
        y_fit, y_validation, y_audit = [torch.tensor([r['label'] for r in rows])
                                        for rows in (fit_rows, validation, audit)]
        for variant in variants:
            x_fit, x_validation, x_audit = [
                torch.stack([torch.stack([value for _, value in sorted(features[(r['id'], variant)])])
                             for r in rows]) for rows in (fit_rows, validation, audit)]
            penalty, weight = fit_candidates(x_fit, y_fit, x_validation, y_validation)
            scores = x_audit @ weight
            by_item = credit(scores, y_audit)
            strict_by_group = defaultdict(list)
            for row, value in zip(audit, by_item.tolist(), strict=True):
                strict_by_group[row['group']].append(value == 1)
            record['variants'][variant] = {'regularization': penalty, 'accuracy': float(by_item.mean()),
                                           'tested': len(audit), 'paired_groups': len(strict_by_group),
                                           'all_three_strict': sum(map(all, strict_by_group.values())) / len(strict_by_group),
                                           'scores': scores.tolist()}
        variant_results[family] = record
    return {'labels_per_family': labels_per_family, 'split_seed': seed, 'families': variant_results}


def oracle_readout(panel: list[dict], labels_per_family: int) -> dict:
    """Run the identical label and audit splits with physically routed oracle features."""
    features = {}
    for row in panel:
        if row['kind'] != 'transfer':
            continue
        proof = row['reference']
        if 'routing_edges' in proof:
            edges, output = proof['routing_edges'], proof['routing_query']
            variants = {'full': edges, 'wiring-ablated': edges[:3], 'candidate-only': []}
            for name, wiring in variants.items():
                features[(row['id'], name)] = [
                    (i, torch.tensor([float(simulate_signal(wiring, source, output))]))
                    for i, source in enumerate(proof['routing_options'])
                ]
            continue
        observed = Fraction(proof['observed'])
        worlds = {item['change']: item for item in proof['candidate_worlds']}
        oracle, no_wiring = [], []
        for index, label in enumerate(row['options']):
            world = worlds[label]
            flow = Fraction(world['input'])
            first, second = map(Fraction, world['gains'])
            oracle.append((index, torch.tensor([float(flow * first * second == observed)])))
            no_wiring.append((index, torch.tensor([float(flow * first == observed)])))
        for variant, vectors in (('full', oracle), ('wiring-ablated', no_wiring)):
            features[(row['id'], variant)] = vectors
        features[(row['id'], 'candidate-only')] = [(i, torch.zeros(1)) for i in range(len(row['options']))]
    return frozen_readout(panel, features, labels_per_family)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('panel', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--groups', type=int)
    parser.add_argument('--fit-labels', type=int, help='Fit a frozen shared readout with this label budget per family')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--backend', choices=('causal', 'masked'), default='causal')
    args = parser.parse_args()
    if args.batch < 1 or args.groups is not None and args.groups < 1 or args.fit_labels is not None and args.fit_labels < 1:
        parser.error('positive group and batch sizes required')
    if args.output.exists():
        parser.error('an output with this name already exists')
    started = time.perf_counter()
    device = torch.device(args.device)
    model_class = AutoModelForMaskedLM if args.backend == 'masked' else AutoModelForCausalLM
    model = model_class.from_pretrained(args.model, local_files_only=True).eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    panel, manifest = load_panel(args.panel, args.groups)
    scores, features = score(model, tokenizer, panel, ('full', 'candidate-only', 'wiring-ablated'),
                             device=device, batch_size=args.batch, readout=args.fit_labels is not None,
                             backend=args.backend)
    report, record = metrics(panel, scores)
    response = {
        'scope': 'Stage II-B development diagnostic. All readout splits are group-disjoint.',
        'panel_sha256': manifest['sha256'], 'model_sha256': digest(args.model / 'model.safetensors'),
        'groups_limit_per_family': args.groups, 'device': str(device),
        'backend': args.backend,
        'wall_seconds': time.perf_counter() - started, 'summary': report, 'predictions': record,
    }
    if args.fit_labels is not None:
        response['frozen_readout'] = frozen_readout(panel, features, args.fit_labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as file:
        json.dump(response, file, indent=2)
        file.write('\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
