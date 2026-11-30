"""Compose development answers from independently scored one-hop facts."""

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

from .stage_ii_b_bank import digest
from .stage_ii_b_routing_tasks import FAMILIES, question, simulate_signal
from .stage_ii_b_task_eval import load_panel, score


def extraction_plan(row: dict) -> tuple[list[dict], list[str], list[str]]:
    proof = row['reference']
    family = row['family']
    _, relay_noun, out_noun, _, _ = FAMILIES[family]
    relay_names = sorted({start for start, _ in proof['routing_edges'][3:]})
    output_names = list(proof['routing_options'])
    if len(relay_names) != 3 or len(output_names) != 3:
        raise ValueError('routing extraction requires three relays and three named outputs')

    def item(suffix: str, query: str, noun: str, names: list[str]) -> dict:
        return {'id': f'{row["id"]}/{suffix}', 'kind': 'primitive', 'context': row['context'],
                'question': query, 'options': [f'The {noun} {name}.' for name in names]}

    one_hop = [item('first-hop', question(family, 'primitive', proof['routing_query']), relay_noun, relay_names)]
    one_hop.extend(item(f'second-hop-{i}', f'Which {out_noun} is directly connected to the {relay_noun} {name}?',
                        out_noun, output_names) for i, name in enumerate(relay_names))
    return one_hop, relay_names, output_names


def normalize(values: list[float]) -> list[float]:
    maximum = max(values)
    if any(not math.isfinite(value) for value in values):
        raise ValueError('extraction scores must be finite')
    weights = [math.exp(value - maximum) for value in values]
    return [weight / sum(weights) for weight in weights]


def choose(values: list[float]) -> int:
    return max(range(len(values)), key=values.__getitem__)


def compose(first: list[float], second: list[list[float]]) -> tuple[int, int, list[float]]:
    """Join extracted links by index. Final output remains in the original option order."""
    if len(first) != 3 or len(second) != 3 or any(len(values) != 3 for values in second):
        raise ValueError('expected three first-hop and three-by-three second-hop scores')
    hard = choose(second[choose(first)])
    probability = normalize(first)
    conditional = [normalize(values) for values in second]
    soft = [sum(probability[i] * conditional[i][j] for i in range(3)) for j in range(3)]
    return hard, choose(soft), soft


def oracle(row: dict, relay_names: list[str], output_names: list[str]) -> tuple[list[int], list[list[int]]]:
    proof = row['reference']
    first, second = proof['routing_edges'][:3], proof['routing_edges'][3:]
    return ([int(simulate_signal(first, proof['routing_query'], relay)) for relay in relay_names],
            [[int(simulate_signal(second, relay, output)) for output in output_names] for relay in relay_names])


def summarize(rows: list[dict], extraction: dict, scores: dict) -> tuple[dict, list[dict]]:
    def values(item: dict) -> list[float]:
        candidates = sorted(scores[item['id'], 'full'])
        if [index for index, _ in candidates] != [0, 1, 2]:
            raise ValueError('incomplete extracted candidate scores')
        return [value for _, value in candidates]

    counts = defaultdict(Counter)
    records = []
    for row in rows:
        probes, relay_names, output_names = extraction[row['id']]
        correct_first, correct_second = oracle(row, relay_names, output_names)
        oracle_hard, oracle_soft, _ = compose(correct_first, correct_second)
        expected = row['label']
        if (sum(correct_first) != 1 or any(sum(pair) != 1 for pair in correct_second)
                or oracle_hard != expected or oracle_soft != expected):
            raise ValueError('separate path oracle disagrees with the composition label')

        first_scores, *second_scores = [values(probe) for probe in probes]
        hard, soft, mixed = compose(first_scores, second_scores)
        direct = values(row)
        reference_relay = choose(correct_first)
        model_relay = choose(first_scores)
        reference_parent_answer = choose(second_scores[reference_relay])
        realized_parent_oracle = choose(correct_second[model_relay])
        first_correct = model_relay == reference_relay
        reference_second_correct = reference_parent_answer == expected
        realized_second_correct = hard == realized_parent_oracle
        first_failure = 1 if not first_correct else 2 if not reference_second_correct else None
        if first_failure is None and hard != expected:
            raise ValueError('reference-parent union check failed for the hard executor')
        family = counts[row['family']]
        family['items'] += 1
        family['first_hop_correct'] += first_correct
        family['second_hop_correct'] += sum(choose(a) == choose(b) for a, b in zip(second_scores, correct_second, strict=True))
        family['second_hop_correct_at_reference_parent'] += reference_second_correct
        family['second_hop_correct_at_realized_parent'] += realized_second_correct
        family['first_failure_hop_1'] += first_failure == 1
        family['first_failure_hop_2'] += first_failure == 2
        family['survived_both_hops'] += first_failure is None
        family['oracle_first_hop_with_model_second_correct'] += reference_second_correct
        family['model_first_hop_with_oracle_second_correct'] += realized_parent_oracle == expected
        family['end_to_end_correct'] += choose(direct) == expected
        family['routed_argmax_correct'] += hard == expected
        family['routed_mixture_correct'] += soft == expected
        family['oracle_correct'] += 1
        records.append({'id': row['id'], 'expected': expected, 'relay_names': relay_names,
                        'output_names': output_names, 'direct_scores': direct, 'first_hop_scores': first_scores,
                        'second_hop_scores': second_scores, 'first_hop_reference': reference_relay,
                        'second_hop_references': [choose(item) for item in correct_second],
                        'first_failing_hop': first_failure, 'realized_parent_oracle': realized_parent_oracle,
                        'second_hop_under_oracle_routing': reference_parent_answer,
                        'routed_argmax': hard, 'routed_mixture': soft, 'routed_candidate_weights': mixed})
    for family in counts.values():
        n = family['items']
        correct_first = family['first_hop_correct']
        family['second_hop_survival_given_first_correct'] = family['survived_both_hops'] / correct_first \
            if correct_first else None
        reference_errors = 2 * n - correct_first - family['second_hop_correct_at_reference_parent']
        family['empirical_reference_parent_error_bound'] = min(reference_errors, n) / n
    return dict(counts), records


def routing_rows(panel: Path, groups: int) -> tuple[list[dict], dict]:
    cases, manifest = load_panel(panel, groups)
    rows = [row for row in cases if row['kind'] == 'composition' and 'routing_edges' in row['reference']]
    if not rows:
        raise ValueError('the routing panel has no compatible composition cases')
    return rows, manifest


def replay_report(panel: Path, report: dict) -> tuple[dict, list[dict]]:
    """Recompute the aggregate and path diagnostics from archived candidate scores."""
    rows, manifest = routing_rows(panel, report['groups_per_family'])
    predictions = report['predictions']
    if (report['panel_sha256'] != manifest['sha256']
            or [row['id'] for row in rows] != [row['id'] for row in predictions]):
        raise ValueError('archived routing predictions do not match the panel')

    plans = {row['id']: extraction_plan(row) for row in rows}
    scores = {}
    for prediction in predictions:
        probes, relays, outputs = plans[prediction['id']]
        if (relays, outputs) != (prediction['relay_names'], prediction['output_names']):
            raise ValueError('archived routing options do not match the panel')
        scores[prediction['id'], 'full'] = list(enumerate(prediction['direct_scores']))
        extracted = [prediction['first_hop_scores'], *prediction['second_hop_scores']]
        for probe, values in zip(probes, extracted, strict=True):
            scores[probe['id'], 'full'] = list(enumerate(values))
    return summarize(rows, plans, scores)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('panel', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--groups', type=int, default=12)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--backend', choices=('causal', 'masked'), default='causal')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if min(args.groups, args.batch) < 1 or args.output.exists():
        parser.error('require positive group and batch counts and a new output path')
    started = time.perf_counter()
    rows, manifest = routing_rows(args.panel, args.groups)
    plans = {row['id']: extraction_plan(row) for row in rows}
    requests = rows + [probe for plan in plans.values() for probe in plan[0]]
    device = torch.device(args.device)
    model_class = AutoModelForMaskedLM if args.backend == 'masked' else AutoModelForCausalLM
    model = model_class.from_pretrained(args.model, local_files_only=True).eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    scores, _ = score(model, tokenizer, requests, ('full',), device=device, batch_size=args.batch,
                      readout=False, backend=args.backend)
    families, predictions = summarize(rows, plans, scores)
    result = {'scope': 'Stage II-B development-only extraction and external composition',
              'bound_scope': 'Within-panel empirical bound for the hard external executor only.',
              'model_sha256': digest(args.model / 'model.safetensors'), 'panel_sha256': manifest['sha256'],
              'backend': args.backend, 'device': args.device, 'groups_per_family': args.groups,
              'direct_questions': len(rows), 'extraction_questions': len(requests) - len(rows),
              'candidate_sequences': sum(len(item['options']) for item in requests),
              'seconds': time.perf_counter() - started, 'families': families, 'predictions': predictions}
    with args.output.open('x') as output:
        json.dump(result, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
