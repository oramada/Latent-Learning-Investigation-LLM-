"""Development probes for primitive reuse and trace-free device composition."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from .corpus import file_hash, write_json
from .diagnosis import _model, label_curve, load_panel
from .interchange import answer
from .lexicon import SyntheticTokenizer
from .synthetic import ALPHABET, LEAVES, ROLE_NAMES, RULES, Change, Device, primitive_observations, rule_library


def stage_local_prompt(device: Device, query: str = 'root', *, swap_marker: bool = False) -> str:
    """Retain every factual clause, grouping the leaf assignments with their consumer."""
    prefix, tail = device.describe(query).rsplit(' The queried value is ', 1)
    clauses = prefix.split('. ')  # leaf assignments, then a pair of clauses per gate
    leaf_sentences = dict(zip(LEAVES, clauses[:4], strict=True))
    gates = [tuple(clauses[i:i + 2]) for i in range(4, 10, 2)]
    first, second = (device.children(role) for role in ('a', 'b'))
    ordered = [*(leaf_sentences[key] for key in first), *gates[1],
               *(leaf_sentences[key] for key in second), *gates[2], *gates[0]]
    normalized = '. '.join(part.removesuffix('.') for part in ordered)
    marker = f' The {ROLE_NAMES["a"]} stage.' if swap_marker else ''
    return f'{normalized}.{marker} The queried value is {tail}'


def routed_output(table: torch.Tensor, device: Device, change: Change | None = None) -> int:
    """External symbolic routing through a model's learned isolated lookup table."""
    values = dict(zip(LEAVES, device.inputs, strict=True))
    if change is not None:
        values[change.leaf] = change.value
    a, b, c, d = device.wiring
    root, left, right = device.motif
    return int(table[root, table[left, values[a], values[b]], table[right, values[c], values[d]]])


def evaluate_factual(model, tokenizer, cases, library, device, answers, batch):
    groups = defaultdict(list)
    for query in ('root', 'a', 'b'):
        for local in (False, True):
            for marker in ((False, True) if query == 'root' else (False,)):
                key = f'{query}/{"stage_local" if local else "original"}/{"swap" if marker else "plain"}'
                for index, case in enumerate(cases):
                    apparatus = case.device
                    if local:
                        prompt = stage_local_prompt(apparatus, query, swap_marker=marker)
                    elif marker:
                        front, end = apparatus.describe(query).rsplit(' The queried value is ', 1)
                        prompt = f'{front} The left stage. The queried value is {end}'
                    else:
                        prompt = apparatus.describe(query)
                    ids = tokenizer.encode(prompt)
                    groups[key, len(ids)].append((index, ids, apparatus.state(library)[query]))
    rows = defaultdict(list)
    for (name, _), tuples in groups.items():
        x = torch.tensor([item[1] for item in tuples], device=device)
        predicted = answer(model, x, answers, batch=batch).tolist()
        rows[name].extend({'index': index, 'expected': expected, 'predicted': guess}
                          for (index, _, expected), guess in zip(tuples, predicted, strict=True))
    return {name: {'accuracy': sum(item['expected'] == item['predicted'] for item in items) / len(items),
                   'cases': len(items), 'outputs': sorted(items, key=lambda item: item['index'])}
            for name, items in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--checkpoint', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('probe output already exists')
    torch.set_num_threads(1)
    device = torch.device('cuda')
    snapshot = args.run / f'checkpoint-{args.checkpoint:06d}.pt'
    model, _ = _model(args.run, snapshot, device)
    config = json.loads((args.data / 'configuration.json').read_text())
    library = rule_library(config['rule_seed'])
    vocab = json.loads((args.data / 'tokenizer.json').read_text())
    tokenizer = SyntheticTokenizer(tuple(vocab['vocabulary']))
    answers = torch.tensor([tokenizer.encode(str(value))[0] for value in ALPHABET], device=device)
    rows = list(primitive_observations(library))
    primitive_inputs = torch.tensor([tokenizer.encode(text.rsplit(' ', 1)[0]) for _, text in rows], device=device)
    width = len(ALPHABET)
    predicted_table = answer(model, primitive_inputs, answers, batch=96).reshape(len(RULES), width, width)
    gold_table = torch.tensor(library)
    paths = tuple(args.data / f'development-{part}.jsonl' for part in ('labels', 'validation', 'audit'))
    panels = tuple(load_panel(path) for path in paths)
    probes = {}
    for name, table in (('learned_primitive_table', predicted_table), ('simulator_table', gold_table)):
        feature_sets = []
        for panel in panels:
            features = [[[float(routed_output(table, case.device, candidate) == case.observed)]
                         for candidate in case.alternatives] for case in panel.cases]
            feature_sets.append(torch.tensor(features))
        probes[name] = label_curve(panels, tuple(feature_sets), budgets=(8, 32, 128, 512), draws=(411, 723, 998),
                                  penalties=(0.001, 0.01, 0.1), target=0.42, raw=False)
    audit = panels[2]
    report = {'phase': 'development diagnostic, external routing is not an RSE model result',
              'checkpoint_sha256': file_hash(snapshot), 'development_files': {p.name: file_hash(p) for p in paths},
              'primitive_top1': float((predicted_table == gold_table).float().mean()), 'learned_table': predicted_table.tolist(),
              'routed_factual_accuracy': sum(routed_output(predicted_table, case.device) == case.factual
                                             for case in audit.cases) / len(audit.cases),
              'routed_diagnosis': probes, 'trace_free_factual': evaluate_factual(model, tokenizer, audit.cases, library, device, answers, 96)}
    write_json(args.output, report)
    print(json.dumps({'primitive_top1': report['primitive_top1'], 'routed_factual': report['routed_factual_accuracy'],
                      'readouts': {key: item['mean_accuracy'] for key, item in probes.items()},
                      'trace_free': {key: item['accuracy'] for key, item in report['trace_free_factual'].items()}}, indent=2))


if __name__ == '__main__':
    main()
