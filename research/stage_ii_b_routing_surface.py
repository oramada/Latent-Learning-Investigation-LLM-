"""Compare original and compact verbal descriptions of fixed development wiring."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .stage_ii_b_bank import digest
from .stage_ii_b_routing_tasks import describe
from .stage_ii_b_task_eval import encode_candidate, load_panel, score


def compact_description(row: dict) -> dict:
    edges = row['reference']['routing_edges']
    opening = describe(row['family'], edges).split('. ', 1)[0]
    text = ' '.join([f'{opening}.', *(f'{a} connects to {b}.' for a, b in edges)])
    return {**row, 'context': text}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'panel', 'original', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    with gzip.open(args.original, 'rt') as file:
        original = json.load(file)
    model_hash = digest(args.model / 'model.safetensors')
    rows, manifest = load_panel(args.panel, original['groups_limit_per_family'])
    if (original['model_sha256'] != model_hash or original['panel_sha256'] != manifest['sha256']
            or original['backend'] != 'causal'):
        raise ValueError('model, panel, or scoring backend differs from the original routing evaluation')
    selected = [row for row in rows if row['kind'] in ('primitive', 'composition')]
    selected_ids = {row['id'] for row in selected}
    predictions = [row for row in original['predictions'] if row['variant'] == 'full' and row['id'] in selected_ids]
    by_id = {row['id']: row for row in predictions}
    if len(by_id) != len(predictions) or by_id.keys() != selected_ids:
        raise ValueError('original scores must cover each primitive and composition case once')
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    compact = [compact_description(row) for row in selected]
    lengths = {}
    for name, panel in (('original_forwards', selected), ('compact_forwards', compact)):
        lengths[name] = sum(len(encode_candidate(tokenizer, row, option, 'full')[0]) - 1
                            for row in panel for option in row['options'])
    results, _ = score(model, tokenizer, compact, ('full',), device=torch.device('cpu'), batch_size=12,
                       readout=False, backend='causal')
    counts = defaultdict(Counter)
    trace = []
    for row in compact:
        identity = row['id']
        old = by_id[identity]
        candidates = sorted(results[identity, 'full'])
        if old['expected'] != row['label'] or [choice for choice, _ in candidates] != [0, 1, 2]:
            raise ValueError(f'candidate pairing failed for {identity}')
        winner = min(candidates, key=lambda option: (-option[1], option[0]))[0]
        correct = winner == row['label']
        paired = counts[row['family'], row['kind']]
        paired['items'] += 1
        paired['original_correct'] += old['correct']
        paired['compact_correct'] += correct
        paired['compact_only_correct'] += correct and not old['correct']
        paired['original_only_correct'] += old['correct'] and not correct
        trace.append({'id': identity, 'expected': row['label'], 'original_predicted': old['predicted'],
                      'compact_predicted': winner, 'compact_scores': [value for _, value in candidates]})
    with args.output.open('x') as output:
        json.dump({'scope': 'Development-only comparison of wiring description on fixed tasks and weights.',
                   'model_sha256': model_hash, 'panel_sha256': manifest['sha256'],
                   'original_archive_sha256': digest(args.original), 'unpadded_token_counts': lengths,
                   'by_family_and_kind': [{'family': family, 'kind': kind, **row}
                                          for (family, kind), row in counts.items()],
                   'wall_seconds': time.monotonic() - start, 'cases': trace}, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
