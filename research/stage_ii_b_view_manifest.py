"""Replay the fixed exposure and target views of a development pilot."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .stage_ii_b_bank import digest
from .stage_ii_b_objective import select_view
from .stage_ii_b_train import batches, limited_batches, open_examples, plan_token_horizon, update_stream_digest, update_view_digest


def view_manifest(data: Path, bank: Path, plan: dict) -> dict:
    policies = plan['policies']
    offsets = open_examples(data, set(policies))
    seed, span, batch = plan['seed'], plan['span_length'], plan['batch_size']
    marker = json.loads(bank.read_text())['marker_ids'][0]
    results = {}
    for policy in policies:
        args = (data, offsets, policy, seed, batch)
        steps, tail, emitted = plan_token_horizon(batches(*args), plan['emitted_token_ceiling'])
        cells = {}
        for source_only in (False, True):
            counts = Counter()
            buckets = Counter()
            stream_hash = hashlib.sha256()
            view_hash = hashlib.sha256()
            for epoch, examples in limited_batches(batches(*args), steps, tail):
                update_stream_digest(stream_hash, epoch, examples)
                views = []
                for tokens, meta in examples:
                    view = select_view(tokens, meta, marker, epoch=epoch, seed=seed,
                                       length=span, source_only=source_only)
                    views.append(view)
                    if view is None:
                        counts['ineligible'] += 1
                    else:
                        counts[view.region] += 1
                        buckets[view.position_bucket] += 1
                update_view_digest(view_hash, epoch, examples, views)
            cells['source_only' if source_only else 'default'] = {
                'emitted_tokens': emitted, 'documents': sum(counts.values()), 'counts': counts,
                'target_position_buckets': buckets, 'stream_sha256': stream_hash.hexdigest(),
                'view_stream_sha256': view_hash.hexdigest(),
                'teacher_tokens_if_active': (counts['source'] + counts['record']) * span,
            }
        results[policy] = cells
    return {'scope': 'Deterministic target schedule on the pilot data and a source-only replay control',
            'seed': seed, 'span': span, 'corpus_sha256': digest(data), 'policies': results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('bank', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    result = view_manifest(args.data, args.bank, plan)
    result['plan_sha256'] = digest(args.plan)
    with args.output.open('x') as file:
        json.dump(result, file, indent=2)
        file.write('\n')


if __name__ == '__main__':
    main()
