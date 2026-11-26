"""Audit how much new content each recursion depth exposes under fixed caps."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .corpus import file_hash, write_json
from .lexicon import BANK as SYNTHETIC_BANK, SyntheticTokenizer, resolve as synthetic_resolve
from .natural import BANK as PHYSICS_BANK, PhysicsTokenizer, resolve as physics_resolve
from .rse import Expander


def audit(corpus: Path, budgets: tuple[int, ...]) -> dict:
    tokenizer_snapshot = json.loads((corpus / 'tokenizer.json').read_text())
    is_physics = tokenizer_snapshot['kind'] == 'physics lexemes with UTF-8 byte fallback'
    if is_physics:
        tokenizer = PhysicsTokenizer(tuple(tokenizer_snapshot['vocabulary']))
        bank, resolver = PHYSICS_BANK, physics_resolve
    else:
        tokenizer = SyntheticTokenizer(tuple(tokenizer_snapshot['vocabulary']))
        bank, resolver = SYNTHETIC_BANK, synthetic_resolve
    expander = Expander(bank, tokenizer.encode, resolver, tokenizer.markers)
    metadata = json.loads((corpus / 'configuration.json').read_text())
    corpus_rows = (json.loads(line) for line in (corpus / 'pretraining.jsonl').read_text().splitlines())
    texts = tuple(row['source'] for row in corpus_rows if row['id'].startswith(('device-', 'physics-')))
    totals = {}
    for limit in budgets:
        corpus_depths = {depth: Counter() for depth in range(5)}
        new_record_counts = {depth: Counter() for depth in range(5)}
        for text in texts:
            previous = set()
            for depth, summary in corpus_depths.items():
                selected = expander.select(text, depth=depth, budget=limit, context=metadata['context'])
                accepted = {entry.record.sense for entry in selected.accepted}
                if not previous <= accepted:
                    raise AssertionError('depth changed the previously reachable breadth-first selections')
                increment = accepted - previous
                summary['auxiliary_tokens'] += selected.auxiliary_tokens
                summary['emitted_tokens'] += len(selected.source) + 1 + selected.auxiliary_tokens
                summary['total_records'] += len(accepted)
                summary['documents_with_new_records'] += bool(increment)
                new_record_counts[depth].update(increment)
                previous = accepted
        totals[limit] = {depth: {'totals': dict(summary), 'new_senses': dict(new_record_counts[depth])}
                         for depth, summary in corpus_depths.items()}
    return {'corpus_manifest_sha256': file_hash(corpus / 'manifest.json'), 'audited_sources': len(texts), 'caps': totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--budget', type=int, action='append', required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    result = audit(args.corpus, tuple(args.budget))
    write_json(args.output, result)
    print(json.dumps({'source_count': result['audited_sources'], 'caps': list(result['caps'])}, indent=2))


if __name__ == '__main__':
    main()
