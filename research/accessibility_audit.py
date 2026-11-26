"""Compare fixed lexical accessibility with paired development transfer descriptively."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path
from time import perf_counter

from .corpus import file_hash, write_json
from .lexicon import BANK as SYNTHETIC_BANK, SyntheticTokenizer, resolve as synthetic_resolve
from .natural import BANK as PHYSICS_BANK, PhysicsTokenizer, resolve as physics_resolve
from .organization import Accessibility
from .rse import Expander


def audit(corpus: Path, analysis: Path) -> dict:
    tokenizer_spec = json.loads((corpus / 'tokenizer.json').read_text())
    config = json.loads((corpus / 'configuration.json').read_text())
    physics = tokenizer_spec['kind'] == 'physics lexemes with UTF-8 byte fallback'
    if physics:
        tokenizer = PhysicsTokenizer(tuple(tokenizer_spec['vocabulary']))
        bank, resolver = PHYSICS_BANK, physics_resolve
    else:
        tokenizer = SyntheticTokenizer(tuple(tokenizer_spec['vocabulary']))
        bank, resolver = SYNTHETIC_BANK, synthetic_resolve
    expander = Expander(bank, tokenizer.encode, resolver, tokenizer.markers)
    rows = (json.loads(line) for line in (corpus / 'pretraining.jsonl').read_text().splitlines())
    cached = {}
    accum = Counter()
    empty = documents = 0
    start = perf_counter()
    for row in rows:
        source = row['source']
        budget = config['auxiliary_budget']
        if physics:
            block_size = len(next(iter(expander.blocks.values())))
            budget = min(budget, 2 * block_size * len(set(resolver(source))))
        selected = expander.select(source, depth=0 if row['id'].startswith('primitive-') else 2,
                                   budget=budget, context=config['context'])
        if selected.serialize(selected.order('tree')) != tuple(row['arms']['tree']):
            raise ValueError('development reconstruction changed the frozen subtree corpus')
        signature = (len(selected.source), tuple(entry.record.sense for entry in selected.accepted),
                     tuple(entry.parent for entry in selected.accepted))
        if signature not in cached:
            score = Accessibility(selected)
            optimized = score.optimize(seeds=(14, 28, 41), swap_cap=32)
            cached[signature] = (dict(optimized.baseline_scores) | {'optimized': optimized.score}, not score.dependencies)
        practices, no_edges = cached[signature]
        accum.update(practices)
        empty += no_edges
        documents += 1
    summary = json.loads(analysis.read_text())['paired_contrasts']['order']
    final = summary[str(max(map(int, summary)))]['paired']
    means = {arm: value / documents for arm, value in accum.items()}
    gap = means['tree'] - means['level']
    return {'phase': 'development descriptive audit', 'corpus_sha256': file_hash(corpus / 'manifest.json'),
            'diagnosis_analysis_sha256': file_hash(analysis), 'documents': documents,
            'no_dependency_graph_fraction': str(Fraction(empty, documents)), 'distinct_layout_signatures': len(cached),
            'mean_accessibility': {arm: str(value) for arm, value in means.items()},
            'subtree_minus_level_accessibility': str(gap), 'scoring_seconds': perf_counter() - start,
            'delayed_diagnosis_subtree_minus_level_by_labels': {size: row['mean'] for size, row in final.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    result = audit(args.corpus, args.analysis)
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
