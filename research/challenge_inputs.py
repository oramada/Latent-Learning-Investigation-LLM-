"""Export accepted records and source provenance for the ordering challenge."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .corpus import canonical_json, file_hash, write_json
from .lexicon import SyntheticTokenizer, resolve as synthetic_resolve
from .natural import PhysicsTokenizer, resolve as physics_resolve
from .rse import Expander, Record


def read(path: Path):
    return json.loads(path.read_text())


def export(snapshot: Path, sources: Path, destination: Path, *, expected_sources: str) -> dict:
    """Replay a frozen tokenizer and bank over a declared independent source pool."""
    if file_hash(sources) != expected_sources:
        raise ValueError('raw source archive differs from the declared SHA-256')
    manifest = snapshot / 'manifest.json'
    hashes = read(manifest)['files_sha256']
    names = ('configuration.json', 'tokenizer.json', 'lexicon.json')
    for name in names:
        if file_hash(snapshot / name) != hashes[name]:
            raise ValueError(f'frozen challenge lexical asset changed: {name}')
    metadata = read(snapshot / 'configuration.json')
    vocabulary = read(snapshot / 'tokenizer.json')
    kinds = {'synthetic grammar regex': (SyntheticTokenizer, synthetic_resolve),
             'physics lexemes with UTF-8 byte fallback': (PhysicsTokenizer, physics_resolve)}
    tokenizer_class, resolve = kinds[vocabulary['kind']]
    tokenizer = tokenizer_class(tuple(vocabulary['vocabulary']))
    records = {key: Record(row['sense'], row['definition'], tuple(row['links']))
               for key, row in read(snapshot / 'lexicon.json').items()}
    expander = Expander(records, tokenizer.encode, resolve, tokenizer.markers)
    block_sizes = {len(tokens) for tokens in expander.blocks.values()}
    physics = tokenizer_class is PhysicsTokenizer
    if physics and len(block_sizes) != 1:
        raise ValueError('physics source-dependent matching needs a common record size')
    context = metadata['context']
    counts = Counter()
    groups, families, ids = set(), set(), set()
    with sources.open() as handle, destination.open('x') as output:
        for line in handle:
            row = json.loads(line)
            # Shared instructional passages are length matched with an empty suffix.
            primitive = row['id'].startswith('primitive-')
            if row['id'] in ids or 'source' not in row:
                raise ValueError('duplicate source or missing observation text')
            ids.add(row['id'])
            group = row.get('source_group')
            family = row.get('configuration_family')
            if primitive and row.get('provenance'):
                group = group or row['provenance']
                family = family or ('shared_instruction',)
            if group is None or family is None:
                raise ValueError('every observation needs explicit source and mechanism-family provenance')
            family = family if isinstance(family, str) else canonical_json(family)
            groups.add(group)
            families.add(family)
            source = row['source']
            cap = metadata['auxiliary_budget']
            if physics:
                cap = min(cap, 2 * next(iter(block_sizes)) * len(set(resolve(source))))
            choice = expander.select(source, depth=0 if primitive else metadata.get('depth', 2),
                                     budget=cap, context=context)
            tree, level = (choice.serialize(choice.order(order)) for order in ('tree', 'level'))
            prior = row.get('arms', {})
            if any(key in prior and prior[key] != list(tokens)
                   for key, tokens in (('tree', tree), ('level', level))):
                raise ValueError(f'round-trip changed frozen source or record order for {row["id"]}')
            counts.update({'documents': 1, 'emitted_tokens': len(tree), 'accepted_blocks': len(choice.accepted),
                           'different_order_documents': tree != level})
            result = {'id': row['id'], 'source_group': group, 'configuration_family': family,
                      'source_tokens': choice.source, 'auxiliary_budget': choice.effective_budget, 'eos_id': choice.eos,
                      'records': [{'id': item.record.sense, 'tokens': item.tokens, 'links': item.record.links,
                                   'parent': item.parent, 'depth': item.depth} for item in choice.accepted]}
            output.write(canonical_json(result) + '\n')
    if not counts['different_order_documents']:
        raise ValueError('selected source pool does not induce an order contrast')
    return {'source_groups': sorted(groups), 'configuration_families': sorted(families),
            'records_file': destination.name, 'records_sha256': file_hash(destination),
            'tokenizer_sha256': hashes['tokenizer.json'], 'lexicon_sha256': hashes['lexicon.json'],
            'source_sha256': expected_sources, 'lexical_snapshot_sha256': file_hash(manifest), 'counts': dict(counts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('snapshot', 'sources', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--expected-sources-sha256', required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = export(args.snapshot, args.sources, args.output / 'accepted-records.jsonl',
                    expected_sources=args.expected_sources_sha256)
    write_json(args.output / 'metadata.json', report)
    print(json.dumps(report['counts']))


if __name__ == '__main__':
    main()
