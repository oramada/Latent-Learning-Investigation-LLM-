"""Independently check paired corpus bytes, then replay a source-stratified sample."""

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict, deque
from heapq import nsmallest
from itertools import islice
from pathlib import Path

from .rse import Expander, Markers
from .stage_ii_b_bank import DirectRanker, LiteralTokenizer, Resolver, bank_records, digest, read_wordnet
from .stage_ii_b_corpus import POLICIES, Excerpt, materialize, segment
from .stage_ii_b_release import GROUP_LINES, GROUPS_PER_BLOCK, keyed


def bank_manifest(path: Path) -> tuple[dict, dict]:
    manifest = json.loads((path / 'manifest.json').read_text())
    source = path / 'records.jsonl'
    if digest(source) != manifest['records_sha256']:
        raise ValueError('WordNet encoded bank digest differs from its manifest')
    bank = {}
    with source.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row['id']
            if key in bank:
                raise ValueError(f'duplicate bank record {key}')
            bank[key] = (row['tokens'], [name for name, _ in row['links']], row['pos'],
                         hashlib.sha256(json.dumps(row['tokens']).encode()).hexdigest())
    if len(bank) != manifest['records']:
        raise ValueError('WordNet bank record count differs from its manifest')
    return manifest, bank


def ancestry(ids: list[str], items: dict, roots: list[str], maximum_depth: int) -> list[str]:
    children = defaultdict(list)
    observed = set()
    for key in ids:
        node = items[key]
        parent, depth = node['parent'], node['depth']
        if not 1 <= depth <= maximum_depth or depth == 1 and (parent is not None or key not in roots):
            raise ValueError(f'wrong starting depth or resolver provenance for {key}')
        if depth > 1 and (parent not in observed or key not in items[parent]['links']
                          or items[parent]['depth'] + 1 != depth):
            raise ValueError(f'wrong ancestry for {key}')
        observed.add(key)
        children[parent].append(key)
    queue = deque(children[None])
    bfs = []
    while queue:
        node = queue.popleft()
        bfs.append(node)
        queue.extend(children[node])
    if bfs != ids:
        raise ValueError('accepted records are out of breadth-first order')
    tree = []
    queue.extend(reversed(children[None]))
    while queue:
        node = queue.pop()
        tree.append(node)
        queue.extend(reversed(children[node]))
    return tree


def verify_train(row: dict, bank: dict, marker: Markers, shape: dict, counts: Counter) -> None:
    arms, sidecar = row['token_ids'], row['sidecar']
    if not {'O', 'T', 'C', 'L', 'P'} <= arms.keys() or not arms.keys() <= set(POLICIES):
        raise ValueError('missing core paired data policies')
    source_length = sidecar['source_tokens']
    roots = sidecar['roots']
    if len(set(roots)) != len(roots) or len(roots) > shape['root_cap'] or not set(roots) <= bank.keys():
        raise ValueError('root resolver sidecar contains an invalid bank selection')
    sentence_starts = sidecar['source_sentence_starts']
    if sentence_starts != sorted(set(sentence_starts)) or any(not 0 < i < source_length for i in sentence_starts):
        raise ValueError('source-only target context includes an invalid boundary')
    items = {record['id']: record for record in sidecar['accepted']}
    ids = list(items)
    if len(ids) != len(sidecar['accepted']):
        raise ValueError('duplicate accepted blocks')
    for key, item in items.items():
        tokens, links, pos, checksum = bank[key]
        if (item['length'], item['links'], item['block_sha256']) != (len(tokens), links, checksum):
            raise ValueError(f'accepted record differs from the bank: {key}')
        counts[f'records_pos_{pos}'] += 1
        counts[f'records_depth_{item["depth"]}'] += 1
    tree = ancestry(ids, items, roots, shape['depth'])
    orders = sidecar['orders']
    if orders['T'] != tree or orders['L'] != ids or orders['C'] != sorted(ids):
        raise ValueError('layout disagrees with the selection trace')
    if sorted(orders['P']) != sorted(ids):
        raise ValueError('organizer altered the selected blocks')
    if sidecar['auxiliary_tokens'] != sum(len(bank[key][0]) for key in ids):
        raise ValueError('accepted block charges differ from logged auxiliary tokens')
    budget = sidecar['auxiliary_tokens']
    if budget > shape['auxiliary_cap']:
        raise ValueError('auxiliary budget exceeded')
    prefix = arms['O'][:-1]
    for policy, order in orders.items():
        expected = prefix + [token for key in order for token in bank[key][0]] + [marker.eos]
        if arms[policy] != expected:
            raise ValueError(f'{policy} does not serialize the traced bank blocks')
    if 'D' in arms:
        direct = sidecar['direct_ids']
        if direct != sorted(set(direct)) or arms['D'] != prefix + [
                token for key in direct for token in bank[key][0]] + [marker.eos]:
            raise ValueError('direct retrieval sidecar and packed tokens differ')
    elif sidecar['direct_ids'] is not None:
        raise ValueError('unmatched direct policy has an emitted record list')
    if 'R' in arms:
        evidence = sidecar['restatement_evidence']
        if len(evidence) != len(tree):
            raise ValueError('restatement record count differs from the semantic layout')
        cursor = source_length
        for key, entry in zip(tree, evidence, strict=True):
            length = items[key]['length']
            block = arms['R'][cursor:cursor + length]
            cursor += length
            if (block[0] != marker.record or block[-1] != marker.end_record
                    or block.count(marker.definition) != 1 or block.count(marker.links) != 1
                    or block.index(marker.definition) >= block.index(marker.links)
                    or not entry['neutral_id'].startswith('body-') or not entry['verbatim_source_sentences']):
                raise ValueError('restatement block does not have its matched format or evidence')
        if cursor != len(arms['R']) - 1:
            raise ValueError('restatement block lengths do not cover its packed auxiliary tokens')
    counts['changed_tree_level'] += arms['T'] != arms['L']
    counts['changed_tree_organizer'] += arms['T'] != arms['P']
    counts['no_auxiliary_records'] += not ids
    counts['unmatched_restatement'] += 'R' not in arms
    counts['unmatched_direct'] += 'D' not in arms


def inspect_rows(path: Path, split: str, manifest: dict, marker: Markers, bank: dict,
                 seen: dict, sample_size: int):
    counts = Counter()
    sample = defaultdict(list)
    shape = manifest['policy_shape']
    evidence_seen = seen['source_hashes']
    docs_seen = seen['document_ids']
    blocks_seen = seen['blocks']
    data = manifest['splits'][split]
    if digest(path) != data['sha256']:
        raise ValueError(f'{split} data hash differs from its manifest')
    with path.open() as stream:
        while line := stream.readline():
            row = json.loads(line)
            arms, meta = row['token_ids'], row['sidecar']
            doc = meta['id']
            source = meta['source']
            source_file, interval, part = doc.rsplit(':', 2)
            start, end = map(int, interval.split('-', 1))
            block = start // (GROUP_LINES * GROUPS_PER_BLOCK)
            if (source_file != source or start % GROUP_LINES or end != start + GROUP_LINES - 1
                    or int(part) < 0 or block != meta['source_block']):
                raise ValueError(f'wrong source interval for {doc}')
            expected_development = keyed(manifest['seed'], source, block, 'split') % 20 == 0
            if expected_development != (split == 'development') or blocks_seen.setdefault((source, block), split) != split:
                raise ValueError(f'document has crossed its source split: {doc}')
            checksum = meta['text_sha256']
            if doc in docs_seen or checksum in evidence_seen:
                raise ValueError(f'duplicate retained source excerpt: {doc}')
            docs_seen.add(doc)
            evidence_seen.add(checksum)
            source_length = meta['source_tokens']
            prefix = arms['O'][:-1]
            if not 0 < source_length <= shape['source_cap'] or source_length != len(prefix):
                raise ValueError(f'ordinary text contains an invalid source length: {doc}')
            if any(not 0 <= item < marker.record or item == marker.eos for item in prefix):
                raise ValueError(f'ordinary text contains a reserved marker: {doc}')
            for policy, ids in arms.items():
                if (len(ids) > 511 or ids[-1] != marker.eos or ids.count(marker.eos) != 1
                        or ids[:source_length] != prefix or policy != 'O' and len(ids) != len(arms['T'])):
                    raise ValueError(f'invalid shared source, length or EOS for {doc} {policy}')
                counts[f'{policy}_eligible'] += 1
                counts[f'{policy}_emitted_tokens'] += len(ids) + 1
            if split == 'train':
                verify_train(row, bank, marker, shape, counts)
            elif set(arms) != {'O'}:
                raise ValueError('plain-language development split contains augmented policies')
            counts['examples'] += 1
            counts['source_tokens'] += source_length
            sample[source].append((hashlib.sha256(('stage-ii-b-replay-v1/' + doc).encode()).digest(), doc))
    for field, count in data['counts'].items():
        if not field.startswith('excluded_') and counts[field] != count:
            raise ValueError(f'{split} realized count for {field} differs from release manifest')
    return counts, {doc for rows in sample.values() for _, doc in nsmallest(sample_size, rows)}


def raw_excerpts(sources: Path, docs: set[str], tokenizer: LiteralTokenizer, cap: int):
    by_source = defaultdict(list)
    for doc in docs:
        source, span, part = doc.rsplit(':', 2)
        start, end = map(int, span.split('-', 1))
        by_source[source].append((start, end, int(part)))
    for name, locations in by_source.items():
        current = 0
        group = -1
        with (sources / name).open() as file:
            for start, end, part in sorted(locations):
                if group != start:
                    text = ''.join(islice(file, start - current, end - current + 1))
                    pieces = tuple(segment(text, tokenizer, cap))
                    current, group = end + 1, start
                excerpt = Excerpt(name, start, end, part, pieces[part])
                yield excerpt.identifier, excerpt


def replay_sample(paths: dict, selected: dict, args, manifest: dict) -> dict:
    tokenizer = LiteralTokenizer(args.tokenizer)
    shape = manifest['policy_shape']
    synsets, _ = read_wordnet(args.wordnet)
    bank, _ = bank_records(synsets, 3)
    expander = Expander(bank, tokenizer, Resolver(synsets, max_roots=shape['root_cap']), tokenizer.markers)
    ranker = DirectRanker(synsets)
    report = {}
    for split, path in paths.items():
        examples = dict(raw_excerpts(args.sources, selected[split], tokenizer, shape['source_cap']))
        checked = Counter()
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                info = row['sidecar']
                if (example := examples.get(info['id'])) is None:
                    continue
                text = example.text
                if hashlib.sha256(text.encode()).hexdigest() != info['text_sha256']:
                    raise ValueError(f'raw source digest differs for {example.identifier}')
                source_ids = list(tokenizer(text))
                if source_ids + [tokenizer.markers.eos] != row['token_ids']['O']:
                    raise ValueError('pinned tokenizer did not reproduce the plain prefix')
                if split == 'train':
                    arms, sidecar = materialize(example, expander, ranker, depth=shape['depth'],
                                                budget=shape['auxiliary_cap'], context=511)
                    info = {key: val for key, val in info.items() if key != 'source_block'}
                    if arms != row['token_ids'] or json.loads(json.dumps(sidecar)) != info:
                        raise ValueError(f'deterministic policy replay differs for {example.identifier}')
                    empty = expander.select(text, depth=0, budget=shape['auxiliary_cap'], context=511)
                    if list(empty.serialize(())) != row['token_ids']['O']:
                        raise ValueError('depth-zero serialization differs from ordinary text')
                    if any(sentence not in text for item in info['restatement_evidence']
                           for sentence in item['verbatim_source_sentences']):
                        raise ValueError('restatement evidence does not occur in the raw source')
                checked[example.source] += 1
        if sum(checked.values()) != len(examples):
            raise ValueError(f'{split} replay sample was not completely covered')
        report[split] = checked
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('release', type=Path)
    parser.add_argument('bank', type=Path)
    parser.add_argument('sources', type=Path)
    parser.add_argument('wordnet', type=Path)
    parser.add_argument('tokenizer', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--sample-per-source', type=int, default=64)
    args = parser.parse_args()
    if args.sample_per_source < 1 or args.output.exists():
        parser.error('require a positive replay sample and an unused output path')
    started = time.perf_counter()
    path = args.release / 'manifest.json'
    release = json.loads(path.read_text())
    bank, records = bank_manifest(args.bank)
    if digest(args.tokenizer) != bank['tokenizer_sha256'] or release['tokenizer_sha256'] != bank['tokenizer_sha256']:
        raise ValueError('paired source and bank do not share the audited tokenizer')
    for source, checksum in release['source_hashes'].items():
        if digest(args.sources / source) != checksum:
            raise ValueError(f'raw source content differs from the manifest: {source}')
    for name, checksum in bank['source_hashes'].items():
        if release['bank_source_hashes'][name] != checksum or digest(args.wordnet / name) != checksum:
            raise ValueError(f'WordNet source differs from the manifest: {name}')
    markers = Markers(*bank['marker_ids'])
    seen = {'source_hashes': set(), 'document_ids': set(), 'blocks': {}}
    paths = {split: args.release / f'{split}.jsonl' for split in ('development', 'train')}
    results, selected = {}, {}
    for split, data in paths.items():
        results[split], selected[split] = inspect_rows(data, split, release, markers, records, seen,
                                                      args.sample_per_source)
    del records
    replay = replay_sample(paths, selected, args, release)
    result = {'scope': 'Whole-release structural verification and source-stratified deterministic replay. No independent test questions were opened.',
              'release_manifest_sha256': digest(path), 'bank_records_sha256': bank['records_sha256'],
              'verification_code_sha256': digest(Path(__file__)),
              'structural_checks': results, 'exact_replay_by_source': replay,
              'selected_sample_sha256': hashlib.sha256(json.dumps({split: sorted(ids) for split, ids in selected.items()},
                                                                  sort_keys=True).encode()).hexdigest(),
              'seconds': time.perf_counter() - started}
    with args.output.open('x') as output:
        json.dump(result, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
