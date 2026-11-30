"""Build an isolated BabyLM corpus release for Stage II-B development."""

import argparse
import hashlib
import json
import re
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from heapq import nsmallest
from pathlib import Path

from .rse import Expander
from .stage_ii_b_bank import DirectRanker, LiteralTokenizer, Resolver, bank_records, digest, read_wordnet
from .stage_ii_b_corpus import Excerpt, materialize, segment

GROUP_LINES = 8
GROUPS_PER_BLOCK = 64
DEDUPE_TOKENS = re.compile(r'\w+|[^\w\s]')


def keyed(seed: int, source: str, index: int, role: str) -> int:
    key = json.dumps((seed, source, index, role), separators=(',', ':')).encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), 'big')


def grouped_lines(path: Path) -> Iterable[tuple[int, str]]:
    chunk = []
    with path.open() as file:
        for index, line in enumerate(file):
            chunk.append(line)
            if len(chunk) == GROUP_LINES:
                yield index // GROUP_LINES, ''.join(chunk)
                chunk.clear()


def selected_excerpts(path: Path, tokenization: LiteralTokenizer, *, seed: int, split: str,
                      count: int, max_tokens: int) -> Iterable[Excerpt]:
    def candidates():
        for group, text in grouped_lines(path):
            block = group // GROUPS_PER_BLOCK
            development = keyed(seed, path.name, block, 'split') % 20 == 0
            if development == (split == 'development') and text.strip():
                yield keyed(seed, path.name, group, 'sample'), group, text

    for _, group, text in sorted(nsmallest(count, candidates()), key=lambda row: row[1]):
        start = group * GROUP_LINES
        for part, excerpt in enumerate(segment(text, tokenization, max_tokens)):
            yield Excerpt(path.name, start, start + GROUP_LINES - 1, part, excerpt)


def fingerprint(tokens: tuple[str, ...]) -> int | None:
    if len(tokens) < 20:
        return None
    trigrams = set(zip(tokens, tokens[1:], tokens[2:]))
    bits = [0] * 64
    for trigram in trigrams:
        code = int.from_bytes(hashlib.blake2b(' '.join(trigram).encode(), digest_size=8).digest(), 'big')
        for bit in range(64):
            bits[bit] += 1 if code & (1 << bit) else -1
    return sum(1 << i for i, value in enumerate(bits) if value >= 0)


class DuplicateIndex:
    """Catch exact text and near duplicates of longer excerpts across split boundaries."""

    def __init__(self) -> None:
        self.exact = set()
        self.bands = defaultdict(set)

    def admit(self, text: str) -> tuple[bool, str]:
        normalized = unicodedata.normalize('NFKC', text).casefold()
        tokens = tuple(DEDUPE_TOKENS.findall(normalized))
        exact = hashlib.sha256(' '.join(tokens).encode()).digest()
        if not tokens or exact in self.exact:
            return False, 'exact_or_empty'
        approximation = fingerprint(tokens)
        if approximation is not None:
            bands = [(i, (approximation >> (16 * i)) & 0xffff) for i in range(4)]
            if any((other ^ approximation).bit_count() <= 3 for band in bands
                   for other in self.bands.get(band, ())):
                return False, 'near'
            for band in bands:
                self.bands[band].add(approximation)
        self.exact.add(exact)
        return True, ''


def rows(paths: list[Path], tokenizer: LiteralTokenizer, split: str, *, seed: int,
         train_groups: int, dev_groups: int, cap: int) -> Iterable[Excerpt]:
    corpus_size = sum(path.stat().st_size for path in paths)
    for path in paths:
        count = (dev_groups if split == 'development'
                 else max(1, round(train_groups * path.stat().st_size / corpus_size)))
        yield from selected_excerpts(path, tokenizer, seed=seed, split=split, count=count, max_tokens=cap)


def build(args) -> dict:
    start = time.perf_counter()
    tokenizer = LiteralTokenizer(args.tokenizer)
    synsets, _ = read_wordnet(args.wordnet)
    records, _ = bank_records(synsets, 3)
    expander = Expander(records, tokenizer, Resolver(synsets, max_roots=3), tokenizer.markers)
    ranker = DirectRanker(synsets)
    paths = sorted(args.sources.glob('*.train.txt'))
    if not paths:
        raise ValueError('expected the six pinned BabyLM source files')
    args.output.mkdir(parents=True, exist_ok=False)
    dedup = DuplicateIndex()
    blocks = {}
    results = {}
    for split in ('development', 'train'):
        counts = Counter()
        by_source = defaultdict(Counter)
        destination = args.output / f'{split}.jsonl'
        with destination.open('x') as file:
            for excerpt in rows(paths, tokenizer, split, seed=args.seed, train_groups=args.train_groups,
                                dev_groups=args.dev_groups, cap=254):
                allowed, reason = dedup.admit(excerpt.text)
                if not allowed:
                    counts[f'excluded_{reason}'] += 1
                    continue
                block = (excerpt.source, excerpt.start_line // (GROUP_LINES * GROUPS_PER_BLOCK))
                if blocks.setdefault(block, split) != split:
                    raise ValueError('source block crossed the split boundary')
                if split == 'train':
                    token_ids, info = materialize(excerpt, expander, ranker, depth=3, budget=256, context=511)
                else:
                    source = tokenizer(excerpt.text)
                    token_ids = {'O': [*source, tokenizer.markers.eos]}
                    info = {'id': excerpt.identifier, 'source': excerpt.source, 'source_tokens': len(source),
                            'source_sentence_starts': [],
                            'text_sha256': hashlib.sha256(excerpt.text.encode()).hexdigest()}
                info['source_block'] = block[1]
                file.write(json.dumps({'token_ids': token_ids, 'sidecar': info},
                                      separators=(',', ':')) + '\n')
                counts['examples'] += 1
                counts['source_tokens'] += info['source_tokens']
                by_source[excerpt.source]['examples'] += 1
                by_source[excerpt.source]['source_tokens'] += info['source_tokens']
                if split == 'train':
                    counts['changed_tree_level'] += token_ids['T'] != token_ids['L']
                for arm, tokens in token_ids.items():
                    counts[f'{arm}_eligible'] += 1
                    counts[f'{arm}_emitted_tokens'] += len(tokens) + 1
                if counts['examples'] % 5000 == 0:
                    print(f'{split}: {counts["examples"]:,} excerpts', flush=True)
        if not counts['examples']:
            raise ValueError(f'no retained excerpts for {split}')
        results[split] = {'counts': counts, 'per_source': by_source, 'sha256': digest(destination)}
    manifest = {
        'scope': 'development data release; the independent delayed-task test set is absent',
        'seed': args.seed,
        'splitting': {'lines_per_group': GROUP_LINES, 'groups_per_block': GROUPS_PER_BLOCK,
                      'development_block_rule': 'keyed(source, block, split) mod 20 == 0',
                      'development_priority_for_dedup': True,
                      'near_duplicate_rule': '64-bit trigram SimHash, at most 3 differing bits, at least 20 words',
                      'train_group_quota_total': args.train_groups, 'dev_group_quota_per_source': args.dev_groups},
        'policy_shape': {'depth': 3, 'root_cap': 3, 'auxiliary_cap': 256, 'source_cap': 254},
        'source_hashes': {path.name: digest(path) for path in paths},
        'tokenizer_sha256': digest(args.tokenizer),
        'bank_source_hashes': {path.name: digest(path) for path in sorted(args.wordnet.glob('data.*'))},
        'splits': results,
        'build_seconds': time.perf_counter() - start,
    }
    with (args.output / 'manifest.json').open('x') as file:
        json.dump(manifest, file, indent=2)
        file.write('\n')
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path)
    parser.add_argument('wordnet', type=Path)
    parser.add_argument('tokenizer', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=581390)
    parser.add_argument('--train-groups', type=int, default=24000)
    parser.add_argument('--dev-groups', type=int, default=192)
    args = parser.parse_args()
    if min(args.train_groups, args.dev_groups) < 1:
        parser.error('positive group counts required')
    manifest = build(args)
    print(json.dumps({name: row['counts'] for name, row in manifest['splits'].items()}, indent=2))


if __name__ == '__main__':
    main()
