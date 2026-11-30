"""Screen development prompts against the released source and auxiliary text."""

import argparse
import hashlib
import json
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from tokenizers import Tokenizer

from .stage_ii_b_bank import digest


WORDS = re.compile(r'[^\W_]+(?:[./-][^\W_]+)*')
GRAM_SIZE = 5
EXACT_SIZE = 12
LEXICAL_MINIMUM = 4
LEXICAL_COVERAGE = .4


def normalized(text: str) -> tuple[str, ...]:
    return tuple(WORDS.findall(unicodedata.normalize('NFKC', text).casefold()))


def grams(tokens: tuple[str, ...], size: int) -> set[tuple[str, ...]]:
    return {tokens[i:i + size] for i in range(len(tokens) - size + 1)}


class Prompts:
    def __init__(self, path: Path):
        self.short = defaultdict(set)
        self.long = defaultdict(set)
        self.counts = {}
        self.rows = {}
        self.total = 0
        with path.open() as file:
            for line in file:
                row = json.loads(line)
                self.total += 1
                fields = [('context', row['context']), ('question', row['question'])]
                fields.extend((f'candidate-{i}', value) for i, value in enumerate(row['options']))
                for role, text in fields:
                    tokens = normalized(text)
                    if len(tokens) < EXACT_SIZE:
                        continue
                    key = hashlib.sha256(' '.join(tokens).encode()).hexdigest()
                    self.rows.setdefault(key, {'id': row['id'], 'field': role, 'text': text})
                    near = grams(tokens, GRAM_SIZE)
                    self.counts[key] = len(near)
                    for item in near:
                        self.short[item].add(key)
                    for item in grams(tokens, EXACT_SIZE):
                        self.long[item].add(key)

    def hits(self, text: str) -> tuple[set, set]:
        tokens = normalized(text)
        exact = set()
        for item in grams(tokens, EXACT_SIZE):
            exact.update(self.long.get(item, ()))
        counts = Counter(key for item in grams(tokens, GRAM_SIZE) for key in self.short.get(item, ()))
        near = {key for key, count in counts.items()
                if count >= LEXICAL_MINIMUM and count / self.counts[key] >= LEXICAL_COVERAGE}
        return exact, near


def corpus_views(release: Path, bank: Path, tokenizer: Tokenizer):
    with (release / 'train.jsonl').open() as file:
        for line in file:
            row = json.loads(line)
            meta = row['sidecar']
            yield 'plain_source', meta['id'], tokenizer.decode(row['token_ids']['O'][:-1])
            for record in meta['restatement_evidence']:
                for sentence in record['verbatim_source_sentences']:
                    yield 'restatement', f'{meta["id"]}/{record["neutral_id"]}', sentence
    with (bank / 'records.jsonl').open() as file:
        for line in file:
            row = json.loads(line)
            yield 'bank_definition', row['id'], row['definition']


def audit(panel: Path, release: Path, bank: Path, tokenizer_path: Path) -> dict:
    started = time.perf_counter()
    manifest = json.loads((release / 'manifest.json').read_text())
    bank_manifest = json.loads((bank / 'manifest.json').read_text())
    hashes = {'train': digest(release / 'train.jsonl'), 'bank': digest(bank / 'records.jsonl'),
              'tokenizer': digest(tokenizer_path), 'panel': digest(panel)}
    if (hashes['train'] != manifest['splits']['train']['sha256'] or
            hashes['bank'] != bank_manifest['records_sha256']
            or hashes['tokenizer'] != bank_manifest['tokenizer_sha256']
            or hashes['tokenizer'] != manifest['tokenizer_sha256']):
        raise ValueError('source release or tokenizer hash does not match the registered manifest')
    prompts = Prompts(panel)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    counts = defaultdict(Counter)
    examples = []
    for kind, identifier, text in corpus_views(release, bank, tokenizer):
        exact, near = prompts.hits(text)
        row = counts[kind]
        row['scanned'] += 1
        row['exact_hit_documents'] += bool(exact)
        row['lexical_hit_documents'] += bool(near)
        row['distinct_fragment_matches'] += len(exact | near)
        if (exact or near) and len(examples) < 32:
            examples.append({'corpus_channel': kind, 'corpus_id': identifier,
                             'corpus_text_sha256': hashlib.sha256(text.encode()).hexdigest(),
                             'exact': [prompts.rows[key] for key in sorted(exact)],
                             'lexical': [prompts.rows[key] for key in sorted(near)]})
    return {'scope': 'Development lexical screening on plain sources, bank definitions and emitted restatement evidence',
            'panel_rows': prompts.total, 'distinct_screened_fragments': len(prompts.rows),
            'minimum_fragment_words': EXACT_SIZE, 'exact_shingle_size': EXACT_SIZE, 'lexical_shingle_size': GRAM_SIZE,
            'lexical_minimum_shared': LEXICAL_MINIMUM, 'lexical_minimum_fraction': LEXICAL_COVERAGE,
            'input_sha256': hashes, 'corpus_counts': counts, 'example_hits': examples,
            'seconds': time.perf_counter() - started}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('panel', 'release', 'bank', 'tokenizer', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('require a fresh screening output path')
    result = audit(args.panel, args.release, args.bank, args.tokenizer)
    with args.output.open('x') as file:
        json.dump(result, file, indent=2)
        file.write('\n')


if __name__ == '__main__':
    main()
