"""Build the Stage II-B WordNet bank and deterministic source-only resolver."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from heapq import nsmallest
from math import log1p
from pathlib import Path

from .rse import Expander, Markers, Record

DATA_FILES = ('data.noun', 'data.verb', 'data.adj', 'data.adv')
SPECIAL_STRINGS = ('<unk>', '<s>', '</s>', '<pad>', '<mask>')
ADDED_MARKERS = ('<rse_record>', '<rse_definition>', '<rse_links>', '<rse_separator>', '<rse_end>')
WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")
STOP = frozenset('a an and are as at be been but by can could did do does for from had has have he '
                 'her here him his how i if in is it its may me might my no nor not of on one or our '
                 'out per she so some than that the their them then there these they this those to '
                 'up us was we were what when where which who will with would you your'.split())
# Ordered to favor usable semantic relationships when a synset has many links.
RELATIONS = ('@', '@i', '%p', '#p', '%s', '#s', '%m', '#m', '*', '>', '=', '&', '^', '\\', '$', '~', '~i')


def words(text: str) -> tuple[str, ...]:
    normalized = unicodedata.normalize('NFKC', text).casefold().replace('_', ' ')
    return tuple(WORD.findall(normalized))


def significant(tokens) -> frozenset[str]:
    return frozenset(token for token in tokens if token not in STOP and len(token) > 1)


def sense_id(offset: str, pos: str) -> str:
    return f'wn31-{pos.replace("s", "a")}{offset}'


@dataclass(frozen=True, slots=True)
class Synset:
    identifier: str
    part_of_speech: str
    lemmas: tuple[str, ...]
    gloss: str
    pointers: tuple[tuple[str, str], ...]
    source: str

    @property
    def definition(self) -> str:
        # The published examples stay in the provenance gloss.
        return self.gloss.split('; "', 1)[0]


def read_wordnet(directory: Path) -> tuple[dict[str, Synset], str]:
    synsets = {}
    license_text = []
    for name in DATA_FILES:
        with (directory / name).open(encoding='latin-1') as file:
            for line in file:
                if not line or not line[0].isdigit():
                    if name == 'data.noun':
                        license_text.append(line.rstrip())
                    continue
                raw_entry, separator, gloss = line.partition('|')
                fields = raw_entry.split()
                identifier = sense_id(fields[0], fields[2])
                word_end = 4 + 2 * int(fields[3], 16)
                lemmas = tuple(fields[4:word_end:2])
                pointer_count = int(fields[word_end])
                pointers = []
                for p in range(word_end + 1, word_end + 1 + 4 * pointer_count, 4):
                    symbol, offset, part, scope = fields[p:p+4]
                    if scope == '0000' and symbol in RELATIONS:
                        pointers.append((symbol, sense_id(offset, part)))
                if not separator or not gloss.strip() or identifier in synsets:
                    raise ValueError(f'invalid or duplicate WordNet record {identifier} in {name}')
                synsets[identifier] = Synset(identifier, fields[2], lemmas, gloss.strip(), tuple(pointers), name)
    if not synsets or not any('WordNet 3.1 Copyright' in line for line in license_text):
        raise ValueError('expected Princeton WordNet 3.1 with license notice')
    return synsets, '\n'.join(license_text) + '\n'


def bank_records(synsets: dict[str, Synset], max_links: int) -> tuple[dict[str, Record], dict]:
    if max_links < 0:
        raise ValueError('link cap must be nonnegative')
    precedence = {relation: rank for rank, relation in enumerate(RELATIONS)}
    records = {}
    links_by_record = {}
    for identifier, synset in synsets.items():
        pointers = sorted(set(synset.pointers), key=lambda p: (precedence[p[0]], p[1]))
        by_destination = {}
        for relation, destination in pointers:
            if destination in synsets and destination != identifier:
                by_destination.setdefault(destination, relation)
        links = tuple(by_destination.items())[:max_links]
        records[identifier] = Record(identifier, synset.definition, tuple(d for d, _ in links))
        links_by_record[identifier] = links
    return records, links_by_record


class Resolver:
    """Greedy multiword lookup with gloss-context disambiguation and abstention."""

    def __init__(self, synsets: dict[str, Synset], *, max_roots: int = 6) -> None:
        if max_roots < 1:
            raise ValueError('max_roots must be positive')
        indexed = defaultdict(set)
        self.signatures = {}
        for sense, synset in synsets.items():
            spellings = [words(lemma) for lemma in synset.lemmas]
            for phrase in spellings:
                if phrase and len(phrase) <= 5 and significant(phrase):
                    indexed[phrase].add(sense)
            self.signatures[sense] = significant((*words(synset.definition),
                                                   *(word for phrase in spellings for word in phrase)))
        self.indexed = {phrase: tuple(sorted(ids)) for phrase, ids in indexed.items()}
        self.max_roots = max_roots

    def __call__(self, source: str) -> tuple[str, ...]:
        tokens = words(source)
        roots = {}
        cursor = 0
        while cursor < len(tokens) and len(roots) < self.max_roots:
            matches = ()
            for end in range(min(cursor + 5, len(tokens)), cursor, -1):
                phrase = tokens[cursor:end]
                matches = self.indexed.get(phrase, ())
                if matches:
                    break
            if not matches:
                cursor += 1
                continue
            if len(matches) == 1:
                roots.setdefault(matches[0], None)
            else:
                context = significant((*tokens[max(0, cursor - 32):cursor], *tokens[end:end + 32]))
                ranked = sorted((-len(context & self.signatures[sense]), sense) for sense in matches)
                # Abstain at zero evidence or an unresolved best-score tie.
                if ranked[0][0] < 0 and ranked[0][0] < ranked[1][0]:
                    roots.setdefault(ranked[0][1], None)
            cursor = end
        return tuple(roots)


class DirectRanker:
    """Inverted BM25 over the same bank, with a bounded source-only shortlist."""

    def __init__(self, synsets: dict[str, Synset]) -> None:
        postings = defaultdict(list)
        lengths = {}
        for sense, synset in synsets.items():
            counts = Counter(w for w in words(' '.join((*synset.lemmas, synset.definition)))
                             if w not in STOP and len(w) > 1)
            lengths[sense] = counts.total()
            for word, count in counts.items():
                postings[word].append((sense, count))
        mean = sum(lengths.values()) / len(lengths)
        self.postings = {}
        for word, rows in postings.items():
            idf = log1p((len(synsets) - len(rows) + .5) / (len(rows) + .5))
            self.postings[word] = tuple((sense, idf * count * 2.2 /
                                        (count + 1.2 * (.25 + .75 * lengths[sense] / mean)))
                                        for sense, count in rows)

    def __call__(self, source: str, *, limit: int = 64) -> tuple[str, ...]:
        scores = defaultdict(float)
        for token in sorted(significant(words(source))):
            for sense, score in self.postings.get(token, ()):
                scores[sense] += score
        return tuple(nsmallest(limit, scores, key=lambda sense: (-scores[sense], sense)))


class LiteralTokenizer:
    """Keep the upstream BPE and reserve additional IDs uniformly across data arms."""

    def __init__(self, tokenizer: Path) -> None:
        from tokenizers import Tokenizer

        self.backend = Tokenizer.from_file(str(tokenizer))
        base = self.backend.get_vocab_size()
        self.vocabulary = base + len(ADDED_MARKERS)
        self.bos = self.backend.token_to_id('<s>')
        eos = self.backend.token_to_id('</s>')
        self.markers = Markers(*range(base, self.vocabulary), eos)

    def __call__(self, text: str) -> tuple[int, ...]:
        text = unicodedata.normalize('NFKC', text)
        for token in (*SPECIAL_STRINGS, *ADDED_MARKERS):
            text = text.replace(token, token.replace('<', '< ', 1))
        return tuple(self.backend.encode(text, add_special_tokens=False).ids)


def digest(path: Path) -> str:
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wordnet', type=Path)
    parser.add_argument('tokenizer', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--max-links', type=int, default=3)
    args = parser.parse_args()
    synsets, license_text = read_wordnet(args.wordnet)
    records, links = bank_records(synsets, args.max_links)
    tokenizer = LiteralTokenizer(args.tokenizer)
    expander = Expander(records, tokenizer, lambda source: (), tokenizer.markers)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'WORDNET-LICENSE.txt').write_text(license_text)
    with (args.output / 'records.jsonl').open('x') as file:
        for sense in sorted(synsets):
            synset = synsets[sense]
            row = {'id': sense, 'lemmas': synset.lemmas, 'pos': synset.part_of_speech,
                   'original_gloss': synset.gloss, 'definition': records[sense].definition,
                   'links': links[sense], 'tokens': expander.blocks[sense], 'source': synset.source}
            print(json.dumps(row, separators=(',', ':')), file=file)
    manifest = {
        'source': 'Princeton WordNet 3.1',
        'source_hashes': {name: digest(args.wordnet / name) for name in DATA_FILES},
        'link_cap': args.max_links, 'pointer_precedence': RELATIONS,
        'tokenizer_sha256': digest(args.tokenizer), 'marker_ids': tokenizer.markers.ids,
        'records': len(synsets), 'records_sha256': digest(args.output / 'records.jsonl'),
        'pos_counts': Counter(record.part_of_speech for record in synsets.values()),
        'block_token_range': [min(map(len, expander.blocks.values())), max(map(len, expander.blocks.values()))],
    }
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
