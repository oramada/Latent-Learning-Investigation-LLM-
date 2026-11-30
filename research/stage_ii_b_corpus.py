"""Materialize and audit matched Stage II-B text policies on development sources."""

import argparse
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .organization import Accessibility
from .rse import Expander, Record, Selection, Tokens
from .stage_ii_b_bank import DirectRanker, LiteralTokenizer, Resolver, bank_records, digest, read_wordnet

POLICIES = ('O', 'R', 'D', 'C', 'T', 'L', 'P')
SENTENCES = re.compile(r'(?<=[.!?])\s+|\n+')


@dataclass(frozen=True, slots=True)
class Excerpt:
    source: str
    start_line: int
    end_line: int
    part: int
    text: str

    @property
    def identifier(self) -> str:
        return f'{self.source}:{self.start_line}-{self.end_line}:{self.part}'


def segment(text: str, encode, limit: int) -> Iterable[str]:
    remaining = text.strip()
    while remaining:
        if len(encode(remaining)) <= limit:
            yield remaining
            return
        # Find a prefix that fits on word boundaries, advancing even for an overlong word.
        boundaries = [m.start() for m in re.finditer(r'\s+', remaining)]
        lo, hi = 0, len(boundaries)
        while lo < hi:
            mid = (lo + hi) // 2
            if len(encode(remaining[:boundaries[mid]])) <= limit:
                lo = mid + 1
            else:
                hi = mid
        if lo:
            cut = boundaries[lo - 1]
            sentences = [m.start() for m in SENTENCES.finditer(remaining, 0, cut + 1)
                         if m.start() > cut // 2]
            if sentences and len(encode(remaining[:sentences[-1]])) <= limit:
                cut = sentences[-1]
        else:
            lo, hi = 1, len(remaining)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if len(encode(remaining[:mid])) <= limit:
                    lo = mid
                else:
                    hi = mid - 1
            cut = lo
        chunk = remaining[:cut].strip()
        if not chunk or len(encode(chunk)) > limit:
            raise ValueError('source could not be segmented into valid token blocks')
        yield chunk
        remaining = remaining[cut:].lstrip()


def development_excerpts(directory: Path, encode, limit: int, per_source: int) -> Iterable[Excerpt]:
    """Draw a deterministic development sample from spaced, nonoverlapping line groups."""
    for file in sorted(directory.glob('*.train.txt')):
        rows = []
        with file.open() as stream:
            for line, text in enumerate(stream):
                group, slot = divmod(line, 8)
                if group % 128 != 19:
                    continue
                rows.append(text)
                if slot != 7:
                    continue
                for part, chunk in enumerate(segment(''.join(rows), encode, limit)):
                    yield Excerpt(file.name, line - 7, line, part, chunk)
                rows = []
                if group // 128 + 1 >= per_source:
                    break


def first_exact_match(lengths: list[int], cost: int) -> tuple[int, ...] | None:
    """Choose the earliest feasible ranked index at each positive-length block."""
    if cost < 0 or any(length <= 0 for length in lengths):
        raise ValueError('matching requires positive block lengths and a nonnegative cost')
    mask = (1 << (cost + 1)) - 1
    suffix = [1] * (len(lengths) + 1)
    for i in range(len(lengths) - 1, -1, -1):
        rest = suffix[i + 1]
        suffix[i] = rest | ((rest << lengths[i]) & mask)
    if not suffix[0] & (1 << cost):
        return None
    remaining = cost
    selected = []
    for i, length in enumerate(lengths):
        if length <= remaining and suffix[i + 1] & (1 << (remaining - length)):
            selected.append(i)
            remaining -= length
            if remaining == 0:
                break
    return tuple(selected)


def exact_direct(expander: Expander, ranker: DirectRanker, text: str,
                 cost: int, context: int) -> Selection | None:
    if cost == 0:
        return expander.direct(text, (), budget=0, context=context)
    ranked = ranker(text)
    chosen = first_exact_match([len(expander.blocks[sense]) for sense in ranked], cost)
    if chosen is None:
        return None
    selection = expander.direct(text, (ranked[i] for i in chosen), budget=cost, context=context)
    if selection.auxiliary_tokens != cost:
        raise ValueError('direct selection did not reproduce exact-fit ranking')
    return selection


def restatement(expander: Expander, text: str, selection: Selection) -> tuple[Tokens | None, list]:
    """Repeat whole verbatim source sentences inside neutral length-matched records."""
    clauses = tuple(dict.fromkeys(s.strip() for s in SENTENCES.split(text)
                                  if s.strip().endswith(('.', '!', '?'))))
    pool = [(source, tuple(expander.tokenize(source))) for source in clauses]
    if not selection.accepted:
        return selection.serialize(()), []
    accepted = {item.record.sense: item for item in selection.accepted}
    neutral = {sense: f'body-{slot:02d}' for slot, sense in enumerate(accepted)}
    linked = sorted({link for item in accepted.values() for link in item.record.links if link not in neutral})
    neutral.update({sense: f'reference-{slot:02d}' for slot, sense in enumerate(linked)})
    pieces: list[int] = []
    evidence = []
    for sense in selection.order('tree'):
        item = accepted[sense]
        links = tuple(neutral[s] for s in item.record.links)
        blank = expander.encode(Record(neutral[sense], '', links))
        marker = expander.markers
        line_start = blank.index(marker.definition) + 1
        line_end = blank.index(marker.links)
        cost = len(item.tokens) - len(blank) + line_end - line_start
        if cost < 1:
            return None, []
        choices = {0: ()}
        for size in range(cost + 1):
            if size not in choices:
                continue
            for index, (_, tokens) in enumerate(pool):
                next_size = size + len(tokens)
                if tokens and next_size <= cost:
                    proposal = (*choices[size], index)
                    if next_size not in choices or (len(proposal), proposal) < (
                            len(choices[next_size]), choices[next_size]):
                        choices[next_size] = proposal
        if cost not in choices:
            return None, []
        sentences = [pool[i][0] for i in choices[cost]]
        body = tuple(token for i in choices[cost] for token in pool[i][1])
        block = blank[:line_start] + body + blank[line_end:]
        if len(block) != len(item.tokens) or any(sentence not in text for sentence in sentences):
            raise ValueError('restatement changed budget or added unobserved text')
        pieces.extend(block)
        evidence.append({'neutral_id': neutral[sense], 'verbatim_source_sentences': sentences})
    return selection.source + tuple(pieces) + (selection.eos,), evidence


def materialize(excerpt: Excerpt, expander: Expander, ranker: DirectRanker,
                *, depth: int, budget: int, context: int) -> tuple[dict, dict]:
    text = excerpt.text
    choice = expander.select(text, depth=depth, budget=budget, context=context)
    organizer = Accessibility(choice)
    result = organizer.optimize(seeds=(611, 751), swap_cap=12)
    orders = {'C': choice.order('canonical'), 'T': choice.order('tree'),
              'L': choice.order('level'), 'P': result.layout}
    arms = {'O': list(choice.source + (choice.eos,))}
    arms.update({policy: list(choice.serialize(order)) for policy, order in orders.items()})
    if any(Counter(arms[arm]) != Counter(arms['T']) for arm in ('C', 'L', 'P')):
        raise ValueError('identical-content policies must share the token multiset')
    other = exact_direct(expander, ranker, text, choice.auxiliary_tokens, context)
    controls, evidence = restatement(expander, text, choice)
    if other is not None:
        arms['D'] = list(other.serialize(other.order('canonical')))
    if controls is not None:
        arms['R'] = list(controls)
    if any(len(tokens) != len(arms['T']) for policy, tokens in arms.items() if policy != 'O'):
        raise ValueError('materialized comparators must match emitted augmented length')
    for policy, tokens in arms.items():
        if tokens[:len(choice.source)] != list(choice.source) or len(tokens) > context:
            raise ValueError(f'invalid source prefix or example length in policy {policy}')
    source_boundaries = []
    for match in SENTENCES.finditer(text):
        prefix = tuple(expander.tokenize(text[:match.end()].rstrip()))
        if 0 < len(prefix) < len(choice.source) and choice.source[:len(prefix)] == prefix:
            source_boundaries.append(len(prefix))
    record_lengths = {item.record.sense: len(item.tokens) for item in choice.accepted}
    sidecar = {
        'id': excerpt.identifier, 'source': excerpt.source, 'source_tokens': len(choice.source),
        'auxiliary_tokens': choice.auxiliary_tokens, 'text_sha256': hashlib.sha256(text.encode()).hexdigest(),
        'source_sentence_starts': sorted(set(source_boundaries)),
        'roots': expander.resolve(text),
        'accepted': [{'id': item.record.sense, 'parent': item.parent, 'depth': item.depth,
                      'block_sha256': hashlib.sha256(json.dumps(item.tokens).encode()).hexdigest(),
                      'links': item.record.links, 'length': record_lengths[item.record.sense]}
                     for item in choice.accepted],
        'orders': orders, 'direct_ids': None if other is None else other.order('canonical'),
        'restatement_evidence': evidence, 'organizer_scores': {arm: str(organizer.score(order))
                                                               for arm, order in orders.items()},
    }
    return arms, sidecar


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path)
    parser.add_argument('wordnet', type=Path)
    parser.add_argument('tokenizer', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--per-source', type=int, default=64)
    parser.add_argument('--budget', type=int, default=128)
    parser.add_argument('--depth', type=int, default=2)
    parser.add_argument('--roots', type=int, default=6)
    parser.add_argument('--source-cap', type=int, default=383)
    args = parser.parse_args()
    if (not 0 <= args.budget <= 256 or args.depth < 0 or args.per_source < 1
            or args.roots < 1 or not 1 <= args.source_cap <= 510):
        parser.error('invalid development sampling, depth or budget')
    start = time.perf_counter()
    tokenizer = LiteralTokenizer(args.tokenizer)
    synsets, _ = read_wordnet(args.wordnet)
    records, _ = bank_records(synsets, 3)
    expander = Expander(records, tokenizer, Resolver(synsets, max_roots=args.roots), tokenizer.markers)
    ranker = DirectRanker(synsets)
    args.output.mkdir(parents=True, exist_ok=False)
    data = args.output / 'paired.jsonl'
    count: Counter = Counter()
    by_source = defaultdict(Counter)
    seen = set()
    with data.open('x') as out:
        for excerpt in development_excerpts(args.sources, tokenizer, args.source_cap, args.per_source):
            key = hashlib.sha256(excerpt.text.casefold().encode()).digest()
            if key in seen:
                count['excluded_exact_duplicates'] += 1
                continue
            seen.add(key)
            # Reserve one more position for the BOS inserted by the training packer.
            arms, sidecar = materialize(excerpt, expander, ranker, depth=args.depth,
                                        budget=args.budget, context=511)
            row = {'token_ids': arms, 'sidecar': sidecar}
            print(json.dumps(row, separators=(',', ':')), file=out)
            count['source_examples'] += 1
            count['sources_with_expansion'] += sidecar['auxiliary_tokens'] > 0
            count['different_tree_level'] += arms['T'] != arms['L']
            count['different_tree_organizer'] += arms['T'] != arms['P']
            by_source[excerpt.source]['examples'] += 1
            by_source[excerpt.source]['expanded'] += sidecar['auxiliary_tokens'] > 0
            for name, tokens in arms.items():
                count[f'{name}_eligible'] += 1
                count[f'{name}_tokens'] += len(tokens) + 1
    elapsed = time.perf_counter() - start
    if not count['source_examples']:
        raise ValueError('source manifest is empty')
    summary = {'scope': 'development materialization; O is source-matched',
               'parameters': {'depth': args.depth, 'budget': args.budget, 'roots': args.roots,
                              'source_cap': args.source_cap, 'per_source': args.per_source},
               'counts': count, 'by_source': by_source, 'tokenizer_sha256': digest(args.tokenizer),
               'paired_sha256': digest(data), 'seconds': elapsed}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
