"""Deterministic selection and block serialization (manuscript Algorithm 1)."""

from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

Tokens = tuple[int, ...]
Tokenizer = Callable[[str], Sequence[int]]
Resolver = Callable[[str], Iterable[str]]
Order = Literal['tree', 'level', 'canonical']


@dataclass(frozen=True, slots=True)
class Record:
    sense: str
    definition: str
    links: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Markers:
    record: int
    definition: int
    links: int
    separator: int
    end_record: int
    eos: int

    def __post_init__(self) -> None:
        values = self.ids
        if min(values) < 0 or len(set(values)) != len(values):
            raise ValueError('reserved marker IDs must be distinct and nonnegative')

    @property
    def ids(self) -> tuple[int, ...]:
        return (self.record, self.definition, self.links, self.separator, self.end_record, self.eos)


@dataclass(frozen=True, slots=True)
class Accepted:
    record: Record
    tokens: Tokens
    parent: str | None
    depth: int


@dataclass(frozen=True, slots=True)
class Event:
    sense: str
    action: Literal['accept', 'skip_budget', 'skip_missing', 'skip_duplicate']
    cost: int | None
    remaining: int


@dataclass(frozen=True, slots=True)
class Selection:
    source: Tokens
    accepted: tuple[Accepted, ...]
    events: tuple[Event, ...]
    effective_budget: int
    eos: int

    @property
    def auxiliary_tokens(self) -> int:
        return sum(len(entry.tokens) for entry in self.accepted)

    def order(self, policy: Order) -> tuple[str, ...]:
        senses = tuple(entry.record.sense for entry in self.accepted)
        if policy == 'level':
            return senses
        if policy == 'canonical':
            return tuple(sorted(senses))
        if policy != 'tree':
            raise ValueError(f'unknown order: {policy}')
        children = defaultdict(list)
        for entry in self.accepted:
            children[entry.parent].append(entry.record.sense)
        stack = children[None][::-1]
        preorder = []
        while stack:
            sense = stack.pop()
            preorder.append(sense)
            stack.extend(reversed(children[sense]))
        return tuple(preorder)

    def serialize(self, layout: Sequence[str]) -> Tokens:
        blocks = {entry.record.sense: entry.tokens for entry in self.accepted}
        if len(layout) != len(blocks) or set(layout) != blocks.keys():
            raise ValueError('layout must be a permutation of all accepted records')
        return self.source + tuple(token for sense in layout for token in blocks[sense]) + (self.eos,)


class Expander:
    """Bind a fixed bank, independently encoded fields, and a contextual resolver.

    A tokenizer adapter must encode literal strings without inserting special tokens,
    or escape reserved strings before encoding. The marker check prevents any
    reserved-token emission from an ordinary source or record field.
    """

    def __init__(self, bank: Mapping[str, Record], tokenize: Tokenizer, resolve: Resolver,
                 markers: Markers):
        self.bank = MappingProxyType(dict(bank))
        self.tokenize = tokenize
        self.resolve = resolve
        self.markers = markers
        self._reserved = frozenset(markers.ids)
        if any(sense != record.sense or not sense for sense, record in self.bank.items()):
            raise ValueError('bank keys must match nonempty record sense IDs')
        self.blocks = MappingProxyType({sense: self.encode(record) for sense, record in self.bank.items()})
        sense_encodings = {sense: self._field(sense) for sense in
                           dict.fromkeys((*self.bank, *(link for record in self.bank.values() for link in record.links)))}
        if any(not tokens for tokens in sense_encodings.values()) or len(set(sense_encodings.values())) != len(sense_encodings):
            raise ValueError('sense IDs must have distinct nonempty token encodings')

    def _field(self, text: str) -> Tokens:
        result = tuple(self.tokenize(text))
        if any(token < 0 or token in self._reserved for token in result):
            raise ValueError('literal field contains an invalid or reserved token ID')
        return result

    def encode(self, record: Record) -> Tokens:
        marker = self.markers
        block = [marker.record, *self._field(record.sense), marker.definition,
                 *self._field(record.definition), marker.links]
        for index, link in enumerate(record.links):
            if index:
                block.append(marker.separator)
            block.extend(self._field(link))
        block.append(marker.end_record)
        return tuple(block)

    def select(self, source: str, *, depth: int, budget: int, context: int) -> Selection:
        if depth < 0:
            raise ValueError('depth must be nonnegative')
        return self._select(source, self.resolve(source) if depth else (), depth, budget, context)

    def direct(self, source: str, ranked_ids: Iterable[str], *, budget: int, context: int) -> Selection:
        """Apply the common budget policy to a source-only ranked list at depth one."""
        return self._select(source, ranked_ids, 1, budget, context)

    def _select(self, source: str, roots: Iterable[str], depth: int, budget: int,
                context: int) -> Selection:
        prefix = self._field(source)
        if budget < 0 or len(prefix) + 1 > context:
            raise ValueError('negative auxiliary budget or overlong source prefix')
        remaining = effective_budget = min(budget, context - len(prefix) - 1)
        queue = deque((sense, 1, None) for sense in roots)
        accepted: dict[str, Accepted] = {}
        events = []
        while queue:
            sense, level, parent = queue.popleft()
            if sense in accepted:
                events.append(Event(sense, 'skip_duplicate', None, remaining))
                continue
            if sense not in self.bank:
                events.append(Event(sense, 'skip_missing', None, remaining))
                continue
            block = self.blocks[sense]
            if len(block) > remaining:
                events.append(Event(sense, 'skip_budget', len(block), remaining))
                continue
            record = self.bank[sense]
            accepted[sense] = Accepted(record, block, parent, level)
            remaining -= len(block)
            events.append(Event(sense, 'accept', len(block), remaining))
            if level < depth:
                queue.extend((link, level + 1, sense) for link in record.links)
        return Selection(prefix, tuple(accepted.values()), tuple(events), effective_budget, self.markers.eos)
