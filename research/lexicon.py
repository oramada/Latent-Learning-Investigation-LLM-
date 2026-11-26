"""Versioned synthetic lexicon, source-only ranker, and control construction."""

import re
from collections import Counter
from dataclasses import dataclass
from math import log1p

from .rse import Accepted, Expander, Markers, Record, Selection
from .synthetic import Device, INTERNAL, LEAVES, ROLE_NAMES, RULE_NAMES, Table

MARKERS = ('<R>', '<D>', '<L>', '<I>', '</R>', '<EOS>', '<PAD>', '<QUERY>')
WORDS = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*|[^\s]", re.IGNORECASE | re.ASCII)
ANCHORS = {'stage': 'stage', 'ordered': 'ordered-input'}
BANK = {
    'stage': Record('stage', 'A stage sends its computed result to a receiving stage.', ('dependency',)),
    'ordered-input': Record('ordered-input', 'The first input and second input occupy distinct positions in a rule.', ('reversible',)),
    'dependency': Record('dependency', 'A downstream result can change when an upstream value changes.', ('cascade',)),
    'reversible': Record('reversible', 'Fixing either input makes the other input recoverable from the result.', ('completion',)),
    'cascade': Record('cascade', 'A series of stages passes a value from one stage to another.'),
    'completion': Record('completion', 'Knowing a result and one input determines the other input.'),
    'rule-name': Record('rule-name', 'A rule name identifies the calculation that a stage applies.', ('label',)),
    'query-output': Record('query-output', 'The queried value is the output value asked for by name.', ('label',)),
    'label': Record('label', 'A label names a site without giving its current value.'),
}
PROPOSITIONS = {
    'stage': 'computed-result-can-feed-receiving-stage',
    'ordered-input': 'input-order-defines-argument-roles',
    'dependency': 'upstream-change-can-affect-downstream-output',
    'reversible': 'fixed-argument-permits-inverse',
    'cascade': 'multiple-stages-compose',
    'completion': 'one-argument-plus-output-determines-other-argument',
    'rule-name': 'named-rule-identifies-calculation',
    'query-output': 'query-picks-output-site',
    'label': 'name-does-not-give-value',
}
GRAMMAR = (
    'The value is stage applies rule Its ordered inputs are then queried becomes changed output '
    'computed maps to Result Input rule yields At sends stage able shows consumes when produces '
    'is was receives role reports gives has holding fixed implies determines '
    'Amber Blue Copper Green Left Right Output a an its it The . : , ; = @ < > /',
    ' '.join(RULE_NAMES + tuple(ROLE_NAMES.values()) + tuple(map(str, range(5)))),
)
REST_IDS = tuple(f'{anchor}-restatement-{index + 1}' for index, anchor in enumerate(
    ('stage', 'ordered', 'stage', 'ordered', 'stage', 'ordered', 'stage', 'ordered', 'stage')))
MECH_IDS = tuple(f'value-observation-{index + 1}' for index in range(len(BANK)))
NEUTRAL_LINKS = tuple(f'{family}-link-{index + 1}' for family in ('restatement', 'observation')
                      for index in range(len(BANK)))


def lexemes(text: str) -> tuple[str, ...]:
    return tuple(WORDS.findall(text.lower()))


@dataclass(frozen=True)
class SyntheticTokenizer:
    """Fixed synthetic grammar tokenizer with literal delimiters escaped by tokenization."""

    vocabulary: tuple[str, ...]

    def __post_init__(self):
        if len(self.vocabulary) != len(set(self.vocabulary)) or self.vocabulary[:len(MARKERS)] != MARKERS:
            raise ValueError('invalid tokenizer vocabulary')
        object.__setattr__(self, '_ids', {word: index for index, word in enumerate(self.vocabulary)})

    @classmethod
    def build(cls):
        documents = [*GRAMMAR, *REST_IDS, *MECH_IDS, *NEUTRAL_LINKS]
        for item in BANK.values():
            documents.extend((item.sense, item.definition, *item.links))
        return cls(MARKERS + tuple(sorted({token for text in documents for token in lexemes(text)})))

    @property
    def markers(self) -> Markers:
        return Markers(*range(6))

    def encode(self, text: str) -> tuple[int, ...]:
        try:
            return tuple(self._ids[token] for token in lexemes(text))
        except KeyError as error:
            raise ValueError(f'token outside frozen synthetic grammar: {error.args[0]}') from error

    def decode(self, tokens: tuple[int, ...]) -> tuple[str, ...]:
        return tuple(self.vocabulary[token] for token in tokens)


def resolve(source: str) -> tuple[str, ...]:
    """The synthetic grammar makes these two lexical anchors unambiguous."""
    return tuple(ANCHORS[word] for word in lexemes(source) if word in ANCHORS)


class SourceRanker:
    """BM25 over sense text and definition, queried once with the unchanged source."""

    def __init__(self, bank: dict[str, Record]):
        self.documents = {sense: Counter(lexemes(sense.replace('-', ' ') + ' ' + item.definition))
                          for sense, item in bank.items()}
        frequency = Counter(word for document in self.documents.values() for word in document)
        self.idf = {word: log1p((len(bank) - count + 0.5) / (count + 0.5))
                    for word, count in frequency.items()}
        self.lengths = {sense: document.total() for sense, document in self.documents.items()}
        self.mean_length = sum(self.lengths.values()) / len(self.lengths)

    def __call__(self, source: str) -> tuple[str, ...]:
        query = set(lexemes(source))
        scores = {}
        for sense, document in self.documents.items():
            normalizer = 1.2 * (0.25 + 0.75 * self.lengths[sense] / self.mean_length)
            scores[sense] = sum(self.idf[word] * 2.2 * document[word] / (document[word] + normalizer)
                                for word in sorted(query & document.keys()))
        return tuple(sorted(scores, key=lambda sense: (-scores[sense], sense)))


def _exact_text(clauses: tuple[str, ...], length: int, tokenize, *, required: str | None = None) -> str:
    """Construct a whole-clause realization with exact token length when possible."""
    terms = [(clause, len(tokenize(clause))) for clause in clauses]
    initial = (required,) if required else ()
    starting_length = len(tokenize(required)) if required else 0
    if starting_length > length:
        raise ValueError('required proposition exceeds its record budget')
    best = {starting_length: initial}
    for size in range(starting_length, length + 1):
        if size not in best:
            continue
        for clause, cost in terms:
            target = size + cost
            proposal = best[size] + (clause,)
            if target <= length and (target not in best or len(proposal) < len(best[target])):
                best[target] = proposal
    if length not in best:
        raise ValueError('no proposition-preserving realization fits this record budget')
    result = ' '.join(best[length])
    if len(tokenize(result)) != length:
        raise AssertionError('clause realization violates tokenizer accounting')
    return result


def _restatement_clauses(device: Device, factual: int, index: int) -> tuple[str, ...]:
    site = INTERNAL[index % len(INTERNAL)]
    name = ROLE_NAMES[site]
    rule = RULE_NAMES[device.motif[index % len(INTERNAL)]]
    left, right = (ROLE_NAMES[leaf] for leaf in device.children(site))
    leaf = LEAVES[index % len(LEAVES)]
    value = device.inputs[index % len(LEAVES)]
    leaf_name = ROLE_NAMES[leaf]
    rule_clauses = (f'{name} applies {rule}.', f'The {name} stage applies rule {rule}.')
    wiring_clauses = (f'{name} inputs: {left} then {right}.', f'The {name} inputs are {left} then {right}.')
    preferred = rule_clauses + wiring_clauses if index % 2 == 0 else wiring_clauses + rule_clauses
    return (*preferred, f'{leaf_name} is {value}.', f'{leaf_name} = {value}.',
            f'The {leaf_name} value is {value}.', f'Output is {factual}.', f'Output: {factual}.')


def _mechanism_clauses(device: Device, state: dict[str, int], index: int) -> tuple[str, ...]:
    site = INTERNAL[index % len(INTERNAL)]
    a, b = device.children(site)
    role = ROLE_NAMES[site]
    rule = RULE_NAMES[device.motif[index % len(INTERNAL)]]
    relation = f'{rule} maps {state[a]}, {state[b]} to {state[site]}.'
    return tuple(prefix + relation for prefix in (f'{role}: ', f'{role} stage: ',
                 f'The {role} stage: ', f'At the {role} stage, '))


def build_control(expander: Expander, selected: Selection, device: Device, library: tuple[Table, ...],
                  *, mechanism: bool) -> Selection:
    """Mirror degree/lengths with neutral links and text supplied by a separate factual policy."""
    state = device.state(library)
    names = MECH_IDS if mechanism else REST_IDS
    replacement_ids = {item.record.sense: names[index] for index, item in enumerate(selected.accepted)}
    link_family = 'observation' if mechanism else 'restatement'
    slots = {link: f'{link_family}-link-{index + 1}' for index, link in
             enumerate(sorted({link for item in selected.accepted for link in item.record.links}))}
    entries = []
    for index, item in enumerate(selected.accepted):
        sense = replacement_ids[item.record.sense]
        links = tuple(replacement_ids.get(link, slots[link]) for link in item.record.links)
        blank = Record(sense, '', links)
        budget = len(item.tokens) - len(expander.encode(blank))
        clauses = _restatement_clauses(device, state['root'], index)
        required = None
        if mechanism:
            descriptions = _mechanism_clauses(device, state, index)
            required = next((text for text in descriptions if len(expander.tokenize(text)) == budget), None)
            if required is None:
                required = descriptions[0]
        body = _exact_text(clauses, budget, expander.tokenize, required=required)
        record = Record(sense, body, links)
        encoded = expander.encode(record)
        entries.append(Accepted(record, encoded, replacement_ids.get(item.parent), item.depth))
    return Selection(selected.source, tuple(entries), (), selected.effective_budget, selected.eos)
