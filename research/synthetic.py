"""Ground truth and split-aware observation/diagnosis construction for binary devices."""

from collections import Counter
from dataclasses import dataclass
from itertools import permutations, product
from random import Random

ALPHABET = tuple(range(5))
RULES = tuple(range(8))
LEAVES = ('aa', 'ab', 'ba', 'bb')
INTERNAL = ('root', 'a', 'b')
ROLES = INTERNAL + LEAVES
RULE_NAMES = ('dax', 'fep', 'gim', 'jot', 'kex', 'lum', 'ner', 'pav')
ROLE_NAMES = dict(zip(ROLES, ('output', 'left', 'right', 'amber', 'blue', 'copper', 'green')))
Table = tuple[tuple[int, ...], ...]
Motif = tuple[int, int, int]


def rule_library(seed: int) -> tuple[Table, ...]:
    rng = Random(seed)
    tables = []
    while len(tables) < len(RULES):
        a, b, out = (rng.sample(ALPHABET, len(ALPHABET)) for _ in range(3))
        table = tuple(tuple(out[(a[i] + b[j]) % len(ALPHABET)] for j in ALPHABET) for i in ALPHABET)
        if table not in tables:
            tables.append(table)
    return tuple(tables)


def validate_library(library: tuple[Table, ...]) -> dict[str, int]:
    expected = set(ALPHABET)
    if len(library) != len(RULES) or len(set(library)) != len(RULES):
        raise ValueError('expected eight distinct rules')
    for table in library:
        if len(table) != len(ALPHABET) or any(len(row) != len(ALPHABET) for row in table):
            raise ValueError('invalid rule table size')
        if any(set(row) != expected for row in (*table, *zip(*table))):
            raise ValueError('rule is not bijective in each input')
    return {'distinct_rules': len(library), 'primitive_input_pairs': len(library) * len(ALPHABET) ** 2}


def split_motifs(seed: int, reserve: int) -> dict[str, tuple[Motif, ...]]:
    distinct = list(permutations(RULES, 3))
    if not 1 <= reserve or 2 * reserve >= len(distinct):
        raise ValueError('reserve must leave distinct training motifs')
    Random(seed).shuffle(distinct)
    development = tuple(sorted(distinct[:reserve]))
    test = tuple(sorted(distinct[reserve:2 * reserve]))
    forbidden = set(development + test)
    train = tuple(motif for motif in product(RULES, repeat=3) if motif not in forbidden)
    for side in (1, 2):
        if {(motif[0], motif[side]) for motif in train} != set(product(RULES, repeat=2)):
            raise ValueError('motif reservation removed an ordered parent-child rule pair')
    return {'train': train, 'development': development, 'test': test}


@dataclass(frozen=True, slots=True)
class Device:
    """A fixed depth-two ordered tree with an independently specified leaf wiring."""

    motif: Motif
    wiring: tuple[str, str, str, str]
    inputs: tuple[int, int, int, int]

    def __post_init__(self) -> None:
        if (len(self.motif) != len(INTERNAL) or any(rule not in RULES for rule in self.motif)
                or len(self.wiring) != len(LEAVES) or set(self.wiring) != set(LEAVES)
                or len(self.inputs) != len(LEAVES) or any(value not in ALPHABET for value in self.inputs)):
            raise ValueError('invalid device')

    def children(self, role: str) -> tuple[str, str]:
        if role == 'root':
            return 'a', 'b'
        if role == 'a':
            return self.wiring[0], self.wiring[1]
        if role == 'b':
            return self.wiring[2], self.wiring[3]
        raise ValueError(f'leaf has no children: {role}')

    def state(self, library: tuple[Table, ...], *, intervene: tuple[str, int] | None = None,
              change: 'Change | None' = None) -> dict[str, int]:
        if intervene is not None and (intervene[0] not in ROLES or intervene[1] not in ALPHABET):
            raise ValueError('invalid structural intervention')
        values = dict(zip(LEAVES, self.inputs))
        if change is not None:
            values[change.leaf] = change.value
        if intervene is not None and intervene[0] in LEAVES:
            values[intervene[0]] = intervene[1]
        for role, rule in reversed(tuple(zip(INTERNAL, self.motif))):
            left, right = self.children(role)
            values[role] = (intervene[1] if intervene is not None and role == intervene[0]
                            else library[rule][values[left]][values[right]])
        return values

    def describe(self, query: str = 'root', *, hide_wiring: bool = False) -> str:
        if query not in ROLES:
            raise ValueError('unknown query role')
        inputs = ' '.join(f'The {ROLE_NAMES[leaf]} value is {value}.' for leaf, value in zip(LEAVES, self.inputs))
        stages = []
        for role, rule in zip(INTERNAL, self.motif):
            stage = f'The {ROLE_NAMES[role]} stage applies rule {RULE_NAMES[rule]}.'
            if not hide_wiring:
                left, right = (ROLE_NAMES[child] for child in self.children(role))
                stage += f' Its ordered inputs are {left} then {right}.'
            stages.append(stage)
        return f'{inputs} {" ".join(stages)} The queried value is {ROLE_NAMES[query]}:'

    def observation(self, library: tuple[Table, ...], query: str = 'root') -> str:
        return f'{self.describe(query)} {self.state(library)[query]}.'


def primitive_observations(library: tuple[Table, ...]):
    for rule, a, b in product(RULES, ALPHABET, ALPHABET):
        yield (rule, a, b), (f'The stage applies rule {RULE_NAMES[rule]}. Its ordered inputs are {a} then {b}.'
                             f' The queried value is output: {library[rule][a][b]}.')


def draw_devices(motifs: tuple[Motif, ...], count: int, seed: int):
    """Draw without replacement via numerical configuration IDs."""
    wirings = tuple(permutations(LEAVES))
    settings = tuple(product(ALPHABET, repeat=len(LEAVES)))
    stride = len(wirings) * len(settings)
    for index in Random(seed).sample(range(len(motifs) * stride), count):
        motif_index, suffix = divmod(index, stride)
        wiring_index, state_index = divmod(suffix, len(settings))
        yield Device(motifs[motif_index], wirings[wiring_index], settings[state_index])


@dataclass(frozen=True, slots=True, order=True)
class Change:
    leaf: str
    value: int

    def __post_init__(self) -> None:
        if self.leaf not in LEAVES or self.value not in ALPHABET:
            raise ValueError('invalid leaf change')

    def describe(self) -> str:
        return f'The {ROLE_NAMES[self.leaf]} value becomes {self.value}.'


@dataclass(frozen=True, slots=True)
class Diagnosis:
    device: Device
    factual: int
    observed: int
    alternatives: tuple[Change, Change, Change]
    label: int

    def prompt(self, candidate: Change, *, candidate_only: bool = False, hide_wiring: bool = False) -> str:
        if candidate_only:
            return candidate.describe()
        return (f'{self.device.describe(hide_wiring=hide_wiring)} {self.factual}. '
                f'The changed output is {self.observed}. {candidate.describe()}')


def _candidate_sets(device: Device, factual: int, library: tuple[Table, ...], rng: Random):
    by_outcome: dict[int, list[Change]] = {value: [] for value in ALPHABET if value != factual}
    for leaf, current in zip(LEAVES, device.inputs):
        for replacement in ALPHABET:
            if replacement == current:
                continue
            change = Change(leaf, replacement)
            outcome = device.state(library, change=change)['root']
            by_outcome[outcome].append(change)
    outcomes = rng.sample(list(by_outcome), 3)
    branches = set(device.children('a'))
    sets = [candidates for candidates in product(*(by_outcome[outcome] for outcome in outcomes))
            if len({candidate.leaf for candidate in candidates}) == 3
            and len({candidate.leaf in branches for candidate in candidates}) == 2]
    return rng.choice(sets)


def diagnose(device: Device, library: tuple[Table, ...], rng: Random) -> Diagnosis:
    factual = device.state(library)['root']
    candidates = list(_candidate_sets(device, factual, library, rng))
    selected = rng.choice(candidates)
    observed = device.state(library, change=selected)['root']
    rng.shuffle(candidates)
    return Diagnosis(device, factual, observed, tuple(candidates), candidates.index(selected))


def oracle(diagnosis: Diagnosis, library: tuple[Table, ...]) -> int:
    factual = diagnosis.device.state(library)['root']
    outcomes = [diagnosis.device.state(library, change=change)['root'] for change in diagnosis.alternatives]
    if factual != diagnosis.factual or len(set((*outcomes, factual))) != 4:
        raise ValueError('ambiguous diagnosis case or invalid factual answer')
    return outcomes.index(diagnosis.observed)


def matched_diagnoses(case: Diagnosis, library: tuple[Table, ...]) -> Diagnosis | None:
    """Find identical candidate and outcome text with rewiring and a different answer."""
    base = case.device
    for wiring in permutations(base.wiring):
        if wiring == base.wiring:
            continue
        rewired = Device(base.motif, wiring, base.inputs)
        factual = rewired.state(library)['root']
        if factual != case.factual:
            continue
        outcomes = [rewired.state(library, change=change)['root'] for change in case.alternatives]
        if (len(set((*outcomes, factual))) != 4 or case.observed not in outcomes
                or outcomes.index(case.observed) == case.label):
            continue
        return Diagnosis(rewired, factual, case.observed, case.alternatives, outcomes.index(case.observed))
    return None


def validate_devices(devices, library: tuple[Table, ...]) -> dict[str, object]:
    motifs: Counter = Counter()
    pair_counts: tuple[Counter, Counter] = (Counter(), Counter())
    for device in devices:
        factual = device.state(library)
        # The site-to-output map is a permutation for either root child or any leaf.
        for role in ROLES[1:]:
            outcomes = [device.state(library, intervene=(role, value))['root'] for value in ALPHABET]
            if sorted(outcomes) != list(ALPHABET) or outcomes[factual[role]] != factual['root']:
                raise AssertionError('simulator failed the structural intervention identity')
        motifs[device.motif] += 1
        for side, counts in enumerate(pair_counts, start=1):
            counts[(device.motif[0], device.motif[side])] += 1
    return {'devices': sum(motifs.values()), 'motifs': len(motifs),
            'ordered_pairs_by_site': [len(pairs) for pairs in pair_counts],
            'ordered_pair_counts_by_site': [{f'{a},{b}': count for (a, b), count in sorted(pairs.items())}
                                             for pairs in pair_counts]}
