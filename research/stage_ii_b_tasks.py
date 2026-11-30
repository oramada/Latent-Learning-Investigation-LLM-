"""Independent development tasks for primitive recall, composition and transfer."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction
from itertools import permutations, product
from pathlib import Path
from random import Random


@dataclass(frozen=True, slots=True)
class Family:
    name: str
    quantity: str
    unit: str
    stages: tuple[str, str]
    law: str
    gains: tuple[Fraction, ...]


FAMILIES = (
    Family('gear-transmission', 'rotation rate', 'rpm', ('the first gear pair', 'the second gear pair'),
           'In an ideal gear pair, multiply the incoming rotation rate by the driver-to-driven tooth ratio.',
           tuple(map(Fraction, ('1/2', '2/3', '3/2', '2', '3')))),
    Family('hydraulic-relay', 'force', 'newtons', ('the first piston relay', 'the second piston relay'),
           'Each relay uses a separate ideal fluid circuit. Equal pressure passes force to the next piston using the output-to-input area ratio.',
           tuple(map(Fraction, ('1/3', '1/2', '3/2', '2', '3')))),
    Family('optical-attenuation', 'light power', 'milliwatts', ('the first optical filter', 'the second optical filter'),
           'Each filter passes only its stated fraction of the incoming light power. Ignore reflections.',
           tuple(map(Fraction, ('1/4', '1/3', '1/2', '2/3', '3/4')))),
)


def gain_text(family: Family, stage: str, value: Fraction) -> str:
    if family.name == 'gear-transmission':
        return f'At {stage}, the driving gear has {12 * value.numerator} teeth and the driven gear has {12 * value.denominator} teeth.'
    if family.name == 'hydraulic-relay':
        return f'At {stage}, the output and input piston areas are {value.numerator} and {value.denominator} square centimeters, respectively.'
    return f'For {stage}, {value.numerator} of every {value.denominator} equal portions of incoming light pass through.'


def number(value: Fraction) -> str:
    return str(value) if value.denominator != 1 else str(value.numerator)


def choices(rng: Random, values: tuple[str, str, str], correct: str) -> tuple[list[str], int]:
    if len(set(values)) != 3:
        raise ValueError('options must be distinct')
    shuffled = list(values)
    rng.shuffle(shuffled)
    return shuffled, shuffled.index(correct)


def prompt(family: Family, x: Fraction, gains: tuple[Fraction, ...]) -> str:
    inputs = f'The entering {family.quantity} is {number(x)} {family.unit}.'
    hardware = [gain_text(family, stage, value) for stage, value in zip(family.stages, gains)]
    if len(gains) == 2:
        hardware.append('The output of the first stage is the input of the second stage.')
    return ' '.join((family.law, inputs, *hardware))


def group_items(family: Family, group: int, rng: Random,
                x: Fraction, a: Fraction, b: Fraction) -> list[dict]:
    base = f'{family.name}:{group:05d}'
    rows = []

    def add(kind: str, label: str, context: str, question: str,
            alternatives: tuple[str, str, str], answer: str, proof: dict) -> None:
        ordered, correct = choices(rng, alternatives, answer)
        rows.append({'family': family.name, 'group': base, 'id': f'{base}/{label}', 'kind': kind,
                     'context': context, 'question': question, 'options': ordered, 'label': correct,
                     'reference': proof})

    def option(value: Fraction) -> str:
        return f'{number(value)} {family.unit}'

    primitive = option(x * a)
    add('primitive', 'single-stage', prompt(family, x, (a,)),
        f'What is the output {family.quantity} of this stage?',
        (option(x), primitive, option(x / a)), primitive,
        {'input': str(x), 'gains': [str(a)], 'answer_value': str(x * a)})

    composed = option(x * a * b)
    context = prompt(family, x, (a, b))
    add('composition', 'two-stage', context,
        f'What is the final {family.quantity} at the output of the second stage?',
        (option(x * a), composed, option(x * b)), composed,
        {'input': str(x), 'gains': [str(a), str(b)], 'answer_value': str(x * a * b)})

    inputs = [x, x, x]
    first = [a, a, a]
    second = [b, b, b]
    if family.name == 'optical-attenuation':
        first[1], second[2] = a / 3, b / 4
        inputs[0] = x / 2
    else:
        first[1], second[2] = 3 * a, 4 * b
        inputs[0] = 2 * x
    descriptions = (
        f'Change only the entering {family.quantity} to {option(inputs[0])}.',
        f'Change only {family.stages[0]}. ' + gain_text(family, family.stages[0], first[1]),
        f'Change only {family.stages[1]}. ' + gain_text(family, family.stages[1], second[2]),
    )
    outputs = [s * u * v for s, u, v in zip(inputs, first, second, strict=True)]
    if len(set(outputs)) != 3:
        raise ValueError('ambiguous intervention profile')
    for i, observed in enumerate(outputs):
        observation = f' Exactly one setting was changed. The observed final {family.quantity} was {option(observed)}.'
        add('transfer', f'intervention-{i}', context + observation, 'Which single change produced this result?',
            descriptions, descriptions[i], {'input': str(x), 'gains': [str(a), str(b)],
                                              'observed': str(observed),
                                              'candidate_worlds': [
                                                  {'change': desc, 'input': str(s), 'gains': [str(u), str(v)]}
                                                  for desc, s, u, v in zip(descriptions, inputs, first, second, strict=True)]})
    return rows


def verify_item(row: dict) -> None:
    proof = row['reference']
    if 'routing_edges' in proof:
        from .stage_ii_b_routing_tasks import verify_routing_item
        verify_routing_item(row)
    elif 'comparison' in proof:
        result = Fraction(proof['input'])
        for gain in proof['gains']:
            result *= Fraction(gain)
        reference = Fraction(proof['comparison'])
        expected = ('It is lower.' if result < reference else
                    'It is higher.' if result > reference else 'It is unchanged.')
        if row['options'][row['label']] != expected:
            raise ValueError(f'failed independent ordinal comparison for {row["id"]}')
    elif row['kind'] == 'transfer':
        matching = []
        for world in proof['candidate_worlds']:
            a, b = map(Fraction, world['gains'])
            if Fraction(world['input']) * a * b == Fraction(proof['observed']):
                matching.append(world['change'])
        if matching != [row['options'][row['label']]]:
            raise ValueError(f'failed independent intervention calculation for {row["id"]}')
    else:
        answer = Fraction(proof['input'])
        for gain in proof['gains']:
            answer *= Fraction(gain)
        candidate = row['options'][row['label']].split(maxsplit=1)[0]
        if answer != Fraction(candidate) or answer != Fraction(proof['answer_value']):
            raise ValueError(f'failed independent primitive or composition calculation for {row["id"]}')


def qualitative_items(rng: Random) -> list[dict]:
    """An ordinal development diagnostic without copying a numeric input as an answer."""
    options = ('It is lower.', 'It is unchanged.', 'It is higher.')
    items = []
    for family in FAMILIES:
        passive = family.name == 'optical-attenuation'
        factors = tuple(map(Fraction, ('1/4', '1/2', '1') if passive else ('1/2', '1', '2')))
        for length in (1, 2):
            comparison = Fraction(1, 2 ** length) if passive else Fraction(1)
            for i, gains in enumerate(product(factors, repeat=length)):
                group = f'ordinal:{family.name}:{length}:{i:02d}'
                hardware = ' '.join(gain_text(family, stage, gain) for stage, gain in zip(family.stages, gains))
                wiring = ' The output of the first stage is the input of the second stage.' if length == 2 else ''
                benchmark = (f'The reference path passes {comparison.numerator} of every '
                             f'{comparison.denominator} equal portions of the original light.' if passive
                             else f'The reference level is the entering {family.quantity}.')
                context = f'{family.law} {hardware}{wiring} {benchmark}'
                result = gains[0] if length == 1 else gains[0] * gains[1]
                answer = options[0 if result < comparison else 2 if result > comparison else 1]
                ordered, expected = choices(rng, options, answer)
                items.append({'family': family.name, 'group': group, 'id': group,
                              'kind': 'primitive' if length == 1 else 'composition',
                              'context': context, 'question': f'How does the final {family.quantity} compare with the reference?',
                              'options': ordered, 'label': expected,
                              'reference': {'input': '1', 'gains': list(map(str, gains)),
                                            'comparison': str(comparison)}})
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--groups', type=int, default=96)
    parser.add_argument('--seed', type=int, default=950284)
    parser.add_argument('--qualitative', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.groups <= 340:
        parser.error('--groups must be between 1 and 340')
    args.output.mkdir(parents=True, exist_ok=False)
    data = args.output / 'development.jsonl'
    rng = Random(args.seed)
    records = 0
    with data.open('x') as file:
        if args.qualitative:
            items = qualitative_items(rng)
        else:
            items = []
            for family in FAMILIES:
                configurations = [(Fraction(24 * i), a, b) for i in range(2, 19)
                                  for a, b in permutations(family.gains, 2)]
                for group, (x, a, b) in enumerate(rng.sample(configurations, args.groups)):
                    items.extend(group_items(family, group, rng, x, a, b))
        for item in items:
            verify_item(item)
            file.write(json.dumps(item, separators=(',', ':')) + '\n')
            records += 1
    with data.open('rb') as file:
        digest = hashlib.file_digest(file, 'sha256').hexdigest()
    manifest = {'scope': 'independently constructed development task panel',
                'seed': args.seed, 'families': [family.name for family in FAMILIES],
                'groups_per_family': 12 if args.qualitative else args.groups, 'records': records,
                'group_structure': ('balanced ordinal factual diagnostic; 3 primitive and 9 composed configurations per family'
                                    if args.qualitative else 'one primitive question, one composition question, and three counterfactual uses of the same unchanged starting configuration and change descriptions'),
                'sha256': digest}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
