"""Ordinary-prose development corpus with traceable idealized physics references."""

import argparse
import json
import re
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from random import Random

from .corpus import ARMS, ROOT, canonical_json, digest, file_hash, write_json
from .lexicon import MARKERS, SourceRanker, _exact_text
from .organization import Accessibility
from .physics import (PARAMETERS, SOURCE_URLS, Apparatus, Adjustment, Diagnosis,
                      _show, configuration_space, diagnosis, kinematic_reference,
                      observation, outcome)
from .rse import Accepted, Expander, Markers, Record, Selection

TOKEN_PATTERN = re.compile(r'[A-Za-z]+(?:-[A-Za-z0-9]+)*|[0-9]|[^\s]')
ANCHOR_PATTERN = re.compile(r'\b(?:brake strip|cart|trolley|ramp|spring|push)\b', re.I)
ANCHORS = {'cart': 'cart', 'trolley': 'cart', 'brake strip': 'brake-strip', 'ramp': 'ramp',
           'spring': 'spring', 'push': 'push'}
DEFINITIONS = (
    ('cart', 'A rolling cart translates when its wheels travel along a supporting track.', 'kinetic-energy', 'work_energy'),
    ('brake-strip', 'A brake strip slows motion through a force directed against the travel.', 'opposing-force', 'coasting_stop'),
    ('ramp', 'A smooth ramp can trade gravitational energy for motion during a descent.', 'gravity-work', 'work_energy'),
    ('spring', 'A compressed ideal spring releases stored energy as it moves toward equilibrium.', 'elastic-work', 'spring_work'),
    ('push', 'A steady push delivers work when its direction follows the resulting motion.', 'applied-work', 'work_energy'),
    ('kinetic-energy', 'Translation energy increases with mass and with the square of the speed.', 'motion-energy', 'work_energy'),
    ('opposing-force', 'A force against displacement removes motion energy as the object travels onward.', 'stopping-distance', 'coasting_stop'),
    ('gravity-work', 'Gravity does positive work during descent according to the vertical height lost.', 'motion-energy', 'work_energy'),
    ('elastic-work', 'Ideal spring work depends on stiffness and the square of the compression.', 'motion-energy', 'spring_work'),
    ('applied-work', 'Aligned constant force transfers energy in proportion to the distance it acts.', 'motion-energy', 'work_energy'),
    ('motion-energy', 'The work of all forces equals the change in energy of motion.', 'kinetic-energy', 'work_energy'),
    ('stopping-distance', 'A constant opposing force stops motion after its work removes initial energy.', 'opposing-force', 'coasting_stop'),
    ('mass-setting', 'The mass describes how much inertia the cart has during its travel.', 'kinetic-energy', 'work_energy'),
    ('entry-speed', 'Approach speed describes motion before the cart reaches a new track section.', 'kinetic-energy', 'work_energy'),
    ('track', 'The track provides a surface and guides the direction of cart motion.', 'cart', 'work_energy'),
)
BANK = {sense: Record(sense, body, (link,)) for sense, body, link, _ in DEFINITIONS}
ORDINARY_ARMS = tuple(arm for arm in ARMS if arm != 'mechanism')
SOURCE_BY_RECORD = {sense: SOURCE_URLS[key] for sense, _, _, key in DEFINITIONS}
TRAIN_LAYOUTS = ((), ('ramp',), ('spring',), ('push',))
DEV_LAYOUTS = (('ramp', 'spring'),)
TEST_LAYOUTS = (('ramp', 'push'), ('spring', 'push'), ('ramp', 'spring', 'push'))
TRAIN_STYLES = ('log', 'classroom', 'technician')
DEV_STYLES = ('field', 'notebook')
TEST_STYLES = ('commissioning',)
PASSAGES = (
    ('work_energy', 'Track exercise. On a smooth descent the height change determines gravity’s contribution to the motion. The speed gain follows from the increase in kinetic energy.'),
    ('spring_work', 'Spring exercise. A spring stores energy when compressed. For an ideal spring, doubling the compression quadruples the stored energy if the stiffness is unchanged.'),
    ('coasting_stop', 'Brake exercise. A level brake strip can bring a cart to rest. Under constant resistance, a faster approach requires more distance for the strip to absorb the motion energy.'),
    ('work_energy', 'Push exercise. A push along the direction of travel supplies work. The work equals the force multiplied by the length over which it acts when the force is steady.'),
    ('spring_force', 'Force exercise. A spring near its resting length pulls back toward equilibrium. The resisting force grows in direct proportion to the displacement within the elastic range.'),
    ('work_energy', 'Motion exercise. Two carts traveling at the same speed have different kinetic energies if they have different masses. The more massive cart has the greater kinetic energy.'),
)


def units(text: str) -> tuple[str, ...]:
    return tuple(token.lower() for token in TOKEN_PATTERN.findall(text))


@dataclass(frozen=True)
class PhysicsTokenizer:
    vocabulary: tuple[str, ...]

    def __post_init__(self):
        if self.vocabulary[:len(MARKERS)] != MARKERS or len(set(self.vocabulary)) != len(self.vocabulary):
            raise ValueError('invalid tokenizer vocabulary')
        object.__setattr__(self, '_ids', {token: index for index, token in enumerate(self.vocabulary)})

    @classmethod
    def build(cls, sources):
        text = ['Cart mass speed ramp drop spring compression pushing force brake output is traveled reaches stopping '
                'distance before rest kg N m/s m stage with work changes motion track. would was changed The At measured '
                'aj applied yields Input Report level opposite is entry stored energy force of . : ; , ? =']
        for record in BANK.values():
            text.extend((record.sense, record.definition, *record.links))
        text.extend(sources)
        ids = tuple(f'cart-restatement-{index}' for index in range(len(BANK)))
        text.extend(ids)
        words = sorted({token for source in text for token in units(source)})
        fallback = tuple(f'byte:{value:02x}' for value in range(256))
        return cls(MARKERS + tuple(words) + fallback)

    @property
    def markers(self) -> Markers:
        return Markers(*range(6))

    def encode(self, value: str) -> tuple[int, ...]:
        result = []
        for unit in units(value):
            if unit in self._ids:
                result.append(self._ids[unit])
            else:
                result.extend(self._ids[f'byte:{byte:02x}'] for byte in unit.encode())
        return tuple(result)


def resolve(text: str) -> tuple[str, ...]:
    return tuple(ANCHORS[match.lower()] for match in ANCHOR_PATTERN.findall(text))


def _unit_clauses(name: str, setting, unit: str) -> tuple[str, ...]:
    value = _show(setting)
    return (f'{name}: {value} {unit}.', f'{name} is {value} {unit}.', f'The {name} is {value} {unit}.')


def restatements(apparatus: Apparatus, index: int) -> tuple[str, ...]:
    fields = apparatus.fields
    pivot = index % len(fields)
    ordering = fields[pivot:] + fields[:pivot]
    clauses = []
    for field in ordering:
        name, unit = PARAMETERS[field]
        clauses.extend(_unit_clauses(name, getattr(apparatus, field), unit))
    reach_speed, stop_distance = outcome(apparatus)
    clauses.extend(_unit_clauses('strip speed', reach_speed, 'm/s'))
    clauses.extend(_unit_clauses('stopping distance', stop_distance, 'm'))
    clauses.extend(('The track is level at the brake strip.', 'The brake strip is level.'))
    return tuple(clauses)


def control(expander: Expander, selected: Selection, apparatus: Apparatus) -> Selection:
    old_ids = {item.record.sense for item in selected.accepted}
    old_ids.update(link for item in selected.accepted for link in item.record.links)
    mapped = {sense: f'cart-restatement-{index}' for index, sense in enumerate(sorted(old_ids))}
    entries = []
    for index, item in enumerate(selected.accepted):
        rid = mapped[item.record.sense]
        links = tuple(mapped[link] for link in item.record.links)
        room = len(item.tokens) - len(expander.encode(Record(rid, '', links)))
        clauses = restatements(apparatus, index)
        text = _exact_text(clauses, room, expander.tokenize)
        record = Record(rid, text, links)
        entries.append(Accepted(record, expander.encode(record), mapped.get(item.parent), item.depth))
    return Selection(selected.source, tuple(entries), (), selected.effective_budget, selected.eos)


def _apparatus_json(apparatus: Apparatus) -> dict:
    return {field: str(value) for field, value in asdict(apparatus).items()}


def serialize_diagnosis(case: Diagnosis) -> dict:
    return {'apparatus': _apparatus_json(case.apparatus), 'style': case.style, 'factual': list(map(str, case.factual)),
            'observed': list(map(str, case.observed)), 'label': case.label,
            'alternatives': [{'field': change.field, 'setting': str(change.setting)} for change in case.adjustments]}


def deserialize_diagnosis(row: dict) -> Diagnosis:
    apparatus = Apparatus(**{field: Fraction(value) for field, value in row['apparatus'].items()})
    return Diagnosis(apparatus, row['style'], tuple(map(Decimal, row['factual'])), tuple(map(Decimal, row['observed'])),
                     tuple(Adjustment(change['field'], Fraction(change['setting'])) for change in row['alternatives']), row['label'])


def _development(output: Path, rng: Random, counts: dict[str, int]) -> dict:
    if set(counts) != {'labels', 'validation', 'audit'} or min(counts.values()) < 1:
        raise ValueError('natural-language development needs label, validation and audit panels')
    devices = list(configuration_space(DEV_LAYOUTS))
    rng.shuffle(devices)
    remaining = iter(devices)
    results = {}
    for part in ('labels', 'validation', 'audit'):
        report = Counter()
        with (output / f'development-{part}.jsonl').open('w') as handle:
            while report['cases'] < counts[part]:
                apparatus = next(remaining)
                case = diagnosis(apparatus, rng.choice(DEV_STYLES), rng)
                if case is None:
                    report['ambiguous_exclusions'] += 1
                    continue
                idx = report['cases']
                row = {'id': f'physics-development-{part}-{idx}', 'case': serialize_diagnosis(case), 'rewired': None}
                handle.write(canonical_json(row) + '\n')
                report['cases'] += 1
        results[part] = dict(report)
    return results


def build(config: dict, output: Path) -> dict:
    if config['status'] != 'development':
        raise ValueError('this command generates only development inputs')
    if set(TRAIN_STYLES) & (set(DEV_STYLES) | set(TEST_STYLES)) or set(TRAIN_LAYOUTS) & (set(DEV_LAYOUTS) | set(TEST_LAYOUTS)):
        raise AssertionError('source or apparatus held-out split leaked into pretraining')
    rng = Random(config['seed'])
    selected = list(configuration_space(TRAIN_LAYOUTS))
    rng.shuffle(selected)
    sources = [(device, style, observation(device, style)) for device in selected
               for style in (rng.choice(TRAIN_STYLES),)]
    tokenizer = PhysicsTokenizer.build([text for _, _, text in sources] + [text for _, text in PASSAGES])
    expander = Expander(BANK, tokenizer.encode, resolve, tokenizer.markers)
    ranker = SourceRanker(BANK)
    caps = {len(block) for block in expander.blocks.values()}
    if len(caps) != 1:
        raise ValueError('the ordinary matching policy expects a predeclared common record length')
    block_size = caps.pop()
    statistics = Counter()
    accumulated = {name: Counter() for name in ORDINARY_ARMS}
    bank_signatures = Counter()
    golden = None
    with (output / 'pretraining.jsonl').open('w') as handle:
        for index, (source_key, text) in enumerate(PASSAGES):
            boundary = expander.select(text, depth=0, budget=0, context=config['context']).serialize(())
            handle.write(canonical_json({'id': f'primitive-{index}', 'source': text, 'arms': dict.fromkeys(ORDINARY_ARMS, boundary),
                                         'provenance': SOURCE_URLS[source_key]}) + '\n')
            for histogram in accumulated.values():
                histogram[len(boundary)] += 1
        for index, (device, style, text) in enumerate(sources):
            if outcome(device) != kinematic_reference(device):
                raise AssertionError('reference outcome disagreement')
            budget = min(config['auxiliary_budget'], block_size * 2 * len(set(resolve(text))))
            selected = expander.select(text, depth=2, budget=budget, context=config['context'])
            ordered = expander.direct(text, ranker(text), budget=budget, context=config['context'])
            if selected.auxiliary_tokens != ordered.auxiliary_tokens:
                statistics['unmatched_selection'] += 1
                continue
            try:
                rest = control(expander, selected, device)
            except ValueError:
                statistics['unmatched_format'] += 1
                continue
            tree = selected.serialize(selected.order('tree'))
            level = selected.serialize(selected.order('level'))
            arms = {'ordinary': selected.source + (selected.eos,), 'tree': tree, 'level': level,
                    'canonical-rse': selected.serialize(selected.order('canonical')),
                    'canonical-direct': ordered.serialize(ordered.order('canonical')),
                    'restatement': rest.serialize(rest.order('tree'))}
            if Counter(tree) != Counter(level) or len({len(values) for name, values in arms.items() if name != 'ordinary'}) != 1:
                raise AssertionError('ordinary paired controls must keep lengths or order-only contents fixed')
            for name, values in arms.items():
                accumulated[name][len(values)] += 1
            statistics['retained'] += 1
            statistics['documents_with_order_change'] += tree != level
            statistics['token_positions_changed'] += sum(a != b for a, b in zip(tree, level))
            statistics['token_positions_total'] += len(tree)
            statistics['selection_record_overlap'] += len(set(selected.order('canonical')) & set(ordered.order('canonical')))
            statistics['two_hop_records'] += sum(item.depth == 2 for item in selected.accepted)
            bank_signatures[(device.family, style)] += 1
            entry = {'id': f'physics-{index}', 'source': text, 'arms': arms, 'source_group': style,
                     'configuration_family': device.family, 'apparatus': _apparatus_json(device)}
            if golden is None:
                scorer = Accessibility(selected)
                golden = {**entry, 'resolved': resolve(text), 'bank_records': [asdict(item.record) for item in selected.accepted],
                          'accessibility': {name: str(scorer.score(order)) for name, order in scorer.baselines((14,)).items()}}
            handle.write(canonical_json(entry) + '\n')
    if not statistics['documents_with_order_change'] or {item[0] for item in bank_signatures} != set(TRAIN_LAYOUTS):
        raise AssertionError(f'retention invalidated the natural pilot design: {statistics}')
    stats = {'phase': 'ordinary-language development', 'eligible': len(sources), 'counts': dict(statistics),
             'groups': [{'layout': family, 'style': style, 'retained': count}
                        for (family, style), count in sorted(bank_signatures.items())],
             'arms': {arm: {'documents': sum(lengths.values()), 'tokens': sum(length * count for length, count in lengths.items()),
                             'length_counts': dict(lengths)} for arm, lengths in accumulated.items()},
             'development': _development(output, rng, config['development_partitions'])}
    write_json(output / 'lexicon.json', {sense: {**asdict(record), 'source': SOURCE_BY_RECORD[sense]} for sense, record in BANK.items()})
    write_json(output / 'tokenizer.json', {'kind': 'physics lexemes with UTF-8 byte fallback', 'vocabulary': tokenizer.vocabulary})
    write_json(output / 'configuration.json', config)
    write_json(output / 'corpus-statistics.json', stats)
    write_json(output / 'golden-production-example.json', golden)
    write_json(output / 'split-audit.json', {'train_layouts': TRAIN_LAYOUTS, 'development_layouts': DEV_LAYOUTS,
                                           'reserved_layouts': TEST_LAYOUTS, 'train_source_styles': TRAIN_STYLES,
                                           'development_source_styles': DEV_STYLES, 'reserved_source_styles': TEST_STYLES,
                                           'instruction_source_urls': sorted(set(SOURCE_URLS.values())),
                                           'speed_tolerance_m_per_s': '0.05', 'distance_tolerance_m': '0.05'})
    manifest = {'schema_version': 1, 'config_sha256': digest(config), 'reference_commit': config['reference_commit'],
                'split_unit': 'source group and mechanism configuration family',
                'budget_policy': 'minimum of the configured cap and two blocks per distinct resolved source sense',
                'files_sha256': {path.name: file_hash(path) for path in sorted(output.iterdir())},
                'implementation_sha256': {name: file_hash(ROOT / 'research' / name)
                                          for name in ('physics.py', 'natural.py', 'organization.py', 'rse.py', 'lexicon.py')}}
    write_json(output / 'manifest.json', manifest)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs' / 'ordinary-development-v1.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('refusing to overwrite corpus')
    config = json.loads(args.config.read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.natural-', dir=args.output.parent) as temporary:
        staging = Path(temporary) / 'payload'
        staging.mkdir()
        stats = build(config, staging)
        staging.rename(args.output)
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
