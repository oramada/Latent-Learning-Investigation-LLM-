"""Build source-separated learner corpora and independently verified transfer panels."""

import argparse
import json
import tempfile
from collections import Counter
from itertools import combinations
from pathlib import Path
from random import Random

from .challenge_worlds import SOURCES, WORLDS, bank, context, display, measured, observation
from .corpus import canonical_json, file_hash, write_json
from .natural import PhysicsTokenizer
from .rse import Expander


def _rows(path: Path, rows) -> None:
    with path.open('x') as handle:
        for row in rows:
            handle.write(canonical_json(row) + '\n')


def _draw(rng: Random, options: tuple[tuple[int, ...], ...], seen: set) -> tuple[int, ...]:
    for _ in range(100_000):
        values = tuple(rng.choice(pool) for pool in options)
        if values not in seen:
            seen.add(values)
            return values
    raise ValueError('ran out of configurations with distinct parameter tuples')


def shifted(domain: str, layout: int, values: tuple[int, ...], field: int, replacement: int, task: int) -> str:
    variant = values[:field] + (replacement,) + values[field + 1:]
    return display(measured(domain, layout, variant)[task], WORLDS[domain].precision[task])


def _case(domain: str, layout: int, values: tuple[int, ...], task: int, rng: Random) -> tuple[dict, int] | None:
    info = WORLDS[domain]
    factual = display(measured(domain, layout, values)[task], info.precision[task])
    changed = {}
    for field, options in enumerate(info.options):
        candidates = []
        for replacement in options:
            if values[field] == replacement:
                continue
            value = shifted(domain, layout, values, field, replacement, task)
            if value != factual:
                candidates.append((field, replacement, value))
        if candidates:
            changed[field] = candidates
    possible = list(combinations(changed, 3))
    rng.shuffle(possible)
    for fields in possible:
        buckets = [changed[field][:] for field in fields]
        for candidates in buckets:
            rng.shuffle(candidates)
        selected = next(((first, second, third) for first in buckets[0] for second in buckets[1]
                         for third in buckets[2] if len({first[2], second[2], third[2]}) == 3), None)
        if selected is not None:
            rows = list(selected)
            truth = rng.choice(rows)
            rng.shuffle(rows)
            label = rows.index(truth)
            outcome_name, unit = info.outcomes[task], info.units[task]
            prefix = (f'{context(domain, layout, values, evaluation=True)} '
                      f'The original {outcome_name} was {factual} {unit}. '
                      f'After one setting changed, the {outcome_name} was {truth[2]} {unit}.')
            return {'prompt': prefix, 'alternatives': [f'The {info.fields[field]} was changed to {replacement}.'
                                                       for field, replacement, _ in rows]}, label
    return None


def build_domain(domain: str, settings: dict, output: Path) -> dict:
    directory = output / domain
    directory.mkdir()
    world = WORLDS[domain]
    register_rng = Random(settings['seeds'][domain])
    seen = set()
    sources = []
    domain_bank = bank(world)
    train_key = 'authored-' + domain + '-lab-notes'
    test_layout = settings['test_layout']
    if test_layout != 2:
        raise ValueError('challenge protocol reserves the third configuration')
    for layout in (0, 1):
        for index in range(settings['pretraining_examples_per_configuration']):
            values = _draw(register_rng, world.options, seen)
            sources.append({'id': f'{domain}-source-{layout}-{index}', 'source_group': train_key,
                            'configuration_family': f'{domain}-graph-{layout}', 'settings': values,
                            'source': observation(domain, layout, values, index)})
    register_rng.shuffle(sources)
    _rows(directory / 'sources.jsonl', sources)
    # Fit the tokenizer only on pretraining prose and the declared lexical bank.
    vocabulary = PhysicsTokenizer.build([row['source'] for row in sources]
                                        + [f'{key} {item.definition} {" ".join(item.links)}'
                                           for key, item in domain_bank.items()])
    write_json(directory / 'tokenizer.json', {'kind': 'physics lexemes with UTF-8 byte fallback',
                                             'vocabulary': vocabulary.vocabulary})
    write_json(directory / 'configuration.json', {'context': settings['context'], 'environment': 'ordinary-language'})
    write_json(directory / 'lexicon.json', {'roots': world.roots, 'depth': settings['depth'],
                                            'records': {key: {'definition': item.definition, 'links': item.links,
                                                              'source': SOURCES[domain]}
                                                        for key, item in domain_bank.items()}})
    # Labels and downstream prompt formats are independent of selection and training.
    expander = Expander(domain_bank, vocabulary.encode, lambda _: world.roots, vocabulary.markers)
    changes = Counter()
    records = []
    probe = []
    if settings.get('suffix_probe_examples_per_configuration'):
        for layout in (0, 1):
            for index in range(settings['suffix_probe_examples_per_configuration']):
                values = _draw(register_rng, world.options, seen)
                probe.append({'id': f'{domain}-suffix-{layout}-{index}', 'source_group': f'authored-{domain}-suffix-probes',
                              'configuration_family': f'{domain}-graph-{layout}', 'settings': values,
                              'source': observation(domain, layout, values, index)})
    probe_records = []
    for row in [*sources, *probe]:
        selection = expander.select(row['source'], depth=settings['depth'], budget=settings['auxiliary_budget'],
                                    context=settings['context'])
        tree, level = (selection.serialize(selection.order(order)) for order in ('tree', 'level'))
        if len(set(world.roots) & {item.record.sense for item in selection.accepted}) != len(world.roots):
            raise ValueError('context cap made a declared root unavailable')
        if Counter(tree) != Counter(level):
            raise ValueError('source token multisets differ between paired layouts')
        suffix_probe = '-suffix-' in row['id']
        if not suffix_probe:
            changes.update({'emitted_tokens': len(tree), 'records': len(selection.accepted),
                            'different_order_documents': tree != level})
        payload = {key: row[key] for key in ('id', 'source_group', 'configuration_family')}
        payload.update(source_tokens=selection.source, auxiliary_budget=selection.effective_budget, eos_id=selection.eos,
                       records=[{'id': item.record.sense, 'tokens': item.tokens, 'links': item.record.links,
                                 'parent': item.parent, 'depth': item.depth} for item in selection.accepted])
        (probe_records if suffix_probe else records).append(payload)
    if changes['different_order_documents'] != len(sources):
        raise ValueError('challenge corpus must retain the fixed-order intervention')
    records_path = directory / 'accepted-records.jsonl'
    _rows(records_path, records)
    suffix_metadata = {}
    if probe_records:
        probe_path = directory / 'suffix-probe-records.jsonl'
        _rows(probe_path, probe_records)
        _rows(directory / 'suffix-probe-sources.jsonl', probe)
        suffix_metadata = {'suffix_probe_sha256': file_hash(probe_path), 'suffix_probe_count': len(probe)}
    tasks = {}
    sections = (('labels-train', settings['label_fit_examples_per_task']),
                ('validation', settings['validation_examples_per_task']), ('items', settings['reserved_examples_per_task']))
    for task in range(len(world.outcomes)):
        key = f'outcome-{task}'
        panel = directory / key
        panel.mkdir()
        discarded = 0
        for section, count in sections:
            rows, labels = [], []
            while len(rows) < count:
                values = _draw(register_rng, world.options, seen)
                example = _case(domain, test_layout, values, task, register_rng)
                if example is None:
                    discarded += 1
                    continue
                case, label = example
                if any(len(vocabulary.encode(case['prompt'] + ' ' + candidate)) + 1 > settings['context']
                       for candidate in case['alternatives']):
                    raise ValueError('downstream prompt exceeds challenge context')
                identity = f'{domain}-{key}-{section}-{len(rows)}'
                row = {'id': identity, 'case': case, 'rewired': None}
                if section == 'items':
                    labels.append({'id': identity, 'case': label, 'rewired': None})
                else:
                    case['label'] = label
                rows.append(row)
            _rows(panel / f'{section}.jsonl', rows)
            if section == 'items':
                _rows(panel / 'labels.jsonl', labels)
        tasks[key] = {'endpoint': world.outcomes[task], 'seen_training_topology': False,
                      'evaluation_source_group': f'authored-{domain}-inspections',
                      'reserved_configuration_family': f'{domain}-graph-{test_layout}',
                      'eligible_counts': dict(sections), 'eligibility_exclusions': discarded,
                      'panel_files_sha256': {path.name: file_hash(path) for path in sorted(panel.iterdir())}}
    return {'corpus_id': domain, 'documents': len(sources), 'source_groups': [train_key],
            'configuration_families': [f'{domain}-graph-{layout}' for layout in (0, 1)],
            'records_file': f'{domain}/{records_path.name}', 'records_sha256': file_hash(records_path),
            'tokenizer_sha256': file_hash(directory / 'tokenizer.json'), 'source_sha256': file_hash(directory / 'sources.jsonl'),
            'lexicon_sha256': file_hash(directory / 'lexicon.json'), 'statistics': dict(changes), 'tasks': tasks,
            'parameter_configurations_disjoint': True, **suffix_metadata}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    settings = json.loads(args.settings.read_text())
    with tempfile.TemporaryDirectory(prefix='.ordering-data-', dir=args.output.parent) as temporary:
        destination = Path(temporary) / 'payload'
        destination.mkdir()
        report = {name: build_domain(name, settings, destination) for name in settings['domains']}
        implementation = {name: file_hash(Path(__file__).with_name(name))
                          for name in ('challenge_data.py', 'challenge_worlds.py')}
        write_json(destination / 'data-manifest.json', {'schema_version': settings['schema_version'], 'settings_sha256': file_hash(args.settings),
                                                       'implementation_sha256': implementation, 'corpora': report})
        destination.rename(args.output)
    print(json.dumps({name: row['statistics'] for name, row in report.items()}, indent=2))


if __name__ == '__main__':
    main()
