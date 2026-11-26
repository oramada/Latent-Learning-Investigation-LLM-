"""Create evaluation panels under a frozen data protocol, with labels stored separately."""

import argparse
import json
import tempfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from random import Random

from .corpus import canonical_json, digest, file_hash, write_json
from .natural import TEST_LAYOUTS, TEST_STYLES, deserialize_diagnosis, serialize_diagnosis
from .physics import configuration_space, diagnosis as physics_diagnosis, kinematic_reference, outcome
from .synthetic import diagnose, draw_devices, matched_diagnoses, oracle, rule_library, split_motifs, validate_devices


def _verify_corpus(directory: Path, expected: str) -> dict:
    if file_hash(directory / 'manifest.json') != expected:
        raise ValueError('development corpus differs from the frozen data protocol')
    manifest = json.loads((directory / 'manifest.json').read_text())
    for name, checksum in manifest['files_sha256'].items():
        if file_hash(directory / name) != checksum:
            raise ValueError(f'development corpus file changed: {name}')
    return json.loads((directory / 'configuration.json').read_text())


def _synthetic(config: dict, plan: dict):
    motifs = split_motifs(config['motif_split_seed'], config['motifs_per_reserved_split'])
    if set(motifs['test']) & (set(motifs['train']) | set(motifs['development'])):
        raise AssertionError('configuration families overlap')
    library = rule_library(config['rule_seed'])
    rng = Random(plan['candidate_seed'])
    devices = tuple(draw_devices(motifs['test'], plan['cases'], plan['device_seed']))
    stats = validate_devices(devices, library)
    if stats['motifs'] != len(motifs['test']):
        raise ValueError('held-out panel lost motif coverage')
    rows = []
    used = set(devices)
    pairs = 0
    for index, device in enumerate(devices):
        case = diagnose(device, library, rng)
        if oracle(case, library) != case.label:
            raise AssertionError('invalid held-out label from simulator')
        altered = matched_diagnoses(case, library)
        if altered is not None and altered.device not in used:
            if oracle(altered, library) != altered.label or altered.label == case.label:
                raise AssertionError('invalid matched rewiring label')
            if any(case.prompt(c, hide_wiring=True) != altered.prompt(c, hide_wiring=True) for c in case.alternatives):
                raise AssertionError('rewired pair changed its visible shortcut fields')
            pairs += 1
            used.add(altered.device)
            secondary = asdict(altered)
        else:
            secondary = None
        rows.append({'id': f'synthetic-test-{index}', 'case': asdict(case), 'rewired': secondary})
    return rows, {'cases': len(rows), 'matched_rewirings': pairs, 'reserved_motifs': len(motifs['test']),
                  'validation': stats}


def _physics(config: dict, plan: dict, corpus: Path):
    metadata = json.loads((corpus / 'split-audit.json').read_text())
    if set(TEST_STYLES) & set(metadata['train_source_styles'] + metadata['development_source_styles']):
        raise AssertionError('ordinary evaluation sources overlap')
    seen_layouts = {tuple(layout) for layout in metadata['train_layouts'] + metadata['development_layouts']}
    if set(TEST_LAYOUTS) & seen_layouts:
        raise AssertionError('ordinary evaluation configurations overlap')
    all_rows = []
    summary = []
    rng_layout = Random(plan['device_seed'])
    rng = Random(plan['candidate_seed'])
    for family in TEST_LAYOUTS:
        devices = list(configuration_space((family,)))
        rng_layout.shuffle(devices)
        eligible, ambiguous = 0, 0
        rows = []
        for apparatus in devices:
            if outcome(apparatus) != kinematic_reference(apparatus):
                raise AssertionError('ordinary held-out outcome disagreement')
            case = physics_diagnosis(apparatus, rng.choice(TEST_STYLES), rng)
            if case is None:
                ambiguous += 1
                continue
            eligible += 1
            if len(rows) < plan['cases_per_family']:
                row = serialize_diagnosis(case)
                if deserialize_diagnosis(row) != case:
                    raise AssertionError('ordinary held-out diagnosis is not losslessly serialized')
                rows.append({'id': f'ordinary-test-{"-".join(family)}-{len(rows)}', 'case': row, 'rewired': None})
        if len(rows) != plan['cases_per_family']:
            raise ValueError(f'inadequate eligible ordinary-language cases for {family}')
        summary.append({'family': family, 'eligible': eligible, 'ambiguous': ambiguous, 'sampled': len(rows)})
        all_rows.extend(rows)
    return all_rows, {'cases': len(all_rows), 'families': summary, 'source_groups': TEST_STYLES,
                      'reference_methods': ('work-energy', 'stage-wise Newton-force integration')}


def _write_panel(destination: Path, entries: list[dict]) -> dict:
    labels = destination / 'labels.jsonl'
    with (destination / 'items.jsonl').open('x', encoding='utf-8') as handle, labels.open('x', encoding='utf-8') as answer:
        for entry in entries:
            row = {'id': entry['id'], 'case': entry['case'].copy(),
                   'rewired': entry['rewired'].copy() if entry['rewired'] else None}
            solutions = {'id': entry['id'], 'case': row['case'].pop('label'),
                         'rewired': row['rewired'].pop('label') if row['rewired'] is not None else None}
            handle.write(canonical_json(row) + '\n')
            answer.write(canonical_json(solutions) + '\n')
    return {path.name: file_hash(path) for path in destination.iterdir()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--synthetic', type=Path, required=True)
    parser.add_argument('--ordinary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('held-out release exists; use a new version')
    plan = json.loads(args.plan.read_text())
    if plan['purpose'] != 'freeze held-out data construction before final protocol selection and scoring':
        parser.error('need a frozen data protocol')
    sets = [('synthetic', args.synthetic, _synthetic, ()), ('ordinary', args.ordinary, _physics, (args.ordinary,))]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.holdout-', dir=args.output.parent) as temporary:
        output = Path(temporary) / 'payload'
        output.mkdir()
        result = {'schema_version': 1, 'plan_sha256': digest(plan), 'datasets': {}}
        for name, root, generate, extra in sets:
            settings = plan[name]
            config = _verify_corpus(root, settings['development_manifest_sha256'])
            panel, stats = generate(config, settings, *extra)
            destination = output / name
            destination.mkdir()
            files = _write_panel(destination, panel)
            result['datasets'][name] = {'statistics': stats, 'files_sha256': files,
                                        'development_manifest_sha256': settings['development_manifest_sha256']}
        write_json(output / 'data-protocol.json', plan)
        write_json(output / 'manifest.json', result)
        output.rename(args.output)
    print(json.dumps({name: report['statistics']['cases'] for name, report in result['datasets'].items()}, indent=2))


if __name__ == '__main__':
    main()
