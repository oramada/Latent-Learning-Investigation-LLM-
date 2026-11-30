"""Lock fresh rewiring pairs crossed with familiar and unfamiliar wording."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from pathlib import Path
from random import Random
import re
import tarfile

from .corpus import file_hash, write_json
from .second_round_archive_audit import candidate_archive, effective_pairs
from .second_round_data import (ALPHABET, GATE_NAMES, LEAF_NAMES, Graph, graph_from_json,
                                query, rule_name, table_for, verify, write_rows)
from .second_round_wiring import graph, motif_code

N_PAIRS = 320
SEED = 317209
LEADS = {'bench': 'Device on the bench.', 'worksheet': 'Record the device.',
         'inspection': 'Inspect the device on the bench.',
         'service': 'The service record lists the device.'}


def parse_prompt(prompt, environment, family, leaf_count, gate_count):
    """Decode all graph facts from the surface text with an independent grammar."""
    lead = LEADS[family]
    if environment == 'authored-text':
        lead += ' The signal rack uses integer levels zero through four.'
    suffix = ' Final output:'
    if not prompt.startswith(lead + ' ') or not prompt.endswith(suffix):
        raise ValueError('Prompt lost its lead or final-output query')
    clauses = prompt[len(lead)+1:-len(suffix)].removesuffix('.').split('. ')
    if len(clauses) != leaf_count + 2 * gate_count:
        raise ValueError('Prompt lost or duplicated a source, operation, or connection')
    leaves = []
    rules = []
    edges = []
    names = (*LEAF_NAMES[:leaf_count], *GATE_NAMES[:gate_count])
    operations = [rule_name(environment, rule) for rule in range(8)]
    for name, clause in zip(names[:leaf_count], clauses[:leaf_count], strict=True):
        pattern = (rf'Level ([0-4]) enters source {name}' if family in ('worksheet', 'service')
                   else rf'Source {name} has level ([0-4])')
        leaves.append(int(re.fullmatch(pattern, clause)[1]))
    for name, operation, connection in zip(names[leaf_count:], clauses[leaf_count::2],
                                           clauses[leaf_count+1::2], strict=True):
        rule = (rf'Operation (.+) runs at node {name}' if family == 'service'
                else rf'Node {name} runs operation (.+)')
        wiring = (rf'To {name}, connect (\w+) first and (\w+) second' if family in ('worksheet', 'inspection')
                  else rf'The first input of {name} is (\w+) and the second is (\w+)')
        rules.append(operations.index(re.fullmatch(rule, operation)[1]))
        edges.append(tuple(names.index(port) for port in re.fullmatch(wiring, connection).groups()))
    return Graph(tuple(leaves), tuple(rules), tuple(edges))


def group_configurations(group):
    members = group.get('members', [group])
    for row in members:
        device = graph_from_json(row['graph'])
        yield device.identifier
        for edit in group.get('candidate_changes', []):
            yield device.with_leaf(*edit).identifier
        if 'base_configuration_id' in row:
            yield row['base_configuration_id']


def previous_devices(archive_path, expected, results_root, bundles, environment):
    spec = json.loads((bundles/'bundle-audit.json').read_text())
    manifest, train = candidate_archive(bundles, 'training', spec)
    _, evaluated = candidate_archive(bundles, 'evaluation', spec)
    table = table_for(environment)
    occupied = {row['configuration_id'] for row in train['train'] + train['primitives']}
    trained = set()
    for left, right, _ in effective_pairs(train['train'], manifest, table):
        trained.update((left.identifier, right.identifier))
    occupied.update(trained)
    for panel in evaluated.values():
        for group in panel:
            occupied.update(group_configurations(group))
    if file_hash(archive_path) != expected:
        raise ValueError('Development archive changed')
    with tarfile.open(archive_path) as archive:
        dev = json.load(archive.extractfile('manifest.json'))
        present = set(archive.getnames()) - {'manifest.json'}
        declared = {value['file'] for value in dev['records'].values()}
        if not present <= declared or not {'development-rewiring.jsonl', 'development-diagnosis.jsonl'} <= present:
            raise ValueError('Development archive membership changed')
        for value in dev['records'].values():
            if value['file'] not in present:
                continue
            content = archive.extractfile(value['file']).read()
            if sha256(content).hexdigest() != value['sha256']:
                raise ValueError('Development record changed')
            for line in content.splitlines():
                occupied.update(group_configurations(json.loads(line)))
    for file in results_root.rglob('predictions.jsonl'):
        if 'final-crossed-test-v1' not in file.parts:
            for match in re.finditer(rb'"configuration_id"\s*:\s*"([0-9a-f]{24})"', file.read_bytes()):
                occupied.add(match[1].decode())
    return manifest, occupied, len(trained)


def make_pairs(environment, manifest, occupied):
    table = table_for(environment)
    rng = Random(f'{SEED}/{environment}')
    panel = []
    count = len(manifest['motifs']['train'][0]) - 1
    operators = tuple(permutations(range(8), count))
    for familiarity, source in (('familiar', 'train'), ('unfamiliar', 'confirmation')):
        motifs = manifest['motifs'][source]
        order = list(motifs)
        rng.shuffle(order)
        targets = Counter(motif_code(order[i % len(order)]) for i in range(N_PAIRS))
        outcomes = dict.fromkeys(combinations(ALPHABET, 2), 0)
        motif_seen = Counter()
        pairs = []
        for _ in range(500000):
            available = [motif for motif in order if motif_seen[motif_code(motif)] < targets[motif_code(motif)]]
            if not available:
                break
            motif = rng.choice(available)
            rules = rng.choice(operators)
            leaves = tuple(rng.choices(ALPHABET, k=4))
            devices = [graph(motif, rules, leaves, port) for port in rng.sample(range(4), 2)]
            ids = [g.identifier for g in devices]
            if occupied.intersection(ids):
                continue
            labels = tuple(verify(g, environment, table) for g in devices)
            outcome = tuple(sorted(labels))
            if labels[0] == labels[1] or outcomes[outcome] >= N_PAIRS // len(outcomes):
                continue
            pairs.append((motif, devices, labels))
            occupied.update(ids)
            motif_seen[motif_code(motif)] += 1
            outcomes[outcome] += 1
        if len(pairs) != N_PAIRS or len(set(outcomes.values())) != 1:
            raise ValueError(f'Could not balance {environment}/{familiarity}')
        rng.shuffle(pairs)
        for index, (motif, devices, labels) in enumerate(pairs):
            templates = {role: families[(index // stride) % len(families)]
                         for role, families, stride in
                         (('familiar', manifest['templates']['train_and_development'], 1),
                          ('unfamiliar', manifest['templates']['confirmation'], 2))}
            members = []
            for device, answer in zip(devices, labels, strict=True):
                prompts = {role: query(device, environment, template) for role, template in templates.items()}
                for role, prompt in prompts.items():
                    decoded = parse_prompt(prompt, environment, templates[role], len(device.leaves), len(device.rules))
                    if decoded != device or verify(decoded, environment, table) != answer:
                        raise ValueError('Rendering changed the graph or reference answer')
                members.append({'configuration_id': device.identifier, 'expected': answer,
                                'leaves': device.leaves, 'rules': device.rules, 'inputs': device.inputs,
                                'prompts': prompts})
            panel.append({'group':f'{familiarity}/{index:04d}', 'motif':motif_code(motif), 'wiring':familiarity,
                          'templates':templates, 'members':members})
    return panel


def lock(repo, destination):
    results = repo/'results/second-round-v1'
    prior = results/'confirmation-120-v2'
    files = repo/'artifacts/second-round-v1'
    prior_plan = json.loads((prior/'protocol.json').read_text())
    ledger = json.loads((prior/'run-ledger.json').read_text())
    dev = json.loads((results/'wiring-revision/protocol.json').read_text())['bundles_sha256']
    if destination.exists():
        raise ValueError('A locked test already exists')
    destination.mkdir(parents=True)
    sources = {}
    panels = {}
    for environment in prior_plan['environment']:
        manifest, occupied, trained_count = previous_devices(
            files/f'wiring-revision-inputs/{environment}.tar.gz', dev[environment],
            repo/'results', files/'candidate-confirmation'/environment, environment)
        excluded = len(occupied)
        panel = make_pairs(environment, manifest, occupied)
        record = write_rows(destination/f'{environment}.jsonl', panel)
        counts = Counter((r['wiring'], *r['templates'].values()) for r in panel)
        panels[environment] = {**record, 'excluded_prior_device_ids':excluded, 'effective_training_devices':trained_count,
                               'pairs_per_wiring_stratum':N_PAIRS, 'audited_renders':len(panel)*4,
                               'crossed_template_counts':{'/'.join(key):value for key,value in counts.items()},
                               'motif_counts':dict(Counter(r['motif'] for r in panel))}
        sources[environment] = {'development_archive_sha256':dev[environment],
                                'registered_archives':prior_plan['environment'][environment]['archives']}
    jobs = {}
    for env, scale, arm, seed in product(prior_plan['environment'],prior_plan['scales'],('A','E'),prior_plan['seeds']):
        key = f'{env}/{scale}/{arm}/{seed}'
        trained, scored = (ledger[name][key] for name in ('train_cell','evaluate_cell'))
        digest = trained['files']['model.pt']
        if trained['state'] != 'trained' or scored['state'] != 'scored' or scored['checkpoint_sha256'] != digest:
            raise ValueError(f'Unverified saved checkpoint {key}')
        jobs[key] = digest
    write_json(destination/'protocol.json', {
        'locked_at':datetime.now(timezone.utc).isoformat(), 'data_seed':SEED,
        'parent_protocol_sha256':file_hash(prior/'protocol.json'), 'sources':sources, 'panels':panels,
        'analysis_sources':{name:file_hash(repo/'research'/name) for name in
                            ('final_crossed_test.py','final_crossed_modal.py','final_crossed_report.py')},
        'checkpoints':jobs, 'seeds':prior_plan['seeds'], 'primary':'synthetic/25m',
        'endpoint':'strict rewiring pair accuracy, both five-way FP32 predictions correct, ties incorrect',
        'wiring_population':'equally weighted familiar and unfamiliar wiring strata, with fresh exact configurations in both',
        'contrast_1':'E minus A under familiar wording, averaging the two wiring strata equally',
        'contrast_2':'(E minus A under unfamiliar wording) minus (E minus A under familiar wording), equally averaged over wiring',
        'uncertainty':'two-sided 95% paired training-seed t intervals, conditional on the locked devices; secondary strata and environment/scale descriptive',
        'interpretation':'uses previously analyzed checkpoints and existing template families; fresh devices, no new training or recipe selection',
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    lock(Path.cwd(), args.destination)
