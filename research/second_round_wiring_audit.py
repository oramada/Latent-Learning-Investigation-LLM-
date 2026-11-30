"""Replay split, balance, and reference checks for the wiring development benchmarks."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .corpus import file_hash, write_json
from .second_round_data import graph_from_json, verify, table_for
from .second_round_wiring import motif_code


def audit(directory):
    source = directory / 'manifest.json'
    manifest = json.loads(source.read_text())
    environment = manifest['environment']
    operations = manifest.get('operations', len(manifest['motifs']['train'][0])-1)
    table = table_for(environment)
    motifs = {phase: {motif_code(code) for code in values} for phase, values in manifest['motifs'].items()}
    if sum(map(len, motifs.values())) != len(set.union(*motifs.values())):
        raise ValueError('a connectivity motif occurs in multiple phases')
    used = set()
    sections = {}
    train_transitions = set()
    train_operator_orders = set()
    development_transitions = set()
    development_operator_orders = set()

    def reference(row):
        graph = graph_from_json(row['graph'])
        if row['configuration_id'] != graph.identifier or verify(graph, environment, table) != row['expected']:
            raise ValueError('configuration identity or reference label mismatch')
        return graph

    for key, record in manifest['records'].items():
        path = directory / record['file']
        if file_hash(path) != record['sha256']:
            raise ValueError(f'{key} changed since benchmark generation')
        with path.open() as file:
            entries = [json.loads(line) for line in file]
        if key == 'primitives':
            for row in entries:
                reference(row)
            if len({row['configuration_id'] for row in entries}) != 200:
                raise ValueError('primitive recall does not cover 200 distinct input pairs')
            sections[key] = {'cases': len(entries), 'labels': dict(Counter(r['expected'] for r in entries))}
            continue
        phase = 'train' if key == 'train' else 'confirmation' if key.startswith('confirmation_') else 'development'
        group_ids = set()
        counts = {name: Counter() for name in ('families', 'depths', 'labels', 'templates', 'motifs', 'candidate_labels')}
        for entry in entries:
            if entry['group'] in group_ids:
                raise ValueError(f'duplicate group in {key}')
            group_ids.add(entry['group'])
            members = [entry] if key == 'train' else entry['members']
            graphs = [reference(row) for row in members]
            identifiers = {graph.identifier for graph in graphs}
            for row, graph in zip(members, graphs, strict=True):
                root = graph.inputs[-1]
                flip = int(root[0] != 4)
                fixed = (graph.inputs[0][0], root[1-flip]) if operations == 2 else (graph.inputs[0][0], *graph.inputs[1])
                if row['motif'] != motif_code((flip, *fixed)) or row['motif'] not in motifs[phase]:
                    raise ValueError(f'{key} contains an unregistered connectivity motif')
                styles = manifest['templates']['confirmation' if phase == 'confirmation' else 'train_and_development']
                if row['template_family'] not in styles:
                    raise ValueError(f'{key} contains an unregistered wording family')
                for name, field in (('families', 'family'), ('depths', 'depth'), ('labels', 'expected'),
                                    ('templates', 'template_family'), ('motifs', 'motif')):
                    counts[name][row[field]] += 1
                if key in ('train', 'development_rewiring'):
                    transitions = {(site, rule, left, right) for site, (rule, (left, right, _)) in
                                   enumerate(zip(graph.rules, graph.execute(table)[1], strict=True))}
                    if key == 'train':
                        train_transitions.update(transitions)
                        train_operator_orders.add(graph.rules)
                    else:
                        development_transitions.update(transitions)
                        development_operator_orders.add(graph.rules)
            if key != 'train':
                first = graphs[0]
                if any(graph.rules != first.rules or graph.leaves != first.leaves or
                       graph.inputs[1:] != first.inputs[1:] or graph.inputs[0][0] != first.inputs[0][0]
                       for graph in graphs) or len({graph.inputs[0][1] for graph in graphs}) != len(graphs):
                    raise ValueError(f'{key} group changes more than its registered connection')
            if key.endswith('rewiring') and len({row['expected'] for row in members}) != 2:
                raise ValueError(f'{key} group has no output contrast')
            if key.endswith('diagnosis'):
                if {row['label'] for row in members} != {0, 1, 2}:
                    raise ValueError(f'{key} group is not counterbalanced')
                for row, graph in zip(members, graphs, strict=True):
                    variants = [graph.with_leaf(*change) for change in entry['candidate_changes']]
                    outputs = [verify(variant, environment, table) for variant in variants]
                    if outputs != row['candidate_outputs'] or [i for i,x in enumerate(outputs) if x==entry['observed']] != [row['label']]:
                        raise ValueError(f'{key} has an invalid diagnosis label')
                    identifiers.update(v.identifier for v in variants)
                    counts['candidate_labels'][row['label']] += 1
            if used & identifiers:
                raise ValueError(f'{key} reuses a configuration from another group')
            used.update(identifiers)
        sections[key] = {'groups': len(entries), **{name: dict(values) for name, values in counts.items() if values}}
        if key.endswith('rewiring') and len(set(counts['labels'].values())) != 1:
            raise ValueError(f'{key} has unbalanced outputs')
    return {'manifest_sha256': file_hash(source), 'environment': environment, 'operations': operations,
            'sections': sections, 'unique_configurations_including_diagnosis_candidates': len(used),
            'development_rewiring_training_support': {
                'distinct_ordered_rule_sequences': len(development_operator_orders),
                'rule_sequences_missing_from_train': sorted(development_operator_orders-train_operator_orders),
                'distinct_node_position_rule_input_tuples': len(development_transitions),
                'node_position_rule_input_tuples_missing_from_train': sorted(development_transitions-train_transitions),
            }}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('benchmark', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    config = parser.parse_args()
    write_json(config.output, [audit(path) for path in config.benchmark])
