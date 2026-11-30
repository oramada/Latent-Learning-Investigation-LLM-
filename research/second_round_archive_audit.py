"""Audit the exact confirmation archives without scoring a model."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import tarfile

from .corpus import file_hash, write_json
from .second_round_bundles import EVALUATION_KEYS, TRAIN_KEYS
from .second_round_data import adjacent, graph_from_json, table_for, verify
from .second_round_wiring import motif_code


def candidate_archive(directory, phase, registered):
    spec = registered['archives'][phase]
    file = directory/spec['file']
    if file_hash(file)!=spec['sha256']:
        raise ValueError(f'{directory.name} changed its {phase} archive')
    keys = set(TRAIN_KEYS if phase=='training' else EVALUATION_KEYS)
    with tarfile.open(file) as archive:
        manifest_text = archive.extractfile('manifest.json').read()
        manifest = json.loads(manifest_text)
        records = manifest['records']
        names = {'manifest.json',*(item['file'] for item in records.values())}
        if (sha256(manifest_text).hexdigest()!=spec['manifest_sha256'] or
                manifest['base_manifest_sha256']!=registered['base_manifest_sha256'] or
                manifest['bundle_phase']!=phase or set(records)!=keys or
                set(archive.getnames())!=names or len(archive.getnames())!=len(names) or
                any(not item.isfile() or '/' in item.name for item in archive.getmembers())):
            raise ValueError(f'{directory.name} has inconsistent {phase} archive membership')
        contents = {}
        for name, record in records.items():
            payload = archive.extractfile(record['file']).read()
            if sha256(payload).hexdigest()!=record['sha256']:
                raise ValueError(f'{phase}/{name} differs from its manifest')
            rows = [json.loads(line) for line in payload.splitlines()]
            if len(rows)!=record['rows']:
                raise ValueError(f'{phase}/{name} differs from its declared size')
            contents[name] = rows
    return manifest, contents


def effective_pairs(rows, manifest, table):
    """Independently reconstruct the curated body pool, including generated partners."""
    gate, port = manifest['paired_training_port']
    rng = Random('matched-pair-corpus-v1')
    seen = set()
    pairs = []
    for row in rows:
        base = graph_from_json(row['graph'])
        if base.identifier in seen:
            continue
        options = [adjacent(base,gate,port,leaf) for leaf in range(len(base.leaves))
                   if leaf!=base.inputs[gate][port]]
        rng.shuffle(options)
        first_value = base.execute(table)[0]
        for candidate in options:
            if candidate.identifier in seen or candidate.execute(table)[0]==first_value:
                continue
            seen.update((base.identifier,candidate.identifier))
            pairs.append((base,candidate,row['template_family']))
            break
    return pairs


def audit(directory):
    registered = json.loads((directory/'bundle-audit.json').read_text())
    train_manifest, training = candidate_archive(directory,'training',registered)
    eval_manifest, evaluation = candidate_archive(directory,'evaluation',registered)
    env = registered['environment']
    if train_manifest['environment']!=env or eval_manifest['environment']!=env:
        raise ValueError('archive environment identity changed')
    if (train_manifest['motifs']!=eval_manifest['motifs'] or
            train_manifest['templates']!=eval_manifest['templates']):
        raise ValueError('training and evaluation disagree on the declared split')
    spec = train_manifest.get('operations',len(train_manifest['motifs']['train'][0])-1)
    motifs = {phase:{motif_code(value) for value in subset} for phase,subset in train_manifest['motifs'].items()}
    if sum(map(len,motifs.values()))!=len(set.union(*motifs.values())):
        raise ValueError('an apparatus motif crosses split boundaries')
    normal = set(train_manifest['templates']['train_and_development'])
    heldout = set(train_manifest['templates']['confirmation'])
    if not normal or not heldout or normal&heldout:
        raise ValueError('confirmation wording families are not held out')
    table = table_for(env)
    occupied = set()
    counts = {}

    def check(row):
        graph = graph_from_json(row['graph'])
        if graph.identifier!=row['configuration_id'] or verify(graph,env,table)!=row['expected']:
            raise ValueError('independent verification disagrees with device identity or label')
        return graph

    def motif(graph):
        root = graph.inputs[-1]
        flip = int(root[0]!=4)
        fixed = (graph.inputs[0][0],root[1-flip]) if spec==2 else (graph.inputs[0][0],*graph.inputs[1])
        return motif_code((flip,*fixed))

    def primitive_signature(rows):
        return {check(row).identifier:row['expected'] for row in rows}

    primitives = primitive_signature(training['primitives'])
    if len(primitives)!=200 or primitives!=primitive_signature(evaluation['primitives']):
        raise ValueError('rule-table support changed between training and recall')
    selected = effective_pairs(training['train'],train_manifest,table)
    stream_hash = sha256()
    selected_ids = set()
    for first, second, wording in selected:
        if motif(first)!=motif(second) or motif(second) not in motifs['train'] or wording not in normal:
            raise ValueError('an actual paired training example crossed a motif or wording boundary')
        for graph in (first,second):
            value = verify(graph,env,table)
            stream_hash.update(f'{graph.identifier} {wording} {value}\n'.encode())
            selected_ids.add(graph.identifier)
    sections = [('train',training['train'])]+[(key,value) for key,value in evaluation.items() if key!='primitives']
    for name, rows in sections:
        phase = 'train' if name=='train' else 'development' if name in ('fit_diagnosis','validation_diagnosis') else 'confirmation'
        summary = defaultdict(Counter)
        grouped = defaultdict(list)
        for row in rows:
            grouped[row['group']].append(row)
        for group, batch in grouped.items():
            if name!='train' and len(batch)!=1:
                raise ValueError(f'duplicate {name} group: {group}')
            row = batch[0]
            members = batch if name=='train' else row.get('members',batch)
            identifiers = set()
            graphs = [check(member) for member in members]
            for member, graph in zip(members,graphs,strict=True):
                endpoint = graph
                if name=='deeper':
                    endpoint = replace(graph,rules=graph.rules[:-1],inputs=graph.inputs[:-1])
                    if (graph.depth!=3 or endpoint.identifier!=member['base_configuration_id'] or
                            motif(endpoint)!=member['base_motif']):
                        raise ValueError('depth extrapolation is not rooted in its registered apparatus')
                    identifiers.add(endpoint.identifier)
                expected_motif = member.get('base_motif',member['motif'])
                if motif(endpoint)!=expected_motif or expected_motif not in motifs[phase]:
                    raise ValueError(f'{name} crossed a motif boundary')
                if member['template_family'] not in (heldout if phase=='confirmation' else normal):
                    raise ValueError(f'{name} crossed a wording boundary')
                if graph.identifier in identifiers or graph.depth!=member['depth']:
                    raise ValueError(f'inconsistent device or depth in {name}')
                identifiers.add(graph.identifier)
                for key in ('family','depth','expected','template_family','motif'):
                    summary[key][member[key]] += 1
            if len(graphs)>1:
                first = graphs[0]
                if (any((g.leaves,g.rules,g.inputs[1:],g.inputs[0][0])!=
                        (first.leaves,first.rules,first.inputs[1:],first.inputs[0][0]) for g in graphs) or
                        len({g.inputs[0][1] for g in graphs})!=len(graphs)):
                    raise ValueError(f'{name}/{group} differs outside its registered rewiring port')
            if name.endswith('rewiring') or (name=='train' and len(graphs)==2):
                if len(graphs)!=2 or len({member['expected'] for member in members})!=2:
                    raise ValueError(f'{name}/{group} lacks an output contrast')
            if name.endswith('diagnosis'):
                if {member['label'] for member in members}!={0,1,2} or len(members)!=3:
                    raise ValueError(f'{name}/{group} does not counterbalance the causal position')
                for member,graph in zip(members,graphs,strict=True):
                    variants = [graph.with_leaf(*change) for change in row['candidate_changes']]
                    outputs = [verify(candidate,env,table) for candidate in variants]
                    if (outputs!=member['candidate_outputs'] or
                            [i for i,value in enumerate(outputs) if value==row['observed']]!=[member['label']]):
                        raise ValueError(f'{name}/{group} does not have its registered unique cause')
                    identifiers.update(candidate.identifier for candidate in variants)
                    summary['candidate_label'][member['label']] += 1
            if occupied&identifiers:
                raise ValueError(f'{name}/{group} overlaps a previously archived configuration')
            if name!='train' and selected_ids&identifiers:
                raise ValueError(f'{name}/{group} overlaps an actual paired training configuration')
            occupied.update(identifiers)
        if name in ('confirmation_rewiring','deeper') and (
                set(summary['expected'])!=set(range(5)) or len(set(summary['expected'].values()))!=1):
            raise ValueError(f'{name} is not balanced over the full answer vocabulary')
        counts[name] = {'groups':len(grouped), 'members':sum(summary['expected'].values()),
                        **{key:dict(value) for key,value in summary.items()}}
    return {'environment':env,'archive_spec_sha256':file_hash(directory/'bundle-audit.json'),
            'archives':{name:spec['sha256'] for name,spec in registered['archives'].items()},
            'distinct_primitives':len(primitives),'distinct_nonprimitive_configurations':len(occupied),
            'sections':counts,'audit_mode':'reference and disjointness only; no model scored',
            'effective_training_pool':{'pairs':len(selected),'unique_configs':len(selected_ids),
                                       'order_with_template_and_reference_sha256':stream_hash.hexdigest()}}


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle_root',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    write_json(args.output,{name:audit(args.bundle_root/name) for name in ('synthetic','authored-text')})
