"""Construct a sealed depth-three panel rooted in held-out wiring motifs."""

import argparse
from collections import Counter
from itertools import permutations
import json
from pathlib import Path
from random import Random

from .corpus import file_hash, write_json
from .second_round_data import ALPHABET, Graph, graph_from_json, metadata, table_for, verify, write_rows
from .second_round_wiring import graph as base_graph, motif_code


SEED = 901927
PER_VALUE = 60


def build(source, destination):
    source_manifest = source/'manifest.json'
    manifest = json.loads(source_manifest.read_text())
    environment = manifest['environment']
    motifs = manifest['motifs']['confirmation']
    operations = manifest.get('operations',len(motifs[0])-1)
    table = table_for(environment)
    used = set()
    for key,record in manifest['records'].items():
        if key=='primitives':
            continue
        path = source/record['file']
        if file_hash(path)!=record['sha256']:
            raise ValueError(f'existing benchmark input changed: {key}')
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                for member in row.get('members',[row]):
                    used.add(member['configuration_id'])
                    if 'candidate_changes' in row:
                        model = graph_from_json(member['graph'])
                        used.update(model.with_leaf(*change).identifier for change in row['candidate_changes'])

    rng = Random(f'{SEED}/{environment}')
    rules = list(permutations(range(8),operations))
    chosen = []
    outcomes = Counter()
    styles = manifest['templates']['confirmation']
    all_ops = list(range(8))
    for _ in range(100000):
        if len(chosen)==PER_VALUE*len(ALPHABET):
            break
        motif = rng.choice(motifs)
        device = base_graph(motif,rng.choice(rules),tuple(rng.choices(ALPHABET,k=4)),rng.randrange(4))
        root = len(device.leaves)+len(device.rules)-1
        additional_port = rng.randrange(len(device.leaves))
        orientation = rng.randrange(2)
        extra_wiring = (root,additional_port) if orientation==0 else (additional_port,root)
        extended = Graph(device.leaves,device.rules+(rng.choice(all_ops),),device.inputs+(extra_wiring,))
        if device.identifier in used or extended.identifier in used:
            continue
        result = verify(extended,environment,table)
        if outcomes[result]==PER_VALUE:
            continue
        if extended.depth!=3:
            raise ValueError('test device did not extend the depth-two circuit to depth three')
        outcomes[result] += 1
        used.update((device.identifier,extended.identifier))
        chosen.append({**metadata(extended,rng.choice(styles),table),
            'motif':f'{motif_code(motif)}/cascade:{orientation},{additional_port}',
            'base_configuration_id':device.identifier,'base_motif':motif_code(motif),
            'group':f'confirmation/deeper/{len(chosen):04d}','split':'confirmation'})
    if len(chosen)!=PER_VALUE*len(ALPHABET):
        raise ValueError('could not fill the balanced depth panel')
    destination.mkdir(parents=True,exist_ok=True)
    record = write_rows(destination/'confirmation-deeper.jsonl',chosen)
    return {'environment':environment,'phase':'sealed confirmation depth extrapolation',
            'base_manifest_sha256':file_hash(source_manifest),'records':{'deeper':record},'seed':SEED,
            'depth':dict(Counter(row['depth'] for row in chosen)), 'labels':dict(outcomes),
            'templates':dict(Counter(row['template_family'] for row in chosen)),
            'families':dict(Counter(row['family'] for row in chosen)),
            'base_motifs':dict(Counter(row['base_motif'] for row in chosen)),
            'audit':'independent executor; reserved base motifs; no complete graph or base duplicate across the benchmark'}


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('destination',type=Path)
    parser.add_argument('manifest',type=Path)
    args=parser.parse_args()
    write_json(args.manifest,build(args.source,args.destination))
