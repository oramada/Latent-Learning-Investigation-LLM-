"""Replay the wider decoder's in-split training corpus for a matched pilot."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from random import Random
import shutil

from .corpus import canonical_json, file_hash, write_json
from .second_round_data import ALPHABET, table_for, verify
from .second_round_wiring import graph, row


def build(source,destination,*,seed=6421,pair_count=100000):
    original = source/'manifest.json'
    manifest = json.loads(original.read_text())
    if manifest['environment']!='synthetic' or manifest['operations']!=2:
        raise ValueError('expansion expects the registered two-operation synthetic benchmark')
    kept = {phase:{tuple(motif) for motif in manifest['motifs'][phase]}
            for phase in ('train','development','confirmation')}
    if kept['train']&(kept['development']|kept['confirmation']):
        raise ValueError('training motifs overlap a held-out phase')
    motifs = [tuple(motif) for motif in manifest['motifs']['train']]
    destination.mkdir(parents=True,exist_ok=False)
    table = table_for('synthetic')
    rng = Random(f'{seed}/expanded-training-graphs')
    choices = list(permutations(range(8),2))
    used = set()
    stream_hash = sha256()
    count = 0
    record_counts = {kind:Counter() for kind in ('labels','motifs','templates','rules')}
    with (destination/'train.jsonl').open('w') as stream:
        while count<pair_count:
            motif = rng.choice(motifs)
            rules = rng.choice(choices)
            values = tuple(rng.choices(ALPHABET,k=4))
            devices = [graph(motif,rules,values,port) for port in rng.sample(range(4),2)]
            ids = [device.identifier for device in devices]
            if used.intersection(ids):
                continue
            values = [verify(device,'synthetic',table) for device in devices]
            if values[0]==values[1]:
                continue
            style = rng.choice(('bench','worksheet'))
            for device,identifier in zip(devices,ids,strict=True):
                item = row(device,motif,style,table)
                item.update(split='train',group=f'expanded-pair/{count:06d}',rewiring_port=[0,1])
                stream.write(canonical_json(item)+'\n')
                stream_hash.update(identifier.encode())
                record_counts['labels'][item['expected']] += 1
                record_counts['motifs'][item['motif']] += 1
                record_counts['templates'][style] += 1
                record_counts['rules'][','.join(map(str,rules))] += 1
            used.update(ids)
            count += 1
    primitive = manifest['records']['primitives']
    if file_hash(source/primitive['file'])!=primitive['sha256']:
        raise ValueError('registered primitive entries changed')
    shutil.copyfile(source/primitive['file'],destination/primitive['file'])
    manifest.update(scope='expanded paired synthetic training only',base_manifest_sha256=file_hash(original),
                    train_devices=len(used),expansion_seed=seed,expanded_pairs=count,
                    expanded_training_configurations_sha256=stream_hash.hexdigest())
    manifest['records'] = {'primitives':primitive,'train':{'file':'train.jsonl',
                           'sha256':file_hash(destination/'train.jsonl'),'rows':len(used)}}
    manifest['coverage'] = {name:dict(values) for name,values in record_counts.items()}
    write_json(destination/'manifest.json',manifest)
    return manifest


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('destination',type=Path)
    args = parser.parse_args()
    report = build(args.source,args.destination)
    print(report['train_devices'],report['expanded_training_configurations_sha256'])
