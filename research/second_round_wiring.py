"""A development revision that reserves wiring configurations while preserving operator combinations."""

import argparse
from collections import Counter
from itertools import combinations, permutations, product
import json
from pathlib import Path
from random import Random

from .corpus import file_hash, write_json
from .second_round_data import (ALPHABET, ENVIRONMENTS, Graph, adjacent, graph_from_json, metadata,
                                primitive_rows, query, table_for, verify, write_rows)


SEED=785221
OPERATOR_TRIPLES=tuple(permutations(range(8),3))
STYLES=('bench','worksheet')


def motif_groups(environment, operations):
    groups=[(flip,*fixed) for flip in (0,1) for fixed in permutations(range(4),operations)]
    Random(f'{SEED}/{environment}/motifs').shuffle(groups)
    held=len(groups)//6
    return {'train':groups[2*held:],'development':groups[:held],'confirmation':groups[held:2*held]}


def motif_code(group):
    return 'ports:' + ','.join(map(str,group))


def graph(group, rules, leaves, changed_port):
    if len(rules)==2:
        flip,a,c=group
        return Graph(leaves,rules,((a,changed_port),(c,4) if flip else (4,c)))
    flip,a,c,d=group
    root=(5,4) if flip else (4,5)
    return Graph(leaves,rules,((a,changed_port),(c,d),root))


def row(g,group,template,table):
    return {**metadata(g,template,table),'motif':motif_code(group)}


def heldout_pair_rows(environment,table,motifs,rng,phase,operators):
    styles=STYLES if phase=='development' else ('inspection','service')
    buckets={key:[] for key in combinations(ALPHABET,2)}
    used=set()
    for _ in range(200000):
        if all(len(values)==32 for values in buckets.values()):
            break
        motif=rng.choice(motifs)
        leaves=tuple(rng.choices(ALPHABET,k=4))
        rules=rng.choice(operators)
        original,revised=[graph(motif,rules,leaves,n) for n in rng.sample(range(4),2)]
        key=tuple(sorted(verify(g,environment,table) for g in (original,revised)))
        if key[0]==key[1] or len(buckets[key])==32 or used & {g.identifier for g in (original,revised)}:
            continue
        template=rng.choice(styles)
        members=[row(g,motif,template,table) for g in (original,revised)]
        rng.shuffle(members)
        buckets[key].append({'members':members,'connection':[0,1]})
        used.update(g.identifier for g in (original,revised))
    if any(len(bucket)!=32 for bucket in buckets.values()):
        raise ValueError('wiring revision could not balance matched endpoints')
    pairs=[p for values in buckets.values() for p in values]
    rng.shuffle(pairs)
    return [dict(p,split=phase,group=f'{phase}/rewired/{i:04d}') for i,p in enumerate(pairs)],used


def matched_diagnosis(environment,table,motifs,rng,phase,used,operators):
    styles=STYLES if phase!='confirmation' else ('inspection','service')
    results=[]
    for family in range(4):
        count=0
        pool=[triplet for triplet in operators if triplet[-1]//2==family]
        for _ in range(180000):
            if count==16:
                break
            motif=rng.choice(motifs)
            leaves=tuple(rng.choices(ALPHABET,k=4))
            rules=rng.choice(pool)
            members=[graph(motif,rules,leaves,n) for n in rng.sample(range(4),3)]
            changes=rng.sample([(leaf,target) for leaf,old in enumerate(leaves)
                                for target in ALPHABET if target!=old],3)
            candidates=[[g.with_leaf(*change) for change in changes] for g in members]
            signatures={g.identifier for g in members}
            signatures.update(g.identifier for c in candidates for g in c)
            if used & signatures:
                continue
            internal=[[verify(g,environment,table) for g in candidate] for candidate in candidates]
            for observed in ALPHABET:
                if not all(outputs.count(observed)==1 for outputs in internal):
                    continue
                labels=[outputs.index(observed) for outputs in internal]
                if len(set(labels))!=3:
                    continue
                style=rng.choice(styles)
                cases=[dict(row(g,motif,style,table),candidate_outputs=outputs,label=label)
                       for g,outputs,label in zip(members,internal,labels,strict=True)]
                rng.shuffle(cases)
                results.append({'group':f'{phase}/diagnosis/{family}/{count:04d}','split':phase,
                                'observed':observed,'candidate_changes':changes,'members':cases,
                                'connection':[0,1]})
                used.update(signatures)
                count+=1
                break
        if count!=16:
            raise ValueError('could not fill counterbalanced wiring diagnosis')
    return results


def generate(environment, directory, operations=3):
    directory.mkdir(parents=True,exist_ok=False)
    table=table_for(environment)
    split=motif_groups(environment,operations)
    operators=tuple(permutations(range(8),operations))
    rng=Random(f'{SEED}/{environment}/examples')
    selected={}
    trials=[]
    while len(trials)<(42000 if operations==3 else 28000):
        motif=rng.choice(split['train'])
        rules=operators[len(trials)%len(operators)]
        device=graph(motif,rules,tuple(rng.choices(ALPHABET,k=4)),rng.randrange(4))
        if device.identifier in selected:
            continue
        selected[device.identifier]=motif
        info=row(device,motif,rng.choice(STYLES),table)
        if info['expected']!=verify(device,environment,table):
            raise ValueError('training reference mismatch')
        trials.append(dict(info,split='train',group=f'train/{len(trials):05d}'))
    prim=list(primitive_rows(environment,table))
    for item in prim:
        item['one_step_prompt']=query(graph_from_json(item['graph']),environment,'bench')
    files={'train':write_rows(directory/'train.jsonl',trials),
           'primitives':write_rows(directory/'primitives.jsonl',prim)}
    reserved={}
    for phase in ('development','confirmation'):
        labelled,used=heldout_pair_rows(environment,table,split[phase],rng,phase,operators)
        reserved[phase]=used
        files[phase+'_rewiring']=write_rows(directory/f'{phase}-rewiring.jsonl',labelled)
        assert len(set(Counter(m['expected'] for p in labelled for m in p['members']).values()))==1
    for purpose in ('fit','validation','development','confirmation'):
        phase='confirmation' if purpose=='confirmation' else 'development'
        groups=matched_diagnosis(environment,table,split[phase],rng,purpose,reserved[phase],operators)
        files[purpose+'_diagnosis']=write_rows(directory/f'{purpose}-diagnosis.jsonl',groups)
    if set(selected) & (reserved['development']|reserved['confirmation']) or reserved['development'] & reserved['confirmation']:
        raise ValueError('development split leakage')
    manifest={'scope':'Connectivity-held-out development revision with shared primitive and operator inventories',
              'environment':environment,'seed':SEED,'train_devices':len(trials),'records':files,
              'canonical_motif':'Root orientation and the unchanged ordered leaf ports. Keep all options for the edited port in one split.',
              'operations':operations,
              'motifs':split,'train_operator_sequences':len({tuple(x['rules']) for x in trials}),
              'paired_training_port':[0,1],
              'templates':{'train_and_development':STYLES,'confirmation':['inspection','service']},
              'reserved_configurations_including_candidate_variants':{k:len(v) for k,v in reserved.items()},
              'audited_reference':True,'source_sha256':file_hash(Path(__file__))}
    write_json(directory/'manifest.json',manifest)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--operations',type=int,choices=(2,3),default=3)
    parser.add_argument('--environment',choices=ENVIRONMENTS)
    args=parser.parse_args()
    for environment in (args.environment,) if args.environment else ENVIRONMENTS:
        generate(environment,args.destination/environment,args.operations)
        print(environment,'connectivity-held-out panel audited',flush=True)


if __name__=='__main__':
    main()
