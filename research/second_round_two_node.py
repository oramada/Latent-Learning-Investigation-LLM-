"""Development-only two-operation diagnostic with distinct canonical rule motifs."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations, permutations
from pathlib import Path
from random import Random

from .corpus import file_hash, write_json
from .second_round_data import (ALPHABET, ENVIRONMENTS, Graph, adjacent, metadata, primitive_rows, query, graph_from_json,
                                table_for, verify, write_rows)


SEED=851303
FAMILIES=4
STYLES=('bench','worksheet')


def segments(environment):
    rng=Random(f'{SEED}/{environment}/motifs')
    result=defaultdict(list)
    for family in range(FAMILIES):
        candidates=[r for r in permutations(range(8),2) if r[-1]//2==family]
        rng.shuffle(candidates)
        for phase,rules in [('development',candidates[:2]),('confirmation',candidates[2:4]),
                            ('train',candidates[4:])]:
            result[phase].extend(rules)
    for site in (0,1):
        if set(row[site] for row in result['train'])!=set(range(8)):
            raise ValueError('two-operation motif split loses a primitive at one site')
    return result


def sample(rng,motif):
    leaves=tuple(rng.choices(ALPHABET,k=3))
    a,b,c=rng.sample(range(3),3)
    if rng.choice((True,False)):
        root=(c,3)
    else:
        root=(3,c)
    return Graph(leaves,motif,((a,b),root))


def rewire_panel(environment,table,motifs,rng):
    outcomes={pair:[] for pair in combinations(ALPHABET,2)}
    used=set()
    for _ in range(100000):
        if all(len(group)==24 for group in outcomes.values()):
            break
        a=sample(rng,rng.choice(motifs))
        port=rng.randrange(2)
        b=adjacent(a,0,port,rng.choice([p for p in range(3) if p!=a.inputs[0][port]]))
        pair=tuple(sorted(verify(g,environment,table) for g in (a,b)))
        if pair[0]==pair[1] or len(outcomes[pair])==24 or a.identifier in used or b.identifier in used:
            continue
        used.update((a.identifier,b.identifier))
        template=rng.choice(STYLES)
        members=[metadata(g,template,table) for g in (a,b)]
        rng.shuffle(members)
        outcomes[pair].append({'members':members,'connection':[0,port]})
    if any(len(group)!=24 for group in outcomes.values()):
        raise ValueError('could not balance the two-operation targets')
    result=[pair for group in outcomes.values() for pair in group]
    rng.shuffle(result)
    return [dict(pair,group=f'development/rewire/{i:04d}',split='development')
            for i,pair in enumerate(result)], used


def diagnosis(environment,table,motifs,split,rng,used):
    result=[]
    for family in range(FAMILIES):
        sample_pool=[r for r in motifs if r[-1]//2==family]
        count=0
        for _ in range(120000):
            if count==12:
                break
            base=sample(rng,rng.choice(sample_pool))
            port=rng.randrange(2)
            variants=[adjacent(base,0,port,p) for p in range(3)]
            if any(g.identifier in used for g in variants):
                continue
            changes=rng.sample([(i,x) for i,value in enumerate(base.leaves) for x in ALPHABET
                                if x!=value],3)
            candidate_graphs=[[g.with_leaf(*mod) for mod in changes] for g in variants]
            new_ids={g.identifier for row in candidate_graphs for g in row}
            if new_ids & used:
                continue
            outputs=[[verify(g,environment,table) for g in candidates] for candidates in candidate_graphs]
            for observed in ALPHABET:
                if not all(row.count(observed)==1 for row in outputs):
                    continue
                labels=[row.index(observed) for row in outputs]
                if len(set(labels))!=3:
                    continue
                template=rng.choice(STYLES)
                members=[dict(metadata(g,template,table),candidate_outputs=candidates,label=label)
                         for g,candidates,label in zip(variants,outputs,labels,strict=True)]
                rng.shuffle(members)
                result.append({'group':f'{split}/diagnosis/{family}/{count:04d}','split':split,
                               'observed':observed,'candidate_changes':changes,'members':members,
                               'connection':[0,port]})
                used.update(g.identifier for g in variants)
                used.update(new_ids)
                count+=1
                break
        if count!=12:
            raise ValueError(f'could not counterbalance two-operation diagnosis in {environment}/{family}')
    return result


def generate(environment,destination):
    destination.mkdir(parents=True,exist_ok=False)
    table=table_for(environment)
    motifs=segments(environment)
    rng=Random(f'{SEED}/{environment}/sources')
    training=[]
    used=set()
    while len(training)<12000:
        motif=motifs['train'][len(training)%len(motifs['train'])]
        original=sample(rng,motif)
        graph=original if rng.random()<.5 else adjacent(original,0,rng.randrange(2),rng.randrange(3))
        if graph.identifier in used:
            continue
        used.add(graph.identifier)
        item=metadata(graph,STYLES[len(training)%2],table)
        if item['expected']!=verify(graph,environment,table):
            raise ValueError('reference execution disagreed')
        training.append(dict(item,split='train',group=f'train/{len(training):05d}'))
    pairs,evaluation_ids=rewire_panel(environment,table,motifs['development'],rng)
    primitives=list(primitive_rows(environment,table))
    for row in primitives:
        row['one_step_prompt']=query(graph_from_json(row['graph']),environment,'bench')
    entries={'primitives':write_rows(destination/'primitives.jsonl',primitives),
             'train':write_rows(destination/'train.jsonl',training),
             'development_rewiring':write_rows(destination/'development-rewiring.jsonl',pairs)}
    for split in ('fit','validation','development'):
        groups=diagnosis(environment,table,motifs['development'],split,rng,evaluation_ids)
        entries[split+'_diagnosis']=write_rows(destination/f'{split}-diagnosis.jsonl',groups)
    if used & evaluation_ids:
        raise ValueError('train and development device signatures overlap')
    write_json(destination/'manifest.json',{'scope':'Two-operation development only',
        'environment':environment,'motifs':motifs,'records':entries,'train_devices':len(training),
        'development_cases':len(pairs)*2,'source_wording':list(STYLES),
        'reference_audited':True,'development_label_counts':dict(Counter(
            member['expected'] for pair in pairs for member in pair['members'])),
        'implementation_sha256':file_hash(Path(__file__))})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    for env in ENVIRONMENTS:
        generate(env,args.root/env)
        print(env,'balanced two-operation benchmark complete',flush=True)


if __name__=='__main__':
    main()
