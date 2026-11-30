"""Aggregate nested label draws within seeds and replay strict matched-group scores."""

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean,stdev

import pyarrow.parquet as pq
from scipy.stats import t

from .corpus import file_hash,write_json

ROOT=Path('results/latent-learning-program-v1/stage-3')


def save(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(phase,directory=None):
    out=ROOT/phase if directory is None else directory
    plan=json.loads((out/'run_protocol.json').read_text())
    ledger=json.loads((out/'run-ledger.json').read_text())
    cases=defaultdict(list)
    for key in plan['checkpoints']:
        path=out/'predictions'/f'{key}.parquet'
        if ledger[key]['state']!='scored' or file_hash(path)!=ledger[key]['predictions_sha256']:
            raise ValueError(f'Incomplete predictions for {key}')
        for row in pq.read_table(path).to_pylist():
            scores=row['scores']
            best=[i for i,v in enumerate(scores) if v==max(scores)]
            if row['correct']!=(best==[row['expected']]):
                raise ValueError('Corrupt score')
            idx=tuple(row[k] for k in ('objective','split','wording','method','arm','seed','budget_groups'))
            cases[idx,row['draw'],row['group']].append(row['correct'])
    groups=defaultdict(list)
    for (key,_,_),values in cases.items():
        if len(values)!=3:
            raise ValueError('Missing case in strict group')
        groups[key].append((all(values),sum(values)))
    fields=('objective','split','wording','method','arm','seed','budget_groups')
    rows=[dict(zip(fields,k))|{'strict_group_accuracy':mean(v[0] for v in members),
           'case_accuracy':mean(v[1] for v in members)/3,'scored_groups_across_draws':len(members)}
          for k,members in sorted(groups.items())]
    save(out/'per_seed.csv',rows)
    lookup={tuple(row[k] for k in fields):row['strict_group_accuracy'] for row in rows}
    comparisons=[]
    for task,split,wording,method,arm,seed,budget in sorted(groups):
        if method!='frozen' or arm!='coherent':
            continue
        bucket=(task,split,wording,budget)
        if comparisons and bucket==comparisons[-1][0]:
            continue
        comparisons.append((bucket,seed))
    contrasts=[]
    for (task,split,wording,budget) in sorted({c[0] for c in comparisons}):
        for right in ('disrupted','remapped','untrained'):
            seeds=sorted(row['seed'] for row in rows if row['objective']==task and row['split']==split
                         and row['wording']==wording and row['budget_groups']==budget and row['arm']=='coherent')
            left_scores=[lookup[task,split,wording,'frozen','coherent',seed,budget] for seed in seeds]
            right_scores=[lookup[task,split,wording,'frozen',right,seed,budget] for seed in seeds]
            paired=[a-b for a,b in zip(left_scores,right_scores,strict=True)]
            center=mean(paired)
            half=t.ppf(.975,len(seeds)-1)*stdev(paired)/len(seeds)**.5
            contrasts.append({'objective':task,'panel':split,'wording':wording,'budget_groups':budget,
                'left':'coherent','right':right,'seed_count':len(seeds),'left_accuracy':mean(left_scores),
                'right_accuracy':mean(right_scores),'estimate':center,'low_95':center-half,'high_95':center+half})
    save(out/'primary_contrasts.csv',contrasts)
    write_json(out/('development_summary.json' if phase=='readout-pilot' else 'summary.json'),{
        'reference_exact':all(row['strict_group_accuracy']==1 for row in rows if row['method']=='simulator'),
        'coherent_minus_disrupted_familiar':[
             lookup['diagnosis','pilot','familiar','frozen','coherent',s,32]-
             lookup['diagnosis','pilot','familiar','frozen','disrupted',s,32]
             for s in sorted({r['seed'] for r in rows})] if phase=='readout-pilot' else None,
        'contrasts':contrasts,'protocol_sha256':file_hash(out/'run_protocol.json')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('readout-pilot','readout-confirmation'))
    report(p.parse_args().phase)
