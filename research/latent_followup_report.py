"""Replay maze and activation follow-up predictions from their recorded receipts."""

import csv
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean,stdev

from scipy.stats import t

from .corpus import file_hash,write_json

ROOT=Path('results/latent-learning-program-v1')


def read(path):
    return json.loads(path.read_text())


def csv_table(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def estimate(values):
    mid=mean(values)
    margin=t.ppf(.975,len(values)-1)*stdev(values)/len(values)**.5 if len(values)>1 else None
    return {'estimate':mid,'low_95':mid-margin if margin is not None else None,
            'high_95':mid+margin if margin is not None else None}


def activation():
    root=ROOT/'stage-5'/'activation'
    cases=read(root/'cases.json')
    plan=read(root/'run_protocol.json')
    if file_hash(root/'cases.json')!=plan['cases_sha256']:
        raise ValueError('Case receipt changed')
    audit=[]
    for seed,log in read(root/'run-ledger.json').items():
        path=root/f'predictions-{seed}.json'
        if log['state']!='scored' or file_hash(path)!=log['predictions_sha256']:
            raise ValueError('Missing verified activation predictions')
        output=read(path)['rows']
        if [r['receiver'] for r in output]!=[r['receiver'] for r in cases]:
            raise ValueError('Activation cases changed')
        eligible=[r for r in output if r['eligible']]
        for key in ('changed','same_value','irrelevant','sham'):
            audit.append({'seed':int(seed),'condition':key,'candidate_cases':len(output),'eligible':len(eligible),
                          'switched':sum(r['patches'][key]['correct'] for r in eligible),
                          'rate':mean(r['patches'][key]['correct'] for r in eligible)})
    csv_table(root/'intervention_by_seed.csv',audit)
    stats=[]
    for key in ('same_value','irrelevant','sham'):
        left=[r['rate'] for r in audit if r['condition']=='changed']
        right=[r['rate'] for r in audit if r['condition']==key]
        stats.append({'left':'changed','right':key,'checkpoint_count':len(left),
                      'eligible_sum':sum(r['eligible'] for r in audit if r['condition']=='changed'),
                      'target_switch_sum':sum(r['switched'] for r in audit if r['condition']=='changed'),
                      'control_switch_sum':sum(r['switched'] for r in audit if r['condition']==key),
                      **estimate([x-y for x,y in zip(left,right,strict=True)])})
    csv_table(root/'intervention_contrasts.csv',stats)


def shortcut():
    root=ROOT/'stage-4'/'shortcut'
    per_start=defaultdict(dict)
    exclusions=[]
    for name,entry in read(root/'run-ledger.json').items():
        path=root/name.replace('/','-')
        if entry['state']!='scored' or file_hash(path)!=entry['file_sha256']:
            raise ValueError('Shortcut result does not match its receipt')
        for row in read(path)['rows']:
            if row['status']=='excluded':
                exclusions.append(row)
                continue
            per_start[row['maze_family'],row['maze_seed'],row['start']][row['arm']]=row
    csv_table(root/'exclusions.csv',exclusions)
    arms=[('open_announced','open_unannounced'),('open_announced','open_no_exposure_announced')]
    per_maze=defaultdict(list)
    for (family,seed,_),records in per_start.items():
        for left,right in arms:
            for endpoint in ('success','normalized_regret','crossed'):
                per_maze[family,left,right,endpoint,seed].append(records[left][endpoint]-records[right][endpoint])
    rows=defaultdict(list)
    for (family,left,right,endpoint,seed),difference in per_maze.items():
        rows[family,left,right,endpoint].append({'maze_seed':seed,'starts':len(difference),'difference':mean(difference)})
    fields=('family','method','comparison','endpoint')
    csv_table(root/'per_maze.csv',[dict(zip(fields,key))|r for key,values in sorted(rows.items()) for r in values])
    csv_table(root/'primary_contrasts.csv',[dict(zip(fields,key))|{'maze_count':len(values),
        'starts':sum(r['starts'] for r in values),**estimate([r['difference'] for r in values])}
        for key,values in sorted(rows.items())])


def budget():
    root=ROOT/'stage-7'/'maze-objective-budget'
    path=root/'run-ledger.json'
    rows=defaultdict(list)
    for name,entry in read(path).items():
        source=root/name.replace('/','-')
        if entry['state']!='scored' or file_hash(source)!=entry['output_sha256']:
            raise ValueError('Maze budget result does not match its receipt')
        for row in read(source):
            rows[row['budget'],row['maze_seed'],row['task']].append(row)
    by_maze=[{'budget':b,'maze_seed':s,'task':task,'starts':len(data),
              'gap':mean(r['normalized_gap'] for r in data),'failure_rate':1-mean(r['success'] for r in data)}
             for (b,s,task),data in sorted(rows.items())]
    csv_table(root/'per_maze.csv',by_maze)
    overall=[]
    for budget_value in ('0','36','72','144','288','oracle'):
        cases=defaultdict(dict)
        for row in by_maze:
            if row['budget']==budget_value:
                cases[row['maze_seed']][row['task']]=row['gap']
        for task in ('reach','avoid_region','mean_objective','worse_objective'):
            if task=='mean_objective':
                values=[mean(items.values()) for items in cases.values()]
            elif task=='worse_objective':
                values=[max(items.values()) for items in cases.values()]
            else:
                values=[items[task] for items in cases.values()]
            overall.append({'budget':budget_value,'objective':task,'mazes':len(values),**estimate(values)})
    csv_table(root/'objective_gap_summary.csv',overall)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('part',choices=('activation','shortcut','budget'))
    {'activation':activation,'shortcut':shortcut,'budget':budget}[p.parse_args().part]()
