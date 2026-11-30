"""Stress-test zero-feedback effects with exact maze-wise sign rearrangements."""

from collections import Counter,defaultdict
import csv
import json
from pathlib import Path

import pyarrow.parquet as pq

from .latent_maze import distance

ROOT=Path('results/latent-learning-program-v1/stage-4')


def exact_p(differences):
    distribution=Counter({0:1})
    for change in differences:
        next_counts=Counter()
        for value,count in distribution.items():
            next_counts[value-change]+=count
            next_counts[value+change]+=count
        distribution=next_counts
    observed=abs(sum(differences))
    return sum(n for test,n in distribution.items() if abs(test)>=observed)/sum(distribution.values())


def main():
    output=[]
    by_maze=[]
    actions=[]
    for phase in ('primary','replication','extension-v2'):
        path=ROOT/phase/'post_reveal_episodes.parquet'
        table=pq.read_table(path)
        cases=defaultdict(dict)
        for row in table.to_pylist():
            if row['feedback_steps']==0:
                cases[row['maze_seed'],row['start']][row['arm']]=row['success']
        for batch in sorted((ROOT/phase).glob('batch-*.json')):
            entries=json.loads(batch.read_text())['rows']
            for entry in entries:
                world={int(i):{int(a):t for a,t in edges.items()} for i,edges in entry['world'].items()}
                goals=entry['reveal_event']['goal_by_start']
                for row in entry['trajectories']:
                    if row['feedback_steps']!=0:
                        continue
                    arm,start,action=row['arm'],row['start'],row['first_action']
                    goal,blocked=goals[str(start)]
                    blocked=frozenset(blocked)
                    next_state=world[start].get(action)
                    best=next_state is not None and distance(next_state,{goal},world,blocked)==row['optimal_steps']-1
                    actions.append({'phase':phase,'maze_seed':row['maze_seed'],'start':start,'goal':goal,
                                    'arm':arm,'first_action':action,'oracle_shortest_first_action':best})
        for comparator in ('no_exposure','disrupted_map'):
            grouped=defaultdict(list)
            for (seed,_),options in cases.items():
                grouped[seed].append(options['coherent_map']-options[comparator])
            if len(grouped)!=32 or {len(v) for v in grouped.values()}!={4}:
                raise ValueError('Maze sensitivity requires 32 paired clusters with four starts each')
            counts=[sum(v) for v in grouped.values()]
            metadata={'phase':phase,'treatment':'coherent_map','comparator':comparator}
            output.append(metadata|{'mazes':len(counts),'starts':len(cases),'paired_positive_mazes':sum(c>0 for c in counts),
                           'paired_negative_mazes':sum(c<0 for c in counts),'difference':sum(counts)/len(cases),
                           'two_sided_sign_rearrangement_p':exact_p(counts)})
            by_maze.extend(metadata|{'maze_seed':seed,'starts':len(v),'paired_difference':sum(v)/len(v)}
                           for seed,v in sorted(grouped.items()))
    for path,rows in ((ROOT/'sensitivity_contrasts.csv',output),(ROOT/'sensitivity_by_maze.csv',by_maze),
                      (ROOT/'first_actions_audit.csv',actions)):
        with path.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__=='__main__':
    main()
