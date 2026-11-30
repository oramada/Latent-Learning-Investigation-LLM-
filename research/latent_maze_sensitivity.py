"""Stress-test zero-feedback effects with exact maze-wise sign rearrangements."""

from collections import Counter,defaultdict
import csv
from pathlib import Path

import pyarrow.parquet as pq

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
    for phase in ('primary','replication','extension-v2'):
        path=ROOT/phase/'post_reveal_episodes.parquet'
        table=pq.read_table(path)
        cases=defaultdict(dict)
        for row in table.to_pylist():
            if row['feedback_steps']==0:
                cases[row['maze_seed'],row['start']][row['arm']]=row['success']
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
    for path,rows in ((ROOT/'sensitivity_contrasts.csv',output),(ROOT/'sensitivity_by_maze.csv',by_maze)):
        with path.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__=='__main__':
    main()
