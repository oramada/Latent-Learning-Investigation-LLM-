"""Estimate case-set uncertainty independently of training-seed variation."""

from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean

import numpy as np
import pyarrow.parquet as pq

ROOT=Path('results/latent-learning-program-v1/stage-3/readout-confirmation')


def main():
    cases=defaultdict(list)
    for path in sorted((ROOT/'predictions').glob('*.parquet')):
        selected=pq.read_table(path,filters=[('method','=','frozen'),('budget_groups','=',32),
                                             ('arm','in',['coherent','disrupted'])])
        for r in selected.to_pylist():
            key=tuple(r[k] for k in ('objective','split','wording','motif','group','seed','draw','arm'))
            cases[key].append(r['correct'])
    pairs=defaultdict(dict)
    for (*key,arm),members in cases.items():
        if len(members)!=3:
            raise ValueError('There must be three same-group cases per nested fit')
        pairs[tuple(key)][arm]=all(members)
    groups=defaultdict(list)
    for (task,split,wording,motif,group,seed,draw),arms in pairs.items():
        if set(arms)!={'coherent','disrupted'}:
            raise ValueError('Missing matched frozen checkpoint')
        groups[task,split,wording,motif,group].append(arms['coherent']-arms['disrupted'])
    motifs=defaultdict(list)
    for (task,split,wording,motif,_),values in groups.items():
        if len(values)!=12:
            raise ValueError('Use four paired seeds and three nested label draws per group')
        motifs[task,split,wording,motif].append(mean(values))
    experiments=defaultdict(list)
    for (task,split,wording,_),values in motifs.items():
        experiments[task,split,wording].append(values)
    rng=np.random.default_rng(9709)
    output=[]
    for (task,scope,wording),blocks in sorted(experiments.items()):
        group_counts=np.array([len(row) for row in blocks])
        totals=np.array([sum(row) for row in blocks])
        ids=rng.integers(0,len(blocks),size=(8000,len(blocks)))
        estimates=totals[ids].sum(1)/group_counts[ids].sum(1)
        low,high=np.quantile(estimates,[.025,.975])
        output.append({'objective':task,'panel':scope,'wording':wording,'motifs':len(blocks),
                       'groups':int(sum(group_counts)),'trained_seeds_fixed':4,'estimate':sum(totals)/sum(group_counts),
                       'low_95_motif_bootstrap':low,'high_95_motif_bootstrap':high})
    with (ROOT/'case_motif_sensitivity.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)


if __name__=='__main__':
    main()
