"""Summarize matched training exposure and nested-group label efficiency."""

import csv
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .corpus import file_hash,write_json

ROOT=Path('results/latent-learning-program-v1/stage-3')


def main():
    directory=ROOT/'confirmation-v2'
    lock=directory/'training_protocol.json'
    protocol=json.loads(lock.read_text())
    ledger=json.loads((directory/'run-ledger.json').read_text())
    per_cell=[]
    curves=defaultdict(list)
    for key,row in ledger.items():
        path=directory/'runs'/key
        if row['state']!='trained' or any(file_hash(path/n)!=row['files'][n] for n in
                                          ('run.json','exposure_audit.json','forward_curve.json')):
            raise ValueError('Incomplete training receipt')
        info=json.loads((path/'run.json').read_text())
        audit=json.loads((path/'exposure_audit.json').read_text())
        curve=json.loads((path/'forward_curve.json').read_text())
        per_cell.append({**audit,'seed':info['seed'],'arm':info['arm'],'checkpoint_sha256':info['checkpoint_sha256'],
            'reported_training_gpu_seconds':info['training_gpu_seconds'],
            'end_native_forward':curve[-1]['native_forward_accuracy'],
            'end_training_world_forward':curve[-1]['training_world_forward_accuracy'],
            'end_loss':curve[-1]['loss']})
        for point in curve:
            curves[info['arm'],point['step']].append(point['training_world_forward_accuracy'])
    write_json(directory/'forward_audit.json',{'cells':per_cell,'protocol_sha256':file_hash(lock),
        'compute_scope':'Measured worker training loop, loss calculation, forward development scoring and local artifact save.',
        'registered_seeds':protocol['seeds']})
    fig,axes=plt.subplots(1,3,figsize=(12,4.25),layout='constrained')
    for arm in ('coherent','disrupted','remapped'):
        points=sorted((step,mean(values)) for (a,step),values in curves.items() if a==arm)
        axes[0].plot([s for s,_ in points],[v for _,v in points],label=arm)
    axes[0].set(xlabel='Optimizer updates',ylabel='Training-world dev accuracy',title='Forward competence',ylim=(0,1.02))
    analyses=ROOT/'readout-confirmation'
    with (analyses/'per_seed.csv').open() as stream:
        readouts=list(csv.DictReader(stream))
    for ax,wording in zip(axes[1:],('familiar','unfamiliar'),strict=True):
        for arm in ('coherent','disrupted','remapped','untrained'):
            selected=[r for r in readouts if (r['objective'],r['split'],r['wording'],r['method'],r['arm'])==
                      ('diagnosis','primary',wording,'frozen',arm)]
            points=[mean(float(r['strict_group_accuracy']) for r in selected if int(r['budget_groups'])==b)
                    for b in (8,32,128,256)]
            ax.plot((8,32,128,256),points,marker='o',label=arm)
        ax.set(xlabel='Fitting groups',ylabel='Strict group accuracy',ylim=(0,1.02),
               title=f'{wording.capitalize()} wording',xscale='log',xticks=(8,32,128,256))
        ax.set_xticklabels(('8','32','128','256'))
    for ax in axes:
        ax.legend(fontsize=8)
    fig.savefig(analyses/'forward_and_readout_curves.pdf')
    plt.close(fig)


if __name__=='__main__':
    main()
