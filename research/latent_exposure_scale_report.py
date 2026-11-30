"""Verify the 100M replication receipts and summarize the locked contrasts."""

import csv
import json
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

from .corpus import file_hash, write_json
from .latent_exposure_report import report
OUT=Path('results/latent-learning-program-v1/stage-3/replication-100m')
READOUT=OUT/'readout'


def read(path):
    return json.loads(path.read_text())


def main():
    report('readout-confirmation', READOUT)
    scores=read(READOUT/'summary.json')
    if not scores['reference_exact']:
        raise ValueError('Simulator did not solve the complete panel')
    config=read(OUT/'training_protocol.json')
    rows=[]
    for arm,seed in config['jobs']:
        key=f'{arm}-{seed}'
        root=OUT/'runs'/key
        receipt=read(OUT/'run-ledger.json')[key]
        for name in ('exposure_audit.json','forward_curve.json','run.json'):
            if file_hash(root/name)!=receipt['files'][name]:
                raise ValueError(f'Validation receipt mismatch in {key}')
        audit=read(root/'exposure_audit.json')
        curve=read(root/'forward_curve.json')
        spec=read(root/'run.json')
        rows.append({'arm':arm,'seed':seed,'model':spec['model'],
                     'parameters_scale_millions':config['scale_millions'],
                     'checkpoint_sha256':receipt['files']['model.pt'],'training_gpu_seconds':spec['training_gpu_seconds'],
                     'input_tokens':audit['input_tokens'],'optimizer_updates':audit['optimizer_updates'],
                     'forward_accuracy':curve[-1]['training_world_forward_accuracy']})
    eligible=[r for r in scores['contrasts'] if r['budget_groups']==32 and r['right']=='disrupted']
    primary=next(r for r in eligible if (r['objective'],r['panel'],r['wording'])==('diagnosis','primary','familiar'))
    decision=primary['estimate']>=.05 and primary['low_95']>0
    def formatted(r):
        return (f"{r['left_accuracy']:.2%} | {r['right_accuracy']:.2%} | "
                f"{r['estimate']*100:+.2f} [{r['low_95']*100:+.2f}, {r['high_95']*100:+.2f}]")
    cells='\n'.join(f"| {r['objective']} | {r['wording']} | {formatted(r)} |" for r in eligible)
    accuracy={arm:mean(r['forward_accuracy'] for r in rows if r['arm']==arm)
              for arm in ('coherent','disrupted','remapped')}
    with (READOUT/'per_seed.csv').open(newline='') as f:
        strict={(r['seed'],r['arm'],r['wording']):float(r['strict_group_accuracy']) for r in csv.DictReader(f)
                if (r['objective'],r['split'],r['method'],r['budget_groups'])==('diagnosis','primary','frozen','32')}
    effects=[(strict[str(seed),'coherent','familiar']-strict[str(seed),'disrupted','familiar'])
             -(strict[str(seed),'coherent','unfamiliar']-strict[str(seed),'disrupted','unfamiliar'])
             for seed in config['seeds']]
    delta=mean(effects)
    half_width=t.ppf(.975,len(effects)-1)*stdev(effects)/len(effects)**.5
    interaction={'estimate':delta,'low_95':delta-half_width,'high_95':delta+half_width,'seeds':len(effects)}
    write_json(OUT/'verification.json',{'cells':rows,'primary':primary,'rule_passed':decision,
               'forward_accuracy':accuracy,'wording_interaction':interaction,'measured_gpu_hours':sum(r['training_gpu_seconds'] for r in rows)/3600})
    from matplotlib import pyplot as plt

    fig,axes=plt.subplots(1,2,figsize=(8,4),layout='constrained')
    with (READOUT/'per_seed.csv').open(newline='') as f:
        all_rows=list(csv.DictReader(f))
    for ax,wording in zip(axes,('familiar','unfamiliar'),strict=True):
        budgets=[8,32,128,256]
        for arm,label in (('coherent','Coherent'),('disrupted','Disrupted'),
                          ('remapped','Remapped'),('untrained','Untrained')):
            y=[mean(float(r['strict_group_accuracy']) for r in all_rows if
                    (r['objective'],r['split'],r['method'],r['budget_groups'],r['wording'],r['arm'])==
                    ('diagnosis','primary','frozen',str(b),wording,arm)) for b in budgets]
            ax.plot(budgets,y,marker='o',label=label)
        ax.set(xscale='log',xticks=budgets,ylim=(0,1.04),xlabel='Fitting groups',
               ylabel='Strict group accuracy',title=f'{wording.capitalize()} wording')
        ax.set_xticklabels(budgets)
    axes[0].legend(fontsize=8)
    fig.savefig(OUT/'label_budget_replication.pdf')
    plt.close(fig)
    conclusion=('The primary contrast meets the prespecified replication rule.' if decision else
                'The primary contrast does not meet the prespecified replication rule.')
    (OUT/'run_summary.md').write_text(f'''# Cross-scale structural transfer replication

The 100M experiment used four paired initializations on H100s and fresh synthetic graphs. Training compared coherent, disrupted, and remapped targets. The frozen-readout tests include an untrained control. The original 25M training and panel outcomes were not pooled with these estimates. The graph audit excludes archived effective training graphs, previous evaluation panels, and recorded activation donors and receivers.

The primary endpoint was strict accuracy on 320 fresh diagnosis groups in familiar wording. Each fitting draw contained 32 groups and 96 case labels. The compound goal intervention used a separate fresh held-out panel of 320 groups. The intervals pair the four training seeds and hold the tested device and wording families fixed.

| Objective | Wording | Coherent | Disrupted | Difference in points and paired 95% interval |
| --- | --- | ---: | ---: | ---: |
{cells}

{conclusion} Forward validation averaged {accuracy['coherent']:.2%} for coherent training, {accuracy['disrupted']:.2%} for disrupted training, and {accuracy['remapped']:.2%} for the remapped model's own output convention. Different target consistency affects optimization difficulty, and the larger model result applies to the tested synthetic setting.

[Training lock](training_protocol.json) · [Fresh split manifest](splits/split_manifest.json) · [Readout contrasts](readout/primary_contrasts.csv) · [Training audit and effect](verification.json)
''')


if __name__=='__main__':
    main()
