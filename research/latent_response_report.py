"""Replay response calibration, paired loss, and documented rollout gates."""

import csv
from collections import Counter, defaultdict
from math import log
from statistics import mean

from .corpus import file_hash, write_json
from .latent_response_sources import OUT, PROGRAM, read


def save(name, rows):
    with (OUT/name).open('w', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def report():
    from .latent_docket_report import bootstrap

    ledger=read(OUT/'run-ledger.json')
    if ledger['phase']!='scored' or file_hash(OUT/'run_protocol.json')!=ledger['protocol_sha256']:
        raise ValueError('Unverified response forecast')
    for name,digest in ledger['files'].items():
        if file_hash(OUT/name)!=digest:
            raise ValueError('Response outputs changed')
    labels=read(OUT/'verified_labels.json')
    fixed={r['audit_id']:r for r in labels if r['label'] is not None}
    rows=read(OUT/'forecast_predictions.json')
    folds=read(OUT/'fold_status.json')
    delivered=defaultdict(dict)
    for row in rows:
        truth=fixed[row['audit_id']]
        if any(row[key]!=truth[key] for key in ('claim_id','docket_id','fold','label')):
            raise ValueError('Prediction has a different audited label')
        if row['audit_id'] in delivered[row['method']] or not 0<=row['probability']<=1:
            raise ValueError('Invalid or duplicate held-out prediction')
        delivered[row['method']][row['audit_id']]=row
    if len(folds)!=4 or any(row['state']!='scored' for row in folds) or any(set(d)!=set(fixed) for d in delivered.values()):
        raise ValueError('Some docket folds lack a calibrated forecast')
    components=read(PROGRAM/'docket_splits.json')['components']
    brier={}
    results=[]
    bins=[]
    for method,records in sorted(delivered.items()):
        dockets=defaultdict(list)
        bin_rows=defaultdict(list)
        for row in records.values():
            y,p=row['label'],row['probability']
            loss=(y-p)**2
            logarithmic=-log(max(1e-12,p if y else 1-p))
            dockets[row['docket_id']].append((loss,logarithmic))
            bin_rows[min(int(5*p),4)].append((y,p))
        brier[method]={d:mean(r[0] for r in group) for d,group in dockets.items()}
        results.append({'method':method,'dockets':len(dockets),'claims':len(records),
                        'docket_brier':mean(brier[method].values()),
                        'docket_log_loss':mean(mean(r[1] for r in g) for g in dockets.values())})
        for b,values in sorted(bin_rows.items()):
            bins.append({'method':method,'bin_low':b/5,'bin_high':(b+1)/5,'claims':len(values),
                         'observed_rate':mean(r[0] for r in values),'mean_probability':mean(r[1] for r in values)})
    contrasts=[]
    for comparator in ('frequency','proposal_only','fitting_prevalence','full_context'):
        delta={d:x-brier[comparator][d] for d,x in brier['coverage'].items()}
        contrasts.append({'comparison':f'coverage minus {comparator}',
                          'role':'primary' if comparator=='frequency' else 'secondary',
                          **bootstrap(delta,components)})
    gate={'passes':False,'provenance':'Single AI-assisted source adjudication independent of the previous matcher; no inter-rater estimate.',
          'multi_stage_coverage':'Provision-change signal remains weak. Litigation and social outcomes lack validated linked panels.',
          'forecast_gate':all(r['high_95']<0 for r in contrasts if r['comparison'] in
                              ('coverage minus proposal_only','coverage minus fitting_prevalence')),
          'decision':'Do not run rollouts. The necessary linked and verified stage coverage is still absent.'}
    save('metrics.csv',results)
    save('reliability.csv',bins)
    from matplotlib import pyplot as plt

    fig,ax=plt.subplots(figsize=(5,5),layout='constrained')
    ax.plot([0,1],[0,1],color='#999999',linestyle='--',label='Ideal calibration')
    for method,title in (('coverage','Coverage menu'),('frequency','Frequency menu'),
                         ('proposal_only','Proposal and claim'),('fitting_prevalence','Fitting prevalence')):
        values=[r for r in bins if r['method']==method]
        ax.plot([r['mean_probability'] for r in values],[r['observed_rate'] for r in values],
                marker='o',label=title)
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean held-out predicted probability',
           ylabel='Published response rate',title='Reliability across 83 audited claims')
    ax.legend(loc='upper left',fontsize=8)
    fig.savefig(OUT/'reliability.pdf')
    plt.close(fig)
    save('primary_contrasts.csv',contrasts)
    save('per_docket.csv',[{'method':method,'docket_id':d,'brier':x} for method,values in brier.items() for d,x in values.items()])
    counts=Counter('unknown' if r['label'] is None else str(r['label']) for r in labels)
    write_json(OUT/'summary.json',{'labels':dict(counts),'scored_dockets':len(brier['coverage']),
                                    'primary':contrasts[0],'results':results,'rollout_gate':gate})


if __name__=='__main__':
    report()
