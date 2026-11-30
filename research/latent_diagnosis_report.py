"""Replay and verify diagnosis predictions, with readout draws nested in seeds."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from .challenge import paired_interval
from .corpus import file_hash, write_json


INPUTS=('input_graph','input_tokens')


def csv_rows(path,rows):
    with path.open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def aggregate(root,plan):
    import pyarrow as pa
    import pyarrow.parquet as pq

    ledger=json.loads((root/'run-ledger.json').read_text())
    if ledger.keys()!=plan['checkpoints'].keys():
        raise ValueError('Diagnosis checkpoint cohort incomplete')
    references={}
    for split,spec in plan['panels'].items():
        if split in ('fit','validation'):
            continue
        file=Path('artifacts/latent-learning-program-v1/panels')/spec['file']
        if file_hash(file)!=spec['sha256']:
            raise ValueError('Diagnosis reference panel changed')
        for line in file.open():
            group=json.loads(line)
            for item in group['members']:
                references[split,group['group'],item['configuration_id']]=(item['expected_candidate'],group['templates'])
    combined=root/'diagnosis_predictions.parquet'
    writer=None
    totals=[]
    try:
        for key,entry in sorted(ledger.items()):
            _,arm,seed=key.split('/')
            path=root/'predictions'/key/'predictions.parquet'
            if (entry['state']!='scored' or entry['checkpoint_sha256']!=plan['checkpoints'][key] or
                    entry['protocol_sha256']!=file_hash(root/'run_protocol.json') or
                    file_hash(path)!=entry['predictions_sha256']):
                raise ValueError(f'Diagnosis receipt does not verify at {key}')
            groups=defaultdict(dict)
            bucket_stats=defaultdict(lambda:[0,0,0])
            actual=0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=32768):
                actual+=batch.num_rows
                if plan['phase']=='final':
                    batch=pa.Table.from_batches([batch]).append_column('backbone_arm',pa.array([arm]*batch.num_rows))
                    batch=batch.append_column('backbone_seed',pa.array([int(seed)]*batch.num_rows))
                    if writer is None:
                        writer=pq.ParquetWriter(combined,batch.schema,compression='zstd')
                    writer.write_table(batch)
                for row in batch.to_pylist():
                    split,wording,method,template,budget,draw=(row[x] for x in
                         ('split','wording','method','template','budget_groups','draw'))
                    expected, forms=references[split,row['group'],row['configuration_id']]
                    winners=[i for i,x in enumerate(row['scores']) if x==max(row['scores'])]
                    if not (len(row['scores'])==3 and forms[wording]==template and expected==row['expected']==row['answer']
                            and (winners==[expected])==row['correct'] and len(winners)==row['tie_count']
                            and row['budget_cases']==3*budget):
                        raise ValueError(f'Raw diagnosis scores or IDs differ at {key}')
                    if arm!='E' and method=='simulator':
                        continue
                    bucket=(method,split,wording,template,budget,draw)
                    group=groups[bucket,row['group']]
                    if row['configuration_id'] in group:
                        raise ValueError('Repeated case in a scored group')
                    group[row['configuration_id']]=row['correct']
            if actual!=entry['rows']:
                raise ValueError(f'Receipt row count does not match at {key}')
            for (bucket,_),group in groups.items():
                if len(group)!=3:
                    raise ValueError('Missing group case')
                stats=bucket_stats[bucket]
                stats[0]+=1
                stats[1]+=int(all(group.values()))
                stats[2]+=sum(group.values())
            for (method,split,wording,template,budget,draw),(n,correct,case_correct) in sorted(bucket_stats.items()):
                totals.append({'seed':int(seed),'method':method,'split':split,'wording':wording,'template':template,
                               'budget_groups':budget,'budget_cases':3*budget,'draw':draw,'groups':n,
                               'strict_correct_groups':correct,'cases':3*n,'correct_cases':case_correct,
                               'strict_accuracy':correct/n,'case_accuracy':case_correct/(3*n)})
    finally:
        if writer is not None:
            writer.close()
    return totals


def aggregate_draws(rows,plan):
    totals=defaultdict(lambda:[0,0])
    for r in rows:
        key=tuple(r[k] for k in ('seed','method','split','wording','budget_groups','draw'))
        totals[key][0]+=r['groups']
        totals[key][1]+=r['strict_correct_groups']
    draws=defaultdict(list)
    for (*key,_),(n,success) in totals.items():
        if n!=plan['panels'][key[2]]['groups']:
            raise ValueError('An endpoint did not score every locked group')
        draws[tuple(key)].append(success/n)
    for key,results in draws.items():
        if len(results)!=(3 if key[-1] else 1):
            raise ValueError('Readout draw count changed')
    return {key:mean(values) for key,values in draws.items()}


def pilot(root,plan,points):
    seeds=plan['seeds']
    comparison={method:mean(points[s,method,'pilot','unfamiliar',32] for s in seeds) for method in INPUTS}
    selected=min(comparison,key=lambda method:(-comparison[method],method))
    delta=[points[s,'faded','pilot','unfamiliar',32]-points[s,selected,'pilot','unfamiliar',32] for s in seeds]
    oracle=min(points[s,'simulator','pilot',w,0] for w in ('familiar','unfamiliar') for s in seeds)
    shortcut=max(points[s,'candidate_only','pilot',w,32] for w in ('familiar','unfamiliar') for s in seeds)
    low,high=map(float,paired_interval(delta,.95))
    result={'selected_full_input':selected,'development_full_inputs':comparison,'paired_sd':stdev(delta),
            'development_difference_mean':mean(delta),'development_interval':[low,high],
            'nominal_halfwidth':(high-low)/2,'oracle_strict':oracle,'candidate_only_strict_max':shortcut,
            'development_gate_pass':oracle==1. and shortcut<=.05,
            'per_seed_difference':dict(zip(seeds,delta,strict=True))}
    write_json(root/'development-summary.json',result)
    (root/'run_summary.md').write_text(
        f'# Development diagnosis\n\nThe simulator scored {oracle:.1%} on strict groups. The largest '
        f'candidate-only strict score was {shortcut:.1%}. The development-selected full-input method was '
        f'`{selected}`. The faded-feature advantage under unfamiliar wording was {mean(delta):+.1%}, '
        f'with a 95% paired interval from {low:+.1%} to {high:+.1%}. This only informs the final lock.\n')
    print(json.dumps(result,indent=2))


def final(root,plan,points):
    primary=plan['primary']
    comparator=primary['comparison']
    seeds=plan['seeds']
    output=[]
    for split in ('test-unfamiliar','test-familiar'):
        for budget in plan['budgets']:
            for baseline in (comparator,'restated','untrained','candidate_only','wiring_hidden'):
                effects={wording:[points[s,'faded',split,wording,budget]-points[s,baseline,split,wording,budget]
                                  for s in seeds] for wording in ('familiar','unfamiliar')}
                effects['wording_interaction']=[u-f for u,f in zip(effects['unfamiliar'],effects['familiar'],strict=True)]
                for wording,values in effects.items():
                    low,high=map(float,paired_interval(values,.95))
                    chosen=(split,wording,budget,baseline)==('test-unfamiliar','unfamiliar',32,comparator)
                    output.append({'analysis':'primary' if chosen else 'secondary','endpoint':'strict group accuracy',
                                   'treatment':'faded','comparator':baseline,'split':split,'wording':wording,
                                   'fitting_groups':budget,'fitting_cases':3*budget,'training_seeds':len(seeds),
                                   'test_groups':plan['panels'][split]['groups'],
                                   'difference':mean(values),'low_95':low,'high_95':high,
                                   'training_seed_values':json.dumps(dict(zip(seeds,values,strict=True)))})
    csv_rows(root/'diagnosis_contrasts.csv',output)
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,wording in zip(axes,('familiar','unfamiliar'),strict=True):
        for method in ('faded','restated',comparator,'untrained','wiring_hidden','candidate_only'):
            x=plan['budgets']
            y=[mean(points[s,method,'test-unfamiliar',wording,b] for s in seeds) for b in x]
            ax.plot(x,y,marker='o',label=method.replace('_',' '))
        ax.set_xscale('log',base=2)
        ax.set_xticks(x,labels=x)
        ax.set_title(f'{wording.capitalize()} wording')
        ax.set_xlabel('Fitting groups')
        ax.grid(alpha=.3)
    axes[0].set_ylabel('Strict accuracy on unfamiliar wiring')
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(root/'diagnosis_label_budget_curve.pdf')
    plt.close(fig)
    result=next(row for row in output if row['analysis']=='primary')
    familiar=next(row for row in output if row['split']=='test-unfamiliar' and row['wording']=='familiar' and
                  row['fitting_groups']==32 and row['comparator']==comparator)
    interaction=next(row for row in output if row['split']=='test-unfamiliar' and row['wording']=='wording_interaction' and
                     row['fitting_groups']==32 and row['comparator']==comparator)
    oracle=min(points[s,'simulator',split,wording,0] for s in seeds for split in ('test-unfamiliar','test-familiar')
               for wording in ('familiar','unfamiliar'))
    if oracle!=1.:
        raise ValueError('A final panel failed the simulator')
    status=('The held-out wording comparison supports a positive learned-feature advantage.'
            if result['low_95']>0 else 'The held-out wording comparison leaves the learned-feature advantage unestablished.')
    which=lambda r:f"{100*r['difference']:+.2f} points [95% interval {100*r['low_95']:+.2f}, {100*r['high_95']:+.2f}]"
    (root/'run_summary.md').write_text(
        f'# Fresh crossed diagnosis\n\nThe locked primary result was **{which(result)}** for faded features versus '
        f'`{comparator}` on unfamiliar wiring and wording. The readout saw 32 groups, or 96 case labels. '
        f'The six paired backbone seeds each scored {result["test_groups"]} groups. {status}\n\n'
        f'On unfamiliar wiring with familiar wording the contrast was {which(familiar)}. The change under '
        f'unfamiliar wording was {which(interaction)}. The simulator solved every case in both final panels. '
        f'Intervals describe training-seed variation conditional on these cases and tested template families.\n')
    write_json(root/'manifest.json',{'experiment_id':'latent-diagnosis-v1','run_protocol_sha256':file_hash(root/'run_protocol.json'),
               'source_hashes':plan['sources'],'split_hashes':plan['panels'],'checkpoint_hashes':plan['checkpoints'],
               'seeds':seeds,'primary':result,'diagnosis_predictions_sha256':file_hash(root/'diagnosis_predictions.parquet')})
    print(json.dumps(result,indent=2))


def report(root):
    plan=json.loads((root/'run_protocol.json').read_text())
    if plan['sources'][Path(__file__).name]!=file_hash(Path(__file__)):
        raise ValueError('Registered diagnosis analysis source changed')
    observations=aggregate(root,plan)
    csv_rows(root/'diagnosis_by_seed_template.csv',observations)
    points=aggregate_draws(observations,plan)
    (pilot if plan['phase']=='pilot' else final)(root,plan,points)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    report(parser.parse_args().directory)
