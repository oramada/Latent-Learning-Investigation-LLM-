"""Replay docket-macro outcome and coverage estimates from provenance-only exports."""

import csv
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .corpus import file_hash,write_json

ROOT=Path('results/latent-learning-program-v1/stage-6')


def write_csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap(differences,components,seed=13981):
    clusters=defaultdict(list)
    for docket,value in differences.items():
        clusters[components[docket]].append(value)
    rng=np.random.default_rng(seed)
    values=list(clusters.values())
    idx=rng.integers(0,len(values),size=(4000,len(values)))
    sums=np.asarray([sum(v) for v in values])
    counts=np.asarray([len(v) for v in values])
    lower,upper=np.quantile(sums[idx].sum(1)/counts[idx].sum(1),[.025,.975])
    return {'estimate':mean(differences.values()),'low_95':float(lower),'high_95':float(upper),
            'dockets':len(differences),'docket_components':len(values)}


def report():
    plan=json.loads((ROOT/'selector_protocol.json').read_text())
    split=json.loads((ROOT/'docket_splits.json').read_text())
    ledger=json.loads((ROOT/'run-ledger.json').read_text())
    data={}
    if ledger['state']!='scored' or ledger['protocol_sha256']!=file_hash(ROOT/'selector_protocol.json'):
        raise ValueError('Docket jobs incomplete or unverified')
    for key in ('menu_selections','predictions','coverage'):
        path=ROOT/f'{key}.json'
        if file_hash(path)!=ledger['files'][path.name]['sha256']:
            raise ValueError('Raw docket receipt mismatch')
        data[key]=json.loads(path.read_text())
    catalog={(d['docket_id'],d['method']):d for d in data['menu_selections']}
    for (docket,method),row in catalog.items():
        ids=[r['claim_id'] for r in row['claims']]
        if len(ids)!=len(set(ids)) or (method!='full_context' and row['selected_tokens']>plan['budget_tokens']):
            raise ValueError('Repeat evidence or budget violation')
        for source in row['claims']:
            posted,received=source['posted'][:10],source['received'][:10]
            if max(posted,received)>split['cutoffs'][docket]:
                raise ValueError('Outcome chronology leaked into evidence')
    metrics=defaultdict(list)
    predictions=defaultdict(list)
    for row in data['predictions']:
        name,method,docket=row['objective'],row['method'],row['docket_id']
        if name=='provision_change':
            if row['fitting_labels']>plan['label_budget_provisions']:
                raise ValueError('Provision fitting label budget was exceeded')
            loss=(row['label']-row['prediction'])**2
            predictions[method].append(row)
            metrics['provision_brier',method,docket].append(loss)
        else:
            rank=row['rank']
            menu=catalog[docket,method]['claims']
            if rank:
                if row['claim_id']!=menu[rank-1]['claim_id']:
                    raise ValueError('Disposition did not reproduce response retrieval rank')
            elif row['claim_id'] in {e['claim_id'] for e in menu}:
                raise ValueError('Missing rank for a selected linked claim')
            metrics['response_positive_recall',method,docket].append(float(rank is not None))
            metrics['response_reciprocal_rank',method,docket].append(0 if not rank else 1/rank)
    by_docket=[{'endpoint':endpoint,'method':method,'docket_id':docket,'items':len(values),'mean':mean(values)}
              for (endpoint,method,docket),values in sorted(metrics.items())]
    write_csv(ROOT/'metrics_by_docket.csv',by_docket)
    write_csv(ROOT/'coverage_by_docket.csv',data['coverage'])
    points=defaultdict(dict)
    for row in by_docket:
        points[row['endpoint'],row['method']][row['docket_id']]=row['mean']
    contrasts=[]
    for (endpoint,method),dockets in sorted(points.items()):
        for comparator in ('frequency','full_context'):
            if method==comparator:
                continue
            control=points[endpoint,comparator]
            paired={d:score-control[d] for d,score in dockets.items()}
            contrasts.append({'analysis':'feasibility_primary' if (endpoint,method,comparator)==
                              ('provision_brier','coverage','frequency') else 'feasibility_secondary',
                              'endpoint':endpoint,'method':method,'comparator':comparator,'method_macro':mean(dockets.values()),
                              'comparator_macro':mean(control[d] for d in dockets),
                              **bootstrap(paired,split['components'])})
    write_csv(ROOT/'docket_contrasts.csv',contrasts)
    summary={f'{e}/{m}':{'macro':mean(values.values()),'dockets':len(values)}
             for (e,m),values in points.items()}
    counts={'dockets':len(split['components']),'provisions':len(predictions['frequency']),
            'modified_provisions':sum(r['label'] for r in predictions['frequency']),
            'response_linked_claims':sum(1 for r in data['predictions'] if r['method']=='frequency'
                                         and r['objective']=='response_positive_retrieval')}
    write_json(ROOT/'selector_summary.json',{'counts':counts,'docket_macros':summary,
        'primary':next(r for r in contrasts if r['analysis']=='feasibility_primary'),
        'scope':'Conditional on these docket splits and pipeline outcome links. Unmatched response claims are unknown.'})
    fig,(ax,coverage_ax)=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for name in ('frequency','coverage','learned_goal_agnostic','full_context'):
        rows=predictions[name]
        groups=defaultdict(list)
        for row in rows:
            groups[min(6,int(row['prediction']/.05))].append(row)
        anchors=[(mean(r['prediction'] for r in group),mean(r['label'] for r in group),len(group))
                 for _,group in sorted(groups.items())]
        ax.plot([a[0] for a in anchors],[a[1] for a in anchors],marker='o',label=name.replace('_',' '))
    ax.plot([0,.36],[0,.36],color='#aaa',linestyle='--',label='ideal')
    ax.set(xlabel='Mean predicted probability in bin',ylabel='Observed fraction modified',title='Final-provision calibration')
    ax.legend(fontsize=8)
    methods=['random','frequency','semantic','coverage','learned_goal_agnostic','full_context']
    claims=[summary[f'response_positive_recall/{name}']['macro'] for name in methods]
    provisions=[mean(r['linked_provisions_covered']/r['linked_provisions'] for r in data['coverage']
                     if r['method']==name and r['linked_provisions']) for name in methods]
    index=np.arange(len(methods))
    coverage_ax.barh(index-.15,claims,height=.29,label='Observed linked response claims',color='#265e88')
    coverage_ax.barh(index+.15,provisions,height=.29,label='Linked proposed provisions',color='#c88444')
    coverage_ax.set(yticks=index,yticklabels=[s.replace('_',' ') for s in methods],xlim=(0,1.02),xlabel='Docket-macro coverage',
                    title='Frozen menu coverage')
    coverage_ax.legend(fontsize=8,loc='lower right')
    fig.savefig(ROOT/'calibration_and_coverage.pdf')
    plt.close(fig)


if __name__=='__main__':
    report()
