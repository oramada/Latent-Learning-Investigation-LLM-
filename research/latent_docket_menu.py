"""Freeze budgeted evidence menus before scoring later docket outcomes."""

import argparse
from collections import defaultdict
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
import sys

import modal

from .corpus import file_hash,write_json
from .lexicon import lexemes
from .second_round_wiring_modal import immutable_image,volume

APP='rse-latent-docket-menu-cutoff-v2'
MODEL='sentence-transformers/all-MiniLM-L6-v2'
MODEL_REVISION='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
OUT=Path('results/latent-learning-program-v1/stage-6')
INPUT=Path('artifacts/latent-learning-program-v1/dockets/official_docket_features.json')
REMOTE='/latent-learning-program-v1/dockets'
BUDGET=256
LABEL_BUDGET=96
app=modal.App(APP)
image=immutable_image().pip_install('numpy==2.2.5','scikit-learn==1.6.1').env({'HF_HUB_DISABLE_XET':'1','TOKENIZERS_PARALLELISM':'false'})


def component_map(rows):
    names={d['docket_id']:d['docket_id'] for d in rows}
    def root(name):
        while names[name]!=name:
            name=names[name]
        return name
    tags={}
    for docket in rows:
        name=docket['docket_id']
        proposal=docket['proposal']
        rin=re.findall(r'[0-9]{4}-[A-Z0-9]{4}',str(proposal['related_rins']).upper())
        title=' '.join(lexemes(proposal['title'] or ''))
        claims=[' '.join(lexemes(r['text'])) for r in docket['claims']]
        keys=[f'rin/{v}' for v in rin]+[f'title/{title}']*(bool(title))
        keys.extend('campaign/'+sha256(c.encode()).hexdigest() for c in claims if len(c.split())>=40)
        for key in keys:
            other=tags.setdefault(key,name)
            first,second=sorted((root(name),root(other)))
            names[second]=first
    return {name:root(name) for name in names}


def lock():
    deadlines=json.loads((OUT/'official_cutoff_audit.json').read_text())
    rows=json.loads(INPUT.read_text())
    components=component_map(rows)
    grouped=defaultdict(list)
    for row in rows:
        grouped[components[row['docket_id']]].append(row)
    if len(grouped)<12:
        raise ValueError('Insufficient independent docket groups for the feasibility split')
    # Balance split sizes using docket counts only, before viewing selector scores.
    shuffled=sorted(grouped,key=lambda k:(-len(grouped[k]),sha256(f'fixed docket split v1/{k}'.encode()).hexdigest()))
    folds=[[] for _ in range(4)]
    for key in shuffled:
        smallest=min(range(4),key=lambda i:(len(folds[i]),i))
        folds[smallest].extend(d['docket_id'] for d in grouped[key])
    split={'folds':folds,'components':components,'cutoffs':{r['docket_id']:r['official_close'] for r in deadlines['rows']
                                          if r['status']=='verified' and r['docket_id'] in components}}
    write_json(OUT/'docket_splits.json',split)
    write_json(OUT/'selector_protocol.json',{
        'locked_at':datetime.now(timezone.utc).isoformat(),'phase':'single-agency feasibility',
        'device':'Modal CPU, equivalent scoring after L4 capacity wait',
        'original_l4_lock_sha256':file_hash(OUT/'selector_protocol_l4.json'),
        'superseded_cpu_lock_sha256':file_hash(OUT/'selector_protocol_before_campaign_cutoff_audit.json'),
        'campaign_cutoff':'Retain only observed clusters with every member cutoff-valid. Recompute frequency from those member IDs and exclude unknown member dates.',
        'budget_tokens':BUDGET,'tokenizer':'research.lexicon.lexemes, whole claim records, ceiling applies to text only',
        'label_budget_provisions':LABEL_BUDGET,
        'primary':'Docket-macro Brier difference for coverage versus frequency on modified versus survived aligned provisions.',
        'secondary':'Observed linked response claim retrieval. Only documented positive link candidates enter the denominator. Unmatched claims remain unknown.',
        'fold_roles':'Test i, validation (i+1)%4, and train the remaining two folds. Specific training labels shared across readouts. Report cross-validated estimates as feasibility.',
        'unit_grouping':'Whole dockets, grouped by shared RIN, normalized proposal title, and identical normalized campaign claim strings of at least 40 lexical tokens.',
        'comparison':'Random, frequency, semantic, diversity/coverage, fitted goal-agnostic link coverage. Full context and proposal-only references. Goal-aware selector trained for final-provision change only and reported separately.',
        'source_provenance':'Pinned DOCKET machine-extracted claims, matching, and alignments. Official Federal Register dates, cutoff-valid posted and received comments. Link accuracy is audited separately.',
        'outcomes':'Modified and survived aligned final provisions. Removed, missing, ambiguous and unaligned units do not enter binary scoring.',
        'readout':'L2 logistic, C=.2, same 96 fitting labels where available. Platt scaling from disjoint validation dockets when both labels are available.',
        'minimum_interpretation':'Provision forecasts and observed positive link retrieval in this scoped cohort. Response labels lack verified negatives. Agency-held-out and prospective inference require another scoped dataset.',
        'model':MODEL,'model_revision':MODEL_REVISION,'input_sha256':file_hash(INPUT),'splits_sha256':file_hash(OUT/'docket_splits.json'),
        'sources':{name:file_hash(Path('research')/name) for name in ('latent_docket_menu.py','lexicon.py','latent_docket_inventory.py')}})


def encode(model,tokenizer,texts):
    import torch
    from torch.nn import functional as F
    out=[]
    with torch.inference_mode():
        for start in range(0,len(texts),96):
            batch=tokenizer(texts[start:start+96],padding=True,truncation=True,max_length=256,return_tensors='pt').to(model.device)
            matrix=model(**batch).last_hidden_state
            mask=batch.attention_mask.unsqueeze(-1)
            out.append(F.normalize((matrix*mask).sum(1)/mask.sum(1).clamp_min(1)).cpu().numpy())
    import numpy as np
    return np.concatenate(out)


def ordered_menu(scores,costs,budget,*,provision_sim=None):
    import numpy as np

    mask=costs<=budget
    chosen=[]
    used=0
    max_cover=np.zeros(provision_sim.shape[1]) if provision_sim is not None else None
    while mask.any():
        ranking=scores
        if provision_sim is not None:
            gains=np.maximum(provision_sim-max_cover,0).sum(axis=1)
            ranking=gains/np.sqrt(costs)+.0001*scores
        best=int(np.argmax(np.where(mask,ranking,-np.inf)))
        chosen.append(best)
        used+=int(costs[best])
        mask[best]=False
        mask &= costs<=budget-used
        if provision_sim is not None:
            max_cover=np.maximum(max_cover,provision_sim[best])
    return chosen,used


def prepare(rows,plan,split):
    import numpy as np
    import torch
    from transformers import AutoModel,AutoTokenizer

    torch.set_num_threads(6)
    torch.set_float32_matmul_precision('highest')
    tokenizer=AutoTokenizer.from_pretrained(plan['model'],revision=plan['model_revision'])
    model=AutoModel.from_pretrained(plan['model'],revision=plan['model_revision'],use_safetensors=True).eval()
    output={}
    outcomes={}
    for docket in rows:
        ident=docket['docket_id']
        assert docket['cutoff']==split['cutoffs'][ident]
        claims=docket['claims']
        units=docket['provisions']
        selected=[d['text'] for d in claims]+[u['text'] for u in units]
        proposal=docket['proposal']
        embeddings=encode(model,tokenizer,selected+[f'{proposal["title"] or ""}. {proposal["abstract"] or ""}'])
        p=embeddings[len(claims):-1]
        c=embeddings[:len(claims)]
        sim=c@p.T
        view=embeddings[-1]
        costs=np.array([len(lexemes(r['text'])) for r in claims]).clip(1)
        coverage=np.zeros(sim.shape,dtype=bool)
        idx={r['claim_id']:i for i,r in enumerate(claims)}
        for j,unit in enumerate(units):
            for claim in unit['claim_keys']:
                coverage[idx[claim],j]=True
        v=np.maximum(sim,0)
        freq=np.array([r['cluster_size'] for r in claims])
        features=np.column_stack([c@view,v.max(1),v.mean(1),np.log1p(freq),np.log1p(costs)])
        output[ident]={'claims':[{k:v for k,v in r.items() if k!='text'} for r in claims],
            'units':[u['unit_id'] for u in units],'p':p,'c':c,'sim':sim,'view':view,'features':features,
            'costs':costs,'counts':freq,'provision_links':coverage}
        outcomes[ident]={'change':{j:int(u['outcome'][0]=='modified') for j,u in enumerate(units) if u['outcome']},
            'final_unit':{j:u['outcome'][1] for j,u in enumerate(units) if u['outcome']},
            'responses':{idx[claim]:values for claim,values in docket['response_links'].items()}}
    return output,outcomes


def predictor(x,y,c=.2):
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    if len(set(y))<2:
        prior=(sum(y)+.5)/(len(y)+1)
        return lambda test:np.full(len(test),prior)
    model=LogisticRegression(C=c,max_iter=1500).fit(x,y)
    return lambda test:model.predict_proba(test)[:,1]


def menus(data,outcomes,splits,budget):
    import numpy as np

    for i,test in enumerate(splits):
        val=splits[(i+1)%len(splits)]
        train=sorted(set(data)-set(test)-set(val))
        x=np.vstack([data[k]['features'] for k in train])
        relevant=np.concatenate([data[k]['provision_links'].any(1) for k in train])
        selector=predictor(x,relevant)
        modified={k:[j for j,y in outcomes[k]['change'].items() if y] for k in train}
        change=predictor(x,np.concatenate([data[k]['provision_links'][:,modified[k]].any(1) for k in train]))
        menu={}
        for k in data:
            d=data[k]
            random=Random(f'docket random menu v1/{k}')
            uniform=np.asarray([random.random() for _ in d['claims']])
            relevance=d['features'][:,0]
            menu[k]={
                'random':ordered_menu(uniform,d['costs'],budget),
                'frequency':ordered_menu(d['counts'],d['costs'],budget),
                'semantic':ordered_menu(relevance,d['costs'],budget),
                'coverage':ordered_menu(relevance,d['costs'],budget,provision_sim=np.maximum(d['sim'],0)),
                'learned_goal_agnostic':ordered_menu(selector(d['features']),d['costs'],budget),
                'goal_aware_change':ordered_menu(change(d['features']),d['costs'],budget),
                'proposal_only':([],0),'full_context':(list(range(len(d['claims']))),int(d['costs'].sum()))}
        yield i,train,val,test,menu


def provision_features(d,positions):
    import numpy as np

    if not positions:
        summary=np.zeros(d['c'].shape[1],dtype=np.float32)
        sim=np.zeros(len(d['units']))
        avg=sim
    else:
        summary=d['c'][positions].mean(0)
        sim=d['sim'][positions].max(0)
        avg=d['sim'][positions].mean(0)
    cosine=d['p']@d['view']
    return np.column_stack((d['p'],np.tile(summary,(len(sim),1)),sim,avg,cosine))


def evaluate(data,outcomes,plan,split):
    import numpy as np

    logs=[]
    rows=[]
    audits=[]
    for fold,train,val,test,frozen in menus(data,outcomes,split['folds'],plan['budget_tokens']):
        fitting=[(d,j,y) for d in train for j,y in outcomes[d]['change'].items()]
        rng=Random(f'shared provision label draw v1/{fold}')
        rng.shuffle(fitting)
        fitting=fitting[:plan['label_budget_provisions']]
        validation=[(d,j,y) for d in val for j,y in outcomes[d]['change'].items()]
        methods=frozen[test[0]]
        zeros={d:tuple(outcomes[d]['change']) for d in data}
        for method in methods:
            x={d:provision_features(data[d],frozen[d][method][0]) for d in data}
            fit=predictor(np.vstack([x[d][j] for d,j,_ in fitting]),[y for *_,y in fitting])
            p=np.clip(fit(np.vstack([x[d][j] for d,j,_ in validation])),1e-5,1-1e-5)
            def log_odds(v):
                v=np.clip(v,1e-5,1-1e-5)
                return np.log(v/(1-v)).reshape(-1,1)
            calibrate=(predictor(log_odds(p),[y for *_,y in validation],c=1.)
                       if len({y for *_,y in validation})>1 else lambda v:1/(1+np.exp(-v.ravel())))
            for d in test:
                ordered,used=frozen[d][method]
                manifest=[data[d]['claims'][i] for i in ordered]
                if method!='full_context' and used>plan['budget_tokens']:
                    raise ValueError('Evidence menu exceeds locked budget')
                # Export menu and source provenance without the agency outcome in the menu record.
                logs.append({'fold':fold,'docket_id':d,'method':method,'selected_tokens':used,'claims':manifest,
                             'candidate_count':len(data[d]['claims'])})
                indices=list(zeros[d])
                probabilities=calibrate(log_odds(fit(x[d][indices]))) if indices else []
                for j,probability in zip(indices,probabilities,strict=True):
                    rows.append({'objective':'provision_change','docket_id':d,'fold':fold,'method':method,
                        'unit_id':data[d]['units'][j],'label':outcomes[d]['change'][j],'prediction':float(probability),
                        'fitting_labels':len(fitting),'validation_labels':len(validation),
                        'final_unit_id':outcomes[d]['final_unit'][j]})
                if method=='goal_aware_change':
                    continue
                ranks={i:rank for rank,i in enumerate(ordered,1)}
                for i,links in outcomes[d]['responses'].items():
                    rows.append({'objective':'response_positive_retrieval','docket_id':d,'fold':fold,'method':method,
                        'claim_id':data[d]['claims'][i]['claim_id'],'response_keys':links,
                        'rank':ranks.get(i),'prediction':float(i in ranks)})
                covered=data[d]['provision_links'][ordered].any(0) if ordered else np.zeros(len(data[d]['units']),dtype=bool)
                covered_units=data[d]['provision_links'].any(0)
                audits.append({'docket_id':d,'fold':fold,'method':method,'available_claims':len(data[d]['claims']),
                    'selected_claims':len(ordered),'selected_tokens':used,'linked_provisions':int(covered_units.sum()),
                    'linked_provisions_covered':int(covered.sum())})
    return {'menu_selections':logs,'predictions':rows,'coverage':audits}


@app.function(image=image,cpu=8,memory=12288,timeout=900,volumes={'/rse':volume})
def run(protocol_sha):
    sys.path.insert(0,'/opt/second-round')
    from research.corpus import file_hash,write_json
    from research.latent_docket_menu import prepare,evaluate

    volume.reload()
    root=Path('/rse')/REMOTE.lstrip('/')/protocol_sha[:16]
    paths={'input_sha256':root/'dockets.json','splits_sha256':root/'docket_splits.json'}
    file=root/'selector_protocol.json'
    if file_hash(file)!=protocol_sha:
        raise ValueError('Docket protocol changed')
    plan=json.loads(file.read_text())
    for key,path in paths.items():
        if file_hash(path)!=plan[key]:
            raise ValueError('Docket inputs changed')
    for name,digest in plan['sources'].items():
        if file_hash(Path('/opt/second-round/research')/name)!=digest:
            raise ValueError(f'Docket source changed: {name}')
    data=json.loads(paths['input_sha256'].read_text())
    split=json.loads(paths['splits_sha256'].read_text())
    report=evaluate(*prepare(data,plan,split),plan,split)
    files={}
    for name,records in report.items():
        path=root/f'{name}.json'
        write_json(path,records)
        files[path.name]={'sha256':file_hash(path),'rows':len(records)}
    volume.commit()
    return {'state':'scored','protocol_sha256':protocol_sha,'files':files}


def submit():
    from .second_round_confirmation_submit import VOLUME,cli,stage_file

    protocol=OUT/'selector_protocol.json'
    digest=file_hash(protocol)
    plan=json.loads(protocol.read_text())
    root=f'{REMOTE}/{digest[:16]}'
    ledger=OUT/'run-ledger.json'
    if ledger.exists():
        row=json.loads(ledger.read_text())
    else:
        for source,name,checksum in ((protocol,'selector_protocol.json',digest),(INPUT,'dockets.json',plan['input_sha256']),
                                     (OUT/'docket_splits.json','docket_splits.json',plan['splits_sha256'])):
            stage_file(source,f'{root}/{name}',checksum)
        call=modal.Function.from_name(APP,'run').spawn(digest)
        row={'call_id':call.object_id,'state':'dispatched'}
        write_json(ledger,row)
    record=modal.FunctionCall.from_id(row['call_id']).get()
    if record['state']!='scored' or record['protocol_sha256']!=digest:
        raise ValueError('Docket run does not match its lock')
    for name,entry in record['files'].items():
        file=OUT/name
        cli('volume','get','--force',VOLUME,f'{root}/{name}',file)
        if file_hash(file)!=entry['sha256']:
            raise ValueError('Docket output changed during download')
    write_json(ledger,row|record)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=('lock','submit'))
    {'lock':lock,'submit':submit}[p.parse_args().operation]()
