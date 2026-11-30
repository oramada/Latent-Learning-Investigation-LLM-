"""Score independently adjudicated public responses with frozen evidence menus."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random
import sys

import modal

from .corpus import file_hash, write_json
from .latent_docket_menu import image, prepare, predictor, volume
from .latent_response_sources import ASSETS, OUT, PROGRAM, read
from .second_round_confirmation_submit import VOLUME, cli, stage_file

APP='rse-latent-response-forecast-v1'
REMOTE='/latent-learning-program-v1/response-forecast'
app=modal.App(APP)


def freeze_labels():
    sample=read(OUT/'sample_manifest.json')
    if sample['protocol_sha256']!=file_hash(OUT/'protocol.md'):
        raise ValueError('Annotation protocol changed')
    sources=read(OUT/'sources.json')
    from .latent_response_sources import RAW
    annotations=read(OUT/'adjudication.json')
    if set(annotations)!={r['audit_id'] for r in sample['rows']}:
        raise ValueError('All sampled claims must have a disposition or an explicit unknown')
    labels=[]
    for row in sample['rows']:
        record=annotations[row['audit_id']]
        dtype=record['label']
        origin=sources[row['docket_id']]
        xml=RAW/f"{origin['document_number']}.xml"
        preamble=RAW/f"{origin['document_number']}.preamble.json"
        if (file_hash(xml)!=origin['xml_sha256'] or file_hash(preamble)!=origin['preamble_sha256']):
            raise ValueError('Official source snapshot changed')
        references={p['paragraph'] for p in read(preamble)}
        if dtype not in (0,1,None) or not record.get('reason'):
            raise ValueError(f'Invalid disposition at {row["audit_id"]}')
        if dtype is not None and (not record.get('paragraphs') or
                not set(record['paragraphs'])<=references or (dtype==0 and not record.get('complete_preamble_review'))):
            raise ValueError(f'Insufficient provenance at {row["audit_id"]}')
        labels.append(row|record|{'federal_register_number':origin['document_number'],'fold':origin['fold']})
    write_json(OUT/'verified_labels.json',labels)
    files={'dockets.json':ASSETS/'official_docket_features.json','split.json':PROGRAM/'docket_splits.json',
           'menus.json':PROGRAM/'menu_selections.json','verified_labels.json':OUT/'verified_labels.json'}
    parent=read(PROGRAM/'run-ledger.json')
    if file_hash(files['menus.json'])!=parent['files']['menu_selections.json']['sha256']:
        raise ValueError('Earlier frozen menus changed')
    write_json(OUT/'run_protocol.json',{
        'prior_selector_protocol_sha256':file_hash(PROGRAM/'selector_protocol.json'),
        'audit_protocol_sha256':file_hash(OUT/'protocol.md'),
        'official_sources_sha256':file_hash(OUT/'sources.json'),
        'sources':{name:file_hash(Path('research')/name) for name in
                   ('latent_response_forecast.py','latent_docket_menu.py','lexicon.py')},
        'model':read(PROGRAM/'selector_protocol.json')['model'],
        'model_revision':read(PROGRAM/'selector_protocol.json')['model_revision'],
        'files':{name:{'local':str(path),'sha256':file_hash(path)} for name,path in files.items()}})


def score(corpus, menus, labels, plan, split):
    import numpy as np

    data,_=prepare(corpus,plan,split)
    by_docket={}
    indexed={d:{r['claim_id']:i for i,r in enumerate(value['claims'])} for d,value in data.items()}
    for item in menus:
        args=item['docket_id'],item['method']
        if item['method']=='goal_aware_change':
            continue
        if item['method']!='full_context' and item['selected_tokens']>256:
            raise ValueError('Frozen evidence exceeds fixed budget')
        by_docket[args]=[indexed[args[0]][r['claim_id']] for r in item['claims']]
    rows=[row for row in labels if row['label'] is not None]
    features=defaultdict(list)
    methods=sorted({method for _,method in by_docket})
    for item in rows:
        d=item['docket_id']
        i=indexed[d][item['claim_id']]
        value=data[d]
        query=value['c'][i]
        common=np.r_[query,value['features'][i]]
        for method in methods:
            ids=by_docket[d,method]
            sims=value['c'][ids]@query
            menu_repr=value['c'][ids].mean(0) if ids else np.zeros_like(query)
            features[method].append(np.r_[common,menu_repr,float(i in ids),sims.max() if ids else 0.,
                                           sims.mean() if ids else 0.,np.log1p(len(ids))])
    outcome=np.asarray([row['label'] for row in rows])
    fold_ids=np.asarray([row['fold'] for row in rows])
    results=[]
    status=[]
    for fold in range(4):
        validation=(fold+1)%4
        train=np.flatnonzero((fold_ids!=validation)&(fold_ids!=fold)).tolist()
        Random(f'response audit fit v1/{fold}').shuffle(train)
        train=train[:96]
        val=np.flatnonzero(fold_ids==validation)
        test=np.flatnonzero(fold_ids==fold)
        if len(set(outcome[train]))!=2 or len(set(outcome[val]))!=2 or len(test)==0:
            status.append({'fold':fold,'state':'ineligible','fitting':len(train),'calibration':len(val),
                           'test':len(test),'fit_positive':int(outcome[train].sum()),'calibration_positive':int(outcome[val].sum())})
            continue
        status.append({'fold':fold,'state':'scored','fitting':len(train),'calibration':len(val),
                       'test':len(test),'fit_positive':int(outcome[train].sum()),'calibration_positive':int(outcome[val].sum())})
        preds={'fitting_prevalence':np.full(len(test),(sum(outcome[train])+.5)/(len(train)+1))}
        def logodds(p):
            p=np.clip(p,1e-5,1-1e-5)
            return np.log(p/(1-p)).reshape(-1,1)
        for name, vectors in features.items():
            x=np.vstack(vectors)
            initial=predictor(x[train],outcome[train])
            calibration=predictor(logodds(initial(x[val])),outcome[val],c=1.)
            preds[name]=calibration(logodds(initial(x[test])))
        for method,p in preds.items():
            for i,prob in zip(test,p,strict=True):
                item=rows[i]
                results.append({k:item[k] for k in ('audit_id','claim_id','docket_id','fold','label')}
                               |{'method':method,'probability':float(prob)})
    return results,status


@app.function(image=image,cpu=8,memory=12288,timeout=900,volumes={'/rse':volume})
def run(digest):
    sys.path.insert(0,'/opt/second-round')
    volume.reload()
    root=Path('/rse')/REMOTE.lstrip('/')/digest[:16]
    path=root/'run_protocol.json'
    if file_hash(path)!=digest:
        raise ValueError('Unregistered response forecasting protocol')
    plan=read(path)
    for name,expected in plan['sources'].items():
        if file_hash(Path('/opt/second-round/research')/name)!=expected:
            raise ValueError(f'Forecast code changed: {name}')
    data={}
    for name,meta in plan['files'].items():
        path=root/name
        if file_hash(path)!=meta['sha256']:
            raise ValueError(f'Response forecasting input changed: {name}')
        data[name]=read(path)
    predictions,status=score(data['dockets.json'],data['menus.json'],data['verified_labels.json'],plan,data['split.json'])
    write_json(root/'forecast_predictions.json',predictions)
    write_json(root/'fold_status.json',status)
    volume.commit()
    return {'protocol_sha256':digest,'files':{name:file_hash(root/name) for name in
                    ('forecast_predictions.json','fold_status.json')}}


def submit():
    protocol=OUT/'run_protocol.json'
    plan=read(protocol)
    digest=file_hash(protocol)
    root=f'{REMOTE}/{digest[:16]}'
    log=OUT/'run-ledger.json'
    if log.exists():
        ledger=read(log)
    else:
        for name,meta in plan['files'].items():
            stage_file(Path(meta['local']),f'{root}/{name}',meta['sha256'])
        stage_file(protocol,f'{root}/run_protocol.json',digest)
        call=modal.Function.from_name(APP,'run').spawn(digest)
        ledger={'call_id':call.object_id,'phase':'submitted'}
        write_json(log,ledger)
        print(call.object_id,flush=True)
    receipt=modal.FunctionCall.from_id(ledger['call_id']).get()
    if receipt['protocol_sha256']!=digest:
        raise ValueError('Forecast receipt does not match protocol')
    for name,expected in receipt['files'].items():
        target=OUT/name
        cli('volume','get','--force',VOLUME,f'{root}/{name}',target)
        if file_hash(target)!=expected:
            raise ValueError('Downloaded response output hash disagrees with worker')
    write_json(log,ledger|receipt|{'phase':'scored'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('freeze','submit'))
    {'freeze':freeze_labels,'submit':submit}[parser.parse_args().phase]()
