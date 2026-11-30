"""Lock pilot and confirmation assays and receive independently hashed predictions."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime,timezone
import json
from pathlib import Path

import modal

from .corpus import file_hash,write_json
from .frozen_prior_ordered import ROOT
from .frozen_renderer import FAMILIES
from .frozen_twin_assay_modal import APP,REMOTE
from .frozen_twin_data import OUT
from .frozen_twin_modal import REMOTE as TRAIN_REMOTE
from .second_round_confirmation_submit import VOLUME,cli,stage_file


def read(p):
    return json.loads(p.read_text())


def lock(name):
    pilot=name=='pilot-assay'
    selected={'device':'pilot-structured','maze':'pilot'} if pilot else {'device':'confirmation','maze':'confirmation'}
    keys={}
    files=read(OUT/'manifest.json')
    domains=tuple(selected)
    panel_roles=['fit','dev'] if pilot else ['fit','test','repair-test']
    directory=ROOT/name
    directory.mkdir(exist_ok=True)
    path=directory/'run_protocol.json'
    if path.exists():
        raise ValueError('Assay lock already exists')
    for domain,phase in selected.items():
        model_root=ROOT/phase
        origin=model_root/'run_protocol.json'
        plan=read(origin)
        ledger=read(model_root/'run-ledger.json')
        for env,seed in plan['jobs']:
            if env!=domain:
                continue
            key=f'{domain}-{seed}'
            result=ledger[key]
            if result['state']!='trained':
                raise ValueError(f'Missing training checkpoint: {key}')
            keys[key]={'domain':domain,'seed':seed,'checkpoint_sha256':result['checkpoint_sha256'],
                       'training_protocol_sha256':file_hash(origin),
                       'settings':{field:plan['learner'][domain][field] for field in
                                   ('layers','width','rule_conditioned') if field in plan['learner'][domain]},
                       'path':f'{TRAIN_REMOTE}/{file_hash(origin)[:16]}/{key}/model.pt'}
    source_names=('frozen_twins.py','frozen_renderer.py','frozen_interface.py','frozen_learner.py',
                  'frozen_twin_eval.py','frozen_twin_assay_modal.py')
    write_json(path,{'phase':name,'sealed_at':datetime.now(timezone.utc).isoformat(),'checkpoints':keys,
       'panel_roles':panel_roles,'budgets':[8,32],
       'data':{key:files['data'][key] for key in (f'{d}-{p}' for d in domains for p in panel_roles)},
       'source_hashes':{n:file_hash(Path('research')/n) for n in source_names},
       'wordings':{'dev':['familiar','dev','canonical']} if pilot else
                   {'test':['familiar',*FAMILIES[2:8],'canonical'],
                    'repair-test':['familiar',*FAMILIES[-2:],'canonical']},
       'final_analysis_sha256':file_hash(ROOT/'confirmation_protocol.md') if not pilot else None})


def submit(name):
    out=ROOT/name
    protocol=out/'run_protocol.json'
    digest=file_hash(protocol)
    plan=read(protocol)
    remote=f'{REMOTE}/{digest[:16]}'
    path=out/'run-ledger.json'
    receipt=read(path) if path.exists() else {}
    if not receipt:
        for name,entry in plan['data'].items():
            source=OUT/f'{name}.jsonl'
            stage_file(source,f'{remote}/{source.name}',entry['sha256'])
        stage_file(protocol,f'{remote}/run_protocol.json',digest)
    handle=modal.Function.from_name(APP,'score')
    for key in plan['checkpoints']:
        if key not in receipt or receipt[key]['state']=='failed':
            call=handle.spawn(digest,key)
            past=receipt.get(key)
            receipt[key]={'state':'dispatched','call_id':call.object_id}
            if past:
                receipt[key]['previous_attempt']=past
            write_json(path,receipt)
            print(key,call.object_id,flush=True)
    def get(key):
        row=modal.FunctionCall.from_id(receipt[key]['call_id']).get()
        if row['protocol_sha256']!=digest or row['checkpoint_sha256']!=plan['checkpoints'][key]['checkpoint_sha256']:
            raise ValueError('Remote assay receipt differs')
        target=out/'predictions'/f'{key}.parquet'
        target.parent.mkdir(exist_ok=True)
        cli('volume','get','--force',VOLUME,f'{remote}/{key}/predictions.parquet',target)
        if file_hash(target)!=row['predictions_sha256']:
            raise ValueError('Assay download SHA-256 mismatch')
        return row
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures={pool.submit(get,key):key for key,row in receipt.items() if row['state']!='scored'}
        for job in as_completed(futures):
            key=futures[job]
            try:
                receipt[key].update(job.result())
            except Exception as error:
                receipt[key].update(state='failed',error=repr(error))
            write_json(path,receipt)
            print(key,receipt[key]['state'],receipt[key].get('error',''),flush=True)
    if any(row['state']!='scored' for row in receipt.values()):
        raise RuntimeError('Assay incomplete')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('lock','submit'))
    p.add_argument('phase',choices=('pilot-assay','confirmation-assay'))
    args=p.parse_args()
    {'lock':lock,'submit':submit}[args.action](args.phase)
