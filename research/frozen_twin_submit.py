"""Lock and collect frozen-state learner training jobs."""

import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path

import modal

from .corpus import file_hash,write_json
from .frozen_prior_ordered import ROOT
from .frozen_twin_data import OUT
from .frozen_twin_modal import APP,REMOTE
from .second_round_confirmation_submit import VOLUME,cli,stage_file

STRUCTURED='rse-frozen-twin-structured-v1'
PILOT_SEEDS=(17017,22621)
SEEDS=(24697,31033,37307,42463,55733,65071)


def lock(phase,domains):
    directory=ROOT/phase
    directory.mkdir(exist_ok=True)
    path=directory/'run_protocol.json'
    if path.exists():
        raise ValueError('Run is already locked')
    panel=OUT/'manifest.json'
    specs=json.loads(panel.read_text())
    dataset={name:entry for name,entry in specs['data'].items() if name.split('-')[0] in domains and
             name.split('-')[-1] in ('train','dev')}
    write_json(path,{'phase':phase,'sealed_at':datetime.now(timezone.utc).isoformat(),
        'data':dataset,'panel_manifest_sha256':file_hash(panel),
        'protocol_md_sha256':file_hash(ROOT/'protocol.md'),
        'jobs':list(product(domains,PILOT_SEEDS if phase.startswith('pilot') else SEEDS)),
        'source_hashes':{name:file_hash(Path('research')/name) for name in
                         ('frozen_twins.py','frozen_renderer.py','frozen_learner.py','frozen_twin_modal.py')},
        'learner':{d:{'steps':2200 if d=='device' else 1800,'layers':2,'width':96,'batch':72,
                         'rule_conditioned':d=='device' and phase!='pilot'}
                   for d in domains}})


def submit(phase):
    directory=ROOT/phase
    protocol=directory/'run_protocol.json'
    plan=json.loads(protocol.read_text())
    ident=file_hash(protocol)
    remote=f'{REMOTE}/{ident[:16]}'
    ledger_file=directory/'run-ledger.json'
    ledger=json.loads(ledger_file.read_text()) if ledger_file.exists() else {}
    if not ledger:
        for name,row in plan['data'].items():
            file=OUT/f'{name}.jsonl'
            stage_file(file,f'{remote}/{file.name}',row['sha256'])
        stage_file(protocol,f'{remote}/run_protocol.json',ident)
    handle=modal.Function.from_name(APP if phase=='pilot' else STRUCTURED,'train' if phase=='pilot' else 'train_selected')
    for domain,seed in plan['jobs']:
        key=f'{domain}-{seed}'
        if key not in ledger or ledger[key]['state']=='failed':
            call=handle.spawn(ident,domain,seed)
            old=ledger.get(key)
            ledger[key]={'call_id':call.object_id,'state':'dispatched'}
            if old:
                ledger[key]['last_attempt']=old
            write_json(ledger_file,ledger)
            print(key,call.object_id,flush=True)
    def collect(key,record):
        call=modal.FunctionCall.from_id(record['call_id'])
        result=call.get()
        if result['protocol_sha256']!=ident or f"{result['domain']}-{result['seed']}"!=key:
            raise ValueError('Wrong training receipt')
        path=directory/key/'training.json'
        path.parent.mkdir(exist_ok=True)
        cli('volume','get','--force',VOLUME,f'{remote}/{key}/training.json',path)
        if file_hash(path)!=result['training_sha256']:
            raise ValueError('Corrupt training JSON download')
        return result
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures={pool.submit(collect,key,row):key for key,row in ledger.items() if row['state']=='dispatched'}
        for future in as_completed(futures):
            key=futures[future]
            try:
                ledger[key].update(future.result())
            except Exception as error:
                ledger[key].update(state='failed',error=repr(error))
            write_json(ledger_file,ledger)
            print(key,ledger[key]['state'],ledger[key].get('error',''),flush=True)
    if any(r['state']!='trained' for r in ledger.values()):
        raise RuntimeError('Training batch incomplete')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('lock','submit'))
    p.add_argument('phase',choices=('pilot','pilot-structured','confirmation'))
    p.add_argument('--domains',choices=('device','maze'),nargs='+',default=('device','maze'))
    args=p.parse_args()
    if args.action=='lock':
        lock(args.phase,args.domains)
    else:
        submit(args.phase)
