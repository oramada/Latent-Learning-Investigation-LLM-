"""Train the locked coherent-exposure matrix on new paired initializations."""

import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from itertools import product
import json
from pathlib import Path

import modal

from .corpus import file_hash,write_json
from .latent_exposure_readout_submit import ASSETS,ROOT,SOURCES
from .latent_exposure_submit_v2 import ARMS,PARENT,SEEDS
from .latent_exposure_train_v2 import APP,REMOTE
from .second_round_confirmation_submit import retrieve,stage_file

OUT=ROOT/'confirmation-v2'
PILOT=ROOT/'calibration-v2'


def lock():
    from statistics import stdev

    pilot_readout=ROOT/'readout-pilot'
    pilot=json.loads((pilot_readout/'development_summary.json').read_text())
    forward=json.loads((PILOT/'pilot_forward_curves.json').read_text())
    if any(rows[-1]['training_world_forward_accuracy']<.95 for key,rows in forward.items()
           if not key.startswith('disrupted-')):
        raise ValueError('Development forward competence must pass')
    if min(pilot['coherent_minus_disrupted_familiar'])<.20 or not pilot['reference_exact']:
        raise ValueError('Development later-task assay did not separate competent model and controls')
    p=json.loads((PILOT/'pilot_protocol.json').read_text())
    previous=json.loads((PARENT/'protocol.json').read_text())
    ledger=json.loads((PARENT/'run-ledger.json').read_text())
    seeds=sorted(set(previous['seeds'])-set(SEEDS))
    if len(seeds)!=4:
        raise ValueError('Four unseen paired initializes are required')
    for name,digest in p['sources'].items():
        if file_hash(Path('research')/name)!=digest:
            raise ValueError('Confirmation did not use the calibrated implementation')
    OUT.mkdir(exist_ok=True)
    (ROOT/'readout-confirmation').mkdir(exist_ok=True)
    paired_sd=stdev(pilot['coherent_minus_disrupted_familiar'])
    panel=ASSETS/'exposure-panels-audited'/'split_manifest.json'
    p.update(phase='confirmation',locked_at=datetime.now(timezone.utc).isoformat(),
             jobs=list(product(ARMS,seeds)),seeds=seeds,
             warmups={str(s):ledger['warmup_cell'][f'25m/{s}']['files']['model.pt'] for s in seeds},
             pilot_sha256=file_hash(PILOT/'pilot_protocol.json'),
             development_readout_sha256=file_hash(pilot_readout/'development_summary.json'),
             development_paired_sd=paired_sd,nominal_four_seed_halfwidth=3.182*paired_sd/2,
             precision_note='Planning only. The two-seed pilot estimates variance imprecisely. Four independently initialized pairs remain available after excluding development runs.',
             panel_manifest_sha256=file_hash(panel),budget_groups=32,budget_cases=96,
             practical_margin=.05,primary={'objective':'diagnosis','panel':'primary','wording':'familiar',
                 'endpoint':'strict group accuracy','comparison':['coherent','disrupted'],
                 'uncertainty':'Paired Student t interval across independent training seeds, conditional on the fixed cases and template families.',
                 'decision':'Primary interval above zero and point estimate at least five percentage points. Independent device panel must agree in direction.'},
             secondary={'replication':'Distinct configurations from the same held-out motif family.',
                        'compound_intervention':'The task was absent from both training and selection; report separately with independently ordered wording.',
                        'wordings':['familiar','unfamiliar'],'label_budgets':[8,32,128,256]},
             control_scope='A coherent remapped arm changes the learned convention, so native-goal contrast is descriptive. Disrupted targets also alter optimization difficulty.')
    write_json(OUT/'training_protocol.json',p)


def train(directory=OUT, app_name=APP, function_name="train"):
    out=directory
    file=out/'training_protocol.json'
    digest=file_hash(file)
    p=json.loads(file.read_text())
    remote=f'{REMOTE}/{digest[:16]}'
    led=out/'run-ledger.json'
    ledger=json.loads(led.read_text()) if led.exists() else {}
    if not ledger:
        stage_file(file,f'{remote}/run_protocol.json',digest)
    worker=modal.Function.from_name(app_name,function_name)
    for arm,seed in p['jobs']:
        key=f'{arm}-{seed}'
        if key not in ledger or ledger[key]['state']=='failed':
            previous=ledger.get(key)
            call=worker.spawn(digest,arm,seed)
            ledger[key]={'call_id':call.object_id,'state':'dispatched'}
            if previous:
                ledger[key]['previous']=previous
            write_json(led,ledger)
            print(key,call.object_id,flush=True)
    def receive(key):
        receipt=modal.FunctionCall.from_id(ledger[key]['call_id']).get()
        if (receipt['key'],receipt['protocol_sha256'])!=(key,digest):
            raise ValueError('Unexpected confirmation training receipt')
        retrieve(receipt,out/'runs'/key,f'{remote}/runs/{key}')
        return receipt
    with ThreadPoolExecutor(max_workers=8) as pool:
        pending={pool.submit(receive,key):key for key,row in ledger.items() if row['state']=='dispatched'}
        for job in as_completed(pending):
            key=pending[job]
            try:
                ledger[key].update(job.result())
            except Exception as error:
                ledger[key].update(state='failed',error=repr(error))
            write_json(led,ledger)
            print(key,ledger[key]['state'],ledger[key].get('error',''),flush=True)
    for seed in p['seeds']:
        audits=[(out/'runs'/f'{arm}-{seed}'/'exposure_audit.json').read_bytes() for arm in ARMS]
        if len(set(audits))!=1:
            raise ValueError(f'Matched exposure failed for {seed}')


def prepare_readout():
    path=OUT/'training_protocol.json'
    digest=file_hash(path)
    p=json.loads(path.read_text())
    remote=f'{REMOTE.lstrip("/")}/{digest[:16]}'
    result=ROOT/'readout-confirmation'/'run_protocol.json'
    checkpoints={}
    ledger=json.loads((OUT/'run-ledger.json').read_text())
    for key,receipt in ledger.items():
        if receipt['state']!='trained':
            raise ValueError('Training incomplete')
        spec=json.loads((OUT/'runs'/key/'run.json').read_text())
        checkpoints[key]={k:spec[k] for k in ('arm','seed','model')}|{
            'path':f'{remote}/runs/{key}/model.pt','sha256':receipt['files']['model.pt']}
        if spec['arm']=='coherent':
            checkpoints[f'untrained-{spec["seed"]}']=checkpoints[key]|{'arm':'untrained','untrained':True}
    file=ASSETS/'exposure-panels-audited'/'split_manifest.json'
    if file_hash(file)!=p['panel_manifest_sha256']:
        raise ValueError('Final panels changed since the training lock')
    panels=json.loads(file.read_text())['records']
    write_json(result,{'training_protocol_sha256':digest,'phase':'confirmation','locked_at':p['locked_at'],
        'checkpoints':checkpoints,'panels':panels,'budgets':p['secondary']['label_budgets'],'primary':p['primary'],
        'tasks':{'diagnosis':{'fit':'diagnosis-fit','validation':'diagnosis-validation','primary':'diagnosis-primary',
                              'replication':'diagnosis-replication'},
                 'intervention':{'fit':'intervention-fit','validation':'intervention-validation','new_task':'intervention-test'}},
        'sources':{name:file_hash(Path('research')/name) for name in SOURCES}})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('lock','train','prepare-readout'))
    {'lock':lock,'train':train,'prepare-readout':prepare_readout}[parser.parse_args().mode]()
