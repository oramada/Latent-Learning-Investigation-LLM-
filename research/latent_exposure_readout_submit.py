"""Lock a development readout and receive verified frozen-model predictions."""

import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import json
from pathlib import Path

import modal

from .corpus import file_hash,write_json
from .latent_exposure_readout import APP,REMOTE
from .latent_exposure_train_v2 import REMOTE as TRAIN_REMOTE
from .second_round_confirmation_submit import VOLUME,cli,stage_file

ROOT=Path('results/latent-learning-program-v1/stage-3')
ASSETS=Path('artifacts/latent-learning-program-v1')
SOURCES=('latent_exposure_readout.py','latent_diagnosis_modal.py','second_round_precision_probe.py',
         'second_round_train.py','second_round_eval.py','model.py','diagnosis.py')


def lock_pilot():
    records=ROOT/'calibration-v2'
    runs=json.loads((records/'pilot_run_ledger.json').read_text())
    digest=file_hash(records/'pilot_protocol.json')
    checkpoints={}
    for key,run in runs.items():
        if run['state']!='trained':
            raise ValueError('Forward training calibration is incomplete')
        spec=json.loads((records/'pilot-runs'/key/'run.json').read_text())
        checkpoints[key]={k:spec[k] for k in ('arm','seed','model')}|{
            'path':f'{TRAIN_REMOTE.lstrip("/")}/{digest[:16]}/runs/{key}/model.pt',
            'sha256':run['files']['model.pt']}
        if spec['arm']=='coherent':
            checkpoints[f'untrained-{spec["seed"]}']=checkpoints[key]|{'arm':'untrained','untrained':True}
    panels=ASSETS/'panels'
    manifest=json.loads((panels/'split_manifest.json').read_text())['records']
    directory=ROOT/'readout-pilot'
    directory.mkdir(exist_ok=True)
    write_json(directory/'run_protocol.json',{'locked_at':datetime.now(timezone.utc).isoformat(),
        'phase':'development','checkpoints':checkpoints,'panels':{key:manifest[key] for key in ('fit','validation','pilot')},
        'tasks':{'diagnosis':{'fit':'fit','validation':'validation','pilot':'pilot'}},'budgets':[32],
        'sources':{name:file_hash(Path('research')/name) for name in SOURCES}})


def submit(phase, root=None, panels=None, app_name=APP, function_name="run"):
    root=ROOT/phase if root is None else root
    file=root/'run_protocol.json'
    digest=file_hash(file)
    plan=json.loads(file.read_text())
    remote=f'{REMOTE}/{digest[:16]}'
    log=root/'run-ledger.json'
    ledger=json.loads(log.read_text()) if log.exists() else {}
    if not ledger:
        if panels is None:
            panels=ASSETS/('panels' if phase=='readout-pilot' else 'exposure-panels-audited')
        for entry in plan['panels'].values():
            stage_file(panels/entry['file'],f'{remote}/{entry["file"]}',entry['sha256'])
        stage_file(file,f'{remote}/run_protocol.json',digest)
    worker=modal.Function.from_name(app_name,function_name)
    for key in plan['checkpoints']:
        if key not in ledger:
            call=worker.spawn(digest,key)
            ledger[key]={'call_id':call.object_id,'state':'dispatched'}
            write_json(log,ledger)
            print(key,call.object_id,flush=True)
    def receive(key):
        receipt=modal.FunctionCall.from_id(ledger[key]['call_id']).get()
        if (receipt['key'],receipt['protocol_sha256'],receipt['checkpoint_sha256'])!=(
                key,digest,plan['checkpoints'][key]['sha256']):
            raise ValueError('Unexpected structural exposure readout receipt')
        path=root/'predictions'/f'{key}.parquet'
        path.parent.mkdir(exist_ok=True)
        cli('volume','get','--force',VOLUME,f'{remote}/{key}/predictions.parquet',path)
        if file_hash(path)!=receipt['predictions_sha256']:
            raise ValueError('Corrupt exposure prediction download')
        return receipt
    with ThreadPoolExecutor(max_workers=8) as pool:
        pending={pool.submit(receive,key):key for key,row in ledger.items() if row['state']!='scored'}
        for job in as_completed(pending):
            key=pending[job]
            try:
                ledger[key].update(job.result())
            except Exception as error:
                ledger[key]['error']=repr(error)
            else:
                ledger[key].pop('error',None)
            write_json(log,ledger)
            print(key,ledger[key],flush=True)
    if any(row['state']!='scored' for row in ledger.values()):
        raise RuntimeError('Incomplete frozen readout batch')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('lock-pilot','readout-pilot','readout-confirmation'))
    phase=p.parse_args().phase
    if phase=='lock-pilot':
        lock_pilot()
    else:
        submit(phase)
