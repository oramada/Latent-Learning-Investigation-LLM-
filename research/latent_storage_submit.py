"""Freeze a fresh edge and rescue study and collect predictions from Modal."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path

import modal

from .corpus import file_hash, write_json
from .latent_storage_modal import APP, REMOTE
from .second_round_confirmation_submit import VOLUME, cli, stage_file

ROOT = Path('results/latent-learning-program-v1')
OUT = ROOT/'stage-5'
PARENT = Path('results/second-round-v1/confirmation-120-v2')


def lock():
    inventory=json.loads((ROOT/'checkpoint_access.json').read_text())
    panels=json.loads((OUT/'split_manifest.json').read_text())['records']
    for entry in panels.values():
        path=OUT/entry['file']
        if file_hash(path)!=entry['sha256'] or len(path.read_text().splitlines())!=entry['rows']:
            raise ValueError('Bad paired storage panel')
    write_json(OUT/'run_protocol.json',{
        'locked_at':datetime.now(timezone.utc).isoformat(),'panels':panels,
        'parent_protocol_sha256':file_hash(PARENT/'protocol.json'),
        'checkpoints':{key.split('/')[-1]:value['checkpoint_sha256'] for key,value in inventory.items()
                       if key.startswith('synthetic/25m/E/')},
        'primary':{'metric':'strict pair accuracy','wording':'unfamiliar','wiring':'unfamiliar',
                   'conditions':['trained_canonical','trained_canonical_control']},
        'interval':'95% paired t across six saved seeds conditional on shared cases and authored templates',
        'secondary':['canonical versus plain','intermediate control and plain','retrieval interaction','edge probes'],
        'probe':'Familiar-wording ridge penalty 0.1 on normalized final-token features; labels are the ordered changed leaf.',
        'control':'Mate wiring or mate intermediate gives a matched-length incompatible context. Intermediate analysis separates cases where the two values differ.',
        'sources':{name:file_hash(Path('research')/name) for name in
                   ('latent_storage_modal.py','latent_storage_data.py','latent_diagnosis_modal.py',
                    'second_round_data.py','second_round_train.py','second_round_precision_probe.py','model.py')}})


def submit():
    file=OUT/'run_protocol.json'
    digest=file_hash(file)
    plan=json.loads(file.read_text())
    remote=f'{REMOTE}/{digest[:16]}'
    ledger_file=OUT/'run-ledger.json'
    if ledger_file.exists():
        ledger=json.loads(ledger_file.read_text())
    else:
        ledger={}
        for entry in plan['panels'].values():
            stage_file(OUT/entry['file'],f'{remote}/{entry["file"]}',entry['sha256'])
        stage_file(file,f'{remote}/run_protocol.json',digest)
    worker=modal.Function.from_name(APP,'run')
    for seed in plan['checkpoints']:
        if seed not in ledger:
            call=worker.spawn(digest,seed)
            ledger[seed]={'call_id':call.object_id,'state':'dispatched'}
            write_json(ledger_file,ledger)
            print(seed,call.object_id,flush=True)
    def receive(seed):
        row=modal.FunctionCall.from_id(ledger[seed]['call_id']).get()
        if (row['protocol_sha256'],row['checkpoint_sha256'])!=(digest,plan['checkpoints'][seed]):
            raise ValueError('Unexpected storage job receipt')
        output=OUT/'raw'/f'{seed}.parquet'
        output.parent.mkdir(parents=True,exist_ok=True)
        cli('volume','get','--force',VOLUME,f'{remote}/{seed}/predictions.parquet',output)
        if file_hash(output)!=row['predictions_sha256']:
            raise ValueError('Prediction download hash mismatch')
        return row
    with ThreadPoolExecutor(max_workers=6) as pool:
        work={pool.submit(receive,seed):seed for seed,entry in ledger.items() if entry['state']!='scored'}
        for job in as_completed(work):
            seed=work[job]
            try:
                ledger[seed].update(job.result())
            except Exception as error:
                ledger[seed]['error']=repr(error)
            else:
                ledger[seed].pop('error',None)
            write_json(ledger_file,ledger)
            print(seed,ledger[seed],flush=True)
    if any(row['state']!='scored' for row in ledger.values()):
        raise RuntimeError('Incomplete storage batch')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=('lock','submit'))
    {'lock':lock,'submit':submit}[parser.parse_args().operation]()
