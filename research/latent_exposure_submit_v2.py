"""Submit and verify the coherent/remapped/disrupted training pilots."""

from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from itertools import product
import json
from pathlib import Path

import modal

from .corpus import file_hash,write_json
from .latent_exposure_train_v2 import APP,REMOTE
from .second_round_confirmation_submit import retrieve, stage_file


RESULTS=Path('results/latent-learning-program-v1/stage-3/calibration-v2')
PARENT=Path('results/second-round-v1/confirmation-120-v2')
ARMS=('coherent','disrupted','remapped')
SEEDS=(439727,806951)


def lock():
    RESULTS.mkdir(parents=True,exist_ok=True)
    plan=json.loads((PARENT/'protocol.json').read_text())
    ledger=json.loads((PARENT/'run-ledger.json').read_text())
    dev=json.loads((PARENT.parent/'wiring-revision/protocol.json').read_text())['bundles_sha256']['synthetic']
    protocol={'phase':'development','locked_at':datetime.now(timezone.utc).isoformat(),
              'jobs':list(product(ARMS,SEEDS)),'steps':9000,'batch':96,'primitive_per_step':16,
              'rows_per_value':20000,'parent_protocol_sha256':file_hash(PARENT/'protocol.json'),
              'stage_2_final_lock_sha256':file_hash(RESULTS.parent.parent/'stage-2-final/run_protocol.json'),
              'training_archive_sha256':plan['environment']['synthetic']['archives']['training']['sha256'],
              'forward_development_archive_sha256':dev,
              'warmups':{str(s):ledger['warmup_cell'][f'25m/{s}']['files']['model.pt'] for s in SEEDS},
              'sources':{name:file_hash(Path('research')/name) for name in
                         ('latent_exposure_train_v2.py','latent_exposure_submit_v2.py','second_round_prefix_control.py','model.py','train.py',
                          'second_round_train.py','second_round_data.py','second_round_precision_probe.py')},
              'prior_pilot_sha256':file_hash(RESULTS.parent/'pilot_protocol.json'),
              'purpose':'Qualify shared source-binding and matched intermediate supervision after forward-only development was near chance.'}
    write_json(RESULTS/'pilot_protocol.json',protocol)


def submit():
    plan_file=RESULTS/'pilot_protocol.json'
    digest=file_hash(plan_file)
    protocol=json.loads(plan_file.read_text())
    remote=f'{REMOTE}/{digest[:16]}'
    path=RESULTS/'pilot_run_ledger.json'
    if path.exists():
        ledger=json.loads(path.read_text())
    else:
        stage_file(plan_file,f'{remote}/run_protocol.json',digest)
        ledger={}
    worker=modal.Function.from_name(APP,'train')
    for arm,seed in protocol['jobs']:
        key=f'{arm}-{seed}'
        if key not in ledger or ledger[key]['state']=='failed':
            last=ledger.get(key)
            call=worker.spawn(digest,arm,seed)
            ledger[key]={'state':'dispatched','call_id':call.object_id}
            if last:
                ledger[key]['previous_attempt']=last
            write_json(path,ledger)
            print(key,call.object_id,flush=True)
    def receive(key):
        try:
            receipt=modal.FunctionCall.from_id(ledger[key]['call_id']).get()
        except Exception as error:
            return {'state':'failed','error':repr(error)}
        if receipt['protocol_sha256']!=digest or receipt['key']!=key:
            raise ValueError('Unexpected training receipt')
        retrieve(receipt,RESULTS/'pilot-runs'/key,f'{remote}/runs/{key}')
        return receipt
    with ThreadPoolExecutor(max_workers=6) as pool:
        pending={pool.submit(receive,k):k for k,r in ledger.items() if r['state']=='dispatched'}
        for future in as_completed(pending):
            key=pending[future]
            ledger[key].update(future.result())
            write_json(path,ledger)
            print(key,ledger[key]['state'],ledger[key].get('error',''),flush=True)
    if any(r['state']!='trained' for r in ledger.values()):
        raise ValueError('Pilot training incomplete')
    paired={}
    curves={}
    for seed in SEEDS:
        audits=[]
        for arm in ARMS:
            key=f'{arm}-{seed}'
            source=RESULTS/'pilot-runs'/key
            audits.append(json.loads((source/'exposure_audit.json').read_text()))
            curves[key]=json.loads((source/'forward_curve.json').read_text())
        if not all(r==audits[0] for r in audits):
            raise ValueError(f'Matched exposure audit failed at {seed}')
        paired[str(seed)]=audits[0]
    write_json(RESULTS/'pilot_exposure_audit.json',paired)
    write_json(RESULTS/'pilot_forward_curves.json',curves)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('lock','submit'))
    if parser.parse_args().action=='lock':
        lock()
    else:
        submit()
