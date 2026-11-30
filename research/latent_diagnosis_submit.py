"""Lock and submit disjoint pilot and final diagnosis jobs to Modal."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path

import modal

from .corpus import file_hash, write_json
from .latent_diagnosis_modal import APP, DRAWS, INPUTS, PENALTIES, REMOTE, WIDTH
from .second_round_confirmation_submit import VOLUME, cli, stage_file


ROOT=Path('results/latent-learning-program-v1')
PANELS=Path('artifacts/latent-learning-program-v1/panels')
PARENT=Path('results/second-round-v1/confirmation-120-v2')


def pin(n,phase):
    original=json.loads((PARENT/'protocol.json').read_text())
    records=json.loads((PANELS/'split_manifest.json').read_text())['records']
    ledger=json.loads((PARENT/'run-ledger.json').read_text())
    chosen=('fit','validation','pilot') if phase=='pilot' else ('fit','validation','test-familiar','test-unfamiliar')
    seeds=original['seeds']
    arms=('E',) if phase=='pilot' else ('A','E')
    checks={f'{phase}/{arm}/{seed}':ledger['train_cell'][f'synthetic/25m/{arm}/{seed}']['files']['model.pt']
            for arm in arms for seed in seeds}
    protocol={'phase':phase,'locked_at':datetime.now(timezone.utc).isoformat(),
              'parent_protocol_sha256':file_hash(PARENT/'protocol.json'),'seeds':seeds,
              'panels':{name:records[name] for name in chosen},'checkpoints':checks,
              'budgets':[32] if phase=='pilot' else [8,32,128,256],'readout_width':WIDTH,
              'readout_draws':DRAWS,'penalties':PENALTIES,
              'sources':{name:file_hash(Path('research')/name) for name in
                         ('latent_diagnosis_modal.py','latent_diagnosis_submit.py','latent_diagnosis_report.py',
                          'latent_diagnosis_data.py','diagnosis.py','second_round_precision_probe.py','model.py',
                          'second_round_train.py','second_round_data.py','final_crossed_test.py')}}
    if phase=='final':
        pilot=ROOT/'stage-2-pilot'
        analysis=pilot/'development-summary.json'
        selection=json.loads(analysis.read_text())
        if not selection['development_gate_pass'] or selection['selected_full_input'] not in INPUTS:
            raise ValueError('Pilot failed the oracle or shortcut gate')
        primary=selection['selected_full_input']
        sd=selection['paired_sd']
        halfwidth=selection['nominal_halfwidth']
        inventory=json.loads((ROOT/'checkpoint_access.json').read_text())
        if any(inventory[f'synthetic/25m/{arm}/{seed}']['checkpoint_sha256']!=checks[f'final/{arm}/{seed}']
               for arm in arms for seed in seeds):
            raise ValueError('Saved checkpoint inventory changed')
        protocol.update(primary={'method':'faded','comparison':primary,'budget_groups':32,'budget_cases':96,
            'test':'test-unfamiliar','wording':'unfamiliar','endpoint':'strict all-three-cases-correct',
            'practical_margin':.05,'interval':'95% paired seed t interval conditional on cases and templates',
            'multiplicity':'one primary contrast; all other contrasts secondary'},
            precision={'available_paired_seeds':len(seeds),'pilot_sd':sd,'nominal_halfwidth':halfwidth,
                       'basis':'all available saved matched seeds; conditional interval, small pilot and no new initialization',
                       'meets_five_point_halfwidth':halfwidth<=.05},
            pilot_analysis_sha256=file_hash(analysis),split_manifest_sha256=file_hash(PANELS/'split_manifest.json'))
    file=n/'run_protocol.json'
    write_json(file,protocol)
    return protocol


def verify_inventory():
    original=json.loads((PARENT/'protocol.json').read_text())
    references=json.loads((PARENT/'run-ledger.json').read_text())['train_cell']
    checks={key:entry['files']['model.pt'] for key,entry in references.items()
            if key.startswith('synthetic/25m/') and key.split('/')[2] in ('A','C','E')}
    worker=modal.Function.from_name(APP,'inventory')
    response=worker.remote(file_hash(PARENT/'protocol.json'),checks)
    if len(response)!=18 or any(response[k]['checkpoint_sha256']!=v for k,v in checks.items()):
        raise ValueError('Failed verification of saved arm assets')
    write_json(ROOT/'checkpoint_access.json',response)


def submit(phase):
    destination=ROOT/f'stage-2-{phase}'
    destination.mkdir(exist_ok=True)
    protocol=destination/'run_protocol.json'
    plan=json.loads(protocol.read_text()) if protocol.exists() else pin(destination,phase)
    digest=file_hash(protocol)
    remote=f'{REMOTE}/{digest[:16]}'
    ledger_file=destination/'run-ledger.json'
    if ledger_file.exists():
        ledger=json.loads(ledger_file.read_text())
    else:
        for p in plan['panels'].values():
            stage_file(PANELS/p['file'],f"{remote}/{p['file']}",p['sha256'])
        stage_file(protocol,f'{remote}/run_protocol.json',digest)
        ledger={}
    function=modal.Function.from_name(APP,'run')
    for key in plan['checkpoints']:
        if key not in ledger or ledger[key]['state']=='failed':
            last=ledger.get(key)
            call=function.spawn(digest,key)
            ledger[key]={'state':'dispatched','call_id':call.object_id}
            if last:
                ledger[key]['previous_attempts']=[*last.get('previous_attempts',[]),
                                                 {k:v for k,v in last.items() if k!='previous_attempts'}]
            write_json(ledger_file,ledger)
            print(key,call.object_id,flush=True)
    def receive(key):
        call=modal.FunctionCall.from_id(ledger[key]['call_id'])
        try:
            receipt=call.get()
        except Exception as error:
            return {'state':'failed','error':repr(error)}
        if (receipt['key']!=key or receipt['protocol_sha256']!=digest or
                receipt['checkpoint_sha256']!=plan['checkpoints'][key]):
            raise ValueError('Unexpected diagnosis receipt')
        file=destination/'predictions'/key/'predictions.parquet'
        file.parent.mkdir(parents=True,exist_ok=True)
        cli('volume','get','--force',VOLUME,f'{remote}/runs/{key}/predictions.parquet',file)
        if file_hash(file)!=receipt['predictions_sha256']:
            raise ValueError('Diagnosis predictions changed during download')
        return receipt
    with ThreadPoolExecutor(max_workers=8) as pool:
        outputs={pool.submit(receive,key):key for key,r in ledger.items() if r['state']=='dispatched'}
        for future in as_completed(outputs):
            key=outputs[future]
            try:
                ledger[key].update(future.result())
            except Exception as exc:
                ledger[key]['observation_error']=repr(exc)
            else:
                ledger[key].pop('observation_error',None)
            write_json(ledger_file,ledger)
            print(key,ledger[key]['state'],ledger[key].get('error',ledger[key].get('observation_error','')),flush=True)
    if any(row['state']!='scored' for row in ledger.values()):
        raise RuntimeError('Incomplete diagnosis batch')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=('inventory','pilot','final'))
    op=parser.parse_args().operation
    if op=='inventory':
        verify_inventory()
    else:
        submit(op)
