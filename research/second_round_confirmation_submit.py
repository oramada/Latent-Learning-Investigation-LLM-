"""Submit and resume a locked Modal confirmation matrix."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import modal

from .corpus import file_hash, write_json
from .second_round_confirmation import training_signature, validate


APP = 'rse-second-round-confirmation'
VOLUME = 'rse-stage-ii-b-bert-t-hybrid-v1'


def cli(*arguments):
    subprocess.run([str(Path(sys.executable).with_name('modal')),*map(str,arguments)],check=True)


def stage_file(local, remote, expected):
    if file_hash(local)!=expected:
        raise ValueError(f'local artifact changed before staging: {local}')
    cli('volume','put','--force',VOLUME,local,remote)


def retrieve(receipt, local, remote):
    local.mkdir(parents=True,exist_ok=True)
    for name,digest in receipt['files'].items():
        if Path(name).name!=name:
            raise ValueError('worker returned a nonlocal artifact name')
        if name=='model.pt':
            continue
        target = local/name
        if not target.is_file() or file_hash(target)!=digest:
            cli('volume','get','--force',VOLUME,f'{remote}/{name}',target)
        if file_hash(target)!=digest:
            raise ValueError(f'downloaded artifact changed: {target}')


def await_phase(name, cells, metadata, ledger_file, *, retry_failed):
    """Track exact call identities. An interrupted observer resumes the same IDs."""
    path, protocol_sha, remote = metadata
    ledger = json.loads(ledger_file.read_text()) if ledger_file.exists() else {}
    phase = ledger.setdefault(name,{})
    function = modal.Function.from_name(APP,name)
    active = {}
    expected_state = {'warmup_cell':'warmed','train_cell':'trained','evaluate_cell':'scored',
                      'intervene_cell':'mechanism_recorded'}[name]
    for cell in cells:
        key = '/'.join(map(str,cell))
        entry = phase.get(key)
        if entry and entry['state']==expected_state:
            continue
        if entry is None or (entry['state']=='failed' and retry_failed):
            history = [] if entry is None else [*entry.get('previous_attempts',[]),
                       {k:v for k,v in entry.items() if k!='previous_attempts'}]
            call = function.spawn(protocol_sha,*cell)
            entry = {'state':'dispatched','call_id':call.object_id,'previous_attempts':history}
            phase[key] = entry
            write_json(ledger_file,ledger)
            print(name,key,call.object_id,flush=True)
        if entry['state']=='dispatched':
            active[key] = (cell,entry)

    def receive(cell,entry):
        try:
            result = modal.FunctionCall.from_id(entry['call_id']).get()
        except Exception as exc:
            if isinstance(exc,(ValueError,RuntimeError,KeyError,FileNotFoundError,modal.exception.RemoteError)):
                return {'state':'failed','error':repr(exc)}
            raise
        if result['state']!=expected_state or result['protocol_sha256']!=protocol_sha or result['cell']!=list(cell):
            raise ValueError('worker receipt belongs to another run')
        if name=='warmup_cell':
            scale,seed = cell
            prefix = f'warmup/synthetic/{scale}/{seed}'
            output = path/prefix
        else:
            env,scale,arm,seed = cell
            stage = {'train_cell':'training','evaluate_cell':'evaluation','intervene_cell':'intervention'}[name]
            prefix = f'runs/{env}/{scale}/{arm}-{seed}'
            output = path/prefix
            prefix += f'/{stage}'
        retrieve(result,output,f'{remote}/{prefix}')
        return result

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(receive,cell,entry):key for key,(cell,entry) in active.items()}
        for future in as_completed(futures):
            key = futures[future]
            entry = phase[key]
            try:
                result = future.result()
            except Exception as exc:
                entry['observation_error'] = repr(exc)
            else:
                entry.update(result)
                entry.pop('observation_error',None)
            write_json(ledger_file,ledger)
            print(name,key,entry['state'],entry.get('error',entry.get('observation_error','')),flush=True)
    if any(phase['/'.join(map(str,cell))]['state']!=expected_state for cell in cells):
        raise RuntimeError(f'{name} finished with incomplete receipts; see {ledger_file}')


def verify_downloaded_matrix(path,plan,ledger):
    verified = {}
    for env,scale,seed in product(plan['environment'],plan['scales'],plan['seeds']):
        signatures = []
        settings = plan['environment'][env]
        for arm in plan['arms']:
            cell = path/'runs'/env/scale/f'{arm}-{seed}'
            info = json.loads((cell/'run.json').read_text())
            audit = json.loads((cell/'training-audit.json').read_text())
            receipt = ledger['train_cell'][f'{env}/{scale}/{arm}/{seed}']
            if any(file_hash(cell/name)!=receipt['files'][name] for name in ('run.json','training-audit.json')):
                raise ValueError('a local matched exposure audit changed')
            if (info['epochs']!=settings['epochs_by_scale'][scale] or
                    info['steps']!=settings['scheduled_optimizer_updates_per_cell'] or
                    info['benchmark_sha256']!=settings['archives']['training']['manifest_sha256']):
                raise ValueError('a training cell used an unregistered source or schedule')
            registered_refresh = settings.get('primitive_refresh_steps',0)
            actual_refresh = info.get('post_training_primitive_refresh',{}).get('steps',0)
            if actual_refresh!=registered_refresh:
                raise ValueError('a synthetic cell used another recall refresh schedule')
            if settings.get('value_focused',False) and ('objective' not in info or
                    not all(epoch.get('auxiliary_value_targets',0) for epoch in audit['epochs'])):
                raise ValueError('a synthetic cell omitted the registered value targets')
            signatures.append(training_signature(info,audit,arm))
        if any(signature!=signatures[0] for signature in signatures[1:]):
            raise ValueError(f'exposure mismatch in {env}/{scale}/{seed}')
        verified[f'{env}/{scale}/{seed}'] = signatures[0]
    write_json(path/'matched-confirmation-exposure.json',verified)


def run(path,bundles,*,retry_failed=False):
    source = path/'protocol.json'
    protocol_sha = file_hash(source)
    plan = json.loads(source.read_text())
    validate(plan)
    remote = f'/second-round-execution-v1/confirmation/{protocol_sha[:16]}'
    ledger = path/'run-ledger.json'
    existing = json.loads(ledger.read_text()) if ledger.exists() else {'protocol_sha256':protocol_sha}
    if existing['protocol_sha256']!=protocol_sha:
        raise ValueError('the run ledger belongs to a different protocol')
    if not existing.get('training_inputs_staged'):
        preflight = modal.Function.from_name(APP,'preflight').remote(source.read_text(),protocol_sha)
        if preflight!={'protocol_sha256':protocol_sha,'registered_cells':plan['compute']['training_cells']}:
            raise ValueError('Modal preflight evaluated another registered protocol')
        write_json(path/'modal-preflight.json',preflight)
        for env,setting in plan['environment'].items():
            stage_file(path/'evidence'/f'{env}.json',f'{remote}/evidence/{env}.json',
                       setting['development_qualification_sha256'])
            stage_file(bundles/env/'training.tar.gz',f'{remote}/inputs/{env}/training.tar.gz',
                       setting['archives']['training']['sha256'])
        stage_file(source,f'{remote}/protocol.json',protocol_sha)
        existing['training_inputs_staged'] = True
        write_json(ledger,existing)
    cells = list(product(plan['environment'],plan['scales'],plan['arms'],plan['seeds']))
    metadata = (path,protocol_sha,remote)
    await_phase('warmup_cell',list(product(plan['scales'],plan['seeds'])),metadata,ledger,retry_failed=retry_failed)
    await_phase('train_cell',cells,metadata,ledger,retry_failed=retry_failed)
    existing = json.loads(ledger.read_text())
    if not existing.get('evaluation_inputs_staged'):
        verify_downloaded_matrix(path,plan,existing)
        for env,setting in plan['environment'].items():
            stage_file(bundles/env/'evaluation.tar.gz',f'{remote}/inputs/{env}/evaluation.tar.gz',
                       setting['archives']['evaluation']['sha256'])
        existing['evaluation_inputs_staged'] = True
        write_json(ledger,existing)
    await_phase('evaluate_cell',cells,metadata,ledger,retry_failed=retry_failed)
    target = plan['mechanistic']
    followup = list(product((target['environment'],),(target['scale'],),target['arms'],plan['seeds']))
    await_phase('intervene_cell',followup,metadata,ledger,retry_failed=retry_failed)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('confirmation_directory',type=Path)
    parser.add_argument('candidate_bundles',type=Path)
    parser.add_argument('--retry-failed',action='store_true')
    args = parser.parse_args()
    run(args.confirmation_directory,args.candidate_bundles,retry_failed=args.retry_failed)
