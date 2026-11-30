"""Lock and collect study phases using immutable original checkpoint receipts."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil

from .corpus import file_hash,write_json
from .original_frozen_pairs import PANEL_DIR
from .original_frozen_preflight import ROOT, read

SOURCE_NAMES=('original_frozen_score.py','original_frozen_assay.py','original_frozen_localize.py',
              'original_frozen_repair.py','original_frozen_render.py','original_frozen_run.py',
              'original_frozen_selection.py',
              'second_round_precision_probe.py','second_round_eval.py','second_round_train.py','model.py','lexicon.py')


def lock(phase):
    final = phase=='confirmation'
    target=ROOT/phase
    target.mkdir(exist_ok=True)
    assert not (target/'protocol.json').exists()
    pins=read(ROOT/'pinned_sources.json')
    configs=pins['checkpoints']
    selection={}
    for key,value in configs.items():
        scale,arm,seed=key.split('/')[1:]
        if final or (arm==('E' if scale=='25m' else 'C') and seed in ('338151','439727')):
            selection[key]=value
    parts={}
    for tag,ref in [('fit','development-fit'),('panel','confirmation' if final else 'development-validation')]:
        origin=PANEL_DIR/f'{ref}.jsonl'
        audit=read(PANEL_DIR/f'{ref}-render-audit.json')
        assert file_hash(origin)==audit['data']['sha256']
        shutil.copyfile(origin,target/origin.name)
        parts[tag]=audit['data']
    base=read(ROOT/'integrity'/'protocol.json')
    plan=parts | {
        'mode':phase,'locked_utc':datetime.now(timezone.utc).isoformat(),
        'parent_protocol_sha256':base['parent_protocol_sha256'],'checkpoints':selection,
        'worker_sources':{name:file_hash(Path('research')/name) for name in SOURCE_NAMES},
        'fit_budget_pairs':128,'fit_members':256,'fit_families':['familiar','D1F1','D1F2'],
        'semantic_sites':['connection_end','pre_answer'], 'contrast_threshold':.05,
        'repair_regression_tolerance':.05,
        'causal_hurdles':{'minimum_strict_pair_over_sham':.05,'minimum_over_width_matched':.05,
                           'minimum_wire_target_rate':.65,'minimum_port_preservation':'0.95',
                           'maximum_foil_regression':.05},
        'statistics':{'fixed_pair_seed_ci':'paired seed t interval',
                      'fixed_author_case_ci':'bootstrap whole pairs stratified by motif',
                      'wording':'average families within author, then equal weight over four authors'},
        'author_packet_sha256':file_hash(ROOT/'authors'/'templates.json'),
        'order_sha256':file_hash(ROOT/'COMPUTE-ORDER.md')}
    if final:
        from .original_frozen_selection import select
        choices=select()
        plan['scales']=choices['scales']
        plan['development_selection_sha256']=file_hash(ROOT/'development'/'selection.json')
    write_json(target/'protocol.json',plan)


def submit(phase, method):
    import modal
    from .original_frozen_assay import APP as ASSAY_APP
    from .original_frozen_score import APP as SCORE_APP,REMOTE
    from .second_round_confirmation_submit import VOLUME,stage_file

    target=ROOT/phase
    protocol=target/'protocol.json'
    digest=file_hash(protocol)
    plan=read(protocol)
    remote=f'{REMOTE}/{digest[:16]}'
    path=target/f'{method}-ledger.json'
    ledger=read(path) if path.exists() else {}
    if not (target/'staged.json').exists():
        for entry in (plan['fit'],plan['panel']):
            stage_file(target/entry['file'],f"{remote}/{entry['file']}",entry['sha256'])
        stage_file(protocol,f'{remote}/protocol.json',digest)
        write_json(target/'staged.json',{'protocol_sha256':digest})
    if method=='score':
        app=SCORE_APP
        job_names=plan['checkpoints']
        basename='predictions.jsonl'
        remote_folder='runs'
    else:
        app=ASSAY_APP
        job_names={key:v for key,v in plan['checkpoints'].items() if phase=='development'
                   or key.split('/')[1:3] in (['25m','E'],['100m','C']) and
                      (key.split('/')[1]!='100m' or plan['scales']['100m']['intervention']['qualified'])}
        basename='results.json.gz'
        remote_folder='assay-runs'
    fn=modal.Function.from_name(app,method)
    for key in job_names:
        if key not in ledger or ledger[key]['state']=='failed':
            prior=ledger.get(key)
            ledger[key]={'state':'dispatched','call_id':fn.spawn(digest,key).object_id}
            if prior:
                ledger[key]['previous_attempt']=prior
            write_json(path,ledger)
            print(key,ledger[key]['call_id'],flush=True)

    def receive(key):
        fnid=modal.FunctionCall.from_id(ledger[key]['call_id'])
        receipt=fnid.get()
        assert receipt['key']==key and receipt['protocol_sha256']==digest
        assert receipt['checkpoint_sha256']==job_names[key] and receipt['panel_sha256']==plan['panel']['sha256']
        expected=receipt['predictions']['sha256'] if method=='score' else receipt['predictions_sha256']
        volume=modal.Volume.from_name(VOLUME)
        destination=target/remote_folder/key/basename
        destination.parent.mkdir(parents=True,exist_ok=True)
        with destination.open('wb') as handle:
            for part in volume.read_file(f'{remote}/{remote_folder}/{key}/{basename}'):
                handle.write(part)
        assert file_hash(destination)==expected
        return receipt

    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs={pool.submit(receive,key):key for key,row in ledger.items() if row['state']!='scored'}
        for future in as_completed(jobs):
            key=jobs[future]
            try:
                ledger[key].update(future.result())
            except Exception as error:
                ledger[key].update(state='failed',error=repr(error))
            write_json(path,ledger)
            print(key,ledger[key]['state'],ledger[key].get('error',''),flush=True)
    if any(r['state']!='scored' for r in ledger.values()):
        raise RuntimeError('At least one study result needs recovery')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('lock','assay','score'))
    cli.add_argument('phase',choices=('development','confirmation'))
    args=cli.parse_args()
    if args.action=='lock':
        lock(args.phase)
    else:
        submit(args.phase,args.action)
