"""Match A and E on the qualified synthetic wiring support before confirmation."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

import modal

from .second_round_wiring_modal import hashfile, immutable_image, volume


app = modal.App('rse-second-round-expanded-pilot-value-v2')
image = immutable_image()


def checked_plan(plan_text,plan_sha,arm,seed):
    if sha256(plan_text.encode()).hexdigest()!=plan_sha:
        raise ValueError('expanded pilot plan changed')
    plan = json.loads(plan_text)
    if [arm,seed] not in plan['jobs']:
        raise ValueError(f'unregistered supplemental job: {arm}/{seed}')
    actual = {p:hashfile(Path('/opt/second-round/research')/p) for p in plan['source_sha256']}
    changed = {p:{'expected':h,'actual':actual[p]} for p,h in plan['source_sha256'].items() if actual[p]!=h}
    if changed:
        raise ValueError(f'expanded pilot source changed: {changed}')
    return plan


@app.function(image=image,cpu=1,memory=1024,timeout=60)
def preflight(plan_text,plan_sha,arm,seed):
    plan = checked_plan(plan_text,plan_sha,arm,seed)
    return {'plan_sha256':plan_sha,'scale':plan['training']['scale'],'cell':[arm,seed]}


@app.function(image=image,cpu=8,memory=32768,gpu='H100!',timeout=3600,max_containers=4,volumes={'/rse':volume})
def run(plan_text,plan_sha,arm,seed,validate_only=False):
    sys.path.insert(0,'/opt/second-round')
    from research.corpus import write_json
    from research.second_round_eval import evaluate
    from research.second_round_pair_control import train_paired_arm

    plan = checked_plan(plan_text,plan_sha,arm,seed)
    for routine,filename in ((train_paired_arm,'second_round_pair_control.py'),(evaluate,'second_round_eval.py')):
        loaded = Path(routine.__code__.co_filename)
        if hashfile(loaded)!=plan['source_sha256'][filename]:
            raise ValueError(f'imported routine differs from registered source: {loaded}')
    volume.reload()
    stage = Path('/rse/second-round-execution-v1/wiring-revision')
    scale = plan['training']['scale']
    if scale not in ('25m','100m'):
        raise ValueError('unregistered expanded pilot scale')
    control = 'scale-control' if scale=='100m' else 'scale-control-small'
    qualified = stage/control/'synthetic-6421/evaluation/summary.json'
    if hashfile(qualified)!=plan['qualifying_control_summary_sha256'] or not all(
            g['pass'] for g in json.loads(qualified.read_text())['development_gate'].values()):
        raise ValueError('qualified dense synthetic control is missing or changed')
    warmup = stage/f'shared-warmup/{scale}/synthetic-{seed}'
    warmup_run = json.loads((warmup/'run.json').read_text())
    checkpoint = warmup/'model.pt'
    if (warmup_run['seed']!=seed or warmup_run['counts']['paired_devices'] or warmup_run['counts']['traced_devices'] or
            warmup_run['steps']!=plan['common_warmup_steps'] or hashfile(checkpoint)!=warmup_run['checkpoint_sha256']):
        raise ValueError('shared initialization is not the one-operation-only checkpoint')
    if validate_only:
        import torch
        return {'state':'validated','plan_sha256':plan_sha,'cell':[arm,seed],
                'gpu':torch.cuda.get_device_name(0),'warm_start_sha256':warmup_run['checkpoint_sha256']}
    destination = stage/f'expanded-pilot/{plan_sha[:12]}/synthetic/{arm}-{seed}'
    if (destination/'manifest.json').is_file():
        return json.loads((destination/'manifest.json').read_text())
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        for phase,source,expected in (
                ('train',stage/'inputs'/f'expanded-training-{plan["expanded_archive_sha256"][:12]}.tar.gz',plan['expanded_archive_sha256']),
                ('dev',stage/'inputs/synthetic.tar.gz',plan['development_archive_sha256'])):
            path = work/phase
            path.mkdir()
            archive_bytes = source.read_bytes()
            if sha256(archive_bytes).hexdigest()!=expected:
                raise ValueError(f'{phase} archive changed')
            with tarfile.open(fileobj=BytesIO(archive_bytes)) as archive:
                names = set(archive.getnames())
                if any('confirmation' in member.name or not member.isfile() for member in archive.getmembers()) or (
                        phase=='train' and names!={'manifest.json','train.jsonl','primitives.jsonl'}):
                    raise ValueError('expanded pilot received records outside its phase')
                archive.extractall(path,filter='data')
        source = json.loads((work/'train/manifest.json').read_text())
        if (source['base_manifest_sha256']!=hashfile(work/'dev/manifest.json') or
                source['expanded_training_configurations_sha256']!=plan['expanded_configuration_stream_sha256'] or
                source['base_manifest_sha256']!=warmup_run['benchmark_sha256']):
            raise ValueError('the training corpus, warmup, and dev panel do not share the same split')
        output = work/'training'
        model,tokenizer = train_paired_arm(work/'train',output,'synthetic',arm,seed,
                                         **plan['training'],warm_start=checkpoint)
        if plan.get('score_development')=='fp32':
            import torch
            from research.second_round_precision_probe import score_fp32

            torch.set_float32_matmul_precision('highest')
            summary = evaluate(model,tokenizer,work/'dev','synthetic',work/'evaluation',scorer=score_fp32)
            summary['score_precision'] = 'FP32 model, five-value logit projection, and readout'
        else:
            summary = evaluate(model,tokenizer,work/'dev','synthetic',work/'evaluation')
        summary['training_manifest_sha256'] = hashfile(work/'train/manifest.json')
        write_json(work/'evaluation/summary.json',summary)
        run = json.loads((output/'run.json').read_text())
        run['plan_sha256'] = plan_sha
        run['warmup_counts'] = warmup_run['counts']
        run['warmup_training_seconds'] = warmup_run['training_seconds']
        write_json(output/'run.json',run)
        shutil.copytree(output,destination/'training',dirs_exist_ok=True)
        shutil.copytree(work/'evaluation',destination/'evaluation',dirs_exist_ok=True)
        receipt = {'state':'completed','environment':'synthetic','arm':arm,'seed':seed,'plan_sha256':plan_sha,
                   'gate':summary['development_gate'],'files':{p.relative_to(destination).as_posix():hashfile(p)
                   for p in destination.rglob('*') if p.is_file()}}
        write_json(destination/'manifest.json',receipt)
        volume.commit()
        return receipt
