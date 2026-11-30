"""Execute the gated second-round development on Modal."""

import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import traceback

import modal


ROOT=Path(__file__).resolve().parent.parent
VOLUME='rse-stage-ii-b-bert-t-hybrid-v1'
PREFIX='second-round-execution-v1'
volume=modal.Volume.from_name(VOLUME)
image=(modal.Image.debian_slim(python_version='3.12')
       .apt_install('zstd')
       .pip_install('torch==2.11.0+cu130',extra_index_url='https://download.pytorch.org/whl/cu130')
       .pip_install('transformers==4.57.3')
       .add_local_dir(ROOT/'research',remote_path='/opt/second-round/research',
                      ignore=['**/__pycache__/**']))
app=modal.App('rse-second-round-execution')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


@app.function(image=image,gpu='H100!',cpu=6,memory=24576,timeout=2*3600,max_containers=2,
              volumes={'/rse':volume})
def development(environment,arm,seed,plan_sha256):
    import torch
    sys.path.insert(0,'/opt/second-round')
    from research.corpus import write_json
    from research.second_round_data import ENVIRONMENTS
    from research.second_round_eval import DEV_GATES, evaluate
    from research.second_round_train import ARMS, PILOT_SEEDS, train_one

    volume.reload()
    if 'H100' not in torch.cuda.get_device_name(0):
        raise ValueError('development run expected an H100')
    mount=Path('/rse')/PREFIX
    inputs=mount/'inputs'
    planfile=inputs/('development-protocol.json' if arm=='dense' else 'pilot-protocol.json')
    if digest(planfile)!=plan_sha256:
        raise ValueError('development plan differs from the locked upload')
    plan=json.loads(planfile.read_text())
    if environment not in ENVIRONMENTS or arm not in (*ARMS,'dense'):
        raise ValueError('unknown development condition')
    if arm=='dense' and seed!=plan['dense_seed'] or arm!='dense' and seed not in PILOT_SEEDS:
        raise ValueError('unregistered development seed')
    if plan['development_gates']!=DEV_GATES:
        raise ValueError('development gates differ from the locked plan')
    if any(digest(Path('/opt/second-round/research')/name)!=sha
           for name,sha in plan['implementation_sha256'].items()):
        raise ValueError('deployed development code differs from the locked plan')
    archive=inputs/f'{environment}.tar.gz'
    if digest(archive)!=plan['development_bundles_sha256'][environment]:
        raise ValueError('development data differ from the locked plan')
    if arm!='dense':
        for family in ENVIRONMENTS:
            prior=mount/'development'/family/f'assay-control-{plan["assay_seed"]}'/'evaluation/summary.json'
            if digest(prior)!=plan['assay_results_sha256'][family]:
                raise ValueError('pilot is not linked to the qualified assay checkpoint')
            gates=json.loads(prior.read_text())['development_gate']
            if not all(gate['pass'] for gate in gates.values()):
                raise ValueError('dense control has not qualified the pilot in both environments')
    durable=mount/'development'/environment/f'{arm}-{seed}'
    if (durable/'manifest.json').is_file():
        return json.loads((durable/'manifest.json').read_text())
    durable.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        working=Path(temporary)
        benchmark=working/'benchmark'
        benchmark.mkdir()
        with tarfile.open(archive) as tar:
            if any('confirmation' in item.name or not item.isfile() for item in tar.getmembers()):
                raise ValueError('development bundle contains an unexpected member')
            tar.extractall(benchmark,filter='data')
        try:
            options={'epochs':plan['dense_epochs']} if arm=='dense' else plan['training_recipe']
            model,tokenizer=train_one(benchmark,working/'training',environment,arm,seed,**options)
            summary=evaluate(model,tokenizer,benchmark,environment,working/'evaluation')
            record={'state':'completed','environment':environment,'arm':arm,'seed':seed,
                    'plan_sha256':plan_sha256,'gate':summary['development_gate']}
        except Exception:
            record={'state':'failed','environment':environment,'arm':arm,'seed':seed,
                    'plan_sha256':plan_sha256,'error':traceback.format_exc()}
            print(record['error'],flush=True)
        for folder in ('training','evaluation'):
            if (working/folder).exists():
                shutil.copytree(working/folder,durable/folder,dirs_exist_ok=True)
        record['files']={p.relative_to(durable).as_posix():digest(p) for p in sorted(durable.rglob('*'))
                         if p.is_file() and p.name!='manifest.json'}
        write_json(durable/'manifest.json',record)
        volume.commit()
    return record


@app.function(image=image,gpu='H100!',cpu=4,memory=12288,timeout=1200,max_containers=2,
              volumes={'/rse':volume})
def diagnose_dense(environment,seed):
    import torch
    sys.path.insert(0,'/opt/second-round')
    from research.second_round_probe import assess

    volume.reload()
    torch.set_num_threads(2)
    mount=Path('/rse')/PREFIX
    checkpoint=mount/'development'/environment/f'dense-{seed}'/'training'
    inputs=mount/'inputs'
    archive=inputs/f'{environment}.tar.gz'
    plan=json.loads((inputs/'development-protocol.json').read_text())
    if digest(archive)!=plan['development_bundles_sha256'][environment]:
        raise ValueError('development probe inputs changed')
    durable=mount/'diagnostics'/environment/f'dense-{seed}'
    with tempfile.TemporaryDirectory() as temporary:
        work=Path(temporary)
        benchmark=work/'benchmark'
        benchmark.mkdir()
        with tarfile.open(archive) as tar:
            if any('confirmation' in item.name or not item.isfile() for item in tar.getmembers()):
                raise ValueError('development bundle contains an unexpected member')
            tar.extractall(benchmark,filter='data')
        result=work/'result'
        report=assess(checkpoint,benchmark,environment,result)
        shutil.copytree(result,durable,dirs_exist_ok=True)
        volume.commit()
    return report


@app.function(image=image,gpu='H100!',cpu=6,memory=24576,timeout=3600,max_containers=2,
              volumes={'/rse':volume})
def qualify_curriculum(environment,revision_sha256):
    import torch
    sys.path.insert(0,'/opt/second-round')
    from research.corpus import write_json
    from research.second_round_curriculum import DENSE_SEED, train_curriculum
    from research.second_round_eval import evaluate

    volume.reload()
    if 'H100' not in torch.cuda.get_device_name(0):
        raise ValueError('curriculum qualification expected an H100')
    mount=Path('/rse')/PREFIX
    inputs=mount/'inputs'
    revision=inputs/'dense-revision-02.json'
    if digest(revision)!=revision_sha256:
        raise ValueError('curriculum proposal is not the locked revision')
    plan=json.loads(revision.read_text())
    if any(digest(Path('/opt/second-round/research')/name)!=sha
           for name,sha in plan['implementation_sha256'].items()):
        raise ValueError('curriculum implementation differs from the locked revision')
    archive=inputs/f'{environment}.tar.gz'
    if digest(archive)!=plan['development_bundles_sha256'][environment]:
        raise ValueError('curriculum development bundle changed')
    durable=mount/'development'/environment/f'dense-{DENSE_SEED}'
    if (durable/'manifest.json').is_file():
        return json.loads((durable/'manifest.json').read_text())
    durable.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        work=Path(temporary)
        benchmark=work/'benchmark'
        benchmark.mkdir()
        with tarfile.open(archive) as tar:
            if any('confirmation' in item.name or not item.isfile() for item in tar.getmembers()):
                raise ValueError('development bundle contains an unexpected member')
            tar.extractall(benchmark,filter='data')
        record={'environment':environment,'arm':'dense','seed':DENSE_SEED,
                'plan_sha256':revision_sha256}
        try:
            model,tokenizer=train_curriculum(benchmark,work/'training',environment)
            score=evaluate(model,tokenizer,benchmark,environment,work/'evaluation')
            record.update(state='completed',gate=score['development_gate'])
        except Exception:
            record.update(state='failed',error=traceback.format_exc())
            print(record['error'],flush=True)
        for folder in ('training','evaluation'):
            if (work/folder).exists():
                shutil.copytree(work/folder,durable/folder,dirs_exist_ok=True)
        record['files']={path.relative_to(durable).as_posix():digest(path) for path in durable.rglob('*')
                         if path.is_file() and path.name!='manifest.json'}
        write_json(durable/'manifest.json',record)
        volume.commit()
    return record


@app.function(image=image,gpu='H100!',cpu=4,memory=12288,timeout=1800,max_containers=2,
              volumes={'/rse':volume})
def qualify_assay(environment,plan_sha256):
    import torch
    sys.path.insert(0,'/opt/second-round')
    from research.corpus import write_json
    from research.second_round_eval import evaluate
    from research.second_round_structured_control import scorer, train_control
    from research.second_round_train import Tokenizer

    volume.reload()
    if 'H100' not in torch.cuda.get_device_name(0):
        raise ValueError('assay control requires an H100')
    torch.set_num_threads(2)
    mount=Path('/rse')/PREFIX
    inputs=mount/'inputs'
    control=inputs/'assay-control.json'
    if digest(control)!=plan_sha256:
        raise ValueError('assay experiment is not the frozen plan')
    plan=json.loads(control.read_text())
    if any(digest(Path('/opt/second-round/research')/name)!=sha
           for name,sha in plan['implementation_sha256'].items()):
        raise ValueError('assay control source changed')
    archive=inputs/f'{environment}.tar.gz'
    if digest(archive)!=plan['development_bundles_sha256'][environment]:
        raise ValueError('assay control development bundle changed')
    durable=mount/'development'/environment/f'assay-control-{plan["seed"]}'
    durable.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        work=Path(temporary)
        benchmarking=work/'benchmark'
        benchmarking.mkdir()
        with tarfile.open(archive) as tar:
            if any('confirmation' in item.name or not item.isfile() for item in tar.getmembers()):
                raise ValueError('development bundle contains an unexpected member')
            tar.extractall(benchmarking,filter='data')
        run={'state':'failed','environment':environment,'arm':'assay-control','seed':plan['seed'],
             'plan_sha256':plan_sha256}
        try:
            learned=train_control(benchmarking,work/'training',environment,plan['seed'])
            summary=evaluate(learned,Tokenizer(),benchmarking,environment,work/'evaluation',
                             scorer=scorer(environment))
            summary['readout_settings']['features']=('L2-normalized final five-value distribution from the '
                'learned graph module and the probability of the observed value. Uses the same '
                'shared linear fit, split, label budget, penalties and strict group scoring.')
            summary['readout_settings']['wiring_hidden']=('Average the learned output over all 24 '
                'non-redirected leaf wirings when the ordered input clauses are hidden.')
            write_json(work/'evaluation/summary.json',summary)
            run.update(state='completed',gate=summary['development_gate'])
        except Exception:
            run['error']=traceback.format_exc()
            print(run['error'],flush=True)
        for folder in ('training','evaluation'):
            if (work/folder).exists():
                shutil.copytree(work/folder,durable/folder,dirs_exist_ok=True)
        run['files']={p.relative_to(durable).as_posix():digest(p) for p in durable.rglob('*')
                      if p.is_file() and p.name!='manifest.json'}
        write_json(durable/'manifest.json',run)
        volume.commit()
    return run
