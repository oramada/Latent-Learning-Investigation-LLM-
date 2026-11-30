"""Run the paired wiring decoder recipe and its matched development pilots on H100."""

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
volume=modal.Volume.from_name(VOLUME)
base_image=(modal.Image.debian_slim(python_version='3.12')
       .apt_install('zstd')
       .pip_install('torch==2.11.0+cu130',extra_index_url='https://download.pytorch.org/whl/cu130')
       .pip_install('transformers==4.57.3'))
image=base_image.add_local_dir(ROOT/'research',remote_path='/opt/second-round/research',
                              ignore=['**/__pycache__/**'])
app=modal.App('rse-second-round-wiring-pilot')


def immutable_image():
    return base_image.add_local_dir(ROOT/'research',remote_path='/opt/second-round/research',
                                    ignore=['**/__pycache__/**'],copy=True)


def hashfile(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


@app.function(image=image,gpu='H100!',cpu=6,memory=24576,timeout=2*3600,max_containers=2,
              volumes={'/rse':volume})
def run(environment,arm,seed,plan_sha256):
    import torch
    sys.path.insert(0,'/opt/second-round')
    from research.corpus import write_json
    from research.second_round_eval import evaluate
    from research.second_round_pair_control import SEED, train_pair_control, train_paired_arm

    volume.reload()
    if 'H100' not in torch.cuda.get_device_name(0):
        raise ValueError('expected the registered H100')
    stage=Path('/rse/second-round-execution-v1/wiring-revision')
    inputs=stage/'inputs'
    planfile=inputs/'protocol.json'
    if hashfile(planfile)!=plan_sha256:
        raise ValueError('wiring development plan changed')
    plan=json.loads(planfile.read_text())
    if [environment,arm,seed] not in plan['jobs']:
        raise ValueError('unregistered development job')
    if any(hashfile(Path('/opt/second-round/research')/p)!=h
           for p,h in plan['implementation_sha256'].items()):
        raise ValueError('wired pilot differs from the frozen source')
    if arm!='dense':
        path=Path('/rse/second-round-execution-v1/wiring-control')/environment/'dense-6341/evaluation/summary.json'
        if hashfile(path)!=plan['qualifying_decoder_sha256'][environment]:
            raise ValueError('pilot lacks a verified qualifying decoder')
        if not all(g['pass'] for g in json.loads(path.read_text())['development_gate'].values()):
            raise ValueError('the claimed decoder qualification failed')
    archive=inputs/f'{environment}.tar.gz'
    if hashfile(archive)!=plan['bundles_sha256'][environment]:
        raise ValueError('development bundle does not match the plan')
    output=stage/'runs'/environment/f'{arm}-{seed}'
    if (output/'manifest.json').exists():
        return json.loads((output/'manifest.json').read_text())
    output.mkdir(parents=True,exist_ok=True)
    identity={'environment':environment,'arm':arm,'seed':seed,'plan_sha256':plan_sha256}
    with tempfile.TemporaryDirectory() as directory:
        work=Path(directory)
        data=work/'benchmark'
        data.mkdir()
        with tarfile.open(archive) as tar:
            if any('confirmation' in p.name or not p.isfile() for p in tar.getmembers()):
                raise ValueError('confirmation records were included in development')
            tar.extractall(data,filter='data')
        try:
            if arm=='dense':
                if seed!=SEED:
                    raise ValueError('unexpected dense seed')
                model,tokenizer=train_pair_control(data,work/'training',environment)
            else:
                model,tokenizer=train_paired_arm(data,work/'training',environment,arm,seed,**plan['pilot_recipe'])
            summary=evaluate(model,tokenizer,data,environment,work/'evaluation')
            identity.update(state='completed',gate=summary['development_gate'])
        except Exception:
            identity.update(state='failed',error=traceback.format_exc())
            print(identity['error'],flush=True)
        for name in ('training','evaluation'):
            if (work/name).exists():
                shutil.copytree(work/name,output/name,dirs_exist_ok=True)
        identity['files']={p.relative_to(output).as_posix():hashfile(p) for p in output.rglob('*')
                           if p.is_file() and p.name!='manifest.json'}
        write_json(output/'manifest.json',identity)
        volume.commit()
    return identity
