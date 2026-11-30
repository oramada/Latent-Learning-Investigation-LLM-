"""Run the two-operation dense development diagnostic on Modal."""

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
image=(modal.Image.debian_slim(python_version='3.12')
       .apt_install('zstd')
       .pip_install('torch==2.11.0+cu130',extra_index_url='https://download.pytorch.org/whl/cu130')
       .pip_install('transformers==4.57.3')
       .add_local_dir(ROOT/'research',remote_path='/opt/second-round/research',
                      ignore=['**/__pycache__/**']))
app=modal.App('rse-second-round-two-node')


def hashfile(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


@app.function(image=image,gpu='H100!',cpu=6,memory=24576,timeout=3600,max_containers=2,
              volumes={'/rse':volume})
def run(environment,plan_sha256,recipe='two-node'):
    import torch
    sys.path.insert(0,'/opt/second-round')
    from research.corpus import write_json
    from research.second_round_eval import evaluate
    from research.second_round_train import train_one

    volume.reload()
    if 'H100' not in torch.cuda.get_device_name(0):
        raise ValueError('expected the approved H100 development stack')
    if recipe not in ('two-node','paired-control','wiring-control'):
        raise ValueError('unknown development role')
    root=Path('/rse/second-round-execution-v1')/recipe
    planpath=root/'protocol.json'
    if hashfile(planpath)!=plan_sha256:
        raise ValueError('two-operation protocol changed')
    plan=json.loads(planpath.read_text())
    archive=root/f'{environment}.tar.gz'
    if hashfile(archive)!=plan['bundles_sha256'][environment]:
        raise ValueError('two-operation benchmark changed')
    if any(hashfile(Path('/opt/second-round/research')/p)!=h for p,h in plan['implementation_sha256'].items()):
        raise ValueError('development evaluator source changed')
    seed=plan['seed']
    identity={'environment':environment,'arm':'dense','seed':seed,
              'plan_sha256':plan_sha256,'role':recipe}
    final=root/environment/f'dense-{seed}'
    final.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        work=Path(directory)
        data=work/'benchmark'
        data.mkdir()
        with tarfile.open(archive) as tar:
            if any('confirmation' in p.name or not p.isfile() for p in tar.getmembers()):
                raise ValueError('two-operation bundle contains a disallowed record')
            tar.extractall(data,filter='data')
        try:
            if recipe in ('paired-control','wiring-control'):
                from research.second_round_pair_control import train_pair_control
                current,tokenizer=train_pair_control(data,work/'training',environment)
            else:
                current,tokenizer=train_one(data,work/'training',environment,'dense',seed,**plan['training'])
            metrics=evaluate(current,tokenizer,data,environment,work/'evaluation')
            identity.update(state='completed',gate=metrics['development_gate'])
        except Exception:
            identity.update(state='failed',error=traceback.format_exc())
            print(identity['error'],flush=True)
        for subdir in ('training','evaluation'):
            location=work/subdir
            if location.exists():
                shutil.copytree(location,final/subdir,dirs_exist_ok=True)
        identity['files']={p.relative_to(final).as_posix():hashfile(p) for p in final.rglob('*')
                           if p.is_file() and p.name!='manifest.json'}
        write_json(final/'manifest.json',identity)
        volume.commit()
    return identity
