"""Test a matched primitive-only final stage on the primary synthetic pilot."""

import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

import modal

from .second_round_wiring_modal import hashfile, image, volume


app = modal.App('rse-second-round-recall-refresh')
STEPS = 3000


@app.function(image=image,cpu=6,memory=24576,gpu='H100!',timeout=1800,max_containers=4,volumes={'/rse':volume})
def run(pilot_sha,development_archive_sha,arm,seed,parent_sha):
    sys.path.insert(0,'/opt/second-round')
    from research.corpus import write_json
    from research.second_round_precision_probe import development_scores
    from research.second_round_shared_warmup import train_warmup

    if arm not in ('A','E') or seed not in (2731,4817):
        raise ValueError('invalid primary development refresh cell')
    volume.reload()
    stage = Path('/rse/second-round-execution-v1/wiring-revision')
    origin = stage/f'expanded-pilot/{pilot_sha[:12]}/synthetic/{arm}-{seed}'
    original = json.loads((origin/'manifest.json').read_text())
    if original['plan_sha256']!=pilot_sha or original['files']['training/model.pt']!=parent_sha:
        raise ValueError('primary pilot artifact changed')
    model = origin/'training/model.pt'
    archive = stage/'inputs/synthetic.tar.gz'
    if hashfile(archive)!=development_archive_sha or hashfile(model)!=parent_sha:
        raise ValueError('development bundle or parent checkpoint changed')
    destination = stage/f'recall-refresh/{pilot_sha[:12]}/{arm}-{seed}'
    receipt_path = destination/'manifest.json'
    if receipt_path.exists():
        return json.loads(receipt_path.read_text())
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        data = work/'training-input'
        data.mkdir()
        with tarfile.open(archive) as source:
            source.extract('primitives.jsonl',data,filter='data')
            source.extract('manifest.json',data,filter='data')
        new = train_warmup(data,work/'refresh','100m',seed,STEPS,initial_checkpoint=model)
        base = json.loads((origin/'training/run.json').read_text())
        last = {**base,'checkpoint_sha256':new['checkpoint_sha256'],
                'post_training_primitive_refresh':new}
        summary = development_scores(archive,work/'refresh/model.pt',last,'synthetic',work/'evaluation')
        shutil.copytree(work/'refresh',destination/'refresh',dirs_exist_ok=True)
        shutil.copytree(work/'evaluation',destination/'evaluation',dirs_exist_ok=True)
        write_json(destination/'run.json',last)
    receipt = {'state':'refreshed','arm':arm,'seed':seed,'parent_sha256':parent_sha,
               'checkpoint_sha256':new['checkpoint_sha256'],'gate':summary['development_gate'],
               'files':{p.relative_to(destination).as_posix():hashfile(p) for p in destination.rglob('*') if p.is_file()}}
    write_json(receipt_path,receipt)
    volume.commit()
    return receipt
