"""Add independent paired development seeds before choosing a confirmation budget."""

import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

import modal

from .second_round_wiring_modal import hashfile, immutable_image, volume


app = modal.App('rse-second-round-precision-development')
image = immutable_image()
STAGE = Path('/rse/second-round-execution-v1/wiring-revision')


@app.function(image=image,cpu=6,memory=16384,gpu='H100!',timeout=1800,max_containers=4,volumes={'/rse':volume})
def warmup(plan_text, plan_sha, seed):
    sys.path.insert(0,'/opt/second-round')
    from research.corpus import write_json
    from research.second_round_expanded_pilot import checked_plan
    from research.second_round_shared_warmup import train_warmup

    plan = checked_plan(plan_text,plan_sha,'A',seed)
    if seed not in plan['additional_development_seeds'] or plan['training']['scale']!='25m':
        raise ValueError('unregistered precision development warmup')
    if hashfile(Path(train_warmup.__code__.co_filename))!=plan['source_sha256']['second_round_shared_warmup.py']:
        raise ValueError('imported warmup differs from the precision development protocol')
    volume.reload()
    archive = STAGE/'inputs/synthetic.tar.gz'
    if hashfile(archive)!=plan['development_archive_sha256']:
        raise ValueError('the development archive changed')
    destination = STAGE/'shared-warmup/25m'/f'synthetic-{seed}'
    receipt = destination/'manifest.json'
    if receipt.exists():
        stored = json.loads(receipt.read_text())
        if stored['plan_sha256']!=plan_sha:
            raise ValueError('the development seed already has another warmup')
        return stored
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        with tarfile.open(archive) as bundle:
            names = {'manifest.json','primitives.jsonl'}
            members = [member for member in bundle.getmembers() if member.name in names and member.isfile()]
            if len(members)!=len(names) or {member.name for member in members}!=names:
                raise ValueError('the warmup requires the original manifest and primitives')
            bundle.extractall(work,members=members,filter='data')
        report = train_warmup(work,work/'warmup','25m',seed,plan['common_warmup_steps'])
        report['benchmark_sha256'] = report['training_manifest_sha256']
        write_json(work/'warmup/run.json',report)
        shutil.copytree(work/'warmup',destination,dirs_exist_ok=True)
    result = {'plan_sha256':plan_sha,'seed':seed,'state':'warmed',
              'files':{path.name:hashfile(path) for path in destination.iterdir()}}
    write_json(receipt,result)
    volume.commit()
    return result


@app.function(image=image,cpu=8,memory=32768,gpu='H100!',timeout=3600,max_containers=8,volumes={'/rse':volume})
def run(plan_text,plan_sha,arm,seed):
    sys.path.insert(0,'/opt/second-round')
    from research.second_round_expanded_pilot import run as paired_pilot

    return paired_pilot.local(plan_text,plan_sha,arm,seed)
