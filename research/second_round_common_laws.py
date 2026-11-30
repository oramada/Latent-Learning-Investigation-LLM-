"""Run authored-text pilots with explicit laws in every arm's shared fact stream."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from random import Random
import shutil
import sys
import tarfile
import tempfile

import modal

from .second_round_wiring_modal import hashfile, image, volume


app = modal.App('rse-second-round-common-laws')


@app.function(image=image,cpu=6,memory=24576,gpu='H100!',timeout=3600,max_containers=3,volumes={'/rse':volume})
def run(plan_text,plan_sha,arm,seed):
    sys.path.insert(0,'/opt/second-round')
    from research.corpus import write_json
    from research.second_round_data import TEXT_LAWS, TEXT_RULES, TEMPLATES, write_rows
    from research.second_round_eval import evaluate
    from research.second_round_pair_control import PRIMITIVES_PER_STEP, train_paired_arm
    from research.second_round_train import rows

    if sha256(plan_text.encode()).hexdigest()!=plan_sha:
        raise ValueError('common-laws plan changed')
    plan = json.loads(plan_text)
    if [arm,seed] not in plan['jobs'] or not all(hashfile(Path('/opt/second-round/research')/name)==digest
            for name,digest in plan['source_sha256'].items()):
        raise ValueError('unregistered pilot or updated implementation')
    if plan['shared_laws']!=dict(zip(TEXT_RULES,TEXT_LAWS,strict=True)):
        raise ValueError('explicit laws changed')
    volume.reload()
    stage = Path('/rse/second-round-execution-v1/wiring-revision')
    bundle = (stage/'inputs/authored-text.tar.gz').read_bytes()
    if sha256(bundle).hexdigest()!=plan['base_bundle_sha256']:
        raise ValueError('authored-text development bundle changed')
    destination = stage/f'common-laws/{plan_sha[:12]}/authored-text/{arm}-{seed}'
    if (destination/'manifest.json').exists():
        return json.loads((destination/'manifest.json').read_text())
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        data = work/'benchmark'
        data.mkdir()
        with tarfile.open(fileobj=BytesIO(bundle)) as archive:
            if any('confirmation' in member.name or not member.isfile() for member in archive.getmembers()):
                raise ValueError('development archive contains confirmation data')
            archive.extractall(data,filter='data')
        train = work/'train-input'
        train.mkdir()
        (train/'train.jsonl').hardlink_to(data/'train.jsonl')
        shared = rows(data/'primitives.jsonl')
        law_rows = [{**row,'lookup_prompt':f'Rule {TEXT_RULES[row["rule"]]}: {TEXT_LAWS[row["rule"]]}. {row["lookup_prompt"]}'}
                    for row in shared]
        train_manifest = json.loads((data/'manifest.json').read_text())
        train_manifest['base_manifest_sha256'] = hashfile(data/'manifest.json')
        train_manifest['shared_laws'] = plan['shared_laws']
        train_manifest['records']['primitives'] = write_rows(train/'primitives.jsonl',shared+law_rows)
        write_json(train/'manifest.json',train_manifest)
        output = work/'training'
        model,tokenizer = train_paired_arm(train,output,'authored-text',arm,seed,**plan['training'])
        summary = evaluate(model,tokenizer,data,'authored-text',work/'evaluation')
        result = json.loads((output/'run.json').read_text())
        result['training_manifest_sha256'] = result['benchmark_sha256']
        result['benchmark_sha256'] = summary['benchmark_sha256']
        result['plan_sha256'] = plan_sha
        write_json(output/'run.json',result)
        prepared_slots = 1+len(TEMPLATES['train'])
        base_count = len(shared)*prepared_slots
        rng = Random(f'{seed}/shared-primitive-order')
        repeated = Counter(i for _ in range(result['steps']) for i in
                           rng.choices(range(base_count*2),k=PRIMITIVES_PER_STEP))
        exposures = Counter()
        for index,count in repeated.items():
            if index>=base_count and index%prepared_slots==0:
                row = law_rows[(index-base_count)//prepared_slots]
                exposures[TEXT_RULES[row['rule']]] += count
        if exposures.keys()!=plan['shared_laws'].keys() or sum(repeated.values())!=result['primitive_encounters']:
            raise ValueError('shared training schedule failed its explicit law exposure audit')
        audit = json.loads((output/'training-audit.json').read_text())
        audit['explicit_law_exposures'] = dict(exposures)
        write_json(output/'training-audit.json',audit)
        shutil.copytree(output,destination/'training',dirs_exist_ok=True)
        shutil.copytree(work/'evaluation',destination/'evaluation',dirs_exist_ok=True)
        shutil.copyfile(train/'manifest.json',destination/'training-input-manifest.json')
        receipt = {'state':'completed','arm':arm,'seed':seed,'environment':'authored-text','plan_sha256':plan_sha,
                   'gate':summary['development_gate'],'files':
                   {p.relative_to(destination).as_posix():hashfile(p) for p in destination.rglob('*') if p.is_file()}}
        write_json(destination/'manifest.json',receipt)
        volume.commit()
        return receipt
