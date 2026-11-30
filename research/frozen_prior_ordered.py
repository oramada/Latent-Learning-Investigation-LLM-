"""Lock ordered traces on the byte-identical crossed test and verify the prior release."""

from itertools import product
import json
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile

from .corpus import file_hash,write_json

ROOT=Path('results/frozen-learner-neurips-v1')
OUT=ROOT/'stage-0'/'ordered'
CROSSED=Path('results/final-crossed-test-v1')
ANCESTOR=Path('results/second-round-v1/confirmation-120-v2')
CROSS_COMMIT='4c96e62acaba8a099c7b551cc42e7f5b3ee7f095'
RELEASE_COMMIT='c33791edd712442ffdc603619ee63f91b29da85a'
ZIP_SHA='f3296a6bf517a7230fe352cda2f3c42f7b83572e18566dd7dcf5e28c5d4bf783'


def replay():
    ancestor=ANCESTOR/'protocol.json'
    locked=CROSSED/'protocol.json'
    plan=json.loads(locked.read_text())
    if file_hash(ancestor)!=plan['parent_protocol_sha256']:
        raise ValueError('Original training lock changed')
    for name in ('protocol.json','run-ledger.json','authored-text.jsonl','synthetic.jsonl','results.json'):
        path=CROSSED/name
        previous=subprocess.check_output(['git','show',f'{CROSS_COMMIT}:{path}'])
        if path.read_bytes()!=previous:
            raise ValueError(f'Original crossed file changed: {path}')
    zip_path=Path('artifacts/latent-learning-program-v1/latent-learning-program-results-final.zip')
    if file_hash(zip_path)!=ZIP_SHA:
        raise ValueError('The verified release archive changed')
    with ZipFile(zip_path) as z:
        manifest=json.loads(z.read('manifest.json'))
        if manifest['repository_commit']!=RELEASE_COMMIT or z.testzip() is not None:
            raise ValueError('Wrong release commit or corrupt archive')
    ledger=json.loads((ANCESTOR/'run-ledger.json').read_text())['train_cell']
    checkpoints={}
    for env,scale,seed in product(plan['panels'],('25m','100m'),plan['seeds']):
        key=f'{env}/{scale}/C/{seed}'
        checkpoints[key]=ledger[key]['files']['model.pt']
    for key,digest in plan['checkpoints'].items():
        if ledger[key]['files']['model.pt']!=digest:
            raise ValueError(f'Checkpoint receipt mismatch {key}')
    write_json(ROOT/'stage-0'/'pinned_sources.json',{'release_commit':RELEASE_COMMIT,
         'release_zip_sha256':ZIP_SHA,'crossed_commit':CROSS_COMMIT,'crossed_protocol_sha256':file_hash(locked),
         'verbatim_order_sha256':file_hash(ROOT/'COMPUTE-ORDER.md'),'checkpoint_receipts_sha256':file_hash(ANCESTOR/'run-ledger.json'),
         'verified_release_reproduction_member':'reproduction/stage-7/reproduction.md'})
    plan['checkpoints']=checkpoints
    OUT.mkdir(exist_ok=True,parents=True)
    for entry in plan['panels'].values():
        shutil.copyfile(CROSSED/entry['file'],OUT/entry['file'])
    write_json(OUT/'protocol.json',plan)


if __name__=='__main__':
    replay()
