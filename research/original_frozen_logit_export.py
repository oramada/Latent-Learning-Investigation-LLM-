"""Export raw FP32 digit logits for the already-locked behavioral cohorts."""

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import sys
from time import monotonic

import modal

from .original_frozen_score import image, load_original, read_run, require, volume
from .second_round_wiring_modal import hashfile

app=modal.App('rse-original-frozen-device-logits-v1')


@app.function(image=image,gpu='H100!',cpu=4,memory=16384,timeout=900,
              max_containers=8,volumes={'/rse':volume})
def logits(protocol_sha,key,expected_source):
    sys.path.insert(0,'/opt/second-round')
    import torch

    from research.corpus import write_json
    from research.original_frozen_localize import forward
    from research.second_round_train import Tokenizer,rows

    root,plan=read_run(protocol_sha)
    require(Path('/opt/second-round/research/original_frozen_logit_export.py'),expected_source)
    destination=root/'logits'/key
    archive=destination/'logits.json.gz'
    receipt=destination/'receipt.json'
    if receipt.exists():
        row=json.loads(receipt.read_text())
        require(archive,row['sha256'])
        return row
    panel=plan['panel']
    model,_=load_original(plan,key)
    tokenizer=Tokenizer()
    meta,prompts=[],[]
    for group in rows(require(root/panel['file'],panel['sha256'])):
        for item in group['members']:
            for family,prompt in item['prompts'].items():
                meta.append((group['group'],item['configuration_id'],family))
                prompts.append(prompt)
    started=monotonic()
    raw,prob=forward(model,tokenizer,prompts)
    records=[dict(group=g,configuration_id=c,wording=f,logits=a.tolist(),probabilities=p.tolist())
             for (g,c,f),a,p in zip(meta,raw,prob,strict=True)]
    destination.mkdir(exist_ok=True,parents=True)
    with gzip.GzipFile(filename=archive,mode='wb',mtime=0) as handle:
        handle.write(json.dumps(records,separators=(',',':'),allow_nan=False).encode())
    complete=dict(key=key,protocol_sha256=protocol_sha,checkpoint_sha256=plan['checkpoints'][key],
                  source_sha256=expected_source,sha256=hashfile(archive),rows=len(records),
                  gpu=torch.cuda.get_device_name(0),seconds=monotonic()-started)
    write_json(receipt,complete)
    volume.commit()
    return complete


@app.local_entrypoint()
def run():
    from .corpus import file_hash,write_json
    from .original_frozen_preflight import ROOT,read
    from .original_frozen_score import REMOTE

    target=ROOT/'confirmation'
    lock=target/'protocol.json'
    digest=file_hash(lock)
    source=file_hash(Path(__file__))
    checked=read(lock)['checkpoints']
    keys=[key for key in checked if '/25m/E/' not in key]
    calls={key:logits.spawn(digest,key,source) for key in keys}

    def receive(key):
        row=calls[key].get()
        assert row['checkpoint_sha256']==checked[key] and row['protocol_sha256']==digest
        destination=target/'logits'/key/'logits.json.gz'
        destination.parent.mkdir(exist_ok=True,parents=True)
        with destination.open('wb') as handle:
            for part in volume.read_file(f'{REMOTE}/{digest[:16]}/logits/{key}/{destination.name}'):
                handle.write(part)
        assert row['sha256']==file_hash(destination)
        write_json(destination.parent/'receipt.json', row | {'call_id':calls[key].object_id})

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(receive,keys))
