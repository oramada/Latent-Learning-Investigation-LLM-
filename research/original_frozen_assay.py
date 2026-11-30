"""Modal worker for locked original-checkpoint probes, interventions, and repair."""

import gzip
import json
from pathlib import Path
import sys

import modal

from .original_frozen_score import image, load_original, read_run, require, volume
from .second_round_wiring_modal import hashfile

APP = 'rse-original-frozen-device-assay-v1'
app = modal.App(APP)


@app.function(image=image, gpu='H100!', cpu=6, memory=24576, timeout=1800, max_containers=8,
              volumes={'/rse':volume})
def assay(protocol_sha, key):
    sys.path.insert(0,'/opt/second-round')
    import torch

    from research.corpus import write_json
    from research.original_frozen_localize import analyze_key
    from research.second_round_train import Tokenizer, rows

    torch.set_num_threads(2)
    root, plan = read_run(protocol_sha)
    destination = root / 'assay-runs' / key
    path = destination / 'results.json.gz'
    receipt = destination / 'receipt.json'
    if receipt.exists():
        archived = json.loads(receipt.read_text())
        require(path, archived['predictions_sha256'])
        return archived
    model, _ = load_original(plan,key)
    tokenizer = Tokenizer()
    fit = plan['fit']
    panel = plan['panel']
    fit_rows = rows(require(root / fit['file'],fit['sha256']))[:plan['fit_budget_pairs']]
    held = rows(require(root / panel['file'],panel['sha256']))
    development = plan['mode']=='development'
    scale=key.split('/')[1]
    configuration = plan if development else plan | plan['scales'][scale]
    result = analyze_key(model,tokenizer,fit_rows,held,configuration,int(key.split('/')[-1]),development)
    destination.mkdir(parents=True,exist_ok=True)
    with gzip.GzipFile(filename=path,mode='wb',mtime=0) as handle:
        handle.write(json.dumps(result,separators=(',',':'),allow_nan=False).encode())
    report = dict(key=key, state='scored', protocol_sha256=protocol_sha, checkpoint_sha256=plan['checkpoints'][key],
                  panel_sha256=panel['sha256'], fit_sha256=fit['sha256'], predictions_sha256=hashfile(path),
                  gpu=torch.cuda.get_device_name(0), measured_seconds=result['seconds'],
                  counts={k:len(result[k]) for k in ('predictions','probes','interventions')})
    write_json(receipt,report)
    volume.commit()
    return report
