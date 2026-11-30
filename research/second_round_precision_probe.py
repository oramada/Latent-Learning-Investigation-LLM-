"""Measure whether rounded likelihoods obscure the complete-prompt pilot outcomes."""

import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

import modal

from .second_round_wiring_modal import hashfile, image, volume


app = modal.App('rse-second-round-precision-probe')


def score_fp32(model,tokenizer,prompts,batch=96):
    import torch
    from torch.nn import functional as F

    device = next(model.parameters()).device
    outputs,features = [],[]
    with torch.inference_mode():
        for start in range(0,len(prompts),batch):
            chunk = [tokenizer.prompt(text) for text in prompts[start:start+batch]]
            width = max(map(len,chunk))
            if width>model.config.context:
                raise ValueError('FP32 prompt exceeded the locked context')
            ids = torch.tensor([item+(0,)*(width-len(item)) for item in chunk],device=device)
            last = torch.tensor([len(item)-1 for item in chunk],device=device)
            hidden = model.hidden(ids)[torch.arange(len(chunk),device=device),last].float()
            logits = F.linear(hidden,model.token.weight.index_select(0,tokenizer.answer_ids(device)).float())
            outputs.append(logits.softmax(-1).cpu())
            features.append(F.normalize(hidden,dim=-1).cpu())
    return torch.cat(outputs),torch.cat(features)


def development_scores(archive,checkpoint,spec,environment,output):
    import torch
    from research.corpus import write_json
    from research.model import Decoder, ModelConfig
    from research.second_round_eval import evaluate
    from research.second_round_train import Tokenizer

    torch.set_float32_matmul_precision('highest')
    model = Decoder(ModelConfig(**spec['model'])).cuda().eval()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        inputs = work/'inputs'
        inputs.mkdir()
        with tarfile.open(archive) as items:
            if any('confirmation' in entry.name or not entry.isfile() for entry in items.getmembers()):
                raise ValueError('sensitivity probe accepts development inputs only')
            items.extractall(inputs,filter='data')
        summary = evaluate(model,Tokenizer(),inputs,environment,work/'evaluation',scorer=score_fp32)
        summary['score_precision'] = 'FP32 model, five-value logit projection, and readout'
        summary['checkpoint_sha256'] = spec['checkpoint_sha256']
        summary['training_manifest_sha256'] = spec['benchmark_sha256']
        write_json(work/'evaluation'/'summary.json',summary)
        shutil.copytree(work/'evaluation',output,dirs_exist_ok=True)
    return summary


@app.function(image=image,cpu=6,memory=24576,gpu='H100!',timeout=900,max_containers=4,volumes={'/rse':volume})
def rescore(pilot_sha,development_archive_sha,arm,seed,checkpoint_sha):
    sys.path.insert(0,'/opt/second-round')
    from research.corpus import write_json

    if arm not in ('A','E') or seed not in (2731,4817):
        raise ValueError('registered development comparison only')
    volume.reload()
    stage = Path('/rse/second-round-execution-v1/wiring-revision')
    base = stage/f'expanded-pilot/{pilot_sha[:12]}/synthetic/{arm}-{seed}'
    plan = json.loads((base/'manifest.json').read_text())
    if plan['plan_sha256']!=pilot_sha or plan['files']['training/model.pt']!=checkpoint_sha:
        raise ValueError('attempted to rescore a different pilot checkpoint')
    archive = stage/'inputs/synthetic.tar.gz'
    checkpoint = base/'training/model.pt'
    if hashfile(archive)!=development_archive_sha or hashfile(checkpoint)!=checkpoint_sha:
        raise ValueError('development archive or exact checkpoint changed')
    output = stage/f'precision-probe/{pilot_sha[:12]}/{arm}-{seed}'
    receipt_path = output/'manifest.json'
    if receipt_path.exists():
        return json.loads(receipt_path.read_text())
    spec = json.loads((base/'training/run.json').read_text())
    if spec['seed']!=seed or spec['arm']!=arm or spec['checkpoint_sha256']!=checkpoint_sha:
        raise ValueError('pilot run record changed')
    summary = development_scores(archive,checkpoint,spec,'synthetic',output)
    receipt = {'checkpoint_sha256':checkpoint_sha,'pilot_sha256':pilot_sha,'state':'rescored',
               'composition':summary['composition'],'strict_readout':summary['diagnosis']['readout']['group_accuracy'],
               'files':{path.name:hashfile(path) for path in output.iterdir() if path.is_file()}}
    write_json(receipt_path,receipt)
    volume.commit()
    return receipt


@app.function(image=image,cpu=6,memory=24576,gpu='H100!',timeout=900,max_containers=3,volumes={'/rse':volume})
def qualify_precision(label,development_archive_sha,qualification_sha):
    sys.path.insert(0,'/opt/second-round')
    from research.corpus import write_json

    volume.reload()
    root = Path('/rse/second-round-execution-v1')
    stage = root/'wiring-revision'
    paths = {'synthetic-100m':(stage/'scale-control/synthetic-6421','synthetic'),
             'synthetic-25m':(stage/'scale-control-small/synthetic-6421','synthetic'),
             'authored-text-25m':(root/'wiring-control/authored-text/dense-6341','authored-text')}
    base,environment = paths[label]
    if hashfile(base/'evaluation/summary.json')!=qualification_sha:
        raise ValueError('old qualification input changed')
    source = base/'training' if environment=='authored-text' else base
    spec = json.loads((source/'run.json').read_text())
    archive = stage/'inputs'/f'{environment}.tar.gz'
    checkpoint = source/'model.pt'
    if hashfile(archive)!=development_archive_sha or hashfile(checkpoint)!=spec['checkpoint_sha256']:
        raise ValueError('qualification archive or checkpoint changed')
    output = stage/'precision-controls'/label
    receipt_path = output/'manifest.json'
    if receipt_path.exists():
        return json.loads(receipt_path.read_text())
    summary = development_scores(archive,checkpoint,spec,environment,output)
    receipt = {'state':'rescored','checkpoint_sha256':spec['checkpoint_sha256'],'label':label,
               'gate':summary['development_gate'],'files':{path.name:hashfile(path) for path in output.iterdir() if path.is_file()}}
    write_json(receipt_path,receipt)
    volume.commit()
    return receipt
