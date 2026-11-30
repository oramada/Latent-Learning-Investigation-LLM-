"""Evaluate later objectives with the matched frozen readout interface."""

import json
from pathlib import Path
import sys

import modal

from .latent_diagnosis_modal import evaluate, image, read_verified, volume

APP = 'rse-latent-exposure-readout-v1'
REMOTE = '/latent-learning-program-v1/exposure-readout'
app = modal.App(APP)


def features(groups,wording,model,tokenizer,convention_offset=0):
    import torch
    from torch.nn import functional as F
    from research.second_round_precision_probe import score_fp32
    from research.latent_diagnosis_modal import WIDTH

    cases,prompts,observed,before,reference=[],[],[],[],[]
    for group in groups:
        for member in group['members']:
            cases.append({'group':group['group'],'configuration_id':member['configuration_id'],
                          'motif':group['motif'],'template':group['templates'][wording],
                          'family':group['rule_family'],'answer':member['expected_candidate']})
            prompts.extend(candidate['prompts'][wording] for candidate in member['candidates'])
            reference.append([float(c['expected']==group['observed']) for c in member['candidates']])
            observed.extend([group['observed']]*3)
            before.extend([group['before']]*3)
    probabilities,hidden=score_fp32(model,tokenizer,prompts)
    observed_index=torch.tensor(observed)
    native=probabilities[torch.arange(len(prompts)),(observed_index+convention_offset)%5]
    raw=torch.cat((hidden,native[:,None],F.one_hot(observed_index,5).float(),
                   F.one_hot(torch.tensor(before),5).float()),dim=-1)
    projection=torch.randn(raw.shape[1],WIDTH,generator=torch.Generator().manual_seed(6971))/WIDTH**.5
    return cases,{'frozen':F.normalize((raw@projection).reshape(len(cases),3,WIDTH),dim=-1)},torch.tensor(reference),{}


def run_readout(lock_hash,key):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    sys.path.insert(0,'/opt/second-round')
    from research.corpus import file_hash,write_json
    from research.model import Decoder,ModelConfig
    from research.second_round_train import Tokenizer,rows

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    volume.reload()
    root=Path('/rse')/REMOTE.lstrip('/')/lock_hash[:16]
    plan=read_verified(root/'run_protocol.json',lock_hash)
    for name,digest in plan['sources'].items():
        if file_hash(Path('/opt/second-round/research')/name)!=digest:
            raise ValueError(f'Readout source changed {name}')
    checkpoint=plan['checkpoints'][key]
    path=Path('/rse')/checkpoint['path']
    if file_hash(path)!=checkpoint['sha256']:
        raise ValueError('Training checkpoint changed')
    result=root/key/'receipt.json'
    if result.exists():
        return json.loads(result.read_text())
    torch.manual_seed(checkpoint['seed'])
    model=Decoder(ModelConfig(**checkpoint['model'])).cuda().eval()
    if not checkpoint.get('untrained'):
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    tokenizer=Tokenizer()
    prediction=[]
    for task,splits in plan['tasks'].items():
        view={}
        for split,panel in splits.items():
            entry=plan['panels'][panel]
            path=root/entry['file']
            if file_hash(path)!=entry['sha256']:
                raise ValueError('A diagnostic configuration file changed')
            groups=rows(path)
            for wording in ('familiar',) if split in ('fit','validation') else ('familiar','unfamiliar'):
                view[split,wording]=features(groups,wording,model,tokenizer,plan.get('convention_offset',0))
        prediction.extend(row|{'objective':task,'arm':checkpoint['arm'],'seed':checkpoint['seed']}
                          for row in evaluate(view,plan['budgets'],['frozen']))
    result.parent.mkdir(parents=True,exist_ok=True)
    raw=result.parent/'predictions.parquet'
    pq.write_table(pa.Table.from_pylist(prediction),raw,compression='zstd')
    receipt={'key':key,'state':'scored','protocol_sha256':lock_hash,'checkpoint_sha256':checkpoint['sha256'],
             'predictions_sha256':file_hash(raw),'rows':len(prediction)}
    write_json(result,receipt)
    volume.commit()
    return receipt


@app.function(image=image,gpu='H100!',cpu=6,memory=24576,timeout=1200,max_containers=8,volumes={'/rse':volume})
def run(lock_hash,key):
    return run_readout(lock_hash,key)


convention_app=modal.App('rse-frozen-learner-remap-v1')


@convention_app.function(image=image,gpu='H100!',cpu=6,memory=24576,timeout=1200,max_containers=8,
                         volumes={'/rse':volume})
def score_corrected(lock_hash,key):
    return run_readout(lock_hash,key)
