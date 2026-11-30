"""Run the frozen-representation pilots on Modal."""

import json
import math
from pathlib import Path
import sys
from time import monotonic

import modal

from .second_round_wiring_modal import immutable_image,volume

APP='rse-frozen-twin-pilot-v1'
REMOTE='/frozen-learner-neurips-v1'
app=modal.App(APP)
structured_app=modal.App('rse-frozen-twin-structured-v1')
image=immutable_image().pip_install('scikit-learn==1.6.1','pyarrow==19.0.1')


def immutable(path,digest):
    from research.corpus import file_hash

    if file_hash(path)!=digest:
        raise ValueError(f'Locked input changed: {path}')
    return path


def train_checkpoint(protocol_sha,domain,seed):
    import torch

    sys.path.insert(0,'/opt/second-round')
    from research.corpus import file_hash,write_json
    from research.frozen_learner import inputs_for,train,validation_accuracy

    volume.reload()
    root=Path('/rse')/REMOTE.lstrip('/')/protocol_sha[:16]
    plan=json.loads(immutable(root/'run_protocol.json',protocol_sha).read_text())
    if [domain,seed] not in plan['jobs']:
        raise ValueError('Unexpected pilot seed')
    for name,digest in plan['source_hashes'].items():
        immutable(Path('/opt/second-round/research')/name,digest)
    dest=root/f'{domain}-{seed}'
    if (dest/'receipt.json').is_file():
        return json.loads((dest/'receipt.json').read_text())
    settings=plan['learner'][domain]
    started=monotonic()
    sets=[]
    for phase in ('train','dev'):
        name=f'{domain}-{phase}'
        file=immutable(root/f'{name}.jsonl',plan['data'][name]['sha256'])
        rows=[json.loads(line) for line in file.open()]
        sets.append(inputs_for(rows,domain))
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(2)
    device=torch.device('cuda')
    model,curve,parameters=train(domain,seed,sets[0][0],sets[1][0],device=device,**settings)
    torch.cuda.synchronize()
    seconds=monotonic()-started
    values=validation_accuracy(model,[v.to(device) for v in sets[1][0]])
    by_condition={}
    for arm in ('ambiguous','informative'):
        ids=[i for i,(_,condition,_) in enumerate(sets[1][1]) if condition==arm]
        acc,nll=values[ids].mean((0,1)).tolist()
        by_condition[arm]={'accuracy':acc,'nll':nll,'records':len(ids),
                           'observation_targets':int(values.shape[1])*len(ids)}
    dest.mkdir(exist_ok=True,parents=True)
    torch.save(model.state_dict(),dest/'model.pt')
    output={'domain':domain,'seed':seed,'parameter_count':parameters,'curve':curve,
            'forward_dev':by_condition,'gpu_seconds':seconds,'gpu':torch.cuda.get_device_name(0),
            'settings':settings,'train_examples':len(sets[0][1]),
            'total_exposure_records':settings['steps']*settings['batch']*(8 if domain=='device' else 48),
            'development_items':[{'pair':r[0],'evidence':r[1],'twin':r[2],
                                  'forward_correct':int(values[i,:,0].sum()),'forward_trials':len(values[i])}
                                 for i,r in enumerate(sets[1][1])]}
    write_json(dest/'training.json',output)
    receipt={'protocol_sha256':protocol_sha,'domain':domain,'seed':seed,'state':'trained',
              'checkpoint_sha256':file_hash(dest/'model.pt'),'training_sha256':file_hash(dest/'training.json')}
    write_json(dest/'receipt.json',receipt)
    volume.commit()
    return receipt


@app.function(image=image,gpu='H100!',cpu=6,memory=24576,timeout=1800,max_containers=6,
              volumes={'/rse':volume})
def train(protocol_sha,domain,seed):
    return train_checkpoint(protocol_sha,domain,seed)


@structured_app.function(image=image,gpu='H100!',cpu=6,memory=24576,timeout=1800,max_containers=8,
                         volumes={'/rse':volume})
def train_selected(protocol_sha,domain,seed):
    return train_checkpoint(protocol_sha,domain,seed)
