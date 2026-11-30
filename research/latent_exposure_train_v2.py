"""Matched forward-only coherent, disrupted, and remapped exposure on H100."""

import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
import sys
import tarfile
import time

import modal

from .second_round_wiring_modal import immutable_image, volume


APP='rse-latent-structural-exposure-v2'
REMOTE='/latent-learning-program-v1/exposure-v2'
app=modal.App(APP)
scale_app=modal.App('rse-latent-exposure-scale-v1')
image=immutable_image()


def records(archive,name):
    with tarfile.open(archive) as bundle:
        return [json.loads(line) for line in bundle.extractfile(name)]


def body_rows(archive,tokenizer,seed,per_value):
    from research.second_round_data import graph_from_json,query,table_for

    from research.second_round_prefix_control import example

    table=table_for('synthetic')
    pool=records(archive,'train.jsonl')
    Random(f'{seed}/forward-pool').shuffle(pool)
    seen=set()
    accepted=Counter()
    labels=[]
    prompts=[]
    auxiliary=[]
    child_inputs=[]
    strata=defaultdict(list)
    for row in pool:
        value=row['expected']
        identity=row['configuration_id']
        if identity in seen or accepted[value]>=per_value:
            continue
        device=graph_from_json(row['graph'])
        if device.execute(table)[0]!=value:
            raise ValueError('Forward target disagrees with the reference')
        strata[(device.rules,sum(device.leaves)//4)].append(len(labels))
        prompts.append(tokenizer.prompt(query(device,'synthetic',row['template_family'])))
        _,_,sites=example(device,row['template_family'],table,tokenizer,True)
        auxiliary.append(sites)
        child_inputs.append(4+device.inputs[1].index(len(device.leaves)))
        seen.add(identity)
        labels.append(value)
        accepted[value]+=1
        if len(labels)==5*per_value:
            break
    if set(accepted.values())!={per_value} or len(accepted)!=5:
        raise ValueError('Balanced exposure sample unavailable')
    donor=list(range(len(labels)))
    rng=Random(f'{seed}/within-stratum-permutation')
    for indices in strata.values():
        shuffled=indices.copy()
        rng.shuffle(shuffled)
        for i,j in zip(indices,shuffled,strict=True):
            donor[i]=j
        if Counter(labels[donor[i]] for i in indices)!=Counter(labels[i] for i in indices):
            raise ValueError('Local label marginals changed')
    scrambled=[labels[i] for i in donor]
    alternatives={'coherent':labels,'disrupted':scrambled,'remapped':[(v+1)%5 for v in labels]}
    alternate_aux={arm:[] for arm in alternatives}
    for i,sites in enumerate(auxiliary):
        alternate_aux['coherent'].append(sites)
        for arm in ('disrupted','remapped'):
            modified=[]
            for j,(position,target,weight) in enumerate(sites):
                if arm=='disrupted' and j in (0,child_inputs[i]):
                    target=auxiliary[donor[i]][0][1]
                if j==3:
                    target=alternatives[arm][i]
                modified.append((position,target,weight))
            alternate_aux[arm].append(modified)
    audit={'candidate_record_count':len(labels),'shared_document_ids_sha256':sha256(
           '\n'.join(sorted(seen)).encode()).hexdigest(),'observed_label_frequencies':dict(accepted),
           'disrupted_changed_targets':sum(a!=b for a,b in zip(labels,scrambled,strict=True)),
           'within_stratum_marginals_matched':True}
    return prompts,alternatives,alternate_aux,audit


def train_checkpoint(protocol_hash,arm,seed):
    import torch
    from torch.nn import functional as F

    sys.path.insert(0,'/opt/second-round')
    from research.corpus import file_hash,write_json
    from research.model import ModelConfig
    from research.second_round_data import graph_from_json,query
    from research.second_round_precision_probe import score_fp32
    from research.second_round_train import Tokenizer,tensor_sha
    from research.train import SCALES,TrainConfig,initialize

    volume.reload()
    root=Path('/rse')/REMOTE.lstrip('/')/protocol_hash[:16]
    lock=root/'run_protocol.json'
    if file_hash(lock)!=protocol_hash:
        raise ValueError('Training lock changed')
    p=json.loads(lock.read_text())
    if [arm,seed] not in p['jobs']:
        raise ValueError('Unregistered structural-exposure cell')
    for name,digest in p['sources'].items():
        if file_hash(Path('/opt/second-round/research')/name)!=digest:
            raise ValueError(f'Registered source changed: {name}')
    out=root/'runs'/f'{arm}-{seed}'
    if (out/'receipt.json').is_file():
        return json.loads((out/'receipt.json').read_text())
    parent=Path('/rse/second-round-execution-v1/confirmation')/p['parent_protocol_sha256'][:16]
    scale=p.get('scale_millions',25)
    warmup=parent/'warmup/synthetic'/f'{scale}m'/str(seed)/'model.pt'
    archive=parent/'inputs/synthetic/training.tar.gz'
    development=Path('/rse/second-round-execution-v1/wiring-revision/inputs/synthetic.tar.gz')
    if (file_hash(warmup)!=p['warmups'][str(seed)] or file_hash(archive)!=p['training_archive_sha256'] or
            file_hash(development)!=p['forward_development_archive_sha256']):
        raise ValueError('An input or initialization changed')
    tokenizer=Tokenizer()
    prompts,answers,auxiliary,audit=body_rows(archive,tokenizer,seed,p['rows_per_value'])
    primitive=records(archive,'primitives.jsonl')
    prim=[(tokenizer.prompt(r['lookup_prompt']),r['expected'],()) for r in primitive]
    body=list(zip(prompts,answers[arm],auxiliary[arm],strict=True))
    development_rows=[m for group in records(development,'development-rewiring.jsonl') for m in group['members']]
    dev_prompts=[query(graph_from_json(r['graph']),'synthetic',r['template_family']) for r in development_rows]
    gold=torch.tensor([r['expected'] for r in development_rows])
    target=(gold+1)%5 if arm=='remapped' else gold
    device=torch.device('cuda')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    width,layers,heads=SCALES[scale]
    model_config={'vocabulary':len(tokenizer.vocabulary),'context':384,'width':width,'layers':layers,'heads':heads}
    settings=TrainConfig(seed=seed,batch=p['batch'],steps=p['steps'],warmup_steps=128,learning_rate=.00023)
    model,optimizer=initialize(ModelConfig(**model_config),settings,device)
    model.load_state_dict(torch.load(warmup,map_location='cpu',weights_only=True))
    initial=tensor_sha(model)
    digits=tokenizer.answer_ids(device)
    rng=Random(f'common-forward-training/{seed}')
    log=[]
    tokens=0
    auxiliary_count=0
    start=time.monotonic()
    for step in range(settings.steps):
        batch=rng.choices(body,k=settings.batch-p['primitive_per_step'])+rng.choices(prim,k=p['primitive_per_step'])
        inputs,labels,local=zip(*batch)
        auxiliary_rows=[(i,site,value,weight) for i,targets in enumerate(local) for site,value,weight in targets]
        auxiliary_count+=len(auxiliary_rows)
        ids,local_sites,local_labels=torch.tensor([r[:3] for r in auxiliary_rows],device=device).T
        weights=torch.tensor([r[3] for r in auxiliary_rows],device=device)
        span=max(map(len,inputs))
        matrix=torch.tensor([item+(0,)*(span-len(item)) for item in inputs],device=device)
        positions=torch.tensor([len(seq)-1 for seq in inputs],device=device)
        labels=torch.tensor(labels,device=device)
        tokens+=sum(map(len,inputs))
        for group in optimizer.param_groups:
            group['lr']=settings.rate(step)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            hidden=model.hidden(matrix)
        head=model.token.weight.index_select(0,digits).float()
        logits=F.linear(hidden[torch.arange(len(batch),device=device),positions].float(),head)
        local_logits=F.linear(hidden[ids,local_sites].float(),head)
        local_loss=(F.cross_entropy(local_logits,local_labels,reduction='none')*weights).sum()/weights.sum()
        loss=F.cross_entropy(logits,labels)+.45*local_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
        if (step+1)%250==0 or step+1==settings.steps:
            model.eval()
            probabilities,_=score_fp32(model,tokenizer,dev_prompts)
            guess=probabilities.argmax(-1)
            log.append({'step':step+1,'loss':loss.item(),'native_forward_accuracy':float((guess==gold).float().mean()),
                        'training_world_forward_accuracy':float((guess==target).float().mean()),'input_tokens':tokens})
            model.train()
    torch.cuda.synchronize()
    out.mkdir(parents=True,exist_ok=True)
    model_path=out/'model.pt'
    torch.save(model.state_dict(),model_path)
    audit.update({'input_tokens':tokens,'loss_bearing_targets':settings.steps*settings.batch,
                  'auxiliary_value_targets':auxiliary_count,'primitive_targets':settings.steps*p['primitive_per_step'],'optimizer_updates':settings.steps,
                  'initialization_tensor_sha256':initial})
    write_json(out/'exposure_audit.json',audit)
    write_json(out/'forward_curve.json',log)
    write_json(out/'run.json',{'seed':seed,'arm':arm,'model':model_config,'checkpoint_sha256':file_hash(model_path),
                               'training_gpu_seconds':time.monotonic()-start})
    receipt={'state':'trained','key':f'{arm}-{seed}','protocol_sha256':protocol_hash,
             'files':{f.name:file_hash(f) for f in out.iterdir() if f.is_file()}}
    write_json(out/'receipt.json',receipt)
    volume.commit()
    return receipt


@app.function(image=image,gpu='H100!',cpu=8,memory=24576,timeout=1800,max_containers=6,volumes={'/rse':volume})
def train(protocol_hash,arm,seed):
    return train_checkpoint(protocol_hash,arm,seed)


@scale_app.function(image=image,gpu='H100!',cpu=8,memory=24576,timeout=2400,max_containers=8,volumes={'/rse':volume})
def train_at_scale(protocol_hash,arm,seed):
    return train_checkpoint(protocol_hash,arm,seed)
