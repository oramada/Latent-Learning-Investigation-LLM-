"""Shared synthetic initialization from single-operation training only."""

from random import Random
import time

import torch
from torch.nn import functional as F

from .corpus import file_hash, write_json
from .model import ModelConfig
from .second_round_data import TEMPLATES, graph_from_json, query
from .second_round_prefix_control import single_gate_examples
from .second_round_train import Tokenizer, rows, tensor_sha
from .train import SCALES, TrainConfig, hardware, initialize


def train_warmup(data, output, scale, seed, steps, *, initial_checkpoint=None):
    """Reproduce the single-operation prefix of the qualified scale-control schedule."""
    if not 0 < steps < 13000:
        raise ValueError('invalid one-operation warmup length')
    device = torch.device('cuda')
    tokenizer = Tokenizer()
    width,layers,heads = SCALES[int(scale.removesuffix('m'))]
    dimensions = {'width':width,'layers':layers,'heads':heads,'context':384,'vocabulary':len(tokenizer.vocabulary)}
    settings = TrainConfig(seed=seed,batch=128,steps=13000,checkpoint_every=13000,
                           warmup_steps=256,learning_rate=.00023 if initial_checkpoint is None else .00018)
    torch.set_num_threads(2)
    model,optimizer = initialize(ModelConfig(**dimensions),settings,device)
    if initial_checkpoint is not None:
        model.load_state_dict(torch.load(initial_checkpoint,map_location='cpu',weights_only=True))
    initial = tensor_sha(model)
    singles = single_gate_examples(tokenizer,seed)
    primitive = []
    for record in rows(data/'primitives.jsonl'):
        graph = graph_from_json(record['graph'])
        if len(graph.rules)!=1:
            raise ValueError('shared warmup accepts only single-operation primitive records')
        prompts = [record['lookup_prompt'],*(query(graph,'synthetic',style) for style in TEMPLATES['train'])]
        primitive.extend((tokenizer.prompt(prompt),record['expected']) for prompt in prompts)
    digits = tokenizer.answer_ids(device)
    train_rng = Random(seed)
    start = time.monotonic()
    counts = dict(input_tokens=0,primitive=0,single_gate=0,paired_devices=0,traced_devices=0,
                  node_value_targets=0,source_value_targets=0)
    output.mkdir(parents=True,exist_ok=False)
    for step in range(steps):
        prompts,labels,auxiliary = [],[],[]
        for i,(variants,value,sites) in enumerate(train_rng.choices(singles,k=104)):
            prompts.append(variants[0][:-2])
            labels.append(value)
            auxiliary.extend((i,position,target,weight) for position,target,weight in sites)
        for prompt,value in train_rng.choices(primitive,k=24):
            prompts.append(prompt)
            labels.append(value)
        span = max(map(len,prompts))
        if span > dimensions['context']:
            raise ValueError('would truncate a warmup prompt')
        matrix = torch.tensor([item+(0,)*(span-len(item)) for item in prompts],device=device)
        final_sites = torch.tensor([len(item)-1 for item in prompts],device=device)
        target = torch.tensor(labels,device=device)
        ids,sites,values = torch.tensor([row[:3] for row in auxiliary],device=device).T
        weights = torch.tensor([row[3] for row in auxiliary],device=device)
        for group in optimizer.param_groups:
            group['lr'] = settings.rate(step)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            hidden = model.hidden(matrix)
        digits_weight = model.token.weight.index_select(0,digits).float()
        final = F.linear(hidden[torch.arange(len(prompts),device=device),final_sites].float(),digits_weight)
        probe = F.linear(hidden[ids,sites].float(),digits_weight)
        auxiliary_loss = (F.cross_entropy(probe,values,reduction='none')*weights).sum()/weights.sum()
        loss = F.cross_entropy(final,target)+.45*auxiliary_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
        counts['input_tokens'] += sum(map(len,prompts))
        counts['primitive'] += 24
        counts['single_gate'] += 104
        counts['node_value_targets'] += 104
        counts['source_value_targets'] += 208
        if (step+1)%1000==0:
            print(f'{scale}/{seed} common warmup step {step+1}/{steps}: loss={loss.item():.6f}',flush=True)
    torch.cuda.synchronize()
    checkpoint = output/'model.pt'
    torch.save(model.state_dict(),checkpoint)
    report = {'seed':seed,'scale':scale,'steps':steps,'counts':counts,'model':dimensions,
              'initialization_sha256':initial,'checkpoint_sha256':file_hash(checkpoint),
              'training_manifest_sha256':file_hash(data/'manifest.json'),
              'training_seconds':time.monotonic()-start,'hardware':hardware(device),
              'peak_bytes':torch.cuda.max_memory_allocated()}
    if initial_checkpoint is not None:
        report['parent_checkpoint_sha256'] = file_hash(initial_checkpoint)
    write_json(output/'run.json',report)
    return report
