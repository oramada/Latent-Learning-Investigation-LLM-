"""Development-only dense curriculum after diagnosing one-step and two-node errors."""

import json
from pathlib import Path
from random import Random
import time

import torch
from torch.nn import functional as F

from .corpus import canonical_json, file_hash, write_json
from .model import ModelConfig
from .second_round_data import ALPHABET, Graph, TEMPLATES, query, table_for
from .second_round_train import (ANNOTATION_END, ANNOTATION_START, ANSWER_MARKER, Tokenizer,
                                 prepare_documents, record, tensor_sha)
from .train import TrainConfig, hardware, initialize, synchronize


STAGES=(('primitives',900),('two_node',2000),('three_node',4000))
ANSWER_WEIGHT=24.0
DENSE_SEED=6320


def weighted_update(model,optimizer,matrix,tokenizer,lr):
    for group in optimizer.param_groups:
        group['lr']=lr
    optimizer.zero_grad(set_to_none=True)
    prefix=matrix[:,:-1]
    target=matrix[:,1:]
    output=tokenizer.lookup['output']
    colon=tokenizer.lookup[':']
    digits=tokenizer.answer_ids(matrix.device)
    previous=F.pad(prefix[:,:-1],(1,0))
    observed=(prefix==output)|((prefix==colon)&(previous==output))
    answers=observed & torch.isin(target,digits)
    mask=(target!=0).float()
    weights=mask+answers.float()*(ANSWER_WEIGHT-1)
    with torch.autocast(matrix.device.type,dtype=torch.bfloat16):
        logits=model(prefix)
        losses=F.cross_entropy(logits.flatten(0,1),target.reshape(-1),reduction='none').view_as(target)
        loss=(losses*weights).sum()/weights.sum()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
    optimizer.step()
    return loss.detach(),norm.detach(),answers.sum()


def two_node_examples(environment,table,tokenizer,seed):
    rng=Random(f'{seed}/two-operation')
    examples=[]
    for _ in range(16000):
        child,root=rng.sample(range(8),2)
        values=tuple(rng.choices(ALPHABET,k=3))
        graph=Graph(values,(child,root),((0,1),(2,3) if rng.randrange(2) else (3,2)))
        style=rng.choice(TEMPLATES['train'])
        prefix=tokenizer.prompt(query(graph,environment,style).removesuffix(' Final output:'))
        suffix=tokenizer.ids((*ANSWER_MARKER,str(graph.execute(table)[0])))+(2,)
        note=tokenizer.ids((*ANNOTATION_START,
                            *(word for i in range(2) for word in record(graph,environment,table,i,'worked',32)),
                            *ANNOTATION_END))
        examples.append((prefix+suffix,prefix+note+suffix))
    return examples


def train_curriculum(directory,output,environment,seed=DENSE_SEED):
    output.mkdir(parents=True,exist_ok=False)
    tokenizer=Tokenizer()
    docs,primitives=prepare_documents(directory,environment,('dense',),tokenizer)
    two=two_node_examples(environment,table_for(environment),tokenizer,seed)
    model_config=ModelConfig(vocabulary=len(tokenizer.vocabulary),width=320,layers=6,heads=5,context=384)
    model_shape={key:getattr(model_config,key) for key in ('vocabulary','width','layers','heads','context')}
    steps=sum(n for _,n in STAGES)
    settings=TrainConfig(seed=seed,batch=96,steps=steps,checkpoint_every=steps,learning_rate=.0006,warmup_steps=64)
    device=torch.device('cuda')
    torch.set_num_threads(2)
    model,optimizer=initialize(model_config,settings,device)
    initial=tensor_sha(model)
    rng=Random(f'{seed}/curriculum-stream')
    total=answers_total=step=0
    clock=time.monotonic()
    audit={}
    with (output/'training.jsonl').open('w') as log:
        for stage,n in STAGES:
            stage_counts={'loss_tokens':0,'emphasized_targets':0,'updates':n,'primitive_examples':0,
                          'two_node_examples':0,'three_node_examples':0}
            for _ in range(n):
                if stage=='primitives':
                    batch=rng.choices(primitives,k=96)
                    stage_counts['primitive_examples']+=96
                else:
                    prim_count=24 if stage=='two_node' else 12
                    two_count=72 if stage=='two_node' else 12
                    batch=rng.choices(primitives,k=prim_count)
                    batch.extend(d[rng.randrange(2)] for d in rng.choices(two,k=two_count))
                    remaining=96-len(batch)
                    for received in rng.choices(docs,k=remaining):
                        batch.append(received[3]['worked' if rng.randrange(2) else 'plain'])
                    stage_counts['primitive_examples']+=prim_count
                    stage_counts['two_node_examples']+=two_count
                    stage_counts['three_node_examples']+=remaining
                width=max(map(len,batch))
                if width>model_config.context:
                    raise ValueError('curriculum would truncate examples')
                matrix=torch.tensor([line+(0,)*(width-len(line)) for line in batch],device=device)
                loss,norm,answers=weighted_update(model,optimizer,matrix,tokenizer,settings.rate(step))
                loss_tokens=sum(len(line)-1 for line in batch)
                n_answers=int(answers)
                stage_counts['loss_tokens']+=loss_tokens
                stage_counts['emphasized_targets']+=n_answers
                total+=loss_tokens
                answers_total+=n_answers
                step+=1
                if step==1 or step%100==0 or step==steps:
                    log.write(canonical_json({'step':step,'stage':stage,'loss':loss.item(),
                                              'gradient_norm':norm.item(),'loss_tokens':total,
                                              'emphasized_targets':answers_total,
                                              'elapsed_seconds':time.monotonic()-clock})+'\n')
                    log.flush()
            audit[stage]=stage_counts
            print(f'{environment} curriculum {stage} complete',flush=True)
    synchronize(device)
    torch.save(model.state_dict(),output/'model.pt')
    write_json(output/'training-audit.json',audit)
    info={'recipe':'answer-and-intermediate-weighted dense curriculum',
          'answer_and_intermediate_target_weight':ANSWER_WEIGHT,'environment':environment,'arm':'dense',
          'seed':seed,'model':model_shape,'initialization_sha256':initial,
          'benchmark_sha256':file_hash(directory/'manifest.json'),'hardware':hardware(device),'steps':steps,
          'total_loss_tokens':total,'emphasized_targets':answers_total,'training_seconds':time.monotonic()-clock,
          'peak_bytes':torch.cuda.max_memory_allocated(),'checkpoint_sha256':file_hash(output/'model.pt'),
          'training_log_sha256':file_hash(output/'training.jsonl')}
    write_json(output/'run.json',info)
    return model.eval(),tokenizer
