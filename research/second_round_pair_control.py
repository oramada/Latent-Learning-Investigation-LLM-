"""A dense development control trained directly on output-changing wiring contrasts."""

import json
from pathlib import Path
from random import Random
import time

import torch
from torch.nn import functional as F

from .corpus import canonical_json, file_hash, write_json
from .model import ModelConfig
from .second_round_data import adjacent, graph_from_json, query, table_for
from .second_round_train import (ANNOTATION_END, ANNOTATION_START, ANSWER_MARKER, LARGE, Tokenizer,
                                 prepare_documents, record, rows, tensor_sha)
from .train import TrainConfig, hardware, initialize, synchronize


SEED=6341
STEPS=4800
PAIRS_PER_STEP=32
PRIMITIVES_PER_STEP=24
FINAL_WEIGHT=24
RANK_WEIGHT=.75


def variants(graph, environment, table, tokenizer, template):
    result=graph.execute(table)[0]
    text=query(graph,environment,template).removesuffix(' Final output:')
    start=tokenizer.prompt(text)
    end=tokenizer.ids((*ANSWER_MARKER,str(result)))+(2,)
    notes=tokenizer.ids((*ANNOTATION_START,
                         *(word for i in range(len(graph.rules)) for word in
                           record(graph,environment,table,i,'worked',32)), *ANNOTATION_END))
    return (start+end, start+notes+end),result


def training_pairs(directory, environment, tokenizer, seed):
    table=table_for(environment)
    rng=Random(f'{seed}/training-wires')
    manifest=json.loads((directory/'manifest.json').read_text())
    gate, ports=(manifest['paired_training_port'][0], [manifest['paired_training_port'][1]]) if (
        'paired_training_port' in manifest) else (0, (0, 1))
    structure=[]
    used=set()
    for row in rows(directory/'train.jsonl'):
        one=graph_from_json(row['graph'])
        if one.identifier in used:
            continue
        choices=[adjacent(one,gate,port,leaf) for port in ports
                 for leaf in range(len(one.leaves)) if leaf!=one.inputs[gate][port]]
        rng.shuffle(choices)
        expected=one.execute(table)[0]
        for two in choices:
            if two.identifier in used or two.execute(table)[0]==expected:
                continue
            style=row['template_family']
            left,y0=variants(one,environment,table,tokenizer,style)
            right,y1=variants(two,environment,table,tokenizer,style)
            structure.append(((left,right),(y0,y1)))
            used.update((one.identifier,two.identifier))
            break
    if len(structure)<2000:
        raise ValueError('insufficient paired training cases')
    return structure


def one_update(model,optimizer,batch,sizes,labels,tokenizer,rate):
    for group in optimizer.param_groups:
        group['lr']=rate
    optimizer.zero_grad(set_to_none=True)
    prompt,target=batch[:,:-1],batch[:,1:]
    output=tokenizer.lookup['output']
    colon=tokenizer.lookup[':']
    emphasized=(prompt==colon)&(F.pad(prompt[:,:-1],(1,0))==output) & torch.isin(
        target,tokenizer.answer_ids(batch.device))
    weights=(target!=0).float()+emphasized.float()*(FINAL_WEIGHT-1)
    with torch.autocast(batch.device.type,dtype=torch.bfloat16):
        logits=model(prompt)
        ce=F.cross_entropy(logits.flatten(0,1),target.reshape(-1),reduction='none').view_as(target)
        loss=(weights*ce).sum()/weights.sum()
    constrained=logits[torch.arange(len(labels),device=batch.device),sizes[:len(labels)]-3].float()
    gold=constrained.gather(-1,labels[:,None]).squeeze(-1)
    foil=constrained.gather(-1,labels.view(-1,2).flip(-1).reshape(-1,1)).squeeze(-1)
    margin=F.softplus(foil-gold).mean()
    objective=loss+RANK_WEIGHT*margin
    objective.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    optimizer.step()
    return objective.detach(),norm.detach(),margin.detach()


def train_pair_control(directory,output,environment):
    output.mkdir(parents=True,exist_ok=False)
    tokenizer=Tokenizer()
    examples=training_pairs(directory,environment,tokenizer,SEED)
    _,primitives=prepare_documents(directory,environment,('dense',),tokenizer)
    dimensions={**LARGE,'vocabulary':len(tokenizer.vocabulary)}
    model_config=ModelConfig(**dimensions)
    settings=TrainConfig(seed=SEED,batch=2*PAIRS_PER_STEP+PRIMITIVES_PER_STEP,steps=STEPS,
                         checkpoint_every=STEPS,learning_rate=.00045,warmup_steps=128)
    device=torch.device('cuda')
    torch.set_num_threads(2)
    model,optim=initialize(model_config,settings,device)
    initial=tensor_sha(model)
    rng=Random(f'{SEED}/pairs')
    total=0
    annotated=0
    started=time.monotonic()
    with (output/'training.jsonl').open('w') as log:
        for step in range(STEPS):
            batch,labels=[],[]
            for (first,second),(a,b) in rng.choices(examples,k=PAIRS_PER_STEP):
                traced=int(rng.random()<.40 and step%3!=0)
                batch.extend((first[traced],second[traced]))
                labels.extend((tokenizer.lookup[str(a)],tokenizer.lookup[str(b)]))
                annotated+=2*traced
            batch.extend(rng.choices(primitives,k=PRIMITIVES_PER_STEP))
            width=max(map(len,batch))
            if width>model_config.context:
                raise ValueError('training input would exceed context')
            ids=torch.tensor([x+(0,)*(width-len(x)) for x in batch],device=device)
            sizes=torch.tensor(list(map(len,batch)),device=device)
            target=torch.tensor(labels,device=device)
            loss,norm,ranking=one_update(model,optim,ids,sizes,target,tokenizer,settings.rate(step))
            total+=sum(len(record)-1 for record in batch)
            if step==0 or (step+1)%100==0:
                log.write(canonical_json({'step':step+1,'loss':loss.item(),'ranking_loss':ranking.item(),
                                          'gradient_norm':norm.item(),'loss_tokens':total,
                                          'elapsed_seconds':time.monotonic()-started})+'\n')
                log.flush()
            if (step+1)%1200==0:
                print(f'{environment} dense paired development step {step+1}/{STEPS}',flush=True)
    synchronize(device)
    torch.save(model.state_dict(),output/'model.pt')
    run={'environment':environment,'arm':'dense','seed':SEED,'model':dimensions,
         'benchmark_sha256':file_hash(directory/'manifest.json'),'initialization_sha256':initial,
         'hardware':hardware(device),'steps':STEPS,'total_loss_tokens':total,
         'training_seconds':time.monotonic()-started,'peak_bytes':torch.cuda.max_memory_allocated(),
         'checkpoint_sha256':file_hash(output/'model.pt'),'training_log_sha256':file_hash(output/'training.jsonl')}
    write_json(output/'run.json',run)
    write_json(output/'training-audit.json',{'eligible_training_pairs':len(examples),
                     'sampled_training_pairs':STEPS*PAIRS_PER_STEP,'traced_devices':annotated,
                     'shared_primitives':STEPS*PRIMITIVES_PER_STEP,'pair_rank_weight':RANK_WEIGHT})
    return model.eval(),tokenizer


def matched_documents(directory,environment,tokenizer,seed,*,value_focused=False):
    """Build one shared source pool with fixed loss-bearing positions across A–E."""
    table=table_for(environment)
    manifest=json.loads((directory/'manifest.json').read_text())
    gate,port=manifest['paired_training_port']
    rng=Random('matched-pair-corpus-v1')
    use=set()
    records=[]
    for row in rows(directory/'train.jsonl'):
        base=graph_from_json(row['graph'])
        if base.identifier in use:
            continue
        choices=[adjacent(base,gate,port,leaf) for leaf in range(len(base.leaves))
                 if leaf!=base.inputs[gate][port]]
        rng.shuffle(choices)
        answer=base.execute(table)[0]
        for alternate in choices:
            if alternate.identifier in use or alternate.execute(table)[0]==answer:
                continue
            pair=[]
            for graph in (base,alternate):
                template=row['template_family']
                text=query(graph,environment,template).removesuffix(' Final output:')
                prefix=tokenizer.prompt(text)
                label=tokenizer.lookup[str(graph.execute(table)[0])]
                tail=tokenizer.ids(ANSWER_MARKER)+(label,2)
                members={'plain':prefix+tail}
                blocks={arm:[record(graph,environment,table,k,mode) for k in range(len(graph.rules))]
                        for arm,mode in (('A','restatement'),('B','rule'),('C','worked'))}
                blocks['D']=blocks['C'][::-1]
                blocks['E']=blocks['C']
                for arm,sections in blocks.items():
                    ordered=(*ANNOTATION_START,*(word for section in sections for word in section),
                             *ANNOTATION_END)
                    members[arm]=prefix+tokenizer.ids(ordered)+tail
                assert len({len(members[arm]) for arm in 'ABCDE'})==1
                assert all(sequence[:len(prefix)]==prefix and sequence[-len(tail):]==tail
                           for sequence in members.values())
                assert sorted(blocks['C'])==sorted(blocks['D']) and blocks['C']!=blocks['D']
                if value_focused:
                    value = value_targets(graph,environment,table,tokenizer,template)
                    pair.append((graph.identifier,len(prefix)-1,label,members,value))
                else:
                    pair.append((graph.identifier,len(prefix)-1,label,members))
            use.update((base.identifier,alternate.identifier))
            records.append(pair)
            break
    if any(len(pair)!=2 for pair in records) or len(records)<2000:
        raise ValueError('matched pilot has insufficient training pairs')
    return records


def value_targets(graph,environment,table,tokenizer,template):
    """Shared answer/source targets and one matched, arm-specific annotation target."""
    from .second_round_prefix_control import example

    if environment!='synthetic' or len(graph.rules)!=2:
        raise ValueError('value-focused development requires the two-operation synthetic corpus')
    _, final, positions = example(graph,template,table,tokenizer,True)
    child_close, child_value, _ = positions[0]
    shared = [(positions[3][0],final,1.)]
    for node in range(2):
        for port,source in enumerate(graph.inputs[node]):
            if source<len(graph.leaves):
                shared.append(positions[3*node+port+1])
    assignment = {'A':graph.leaves[graph.inputs[0][0]],'B':table[graph.rules[0]][0][0],
                  'C':child_value,'D':child_value,'E':child_value}
    return shared,child_close,assignment


def update_values(model,optimizer,batch,lengths,labels,tokenizer,rate,auxiliary,note_bounds):
    for group in optimizer.param_groups:
        group['lr']=rate
    optimizer.zero_grad(set_to_none=True)
    width = batch.shape[1]-1
    prompt = batch[:,:-1]
    digits = tokenizer.answer_ids(batch.device)
    final_sites = torch.tensor(lengths,device=batch.device)-3
    answer = batch[torch.arange(len(lengths),device=batch.device),final_sites+1]
    expected = (answer[:,None]==digits).long().argmax(-1)
    ids,positions,targets = torch.tensor([row[:3] for row in auxiliary],device=batch.device).T
    weights = torch.tensor([row[3] for row in auxiliary],device=batch.device)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        hidden = model.hidden(prompt)
    projected = model.token.weight.index_select(0,digits).float()
    final = F.linear(hidden[torch.arange(len(lengths),device=batch.device),final_sites].float(),projected)
    nodes = F.linear(hidden[ids,positions].float(),projected)
    soft = F.cross_entropy(final,expected)
    local = (F.cross_entropy(nodes,targets,reduction='none')*weights).sum()/weights.sum()
    if note_bounds:
        notes = torch.tensor(note_bounds,device=batch.device)
        token_index = torch.arange(width,device=batch.device)
        select = (token_index>=notes[:,1,None])&(token_index<notes[:,2,None])
        record_ids,record_sites = select.nonzero(as_tuple=True)
        note_rows = notes[record_ids,0]
        record_logits = F.linear(hidden[note_rows,record_sites].float(),model.token.weight.float())
        written = F.cross_entropy(record_logits,batch[note_rows,record_sites+1])
    else:
        written = soft.new_zeros(())
    paired = final[:len(labels)]
    gold = expected[:len(labels)]
    rows = torch.arange(len(gold),device=batch.device)
    foil = gold.view(-1,2).flip(-1).reshape(-1)
    rank = F.softplus(paired[rows,foil]-paired[rows,gold]).mean()
    loss = soft+.45*local+.10*written+.40*rank
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    optimizer.step()
    return loss.detach(),norm.detach(),rank.detach()


def paired_mode(arm, epoch, index, epochs):
    if arm=='E':
        return arm if epoch<epochs//4 else 'plain'
    return arm if (epoch+index)%4==0 else 'plain'


def train_paired_arm(directory,output,environment,arm,seed,epochs=8,scale='25m',warm_start=None,value_focused=False):
    import hashlib
    from math import ceil
    from .train import SCALES

    if arm not in 'ABCDE' or len(arm)!=1 or epochs<4 or epochs%4:
        raise ValueError('paired arm needs a complete four-epoch scaffold cycle')
    output.mkdir(parents=True,exist_ok=False)
    tokenizer=Tokenizer()
    pairs=matched_documents(directory,environment,tokenizer,seed,value_focused=value_focused)
    _,primitives=prepare_documents(directory,environment,('dense',),tokenizer)
    width,layers,heads=SCALES[25 if scale=='25m' else 100]
    dimensions={'vocabulary':len(tokenizer.vocabulary),'width':width,'layers':layers,
                'heads':heads,'context':384}
    steps=epochs*ceil(len(pairs)/PAIRS_PER_STEP)
    settings=TrainConfig(seed=seed,batch=2*PAIRS_PER_STEP+PRIMITIVES_PER_STEP,steps=steps,
                         checkpoint_every=steps,learning_rate=.00023 if value_focused else .00045,warmup_steps=128)
    device=torch.device('cuda')
    torch.set_num_threads(2)
    model,optim=initialize(ModelConfig(**dimensions),settings,device)
    if warm_start is not None:
        model.load_state_dict(torch.load(warm_start,map_location='cpu',weights_only=True))
    initial=tensor_sha(model)
    rng=Random(f'{seed}/paired-base-order')
    primitive_rng=Random(f'{seed}/shared-primitive-order')
    total,primitive_tokens,primitive_encounters,step=0,0,0,0
    digest=hashlib.sha256()
    per_epoch=[]
    annotations=[0]*len(pairs)
    start_time=time.monotonic()
    with (output/'training.jsonl').open('w') as log:
        for epoch in range(epochs):
            audit={'source_tokens':0,'annotation_tokens':0,'answer_only_documents':0,'annotated_documents':0}
            if value_focused:
                audit.update(value_targets=0,auxiliary_value_targets=0)
            order=list(range(len(pairs)))
            rng.shuffle(order)
            for start in range(0,len(order),PAIRS_PER_STEP):
                batch,labels=[],[]
                auxiliary,notes=[],[]
                for index in order[start:start+PAIRS_PER_STEP]:
                    mode=paired_mode(arm,epoch,index,epochs)
                    annotations[index]+=mode!='plain'
                    for identifier,source,label,all_modes,*value in pairs[index]:
                        sequence=all_modes[mode]
                        digest.update(identifier.encode())
                        position=len(batch)
                        batch.append(sequence)
                        labels.append(label)
                        audit['source_tokens']+=source
                        audit['annotation_tokens']+=len(sequence)-len(all_modes['plain'])
                        audit['answer_only_documents' if mode=='plain' else 'annotated_documents']+=1
                        if value_focused:
                            source_targets,child,assignments=value[0]
                            auxiliary.extend((position,site,target,weight) for site,target,weight in source_targets)
                            if mode!='plain':
                                auxiliary.append((position,child,assignments[mode],1.))
                                notes.append((position,source,source+len(sequence)-len(all_modes['plain'])))
                extra=primitive_rng.choices(primitives,k=PRIMITIVES_PER_STEP)
                primitive_tokens+=(len(extra) if value_focused else sum(len(row)-1 for row in extra))
                primitive_encounters+=len(extra)
                batch.extend(extra)
                length=max(map(len,batch))
                if length>dimensions['context']:
                    raise ValueError('training input would exceed context')
                matrix=torch.tensor([row+(0,)*(length-len(row)) for row in batch],device=device)
                sizes=list(map(len,batch))
                if value_focused:
                    loss,grad,pair=update_values(model,optim,matrix,sizes,labels,tokenizer,settings.rate(step),auxiliary,notes)
                    audit['value_targets']+=len(batch)
                    audit['auxiliary_value_targets']+=len(auxiliary)
                    total+=len(batch)+len(auxiliary)+sum(last-first for _,first,last in notes)
                else:
                    loss,grad,pair=one_update(model,optim,matrix,torch.tensor(sizes,device=device),
                                              torch.tensor(labels,device=device),tokenizer,settings.rate(step))
                    total+=sum(len(row)-1 for row in batch)
                step+=1
                if step==1 or step%100==0 or step==steps:
                    log.write(canonical_json({'step':step,'epoch':epoch,'loss':loss.item(),
                              'rank_loss':pair.item(),'gradient_norm':grad.item(),
                              'loss_tokens':total,'seconds':time.monotonic()-start_time})+'\n')
                    log.flush()
            per_epoch.append(audit)
            print(f'{environment} {arm}-{seed} epoch {epoch+1}/{epochs}',flush=True)
    if step!=steps or set(annotations)!={epochs//4}:
        raise ValueError('matched training altered schedule or cumulative per-device annotation exposure')
    synchronize(device)
    torch.save(model.state_dict(),output/'model.pt')
    result={'environment':environment,'arm':arm,'seed':seed,'scale':scale,'model':dimensions,
            'steps':steps,'epochs':epochs,'hardware':hardware(device),'training_seconds':time.monotonic()-start_time,
            'peak_bytes':torch.cuda.max_memory_allocated(),'checkpoint_sha256':file_hash(output/'model.pt'),
            'training_log_sha256':file_hash(output/'training.jsonl'),'total_loss_tokens':total,
            'primitive_loss_tokens':primitive_tokens,'primitive_encounters':primitive_encounters,
            'initialization_sha256':initial,'benchmark_sha256':file_hash(directory/'manifest.json')}
    if warm_start is not None:
        result['warm_start_sha256']=file_hash(warm_start)
    if value_focused:
        result['objective']='legal final values, common visible-source targets, matched child assignment slots, and annotation token likelihood'
    write_json(output/'run.json',result)
    write_json(output/'training-audit.json',{'base_order_sha256':digest.hexdigest(),
                'training_pairs':len(pairs),'annotation_encounters_per_device':epochs//4,
                'epochs':per_epoch,'loss_tokens':total,'truncations':0})
    return model.eval(),tokenizer
