"""An independently trained, graph-structured assay control with learned primitive operators."""

from collections import defaultdict
import json
from pathlib import Path
import re
import time

import torch
from torch import nn
from torch.nn import functional as F

from .corpus import canonical_json, file_hash, write_json
from .second_round_data import (ALPHABET, GATE_NAMES, LEAF_NAMES, PORTS, Graph, graph_from_json,
                                rule_name, table_for, wiring_graph)
from .second_round_train import rows
from .train import hardware


class LearnedExecutor(nn.Module):
    """Parameterize one conditional operator distribution for each rule and input pair."""

    def __init__(self):
        super().__init__()
        self.transitions=nn.Parameter(torch.zeros((8,5,5,5)))

    def forward(self,leaves,rules,wiring):
        values=F.one_hot(leaves,num_classes=5).float()
        table=self.transitions.softmax(-1)
        batch=torch.arange(len(leaves),device=leaves.device)
        for node in range(rules.shape[1]):
            a,b=(values[batch,wiring[:,node,side]] for side in (0,1))
            probability=torch.einsum('bi,bj,bijk->bk',a,b,table[rules[:,node]])
            values=torch.cat((values,probability[:,None,:]),dim=1)
        return values[:,-1,:]


class DescriptionParser:
    def __init__(self,environment):
        self.operators={rule_name(environment,i):i for i in range(8)}
        names='|'.join(re.escape(name) for name in self.operators)
        self.leaf=re.compile(r'Source (\w+) has level ([0-4])\.|Level ([0-4]) enters source (\w+)\.')
        self.gate=re.compile(rf'Node (\w+) runs operation ({names})\.|Operation ({names}) runs at node (\w+)\.')
        self.wiring=re.compile(r'The first input of (\w+) is (\w+) and the second is (\w+)\.|'
                               r'To (\w+), connect (\w+) first and (\w+) second\.')
        self.lookup=re.compile(rf'The stage applies rule ({names})\. Its ordered inputs are ([0-4]) then ([0-4])\.')

    def __call__(self,prompt):
        if lookup:=self.lookup.match(prompt):
            rule,a,b=lookup.groups()
            return [Graph((int(a),int(b)),(self.operators[rule],),((0,1),))]
        leaf_values={a or d:int(b or c) for a,b,c,d in self.leaf.findall(prompt)}
        gate_rules={a or d:self.operators[b or c] for a,b,c,d in self.gate.findall(prompt)}
        leaves=tuple(value for slot in LEAF_NAMES if (value:=leaf_values.get(slot)) is not None)
        rules=tuple(gate_rules[slot] for slot in GATE_NAMES if slot in gate_rules)
        wiring={a or d:(b or e,c or f) for a,b,c,d,e,f in self.wiring.findall(prompt)}
        node_ids={name:i for i,name in enumerate((*LEAF_NAMES[:len(leaves)],*GATE_NAMES[:len(rules)]))}
        if len(wiring)==len(rules):
            return [Graph(leaves,rules,tuple(tuple(node_ids[name] for name in wiring[gate])
                                            for gate in GATE_NAMES[:len(rules)]))]
        if not wiring and len(leaves)==4 and len(rules)==3:
            return [wiring_graph(leaves,rules,edges) for edges in PORTS]
        raise ValueError(f'unsupported device description: {prompt}')


def scorer(environment):
    parse=DescriptionParser(environment)

    @torch.inference_mode()
    def score(model,tokenizer,prompts):
        device=model.transitions.device
        result=torch.zeros((len(prompts),5),device=device)
        sizes=torch.zeros(len(prompts),device=device)
        buckets=defaultdict(list)
        for index,prompt in enumerate(prompts):
            for graph in parse(prompt):
                buckets[len(graph.leaves),len(graph.rules)].append((index,graph))
                sizes[index]+=1
        for bucket in buckets.values():
            for start in range(0,len(bucket),512):
                members=bucket[start:start+512]
                index,graphs=zip(*members,strict=True)
                result.index_add_(0,torch.tensor(index,device=device),
                    model(*(torch.tensor([getattr(g,name) for g in graphs],device=device)
                            for name in ('leaves','rules','inputs'))))
        result=result/sizes[:,None]
        return result.cpu(),F.normalize(result,dim=-1).cpu()

    return score


def train_control(directory,output,environment,seed):
    device=torch.device('cuda')
    output.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(seed)
    model=LearnedExecutor().to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=.20)
    table=table_for(environment)
    source=rows(directory/'train.jsonl')
    primitives=rows(directory/'primitives.jsonl')
    targets=[(row['rule'],*row['inputs'],row['expected']) for row in primitives]
    for data in source:
        graph=graph_from_json(data['graph'])
        trace=graph.execute(table)[1]
        targets.extend((rule,a,b,c) for rule,(a,b,c) in zip(graph.rules,trace,strict=True))
    t=torch.tensor(targets,device=device)
    steps=384
    start=time.monotonic()
    with (output/'training.jsonl').open('w') as stream:
        for step in range(1,steps+1):
            idx=torch.randint(len(t),(2048,),device=device)
            r,a,b,target=t[idx].T
            optimizer.zero_grad(set_to_none=True)
            ce=F.cross_entropy(model.transitions[r,a,b],target)
            ce.backward()
            optimizer.step()
            if step==1 or step%64==0:
                stream.write(canonical_json({'step':step,'loss':ce.item()})+'\n')
    torch.cuda.synchronize()
    seconds=time.monotonic()-start
    torch.save(model.state_dict(),output/'model.pt')
    report={'environment':environment,'arm':'assay-control','seed':seed,
            'architecture':'learned operator distributions with wired differentiable message passing',
            'training_uses_reference_intermediates':True,'training_rows':len(targets),
            'steps':steps,'total_loss_tokens':steps*2048,
            'loss_unit':'supervised operation predictions rather than decoder tokens',
            'checkpoint_sha256':file_hash(output/'model.pt'),'training_seconds':seconds,
            'peak_bytes':torch.cuda.max_memory_allocated(),'hardware':hardware(device)}
    write_json(output/'run.json',report)
    write_json(output/'training-audit.json',{'primitive_entries':len(primitives),'traced_examples':len(source),
                                             'supervised_operations':len(targets)})
    return model.eval()
