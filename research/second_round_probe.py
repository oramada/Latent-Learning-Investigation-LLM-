"""Localize one-step decoding and two-operation competence on development data."""

from collections import Counter
import itertools
import json
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .corpus import canonical_json, file_hash, write_json
from .model import Decoder, ModelConfig
from .second_round_data import ALPHABET, Graph, graph_from_json, query, table_for, verify
from .second_round_eval import judgment, metrics, score
from .second_round_train import Tokenizer, rows


@torch.inference_mode()
def fp32_score(model, tokenizer, prompts):
    device = next(model.parameters()).device
    choices = tokenizer.answer_ids(device)
    collected = []
    for index in range(0, len(prompts), 96):
        tokens = [tokenizer.prompt(text) for text in prompts[index:index+96]]
        last = torch.tensor([len(row)-1 for row in tokens], device=device)
        width = max(map(len, tokens))
        ids = torch.tensor([row+(0,)*(width-len(row)) for row in tokens],device=device)
        hidden = model.hidden(ids)[torch.arange(len(tokens),device=device),last]
        collected.append(F.linear(hidden,model.token.weight).index_select(-1,choices).cpu())
    return torch.cat(collected)


def assess(checkpoint, directory, environment, output, *, mode='decoding-and-two-node'):
    model_file = checkpoint/'model.pt'
    run = json.loads((checkpoint/'run.json').read_text())
    if file_hash(model_file)!=run['checkpoint_sha256']:
        raise ValueError('development checkpoint changed')
    device=torch.device('cuda')
    model=Decoder(ModelConfig(**run['model']))
    model.load_state_dict(torch.load(model_file,map_location='cpu',weights_only=True))
    model.to(device).requires_grad_(False).eval()
    torch.set_float32_matmul_precision('highest')
    tokenizer=Tokenizer()
    table=table_for(environment)
    output.mkdir(parents=True,exist_ok=False)
    panels={}
    primitives=rows(directory/'primitives.jsonl')
    panels['primitive_lookup']=[(row['lookup_prompt'],row['expected']) for row in primitives]
    for template in ('bench','worksheet','technician'):
        panels[f'one_step_{template}']=[
            (query(graph_from_json(row['graph']),environment,template),row['expected']) for row in primitives]
    rng=Random(16107)
    pairs=rows(directory/'development-rewiring.jsonl')
    original=[(pair,item) for pair in pairs for item in pair['members']]
    for template in ('bench','technician'):
        panels[f'three_node_new_{template}']=[
            (query(graph_from_json(item['graph']),environment,template),item['expected'],pair['group'])
            for pair,item in original]
    trusted_seen=rng.sample(rows(directory/'train.jsonl'),640)
    panels['three_node_seen_original']=[
        (query(graph_from_json(row['graph']),environment,row['template_family']),row['expected'])
        for row in trusted_seen]
    two_node=[]
    seen=set()
    label_counts=Counter()
    for root, child in itertools.product(range(8),repeat=2):
        if child==root:
            continue
        candidates=list(itertools.product(ALPHABET,repeat=3))
        rng.shuffle(candidates)
        for values in candidates:
            edges=((0,1),(3,2) if rng.randrange(2) else (2,3))
            graph=Graph(values,(child,root),edges)
            target=verify(graph,environment,table)
            if graph.identifier in seen or label_counts[target]>=80:
                continue
            seen.add(graph.identifier)
            label_counts[target]+=1
            two_node.append((graph,target))
            if len(two_node)==400:
                break
        if len(two_node)==400:
            break
    if len(two_node)!=400:
        raise ValueError('could not balance the two-node development probe')
    for template in ('bench','technician'):
        panels[f'two_node_{template}']=[(query(g,environment,template),y) for g,y in two_node]

    records={}
    with (output/'predictions.jsonl').open('w') as stream:
        for name,queries in panels.items():
            prompts=[row[0] for row in queries]
            bfloat,_=score(model,tokenizer,prompts)
            precise=fp32_score(model,tokenizer,prompts)
            grouped=len(queries[0])==3
            records[name]={}
            for precision,choices in [('locked_bfloat16',bfloat),('diagnostic_fp32',precise)]:
                decisions=[]
                for i,(values,row) in enumerate(zip(choices,queries,strict=True)):
                    record=judgment(values,row[1])
                    if grouped:
                        record['group']=row[2]
                    decisions.append(record)
                    stream.write(canonical_json({**record,'panel':name,'precision':precision,
                                                 'index':i,'prompt':row[0]})+'\n')
                records[name][precision]=metrics(decisions,grouped=grouped)
    summary={'scope':mode,'environment':environment,'checkpoint_sha256':run['checkpoint_sha256'],
             'benchmark_sha256':file_hash(directory/'manifest.json'),'panels':records,
             'predictions_sha256':file_hash(output/'predictions.jsonl')}
    write_json(output/'summary.json',summary)
    return summary
