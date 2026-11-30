"""Frozen edge probes and matched-context rescue and retrieval."""

from itertools import product
import json
from pathlib import Path
import sys

import modal

from .latent_diagnosis_modal import archive_for, hash_vector, image, read_verified, volume

APP = 'rse-latent-storage-v1'
REMOTE = '/latent-learning-program-v1/storage'
app = modal.App(APP)


def paired_views(rows, tokenizer):
    from research.second_round_data import (GATE_NAMES, LEAF_NAMES, describe, graph_from_json,
                                            rule_name, table_for)
    from research.second_round_train import ANSWER_MARKER

    table = table_for('synthetic')
    for row in rows:
        graphs = [graph_from_json(item) for item in row['members']]
        changed = [(gate, port) for gate, port in product(range(len(graphs[0].rules)), range(2))
                   if graphs[0].inputs[gate][port] != graphs[1].inputs[gate][port]]
        if len(changed) != 1:
            raise ValueError('Expected one changed ordered edge')
        gate, port = changed[0]
        for i, (member, graph) in enumerate(zip(row['members'], graphs, strict=True)):
            mate = graphs[1-i]
            source = graph.inputs[gate][port]
            if source >= 4:
                raise ValueError('Probe vocabulary requires a leaf source')
            value, trace = graph.execute(table)
            _, mate_trace = mate.execute(table)
            if gate == len(graph.rules)-1 or value != member['expected']:
                raise ValueError('Rescue must supply only a verified nonfinal intermediate')
            suffix = ' Final output:'
            def canonical(device):
                return describe(device,'synthetic','technician')
            def intermediate(number):
                return f'Record node {GATE_NAMES[gate]}. Intermediate output {number}.'
            rule = graph.rules[gate]
            a, b, output = trace[gate]
            irrelevant = next(r for r in range(8) if r not in graph.rules)
            def lookup(r, result):
                return (f'The stage applies rule {rule_name("synthetic",r)}. Its ordered inputs are '
                        f'{a} then {b}. The queried value is output: {result}.')
            for wording, prompt in member['prompts'].items():
                if not prompt.endswith(suffix):
                    raise ValueError('Unexpected answer marker')
                description = prompt[:-len(suffix)]
                blocks = {'canonical':canonical(graph), 'canonical_control':canonical(mate),
                          'intermediate':intermediate(output), 'intermediate_control':intermediate(mate_trace[gate][2]),
                          'relevant_retrieval':lookup(rule,output),
                          'irrelevant_retrieval':lookup(irrelevant,table[irrelevant][a][b])}
                views = {'plain':prompt, **{k:f'{description} {block}{suffix}' for k,block in blocks.items()}}
                for left,right in (('canonical','canonical_control'),('intermediate','intermediate_control'),
                                   ('relevant_retrieval','irrelevant_retrieval')):
                    if len(tokenizer.prompt(views[left])) != len(tokenizer.prompt(views[right])):
                        raise ValueError('Context control token counts differ')
                if any(tokenizer.prompt(p)[-3:] != tokenizer.ids(ANSWER_MARKER) for p in views.values()):
                    raise ValueError('Output marker changed')
                which = ('first','second')[port]
                edge_prompt = f'{description} The {which} input of {GATE_NAMES[gate]} is'
                meta = {'group':row['group'],'wiring':row['wiring'],'motif':row['motif'],
                        'configuration_id':member['configuration_id'],'wording':wording,
                        'template':row['templates'][wording],'answer':value,'edge_answer':source,
                        'gate':gate,'port':port,'intermediate_changes':output != mate_trace[gate][2]}
                yield meta,views,edge_prompt


def edge_scores(model,tokenizer,prompts):
    from torch import arange, cat, inference_mode, tensor
    from torch.nn import functional as F
    from research.second_round_data import LEAF_NAMES

    scores=[]
    device=model.token.weight.device
    with inference_mode():
        weights=model.token.weight[list(tokenizer.ids(LEAF_NAMES[:4]))].float()
        for start in range(0,len(prompts),96):
            encoded=[tokenizer.prompt(p) for p in prompts[start:start+96]]
            width=max(map(len,encoded))
            lengths=tensor([len(p)-1 for p in encoded],device=device)
            inputs=tensor([p+(0,)*(width-len(p)) for p in encoded],device=device)
            hidden=model.hidden(inputs)[arange(len(inputs),device=device),lengths].float()
            scores.append(F.linear(hidden,weights).softmax(-1).cpu())
    return cat(scores)


def learn_probe(training, testing, labels):
    import torch
    from torch.nn import functional as F

    def augment(feat):
        return torch.cat((F.normalize(feat.float(),dim=-1),torch.ones((len(feat),1))),dim=1)
    x=augment(training)
    y=F.one_hot(torch.tensor(labels),num_classes=4).float()
    penalty=torch.eye(x.shape[1])*.1
    penalty[-1,-1]=0
    return augment(testing)@torch.linalg.solve(x.T@x+penalty,x.T@y)


@app.function(image=image,gpu='H100!',cpu=6,memory=24576,timeout=900,max_containers=6,volumes={'/rse':volume})
def run(protocol_sha,seed):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    sys.path.insert(0,'/opt/second-round')
    from research.corpus import file_hash,write_json
    from research.model import Decoder,ModelConfig
    from research.second_round_precision_probe import score_fp32
    from research.second_round_train import Tokenizer,rows
    from research.second_round_eval import judgment

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    volume.reload()
    root=Path('/rse')/REMOTE.lstrip('/')/protocol_sha[:16]
    plan=read_verified(root/'run_protocol.json',protocol_sha)
    for name,digest in plan['sources'].items():
        if file_hash(Path('/opt/second-round/research')/name)!=digest:
            raise ValueError(f'Storage worker changed {name}')
    ckdir=archive_for(plan['parent_protocol_sha256'])/'runs/synthetic/25m'/f'E-{seed}'/'training'
    checkpoint=plan['checkpoints'][str(seed)]
    if file_hash(ckdir/'model.pt')!=checkpoint:
        raise ValueError('Saved faded checkpoint changed')
    receipt=root/str(seed)/'receipt.json'
    if receipt.exists():
        return json.loads(receipt.read_text())
    config=ModelConfig(**json.loads((ckdir/'run.json').read_text())['model'])
    trained=Decoder(config).cuda().eval()
    trained.load_state_dict(torch.load(ckdir/'model.pt',map_location='cpu',weights_only=True))
    torch.manual_seed(int(seed))
    random_model=Decoder(config).cuda().eval()
    tokenizer=Tokenizer()
    panels={}
    for phase,entry in plan['panels'].items():
        path=root/entry['file']
        if file_hash(path)!=entry['sha256']:
            raise ValueError('Locked storage panel changed')
        panels[phase]=list(paired_views(rows(path),tokenizer))
    training=[v for v in panels['discovery'] if v[0]['wording']=='familiar']
    test=panels['final']
    labels=[row[0]['edge_answer'] for row in training]
    output=[]
    def record(name, endpoint, scores):
        for (meta,_,_), score in zip(test,scores,strict=True):
            reference=meta['answer' if endpoint=='execution' else 'edge_answer']
            output.append(meta|judgment(score,reference)|{'endpoint':endpoint,'condition':name,'seed':int(seed)})
    for name,model in (('trained',trained),('untrained',random_model)):
        _,fit=score_fp32(model,tokenizer,[prompt for _,_,prompt in training])
        _,features=score_fp32(model,tokenizer,[prompt for _,_,prompt in test])
        record(f'{name}_probe','edge',learn_probe(fit,features,labels))
        if name=='trained':
            record('trained_edge_query','edge',edge_scores(model,tokenizer,[prompt for _,_,prompt in test]))
        conditions=test[0][1] if name=='trained' else ('plain','relevant_retrieval','irrelevant_retrieval')
        for condition in conditions:
            scores,_=score_fp32(model,tokenizer,[p[condition] for _,p,_ in test])
            record(f'{name}_{condition}','execution',scores)
    def surface(records):
        bags=[]
        for meta,_,prompt in records:
            tokens=tokenizer.prompt(prompt)
            prefix=[f'position/{i}/{t}' for i,t in enumerate(tokens)]
            grams=[f'bigram/{a}/{b}' for a,b in zip(tokens,tokens[1:])]
            bags.append(hash_vector(prefix+grams+[f"gate/{meta['gate']}/port/{meta['port']}"]))
        return torch.tensor(bags)
    record('input_probe','edge',learn_probe(surface(training),surface(test),labels))
    receipt.parent.mkdir(parents=True,exist_ok=True)
    raw=receipt.parent/'predictions.parquet'
    pq.write_table(pa.Table.from_pylist(output),raw,compression='zstd')
    result={'state':'scored','seed':int(seed),'protocol_sha256':protocol_sha,'checkpoint_sha256':checkpoint,
            'rows':len(output),'predictions_sha256':file_hash(raw)}
    write_json(receipt,result)
    volume.commit()
    return result
