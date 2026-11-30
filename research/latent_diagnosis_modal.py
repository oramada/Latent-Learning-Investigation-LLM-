"""Fit matched later-task readouts on frozen pretraining features in Modal."""

from collections import defaultdict
from hashlib import blake2b
import json
from pathlib import Path
from random import Random
import sys

import modal

from .second_round_wiring_modal import immutable_image, volume

APP = 'rse-latent-diagnosis-v1'
REMOTE = '/latent-learning-program-v1/diagnosis'
WIDTH = 96
DRAWS = (1013, 2027, 4079)
PENALTIES = (.001, .01, .1)
INPUTS = ('input_graph','input_tokens')
app = modal.App(APP)
image = immutable_image().pip_install('pyarrow==19.0.1')


def archive_for(parent):
    return Path('/rse/second-round-execution-v1/confirmation')/parent[:16]


def read_verified(path,digest):
    from research.corpus import file_hash

    if file_hash(path)!=digest:
        raise ValueError(f'Changed input {path}')
    return json.loads(path.read_text())


@app.function(image=image,cpu=4,memory=2048,timeout=420,volumes={'/rse':volume})
def inventory(parent,checkpoints):
    sys.path.insert(0,'/opt/second-round')
    from research.corpus import file_hash

    volume.reload()
    source = archive_for(parent)
    read_verified(source/'protocol.json',parent)
    rows={}
    for key,digest in checkpoints.items():
        parts = key.split('/')
        checkpoint = source/'runs'/('/'.join(parts[:2]))/f'{parts[2]}-{parts[3]}'/'training/model.pt'
        actual=file_hash(checkpoint)
        if actual!=digest:
            raise ValueError(f'Saved checkpoint differs for {key}')
        rows[key]={'checkpoint_sha256':actual,'bytes':checkpoint.stat().st_size}
    return rows


def hash_vector(keys):
    features = [0.]*WIDTH
    for key in keys:
        number = int.from_bytes(blake2b(key.encode(),digest_size=8).digest(),'little')
        features[(number>>1)%WIDTH] += 1. if number&1 else -1.
    return features


def tensor_inputs(groups,wording,tokenizer,models):
    import torch
    from torch.nn import functional as F
    from research.second_round_data import graph_from_json, query
    from research.second_round_precision_probe import score_fp32

    cases, prompts, hidden, graph_tokens, text_tokens, candidate_tokens, reference = [],[],[],[],[],[],[]
    for group in groups:
        style = group['templates'][wording]
        for member in group['members']:
            base = graph_from_json(member)
            cases.append({'group':group['group'],'configuration_id':member['configuration_id'],
                          'motif':group['motif'],'template':style,'family':group['rule_family'],
                          'answer':member['expected_candidate']})
            reference.append([float(c['expected']==group['observed']) for c in member['candidates']])
            for port,candidate in zip(group['candidate_ports'],member['candidates'],strict=True):
                prompt = candidate['prompts'][wording]
                prompts.append(prompt)
                edited = type(base)(base.leaves,base.rules,((base.inputs[0][0],port),base.inputs[1]))
                hidden.append(query(edited,'synthetic',style,hide_wiring=True))
                if tokenizer.prompt(prompt)[-3:]!=tokenizer.ids(('final','output',':')):
                    raise ValueError('Candidate prompt lost its answer marker')
                goal = f"{group['before']}/{group['observed']}"
                graph_keys = [f'leaf/{i}/{v}' for i,v in enumerate(edited.leaves)]
                graph_keys += [f'edit/{port}', f'goal/{goal}']
                for i,(rule,edge) in enumerate(zip(edited.rules,edited.inputs,strict=True)):
                    graph_keys += [f'gate/{i}/rule/{rule}',f'gate/{i}/ordered/{edge}',
                                   f'gate/{i}/rule/{rule}/ordered/{edge}',
                                   f'gate/{i}/rule/{rule}/goal/{goal}']
                    for j,source in enumerate(edge):
                        if source<len(edited.leaves):
                            graph_keys += [f'gate/{i}/port/{j}/value/{edited.leaves[source]}/{rule}']
                    if all(source<len(edited.leaves) for source in edge):
                        graph_keys.append(f'gate/{i}/local/{rule}/{tuple(edited.leaves[s] for s in edge)}')
                tokens=tokenizer.prompt(prompt)
                words=[f'token/{t}' for t in tokens]
                grams=[f'bigram/{a}/{b}' for a,b in zip(tokens,tokens[1:])]
                graph_tokens.append(hash_vector(graph_keys + words + grams))
                text_tokens.append(hash_vector(words + grams + [f'goal/{goal}',f'edit/{port}']))
                candidate_tokens.append(hash_vector([f'edit/{port}',f'goal/{goal}']))
    count=len(cases)
    observed=torch.tensor([group['observed'] for group in groups for _ in group['members']]).repeat_interleave(3)
    before=torch.tensor([group['before'] for group in groups for _ in group['members']]).repeat_interleave(3)
    observed_marker=F.one_hot(observed,5).float()
    before_marker=F.one_hot(before,5).float()

    def shape(features):
        return F.normalize(features.reshape(count,3,WIDTH),dim=-1)

    output={'input_graph':shape(torch.tensor(graph_tokens)), 'input_tokens':shape(torch.tensor(text_tokens)),
            'candidate_only':shape(torch.tensor(candidate_tokens))}
    zero={}
    for name,model in models.items():
        views = hidden if name=='wiring_hidden' else prompts
        probabilities,features=score_fp32(model,tokenizer,views)
        obs_prob=probabilities[torch.arange(len(observed)),observed]
        zero[name]=obs_prob.view(count,3)
        raw=torch.cat((features,obs_prob[:,None],observed_marker,before_marker),dim=-1)
        generator=torch.Generator().manual_seed(6971)
        projection=torch.randn(raw.shape[1],WIDTH,generator=generator)/WIDTH**.5
        output[name]=shape(raw@projection)
    return cases,output,torch.tensor(reference),zero


def draw_indices(cases,budget,seed):
    strata=defaultdict(dict)
    for i,row in enumerate(cases):
        strata[row['family']].setdefault(row['group'],[]).append(i)
    if set(strata)!=set(range(4)) or budget%4:
        raise ValueError('Fitting budget cannot balance four rule families')
    selected=[]
    for family,groups in sorted(strata.items()):
        ids=sorted(groups)
        Random(f'{seed}/{family}').shuffle(ids)
        for group in ids[:budget//4]:
            selected.extend(groups[group])
    if len(selected)!=3*budget:
        raise ValueError('Readout fitting labels do not match locked group budget')
    return selected


def evaluate(data,budgets,methods):
    import torch
    from torch.nn import functional as F
    from research.diagnosis import fit
    from research.second_round_eval import judgment

    fit_cases, x, _, _ = data['fit','familiar']
    val_cases, xv, _, _ = data['validation','familiar']
    labels=torch.tensor([r['answer'] for r in fit_cases])
    val_labels=torch.tensor([r['answer'] for r in val_cases])
    test={key:value for key,value in data.items() if key[0] not in ('fit','validation')}
    for name in methods:
        for budget in budgets:
            for draw in DRAWS:
                ids=draw_indices(fit_cases,budget,draw)
                options=[(p,fit(x[name][ids],labels[ids],p)) for p in PENALTIES]
                penalty,weight=min(options,key=lambda v:(F.cross_entropy(xv[name]@v[1],val_labels).item(),v[0]))
                for (split,wording),(cases,features,_,_) in test.items():
                    for case,scores in zip(cases,features[name]@weight,strict=True):
                        yield case|judgment(scores,case['answer'])|{'method':name,'budget_groups':budget,
                             'budget_cases':3*budget,'draw':draw,'split':split,'wording':wording,'penalty':penalty}
    for (split,wording),(cases,_,reference,zero) in test.items():
        for name, scores in {'simulator':reference,**{f'{n}_zero_label':v for n,v in zero.items()
                                                          if n in ('faded','restated')}}.items():
            for case,vector in zip(cases,scores,strict=True):
                yield case|judgment(vector,case['answer'])|{'method':name,'budget_groups':0,'budget_cases':0,
                      'draw':0,'split':split,'wording':wording,'penalty':None}


@app.function(image=image,gpu='H100!',cpu=6,memory=24576,timeout=1200,max_containers=10,volumes={'/rse':volume})
def run(protocol_sha,key):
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
    root=Path('/rse')/REMOTE.lstrip('/')/protocol_sha[:16]
    protocol=read_verified(root/'run_protocol.json',protocol_sha)
    for name,digest in protocol['sources'].items():
        if file_hash(Path('/opt/second-round/research')/name)!=digest:
            raise ValueError(f'Diagnosis worker changed {name}')
    split,arm,seed=key.split('/')
    spec=protocol['checkpoints'][key]
    record=archive_for(protocol['parent_protocol_sha256'])/'runs/synthetic/25m'/f'{arm}-{seed}'/'training'
    ck=record/'model.pt'
    if file_hash(ck)!=spec:
        raise ValueError('Stage 2 checkpoint changed')
    read_verified(archive_for(protocol['parent_protocol_sha256'])/'protocol.json',protocol['parent_protocol_sha256'])
    info=json.loads((record/'run.json').read_text())
    model=Decoder(ModelConfig(**info['model'])).cuda().eval()
    model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True))
    models={'faded' if arm=='E' else 'restated':model}
    methods=list(models)
    if arm=='E':
        torch.manual_seed(int(seed))
        models.update({'wiring_hidden':model,'untrained':Decoder(ModelConfig(**info['model'])).cuda().eval()})
        methods.extend(('wiring_hidden','untrained',*INPUTS,'candidate_only'))
    destination=root/'runs'/key
    receipt=destination/'receipt.json'
    if receipt.exists():
        return json.loads(receipt.read_text())
    data={}
    for name, panel in protocol['panels'].items():
        path=root/panel['file']
        if file_hash(path)!=panel['sha256']:
            raise ValueError('Locked diagnosis panel changed')
        groups=rows(path)
        for wording in ('familiar',) if name in ('fit','validation') else ('familiar','unfamiliar'):
            data[name,wording]=tensor_inputs(groups,wording,Tokenizer(),models)
    output=list(evaluate(data,protocol['budgets'],methods))
    destination.mkdir(parents=True,exist_ok=True)
    pq.write_table(pa.Table.from_pylist(output),destination/'predictions.parquet',compression='zstd')
    actual={'state':'scored','key':key,'protocol_sha256':protocol_sha,'checkpoint_sha256':spec,
            'predictions_sha256':file_hash(destination/'predictions.parquet'),'rows':len(output)}
    write_json(receipt,actual)
    volume.commit()
    return actual
