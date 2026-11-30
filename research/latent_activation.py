"""Replicate a fixed child-state transplant on fresh devices and matched donors."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime,timezone
from itertools import product
import json
from pathlib import Path
from random import Random
import sys

import modal

from .corpus import file_hash,write_json
from .latent_diagnosis_modal import archive_for,image,read_verified,volume

APP='rse-latent-activation-v1'
REMOTE='/latent-learning-program-v1/activation'
ROOT=Path('results/latent-learning-program-v1')
ASSETS=Path('artifacts/latent-learning-program-v1')
OUT=ROOT/'stage-5'/'activation'
PARENT=Path('results/second-round-v1/confirmation-120-v2')
app=modal.App(APP)


def select():
    from .final_crossed_test import previous_devices
    from .second_round_data import graph_from_json,query,table_for

    archived=ASSETS/'activation/prior-familiar-intervention.json'
    mech=json.loads((PARENT/'familiar-intervention-ledger.json').read_text())
    spec=json.loads((PARENT/'run-ledger.json').read_text())['train_cell']
    expected=mech['E-439727']['files']['intervention.json']
    if file_hash(archived)!=expected:
        raise ValueError('Prior intervention result did not match its archived receipt')
    prior=json.loads(archived.read_text())['records']
    exclusions={row[field] for row in prior for field in ('receiver','donor','control_donor')}
    old=json.loads((PARENT.parent/'wiring-revision/protocol.json').read_text())['bundles_sha256']['synthetic']
    assets=Path('artifacts/second-round-v1')
    _,occupied,_=previous_devices(assets/'wiring-revision-inputs/synthetic.tar.gz',old,Path('results'),
                                  assets/'candidate-confirmation/synthetic','synthetic')
    occupied.update(exclusions)
    for folder in ('panels','exposure-panels-audited'):
        for f in (ASSETS/folder).glob('*.jsonl'):
            for line in f.open():
                for case in json.loads(line)['members']:
                    occupied.add(case['configuration_id'])
                    occupied.update(c['configuration_id'] for c in case['candidates'])
    available=[]
    for file in (Path('results/final-crossed-test-v1/synthetic.jsonl'),
                 ROOT/'stage-5/discovery-panel.jsonl',ROOT/'stage-5/final-panel.jsonl'):
        for line in file.open():
            row=json.loads(line)
            for member in row['members']:
                occupied.add(member['configuration_id'])
            if file.name=='final-panel.jsonl' and row['wiring']=='unfamiliar':
                available.append(row)
    rng=Random('locked fresh transplant donors v1')
    table=table_for('synthetic')
    cases=[]
    for pair in available:
        for row in pair['members']:
            receiver=graph_from_json(row)
            if receiver.identifier in exclusions:
                continue
            first,second=receiver.inputs[0]
            other=next(port for port in receiver.inputs[-1] if port<len(receiver.leaves))
            if first==second or other in (first,second):
                continue
            old,trace=receiver.execute(table)
            changed,same=[],[]
            for a,b in product(range(5),repeat=2):
                if a==receiver.leaves[first] or b==receiver.leaves[second]:
                    continue
                donor=receiver.with_leaf(first,a).with_leaf(second,b)
                if donor.identifier in occupied:
                    continue
                new,steps=donor.execute(table)
                value=steps[0][-1]
                if (new==old)!=(value==trace[0][-1]):
                    raise ValueError('Reference lacks the registered bijective root mapping')
                (same if new==old else changed).append((donor,new,value))
            if not same or not changed:
                continue
            donor,target,value=rng.choice(changed)
            control,_,_=rng.choice(same)
            template=pair['templates']['familiar']
            prefix=replace(receiver,rules=receiver.rules[:1],inputs=receiver.inputs[:1])
            cases.append({'pair':pair['group'],'motif':pair['motif'],'template':template,
                'receiver':receiver.identifier,'donor':donor.identifier,'control_donor':control.identifier,
                'prompts':[query(p,'synthetic',template) for p in (receiver,donor,control)],
                'prefix':query(prefix,'synthetic',template).removesuffix(' Final output:'),
                'fixed_leaf':other,'natural':old,'counterfactual':target,'child_before':trace[0][-1],
                'child_after':value})
            occupied.update((donor.identifier,control.identifier))
            break
    if len(cases)<40:
        raise ValueError(f'Insufficient audited intervention cases: {len(cases)}')
    OUT.mkdir(exist_ok=True)
    write_json(OUT/'cases.json',cases)
    write_json(OUT/'run_protocol.json',{
        'locked_at':datetime.now(timezone.utc).isoformat(),'layer_index':10,
        'checkpoint_gate':'Prior familiar-wording held-out strict pair accuracy >= 25%. Current natural receiver/donor predictions must all be correct for case inclusion.',
        'checkpoints':{key.split('-')[-1]:spec[f'synthetic/100m/E/{key.split("-")[-1]}']['files']['model.pt']
                       for key,value in mech.items() if value['state']=='familiar_intervention_scored'},
        'parent_protocol_sha256':file_hash(PARENT/'protocol.json'),'cases_sha256':file_hash(OUT/'cases.json'),
        'candidate_cases':len(cases),'excluded_prior_intervention_configurations':len(exclusions),
        'prior_intervention_sha256':expected,
        'controls':['same-value donor at the child wiring boundary','changed donor at unchanged root operand',
                    'receiver-to-self sham at the child wiring boundary'],
        'primary':'Fraction of eligible receivers that switch to the reference counterfactual at the child wiring boundary.',
        'source_sha256':file_hash(Path(__file__))})


def transplant(model,tokenizer,cases,layer):
    import torch
    from torch.nn import functional as F
    from research.second_round_data import LEAF_NAMES
    from research.second_round_eval import judgment

    output=[]
    digits=tokenizer.answer_ids('cuda')
    with torch.inference_mode():
        for offset in range(0,len(cases),48):
            batch=cases[offset:offset+48]
            views=[[tokenizer.prompt(p) for p in c['prompts']] for c in batch]
            lengths=torch.tensor([len(v[0])-1 for v in views],device='cuda')
            width=max(map(lambda v:len(v[0]),views))
            if any(len(set(map(len,v)))!=1 for v in views):
                raise ValueError('Donor and receiver sites differ')
            inputs=[torch.tensor([v[i]+(0,)*(width-len(v[i])) for v in views],device='cuda') for i in range(3)]
            indices=torch.arange(len(batch),device='cuda')
            boundary=torch.tensor([len(tokenizer.prompt(r['prefix']))-1 for r in batch],device='cuda')
            irrelevant=[]
            for row,view in zip(batch,views,strict=True):
                token=tokenizer.lookup[LEAF_NAMES[row['fixed_leaf']]]
                positions=[i for i,t in enumerate(view[0]) if i>len(tokenizer.prompt(row['prefix']))-1 and t==token]
                if len(positions)!=1:
                    raise ValueError('Unchanged root operand token is ambiguous')
                irrelevant.append(positions[0])
            irrelevant=torch.tensor(irrelevant,device='cuda')
            def logits(matrix,patch=None):
                hidden=model.hidden(matrix,patch=patch)[indices,lengths]
                return F.linear(hidden,model.token.weight).index_select(-1,digits).float().cpu()
            natural=[logits(matrix) for matrix in inputs]
            original,donor,control=[model.residual(matrix,through=layer) for matrix in inputs]
            def substitute(source,site):
                def patch(state):
                    result=state.clone()
                    result[indices,site]=source[indices,site]
                    return result
                return logits(inputs[0],(layer,patch))
            conditions={'changed':substitute(donor,boundary),'same_value':substitute(control,boundary),
                        'irrelevant':substitute(donor,irrelevant),'sham':substitute(original,boundary)}
            for i,case in enumerate(batch):
                old,new=case['natural'],case['counterfactual']
                base=[judgment(v[i],a) for v,a in zip(natural,(old,new,old),strict=True)]
                record=case|{'eligible':all(r['correct'] for r in base),'natural_predictions':base,
                             'patches':{name:judgment(scores[i],new) for name,scores in conditions.items()}}
                if record['patches']['sham']['scores']!=base[0]['scores']:
                    raise ValueError('Identity patch changed receiver logits')
                output.append(record)
    return output


@app.function(image=image,gpu='H100!',cpu=4,memory=16384,timeout=900,max_containers=4,volumes={'/rse':volume})
def run(protocol_hash,seed):
    import torch

    sys.path.insert(0,'/opt/second-round')
    from research.corpus import file_hash
    from research.model import Decoder,ModelConfig
    from research.second_round_train import Tokenizer

    torch.set_float32_matmul_precision('highest')
    volume.reload()
    root=Path('/rse')/REMOTE.lstrip('/')/protocol_hash[:16]
    plan=read_verified(root/'run_protocol.json',protocol_hash)
    if file_hash(Path('/opt/second-round/research/latent_activation.py'))!=plan['source_sha256']:
        raise ValueError('Registered activation implementation changed')
    cases=read_verified(root/'cases.json',plan['cases_sha256'])
    ckdir=archive_for(plan['parent_protocol_sha256'])/'runs/synthetic/100m'/f'E-{seed}'/'training'
    ck=plan['checkpoints'][str(seed)]
    if file_hash(ckdir/'model.pt')!=ck:
        raise ValueError('Frozen activation checkpoint changed')
    config=ModelConfig(**json.loads((ckdir/'run.json').read_text())['model'])
    model=Decoder(config).cuda().eval()
    model.load_state_dict(torch.load(ckdir/'model.pt',map_location='cpu',weights_only=True))
    rows=transplant(model,Tokenizer(),cases,plan['layer_index'])
    return {'seed':seed,'checkpoint_sha256':ck,'protocol_sha256':protocol_hash,'rows':rows}


def submit():
    from .second_round_confirmation_submit import stage_file

    file=OUT/'run_protocol.json'
    digest=file_hash(file)
    plan=json.loads(file.read_text())
    ledger_file=OUT/'run-ledger.json'
    ledger=json.loads(ledger_file.read_text()) if ledger_file.exists() else {}
    if not ledger:
        remote=f'{REMOTE}/{digest[:16]}'
        stage_file(file,f'{remote}/run_protocol.json',digest)
        stage_file(OUT/'cases.json',f'{remote}/cases.json',plan['cases_sha256'])
    worker=modal.Function.from_name(APP,'run')
    for seed in plan['checkpoints']:
        if seed not in ledger:
            call=worker.spawn(digest,seed)
            ledger[seed]={'state':'dispatched','call_id':call.object_id}
            write_json(ledger_file,ledger)
    def receive(seed):
        row=modal.FunctionCall.from_id(ledger[seed]['call_id']).get()
        if (row['protocol_sha256'],row['checkpoint_sha256'])!=(digest,plan['checkpoints'][seed]):
            raise ValueError('Unexpected intervention receipt')
        path=OUT/f'predictions-{seed}.json'
        write_json(path,row)
        return seed,file_hash(path)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for seed,sha in pool.map(receive,[s for s in ledger if ledger[s]['state']!='scored']):
            ledger[seed].update(state='scored',predictions_sha256=sha)
            write_json(ledger_file,ledger)
            print(seed,'scored',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=('lock','submit'))
    {'lock':select,'submit':submit}[p.parse_args().operation]()
