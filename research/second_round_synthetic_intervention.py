"""Intervene on the wider synthetic control after its development qualification."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from random import Random
import sys
import tarfile

import modal

from .second_round_wiring_modal import hashfile, image, volume


app = modal.App('rse-second-round-synthetic-intervention')


def select_cases(pairs,tokenizer):
    from research.second_round_data import ALPHABET, GATE_NAMES, describe, graph_from_json, node_name, query, table_for

    table = table_for('synthetic')
    rng = Random(64219)
    picked = []
    used = set()
    for pair in pairs:
        for item in pair['members']:
            g = graph_from_json(item['graph'])
            if g.identifier in used:
                continue
            first,second = g.inputs[0]
            root_source = next(source for source in g.inputs[-1] if source<len(g.leaves))
            if first==second or root_source in (first,second):
                continue
            old,trace = g.execute(table)
            preserve,change = [],[]
            for a,b in product(ALPHABET,repeat=2):
                if (a==g.leaves[first] or b==g.leaves[second]):
                    continue
                donor = g.with_leaf(first,a).with_leaf(second,b)
                if donor.identifier in used:
                    continue
                final,new_trace = donor.execute(table)
                retained = new_trace[0][-1]==trace[0][-1]
                if retained!=(final==old):
                    raise ValueError('synthetic intervention changed the root’s fixed input or determinism')
                (preserve if retained else change).append((donor,final,new_trace[0][-1]))
            if not preserve or not change:
                continue
            same,_,_ = rng.choice(preserve)
            donor,target,value = rng.choice(change)
            template = item['template_family']
            views = [tokenizer.prompt(query(model,'synthetic',template)) for model in (g,donor,same)]
            if len(set(map(len,views)))!=1:
                raise ValueError('different token sites across donors')
            prefix = replace(g,rules=g.rules[:1],inputs=g.inputs[:1])
            child_view = tokenizer.prompt(describe(prefix,'synthetic',template))
            full_view = describe(g,'synthetic',template)
            root = tokenizer.prompt(full_view.rsplit('. ',1)[-1])[1:]
            offset = len(tokenizer.prompt(full_view))-len(root)
            relevant = offset+root.index(tokenizer.lookup[GATE_NAMES[0]])
            irrelevant = offset+root.index(tokenizer.lookup[node_name(g,root_source)])
            sites = [len(child_view)-1,relevant,irrelevant]
            picked.append(({'group':pair['group'],'motif':item['motif'],'receiver':g.identifier,'donor':donor.identifier,
                            'control_donor':same.identifier,'natural_output':old,'counterfactual_output':target,
                            'child_value':trace[0][-1],'replacement_value':value,'sites':sites},views))
            used.update((g.identifier,donor.identifier,same.identifier))
            break
    return picked


@app.function(image=image,cpu=6,memory=16384,gpu='H100!',timeout=600,volumes={'/rse':volume})
def run(plan_sha,qualification_sha):
    import torch

    sys.path.insert(0,'/opt/second-round')
    from research.model import Decoder, ModelConfig
    from research.second_round_train import Tokenizer

    volume.reload()
    stage = Path('/rse/second-round-execution-v1/wiring-revision')
    plan = stage/'inputs/protocol.json'
    if hashfile(plan)!=plan_sha:
        raise ValueError('development data plan changed')
    source = stage/'scale-control/synthetic-6421'
    qualification = source/'evaluation/summary.json'
    if hashfile(qualification)!=qualification_sha:
        raise ValueError('development qualification changed')
    if not all(gate['pass'] for gate in json.loads(qualification.read_text())['development_gate'].values()):
        raise ValueError('this control must qualify before interpreting a swap')
    checkpoint = source/'model.pt'
    spec = json.loads((source/'run.json').read_text())
    if hashfile(checkpoint)!=spec['checkpoint_sha256']:
        raise ValueError('checkpoint changed')
    bundle = (stage/'inputs/synthetic.tar.gz').read_bytes()
    if sha256(bundle).hexdigest()!=json.loads(plan.read_text())['bundles_sha256']['synthetic']:
        raise ValueError('development bundle changed')
    with tarfile.open(fileobj=BytesIO(bundle)) as archive:
        with archive.extractfile('development-rewiring.jsonl') as stream:
            pairs = [json.loads(line) for line in stream]
    tokenizer = Tokenizer()
    model = Decoder(ModelConfig(**spec['model'])).cuda().eval()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    layers = tuple(range(0,len(model.layers)-1,2))
    return {'checkpoint_sha256':spec['checkpoint_sha256'],'qualification_sha256':qualification_sha,
            'scope':'development only, two changed leaf literals in both donor conditions',
            **score_interventions(model,tokenizer,pairs,layers)}


def score_interventions(model,tokenizer,pairs,layers):
    import torch
    from torch.nn import functional as F
    from research.second_round_eval import judgment

    if not layers or any(not 0<=layer<len(model.layers)-1 for layer in layers):
        raise ValueError('intervention layer is outside the frozen model')
    data = select_cases(pairs,tokenizer)
    records = []
    digits = tokenizer.answer_ids('cuda')
    names = ('boundary_changed','boundary_same','root_reference_changed','root_reference_same','other_operand')
    with torch.inference_mode():
        for start in range(0,len(data),48):
            chunk = data[start:start+48]
            width = max(len(tokens) for _,t in chunk for tokens in t)
            options = [torch.tensor([v[i]+(0,)*(width-len(v[i])) for _,v in chunk],device='cuda') for i in range(3)]
            sites = torch.tensor([metadata['sites'] for metadata,_ in chunk],device='cuda').T
            last = torch.tensor([len(views[0])-1 for _,views in chunk],device='cuda')
            idx = torch.arange(len(chunk),device='cuda')

            def logits(inputs,patch=None):
                hidden = model.hidden(inputs,patch=patch)[idx,last]
                return F.linear(hidden,model.token.weight).index_select(-1,digits).float().cpu()

            natural = [logits(ids) for ids in options]
            per_layer = []
            for layer in layers:
                changed = model.residual(options[1],through=layer)
                same = model.residual(options[2],through=layer)

                def move(site,donor):
                    def clone(state):
                        output = state.clone()
                        output[idx,site] = donor[idx,site]
                        return output
                    return logits(options[0],patch=(layer,clone))

                per_layer.append([move(sites[0],changed),move(sites[0],same),
                                  move(sites[1],changed),move(sites[1],same),move(sites[2],changed)])
            for i,(metadata,_) in enumerate(chunk):
                old,expected = metadata['natural_output'],metadata['counterfactual_output']
                records.append({**metadata,'natural':[judgment(scores[i],answer) for scores,answer in
                                zip(natural,(old,expected,old),strict=True)],'layers':[
                    {'layer':n,'conditions':{name:judgment(scores[i],expected) for name,scores in zip(names,sweep,strict=True)}}
                    for n,sweep in zip(layers,per_layer,strict=True)]})
    eligible = [r for r in records if all(v['correct'] for v in r['natural'])]
    counts = [{'layer':n,'conditions':{name:sum(r['layers'][i]['conditions'][name]['correct'] for r in eligible)
                                      for name in names}} for i,n in enumerate(layers)] if records else []
    return {'candidate_cases':len(records),'eligible_cases':len(eligible),'counts':counts,'records':records}
