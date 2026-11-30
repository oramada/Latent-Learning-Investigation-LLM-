"""Fit source probes and test strictly targeted residual edits in the original model."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from .lexicon import lexemes
from .model import Decoder
from .original_frozen_render import EDGES
from .second_round_eval import judgment


SITES = ('connection_end','pre_answer')
MODES = ('hidden','input_only','untrained','majority')
BATCH = 96


@dataclass(frozen=True)
class View:
    pair: str
    motif: str
    twin: int
    kind: str
    family: str
    row: dict

    @property
    def key(self):
        return self.pair,self.twin,self.kind,self.family

    @property
    def roles(self):
        return tuple(p for edge in self.row['inputs'] for p in edge)

    @property
    def prompt(self):
        return self.row['prompts'][self.family]

    def position(self, site):
        return self.row['semantic_indices'][self.family][site]


def flatten(pairs, controls):
    all_views = {}
    for pair in pairs:
        for twin,member in enumerate(pair['members']):
            variants = {'original':member}
            if controls:
                variants |= {'foil':member['foil'],'same_source':member['same_source_donor']}
            for kind,row in variants.items():
                for family in row['prompts']:
                    view=View(pair['group'],pair['motif'],twin,kind,family,row)
                    all_views[view.key]=view
    return all_views


def packed(tokenizer, prompts, context):
    values=[tokenizer.prompt(p) for p in prompts]
    if any(tuple(tokenizer.vocabulary[i] for i in ids[1:])!=tuple(lexemes(p))
           for ids,p in zip(values,prompts,strict=True)):
        raise ValueError('Prompt tokenization failed round trip')
    width=max(map(len,values))
    if width>context:
        raise ValueError('Prompt exceeded checkpoint context')
    ids=torch.tensor([row+(0,)*(width-len(row)) for row in values],device='cuda')
    last=torch.tensor([len(row)-1 for row in values],device='cuda')
    return ids,last


def forward(model, tokenizer, prompts, edits=None, layer=None, site=None):
    logits=[]
    answer_ids=tokenizer.answer_ids('cuda')
    with torch.inference_mode():
        for start in range(0,len(prompts),BATCH):
            ids,last=packed(tokenizer,prompts[start:start+BATCH],model.config.context)
            batch=torch.arange(len(ids),device='cuda')
            patch=None
            if edits is not None:
                coords=torch.as_tensor(site[start:start+len(ids)],device='cuda',dtype=torch.long)
                delta=torch.as_tensor(np.stack(edits[start:start+len(ids)]),device='cuda',dtype=torch.float32)
                if (coords>last).any():
                    raise ValueError('Patch site is outside the causal prefix')
                def add(x):
                    edited=x.clone()
                    edited[batch,coords]+=delta
                    return edited
                patch=(layer,add)
            h=model.hidden(ids,patch=patch)[batch,last].float()
            logits.append(F.linear(h,model.token.weight.index_select(0,answer_ids).float()).cpu())
    x=torch.cat(logits)
    return x,x.softmax(-1)


def harvest(model,tokenizer,views,layers):
    result={}
    logits=[]
    all_views=list(views.values())
    with torch.inference_mode():
        for index in range(0,len(all_views),BATCH):
            chunk=all_views[index:index+BATCH]
            ids,last=packed(tokenizer,[v.prompt for v in chunk],model.config.context)
            batch=torch.arange(len(ids),device='cuda')
            hidden=model.token(ids)+model.position(torch.arange(ids.shape[1],device='cuda'))
            for layer,block in enumerate(model.layers):
                hidden=block(hidden)
                if layer not in layers:
                    continue
                for site in SITES:
                    positions=torch.tensor([v.position(site) for v in chunk],device='cuda')
                    if (positions>last).any():
                        raise ValueError('Semantic alignment outside valid prefix')
                    values=hidden[batch,positions].float().cpu().numpy()
                    result.setdefault((layer,site),{}).update((v.key,x) for v,x in zip(chunk,values,strict=True))
            answer=model.token.weight.index_select(0,tokenizer.answer_ids('cuda')).float()
            logits.append(F.linear(model.norm(hidden)[batch,last].float(),answer).cpu())
    data=torch.cat(logits)
    return result,dict(zip(views,zip(data,data.softmax(-1),strict=True),strict=True))


def fit_linear(x, labels):
    from sklearn.linear_model import LogisticRegression
    if len(set(labels)) < 2:
        return None
    return LogisticRegression(C=.4,max_iter=350).fit(x,labels)


def text_matrix(views,site,width):
    from sklearn.feature_extraction.text import HashingVectorizer
    vectorizer=HashingVectorizer(n_features=width,ngram_range=(1,3),alternate_sign=False,token_pattern=r'(?u)\S+')
    return vectorizer.transform([' '.join(tuple(lexemes(v.prompt))[:v.position(site)]) for v in views])


def scored(probabilities, label):
    winners=[i for i,x in enumerate(probabilities) if x==max(probabilities)]
    return {'wire_prediction':winners[0] if len(winners)==1 else None,
            'wire_probabilities':probabilities.tolist(),'wire_correct':winners==[label]}


def linear_axis(probe):
    coef=probe.coef_
    return coef-coef.mean(axis=0)


def orthogonal_span(x):
    if not x.size:
        return np.empty((x.shape[1],0))
    _,s,v=np.linalg.svd(x,full_matrices=False)
    return v[s>max(s[0]*1e-6,1e-10)].T


def counterfactual_basis(main, protected):
    locked=orthogonal_span(np.vstack([linear_axis(x) for x in protected if x is not None]))
    direction=linear_axis(main)
    return orthogonal_span(direction-(direction@locked)@locked.T),locked


def strict_summary(rows):
    buckets=defaultdict(list)
    for r in rows:
        buckets[r['family'],r['method'],r['group']].append(r)
    out={}
    for family,method in sorted({key[:2] for key in buckets}):
        pairs=[rs for kk,rs in buckets.items() if kk[:2]==(family,method)]
        out[f'{family}/{method}']=dict(pairs=len(pairs),
                strict=sum(len(r)==2 and all(x['correct'] for x in r) for r in pairs)/len(pairs),
                member=sum(x['correct'] for r in pairs for x in r)/sum(map(len,pairs)))
    return out


def extract(model,tokenizer,fit,test,layers,seed):
    """
    Each probe uses all fit families, and never receives confirmation labels.
    Other ports are fitted only to define protected readout directions.
    """
    fit_states,_=harvest(model,tokenizer,fit,layers)
    states,original=harvest(model,tokenizer,test,layers)
    original_views={k:v for k,v in test.items() if v.kind=='original'}
    torch.manual_seed(seed)
    random=Decoder(model.config).cuda().eval()
    untrained_fit,_=harvest(random,tokenizer,fit,layers)
    untrained_test,_=harvest(random,tokenizer,original_views,layers)
    del random
    fit_views=list(fit.values())
    test_views=list(original_views.values())
    labels=[v.roles[1] for v in fit_views]
    xt={site:(text_matrix(fit_views,site,model.config.width),text_matrix(test_views,site,model.config.width)) for site in SITES}
    outcomes=[]
    fitted={}
    for point in states:
        layer,site=point
        current=states[point]
        train=np.stack([fit_states[point][v.key] for v in fit_views])
        held=np.stack([current[v.key] for v in test_views])
        modes={}
        for name,x,y in [('hidden',train,held),('input_only',*xt[site]),
                         ('untrained',np.stack([untrained_fit[point][v.key] for v in fit_views]),
                          np.stack([untrained_test[point][v.key] for v in test_views]))]:
            classifier=fit_linear(x,labels)
            if set(classifier.classes_) != set(range(4)):
                raise ValueError('Fit labels do not cover the four source identities')
            modes[name]=(classifier,classifier.predict_proba(y))
        weights=np.bincount(labels,minlength=4)/len(labels)
        modes['majority']=(None,np.broadcast_to(weights,(len(test_views),4)))
        head=modes['hidden'][0]
        others=tuple(fit_linear(train,[v.roles[index] for v in fit_views]) for index in (0,2,3))
        basis,protected=counterfactual_basis(head,others)
        fitted[point]={'head':head,'others':others,'basis':basis,'protected':protected}
        for mode,(_,p) in modes.items():
            for v,dist in zip(test_views,p,strict=True):
                a,z=original[v.key]
                outcomes.append({'group':v.pair,'motif':v.motif,'family':v.family,'twin':v.twin,
                    'configuration_id':v.row['configuration_id'],'layer':layer,'site':site,'probe':mode,
                    'wire_expected':v.roles[1],**scored(dist,v.roles[1]),
                    'answer_logits':a.tolist(),'final_expected':v.row['expected'],
                    'forward_correct':judgment(z,v.row['expected'])['correct']})
    return states,original,fitted,outcomes


def treatments(model,tokenizer,views,states,original,site_info,point,seed,include_all):
    layer,site=point
    bank=states[point]
    head=site_info['head']
    protected=site_info['protected']
    basis=site_info['basis']
    if not basis.shape[1]:
        raise ValueError('No residual direction available under the protective projection')
    rng=np.random.default_rng(71922+seed)
    random=rng.normal(size=(model.config.width,basis.shape[1]))
    guard=np.column_stack((basis,protected))
    random-=guard@(guard.T@random)
    random,_=np.linalg.qr(random)
    pending=[]
    for v in views.values():
        if v.kind=='same_source' or (not include_all and v.family!='familiar'):
            continue
        other=views[v.pair,1-v.twin,v.kind,v.family]
        good=views[v.pair,v.twin,v.kind,'familiar']
        wrong=views[v.pair,1-v.twin,v.kind,'familiar']
        base=bank[v.key]
        delta=bank[other.key]-base
        swap=basis@(basis.T@delta)
        sham=np.zeros_like(swap)
        own=bank[good.key]
        via_familiar=basis@(basis.T@(bank[wrong.key]-base))
        restore=basis@(basis.T@(own-base))
        length=float(np.linalg.norm(swap))
        orth=random@(basis.T@delta)
        edits=[('width_matched',orth,other),('identity_sham',sham,other),
               ('within_swap',swap,other),('within_restore',swap+(basis@(basis.T@(base-bank[other.key]))),v),
               ('irrelevant_site',swap,other)]
        if v.kind=='original':
            same=views[v.pair,v.twin,'same_source',v.family]
            same_delta=basis@(basis.T@(bank[same.key]-base))
            if np.linalg.norm(same_delta)>0:
                same_delta*=length/np.linalg.norm(same_delta)
            edits.append(('same_source',same_delta,other))
        if v.family!='familiar':
            edits.extend([('familiar_swap',via_familiar,wrong),('familiar_restore',restore,good)])
        for name,edit,target in edits:
            pos=0 if name=='irrelevant_site' else v.position(site)
            observed=base if name=='irrelevant_site' else base+edit
            projected=head.predict_proba(observed.reshape(1,-1))[0]
            raw_sites=[{'before':clf.predict([base])[0].item(),'after':clf.predict([observed])[0].item()}
                       for clf in site_info['others'] if clf is not None]
            pending.append((v,name,edit,pos,target,projected,raw_sites,length))
    prompts=[row[0].prompt for row in pending]
    a,p=forward(model,tokenizer,prompts,[row[2] for row in pending],layer,[row[3] for row in pending])
    output=[]
    for (v,name,edit,pos,target,prob,controls,expected_norm),logits,dist in zip(pending,a,p,strict=True):
        _,before=original[v.key]
        _,donor_eval=original[target.key]
        truth=v.row['expected']
        counterfactual=target.row['expected']
        score=judgment(dist,counterfactual)
        output.append({'group':v.pair,'motif':v.motif,'family':v.family,'twin':v.twin,'kind':v.kind,
                  'configuration_id':v.row['configuration_id'],'layer':layer,'site':site,'patched_token':pos,
                  'method':name,'target_configuration_id':target.row['configuration_id'],
                  'unpatched_correct':judgment(before,truth)['correct'],
                  'unpatched_prediction':judgment(before,truth)['prediction'],
                  'donor_competent':judgment(donor_eval,counterfactual)['correct'],
                  'factual_expected':truth,'target_expected':counterfactual,'true_wire':v.roles[1],
                  'target_wire':target.roles[1],'wire_scores':prob.tolist(),
                  'wire_target':int(prob.argmax())==target.roles[1],
                  'protected_ports':controls,'rank':basis.shape[1],'edit_norm':float(np.linalg.norm(edit)),
                  'within_swap_norm':expected_norm,'answer_logits':logits.tolist(),**score})
    return output


def analyze_key(model,tokenizer,fit_pairs,test_pairs,plan,seed,development):
    from .original_frozen_repair import Rewriters,deterministic,development_examples
    from .second_round_data import graph_from_json,query

    begin=monotonic()
    fit=flatten(fit_pairs,False)
    test=flatten(test_pairs,True)
    all_layers=sorted({1,model.config.layers//2,model.config.layers-2})
    point=plan.get('intervention')
    # Alternative layers remain development outputs. Confirmation reads its sealed primary site.
    layers=all_layers if development else [point['layer'] if point else plan['readout']['layer']]
    states,original,heads,recoverability=extract(model,tokenizer,fit,test,layers,seed)
    interventions=[]
    if development:
        for alt in sorted(heads):
            interventions.extend(treatments(model,tokenizer,test,states,original,heads[alt],alt,seed,False))
    elif point and point['qualified']:
        coordinates=(point['layer'],point['site'])
        interventions=treatments(model,tokenizer,test,states,original,heads[coordinates],coordinates,seed,True)

    views=[v for v in test.values() if v.kind=='original']
    builders=Rewriters(development_examples(fit_pairs,plan['fit_budget_pairs']))
    rewrite_methods=['deterministic','alignment_baseline','learned_slot_alignment','oracle_graph']
    if not development:
        rewrite_methods=list(dict.fromkeys(['deterministic',plan['repair']['comparator'],
                                          plan['repair']['method'],'oracle_graph']))
    predictions=[]
    for v in views:
        a,p=original[v.key]
        predictions.append({'group':v.pair,'motif':v.motif,'family':v.family,'method':'unmodified','twin':v.twin,
                            'configuration_id':v.row['configuration_id'],'expected':v.row['expected'],
                            'answer_logits':a.tolist(),**judgment(p,v.row['expected'])})
    for method in rewrite_methods:
        start=monotonic()
        jobs=[]
        for v in views:
            if method=='oracle_graph':
                graph=graph_from_json(v.row)
                decoded=graph.identifier,query(graph,'synthetic','bench')
            elif method=='deterministic':
                decoded=deterministic(v.prompt)
            else:
                decoded=builders.render(v.prompt,method)
            jobs.append((v,decoded))
        preparation=monotonic()-start
        a,p=forward(model,tokenizer,[decoded[1] if decoded else v.prompt for v,decoded in jobs])
        for (v,decoded),logits,dist in zip(jobs,a,p,strict=True):
            predictions.append({'group':v.pair,'motif':v.motif,'family':v.family,'method':method,'twin':v.twin,
                'configuration_id':v.row['configuration_id'],'expected':v.row['expected'],
                'detected_graph_id':decoded[0] if decoded else None,'decoded_exact':bool(decoded and decoded[0]==v.row['configuration_id']),
                'total_parser_seconds':preparation,'forward_passes':1,'answer_logits':logits.tolist(),
                **judgment(dist,v.row['expected'])})
    return {'predictions':predictions,'probes':recoverability,'interventions':interventions,
            'seconds':monotonic()-begin}
