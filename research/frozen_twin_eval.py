"""Assays for evidence sufficiency, frozen readout, and graph-mediated causality."""

from collections import Counter
from hashlib import sha256
from itertools import permutations,product
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

from .frozen_interface import Parser
from .frozen_renderer import FAMILIES, render, values
from .frozen_twins import (ADJ,VALUES,actions,connect,device_candidates,device_value,
                           digest,distance,maze_from_observations,maze_known,maze_value,rng_for)

DEVICE_TRIALS=tuple(rng_for('fixed neural response bank').sample(VALUES,36))
MAZE_TRIALS=tuple((s,a) for s,opts in ADJ.items() for a in opts)
INDEX={key:i for i,key in enumerate(MAZE_TRIALS)}
CONTROL_PARSERS=('familiar_only','repair','augmentation_ablation')


def snapshot(rows,model,blank=False):
    domain=model.domain
    trials=DEVICE_TRIALS if domain=='device' else MAZE_TRIALS
    keys=[]
    history=[]
    public=[]
    for row in rows:
        for condition,twin in product(('ambiguous','informative'),range(2)):
            keys.append((row['pair'],condition,twin))
            history.append(row['exposure'][condition][twin])
            info=row['public']
            public.append([*info['motif'],*info['rules']] if domain=='device' else [])
    device=next(model.parameters()).device
    x=torch.tensor(history,dtype=torch.long,device=device)
    meta=torch.tensor(public,dtype=torch.long,device=device)
    q=torch.tensor(trials,device=device)
    if blank:
        x=torch.full_like(x,8 if domain=='device' else 16)
    compiled={}
    with torch.inference_mode():
        for offset in range(0,len(keys),48):
            z=model.freeze(x[offset:offset+48],meta[offset:offset+48])
            bank=model.decode(z,q[None].expand(len(z),-1,-1)).softmax(-1).cpu()
            states=z.cpu()
            for i,(key,obs) in enumerate(zip(keys[offset:offset+48],states,strict=True)):
                h=torch.cat((obs[0],obs[-1],obs.mean(0))).numpy()
                compiled[key]={'state':obs,'hidden':h,'probability':bank[i].numpy()}
    for row in rows:
        k=row['pair']
        if not torch.equal(compiled[k,'ambiguous',0]['state'],compiled[k,'ambiguous',1]['state']):
            raise ValueError(f'Shared history generated a different frozen state: {k}')
    return compiled


def probability(model,states,queries):
    device=next(model.parameters()).device
    outputs=[]
    with torch.inference_mode():
        for start in range(0,len(queries),64):
            z=torch.stack(states[start:start+64]).to(device,non_blocking=True)
            q=torch.tensor(queries[start:start+64],device=device)[:,None,:]
            outputs.extend(model.decode(z,q)[:,0,:].float().softmax(-1).cpu().numpy())
    return outputs


def device_enumerate(case,prob):
    info=case['public']
    likelihood=[]
    for port in range(4):
        outcomes=[device_value(info['motif'],info['rules'],port,x) for x in DEVICE_TRIALS]
        likelihood.append(np.log(np.clip(prob[np.arange(len(outcomes)),outcomes],1e-8,1)).mean())
    return np.asarray(likelihood)


def maze_map(probs):
    world=[{} for _ in ADJ]
    for s,opts in ADJ.items():
        for a,t in opts.items():
            if t<s:
                continue
            clockwise=probs[INDEX[s,a]]
            reverse=probs[INDEX[t,(a+2)%4]]
            if clockwise[t]+reverse[s]>clockwise[s]+reverse[t]:
                connect(world,s,a,t)
    return world


def maze_action(world,q):
    if q is None or q[0]==q[1] or q[2] in q[:2] or any(n not in ADJ for n in q[:2]) or not 0<=q[2]<=16:
        return None
    found=actions(world,*q[:2],None if q[2]==16 else q[2])
    return found[0] if len(found)==1 else None


def map_with(world,s,a,t,opened):
    edited=[dict(e) for e in world]
    if opened:
        connect(edited,s,a,t)
    else:
        edited[s].pop(a,None)
        edited[t].pop((a+2)%4,None)
    return edited


def copy_actual(row,twin):
    return [{int(k):v for k,v in slots.items()} for slots in row['worlds'][twin]]


def route(world,prediction,q,horizon=32):
    if q is None or q[0]==q[1] or q[2] in q[:2]:
        return 0,0,[],False
    cell,goal,avoid=q
    learn=[dict(e) for e in prediction]
    history=[]
    visited=set()
    for _ in range(horizon):
        if cell==goal:
            break
        step=maze_action(learn,(cell,goal,avoid))
        if step is None:
            possible=[a for a,t in ADJ[cell].items() if t!=avoid]
            if not possible:
                break
            step=min(possible,key=lambda a:((cell,a) in visited,a))
        visited.add((cell,step))
        nxt=maze_value(world,cell,step)
        learn=map_with(learn,cell,step,ADJ[cell][step],nxt!=cell)
        history.append((cell,step,nxt))
        cell=nxt
        if cell==avoid:
            break
    return int(cell==goal),len(history),history,cell==avoid


def raw_features(row,condition,twin):
    info=row['public']
    obs=row['exposure'][condition][twin]
    raw=[v for record in obs for v in record]
    if row['domain']=='device':
        raw.extend((*info['motif'],*info['rules']))
    return np.asarray(raw,dtype=np.float64)


def descriptor(case,mode,raw,random):
    if mode=='hidden':
        return case['hidden']
    if mode=='probability':
        return case['probability'].ravel()
    if mode=='combined':
        return np.r_[case['hidden'],case['probability'].ravel()]
    if mode=='input_only':
        return raw
    if mode=='untrained':
        return random['hidden']
    raise ValueError(f'Unknown feature mode {mode}')


def learn_mode(rows,states,untrained,task,mode,budget,objective,domain,seed):
    selection=list(rows)
    rng_for('sealed fitting draw',seed,domain,task).shuffle(selection)
    a,b=[],[]
    for row in selection[:budget]:
        for twin in range(2):
            event=(row['pair'],'informative',twin)
            default=states[event]
            raw=raw_features(row,'informative',twin)
            feature=descriptor(default,mode,raw,untrained[event])
            if task!='structure':
                feature=np.r_[feature,values(domain,row['question'],objective)]
            elif domain=='maze':
                feature=np.r_[feature,row['witness']['hidden_slot'][:2]]
            a.append(feature)
            b.append(row['targets'][task][twin])
    if len(set(b))<2:
        raise ValueError('Fitting draw needs more than one class')
    scale=StandardScaler().fit(a)
    model=LogisticRegression(max_iter=800,C=.04).fit(scale.transform(a),b)
    return scale,model,Counter(b).most_common(1)[0][0]


def predict_mode(components,rows):
    scale,model,_=components
    p=model.predict_proba(scale.transform(rows))
    return list(zip(model.classes_[p.argmax(1)].tolist(),p.tolist(),strict=True))




def reveal(stored):
    """Realize the late query after the encoder outputs have been hashed."""
    seed=stored['witness']['query_draw_seed']
    if stored['domain']=='device':
        rng=rng_for('post-freeze device choice',seed,stored['state_commitment'])
        if rng.randrange(2):
            return stored|{'question':stored['edited_question'],'edited_question':stored['question'],
                           'targets':stored['edited_targets'],'edited_targets':stored['targets']}
        return stored
    start_slot,_,_=stored['witness']['hidden_slot']
    raw=[copy_actual(stored,i) for i in range(2)]
    closed,opened=sorted(raw,key=lambda world:sum(map(len,world)))
    _,_,neighbor=stored['witness']['hidden_slot']
    eligible=[(x,g) for x,g in permutations(ADJ,2) if x not in (start_slot,neighbor)
              and len(a:=actions(closed,x,g))==len(b:=actions(opened,x,g))==1 and a!=b]
    rng=rng_for('late-mazes',seed,stored['state_commitment'])
    if rng.choice(eligible)!=(stored['question']['start'],stored['question']['goal']):
        raise ValueError('Runtime draw and maze oracle witness disagree')
    return stored


def state_counterfactuals(model,state,truth,other):
    """Edit only the selected port-logit margin via the decoder-visible anchor."""
    w=model.port_head.weight.detach().cpu().float()
    bias=model.port_head.bias.detach().cpu().float()
    logits=w@state[0]+bias
    inverse=torch.linalg.pinv(w)
    residual=logits[truth]-logits[other]
    magnitude=max(float(residual.abs()),2.)
    variants={'neural_sham':residual,'neural_erase':0.,'neural_wrong':-magnitude,
              'neural_restore':magnitude}
    output={}
    for method,distance in variants.items():
        delta=torch.zeros_like(logits)
        delta[truth]=(distance-residual)/2
        delta[other]=-delta[truth]
        edited=state.clone()
        edited[0]+=inverse@delta
        if not torch.allclose(w@(edited[0]-state[0]),delta,atol=2e-5,rtol=2e-5):
            raise ValueError('Selective latent contrast moved another registered port logit')
        output[method]=edited
    positions=[j for j in range(4) if j not in (truth,other)]
    unwanted=torch.zeros_like(logits)
    unwanted[positions[0]]=magnitude/2
    unwanted[positions[1]]=-magnitude/2
    edited=state.clone()
    edited[0]+=inverse@unwanted
    output['neural_irrelevant']=edited
    return output


def evaluate(frozen,fit_rows,rows,untrained,wordings,budgets,seed,repair_panel=False):
    domain=frozen.domain
    started=time.monotonic()
    states=snapshot(rows,frozen)
    empty=snapshot(rows,frozen,True)
    training=snapshot(fit_rows,frozen)
    untrained_training=snapshot(fit_rows,untrained)
    untrained_states=snapshot(rows,untrained)
    interfaces={label:Parser(domain,label) for label in CONTROL_PARSERS}
    trained_probes={}
    tasks=('effect','structure') if domain=='device' else ('effect','structure','avoidance')
    modes=('probability','hidden','combined','input_only','untrained')
    for task,mode,budget in product(tasks,modes,budgets):
        objective='effect' if task=='structure' else task
        trained_probes[task,mode,budget]=learn_mode(fit_rows,training,untrained_training,task,mode,budget,
                                                   objective,domain,seed)
    items=[]
    pending=[]
    replays=[]
    for stored in rows:
        ident=stored['pair']
        commitments={f'{arm}/{twin}':sha256(states[ident,arm,twin]['state'].numpy().tobytes()).hexdigest()
                     for arm,twin in product(('ambiguous','informative'),range(2))}
        row=reveal(stored)
        query_hash=digest((row['question'],row['edited_question']))
        for condition,twin in product(('ambiguous','informative'),range(2)):
            key=ident,condition,twin
            state=states[key]
            raw=row['exposure'][condition][twin]
            underlying=raw_features(row,condition,twin)
            history={'pair':ident,'world_twin':twin,'evidence':condition,'stratum':row['stratum'],
                     'family':row['family'],'domain':domain,'seed':seed,
                     'frozen_state_sha256':commitments[f'{condition}/{twin}'],'late_query_sha256':query_hash}
            if domain=='device':
                direct_graph=int(device_enumerate(row,state['probability']).argmax())
                empty_graph=int(device_enumerate(row,empty[key]['probability']).argmax())
                actual_graph=row['targets']['structure'][twin]
                wrong_graph=row['targets']['structure'][1-twin]
                raw_graph=device_candidates(row['public']['motif'],row['public']['rules'],raw)[0]
            else:
                direct_graph=maze_map(state['probability'])
                empty_graph=maze_map(empty[key]['probability'])
                actual_graph=copy_actual(row,twin)
                wrong_graph=copy_actual(row,1-twin)
                s,a,t=row['witness']['hidden_slot']
                known=maze_known(raw)
                raw_graph=maze_from_observations(raw,s,a,t,known.get((s,a),s)==t)
            for task in tasks:
                expected=row['targets'][task][twin]
                natural=values(domain,row['question'],task)
                def save(method,prediction,wording='canonical',extra=None,expected_override=None):
                    answer=expected if expected_override is None else expected_override
                    out=history|{'method':method,'wording':wording,'task':task,'expected':answer,
                          'prediction':prediction,'correct':prediction==answer,
                          'panel':'repair-test' if repair_panel else 'main'}
                    items.append(out|(extra or {}))
                def decode_graph(graph,q):
                    if domain=='device':
                        if graph is None:
                            return None
                        if task=='structure':
                            return graph
                        info=row['public']
                        return device_value(info['motif'],info['rules'],graph,q)
                    if task=='structure':
                        s,a,t=row['witness']['hidden_slot']
                        return maze_value(graph,s,a)
                    return maze_action(graph,q)
                save('full_world_oracle',decode_graph(actual_graph,natural))
                save('exact_replay',decode_graph(raw_graph,natural))
                save('learned_graph',decode_graph(direct_graph,natural))
                save('empty_history',decode_graph(empty_graph,natural))
                if task=='effect' and domain=='maze':
                    targets=np.asarray([maze_value(actual_graph,s,a) for s,a in MAZE_TRIALS])
                    forecast=state['probability']
                    observed=forecast[np.arange(len(targets)),targets]
                    save('transition_audit',int(np.array_equal(forecast.argmax(-1),targets)),
                         extra={'mean_nll':float(-np.log(np.clip(observed,1e-8,1)).mean()),
                                'mean_brier':float(((forecast-np.eye(16)[targets])**2).sum(-1).mean()),
                                'transition_accuracy':float((forecast.argmax(-1)==targets).mean())},expected_override=1)
                if task=='structure':
                    majority=int(trained_probes[task,'hidden',budgets[0]][2])
                    save('majority_baseline',majority)
                if domain=='device' and task=='effect' and not repair_panel:
                    for name,slot in (('model_graph_serialized',direct_graph),('oracle_graph_serialized',actual_graph)):
                        info=row['public']
                        synthetic=[(*x,device_value(info['motif'],info['rules'],slot,x)) for x in DEVICE_TRIALS[:8]]
                        replays.append((synthetic,[*info['motif'],*info['rules']],natural,history|{
                            'method':name,'task':task,'wording':'canonical','panel':'main','expected':expected}))
                    if frozen.rule_conditioned and condition=='informative':
                        patches=state_counterfactuals(frozen,state['state'],actual_graph,wrong_graph)
                        for name,counterfactual_state in patches.items():
                            pending.append((counterfactual_state,natural,history|{'method':name,'wording':'canonical',
                                'task':task,'expected':expected,'counterfactual_expected':row['targets'][task][1-twin],
                                'panel':'main'}))
                if domain=='maze' and task=='effect':
                    save('exact_structure',int(direct_graph==actual_graph),expected_override=1)
                    for method,graph in [('learned_graph_route',direct_graph),('replay_route',raw_graph),
                                         ('oracle_route',actual_graph),('empty_history_route',empty_graph)]:
                        reach,steps,trajectory,avoid_hit=route(actual_graph,graph,natural)
                        save(method,reach,extra={'steps':steps,'route':trajectory,'avoid_hit':avoid_hit},
                             expected_override=1)
                if condition=='informative':
                    if domain=='device':
                        masked=None
                        correct_graph=actual_graph
                        wrong=wrong_graph
                        meaningful=[k for k in range(4) if k not in (row['public']['motif'][1],
                                    row['public']['motif'][2],direct_graph,actual_graph,wrong_graph)]
                        irrelevant=list(natural)
                        if meaningful and task=='effect':
                            irrelevant[meaningful[0]]=(irrelevant[meaningful[0]]+1)%5
                            if decode_graph(actual_graph,irrelevant)!=expected:
                                raise ValueError('Irrelevant edit changed reference')
                    else:
                        masked=map_with(direct_graph,s,a,t,False)
                        correct_graph=map_with(direct_graph,s,a,t,a in actual_graph[s])
                        wrong=map_with(direct_graph,s,a,t,a in wrong_graph[s])
                        irrelevant=list(natural)
                        meaningful=[(u,b,v) for u,opts in ADJ.items() for b,v in opts.items()
                             if u<v and {u,v}.isdisjoint({s,t}) and all(
                                 decode_graph(map_with(g,u,b,v,b not in g[u]),natural)==decode_graph(g,natural)
                                 for g in (actual_graph,wrong_graph,direct_graph))]
                    save('feature_mask',decode_graph(masked,natural),extra={'mask_is_abstain':domain=='device'})
                    save('feature_correct',decode_graph(correct_graph,natural))
                    restore=correct_graph if domain=='device' else map_with(masked,s,a,t,a in actual_graph[s])
                    save('feature_restore',decode_graph(restore,natural))
                    save('feature_sham',decode_graph(direct_graph,natural))
                    save('feature_wrong',decode_graph(wrong,natural),extra={
                         'counterfactual_expected':row['targets'][task][1-twin],
                         'counterfactual_correct':decode_graph(wrong,natural)==row['targets'][task][1-twin]})
                    if meaningful:
                        if domain=='maze':
                            u,b,v=meaningful[0]
                            ig=map_with(direct_graph,u,b,v,b not in direct_graph[u])
                        else:
                            ig=direct_graph
                        save('feature_irrelevant',decode_graph(ig,irrelevant),extra={'irrelevant_edit_tested':True})
                for family in wordings:
                    for parser_name in CONTROL_PARSERS if repair_panel else ('familiar_only',):
                        text=render(domain,row['question'],task,family) if not(domain=='maze' and task=='structure') else ''
                        parsed=natural if family=='canonical' or task=='structure' else interfaces[parser_name].decode(text)
                        parsable=parsed is not None
                        semantically_correct=parsed==natural
                        method={'familiar_only':'direct','repair':'repaired_readout',
                                'augmentation_ablation':'repair_ablation'}[parser_name]
                        details={'parser_exact':semantically_correct,'query':text}
                        if domain=='device' and task=='effect':
                            if not parsable:
                                save(method,None,family,details)
                            else:
                                pending.append((state['state'],parsed,history|{'method':method,'wording':family,
                                    'task':task,'expected':expected,**details,'panel':'repair-test' if repair_panel else 'main'}))
                        else:
                            save(method,decode_graph(direct_graph,parsed),family,details)
                        if task=='effect' and family!='canonical' and not repair_panel:
                            updated=values(domain,row['edited_question'],task)
                            text=render(domain,row['edited_question'],task,family)
                            detected=interfaces[parser_name].decode(text)
                            extra={'parser_exact':detected==updated,'query':text,'reference_changes':
                                   row['edited_targets'][task][twin]!=expected}
                            if domain=='device' and detected is not None:
                                pending.append((state['state'],detected,history|{'method':'direct_meaning_edit','wording':family,
                                    'task':task,'expected':row['edited_targets'][task][twin],'panel':'main',**extra}))
                            else:
                                save('direct_meaning_edit',decode_graph(direct_graph,detected) if domain=='maze' else None,
                                     family,extra,row['edited_targets'][task][twin])
                if not repair_panel:
                    for mode,budget in product(modes,budgets):
                        f=descriptor(state,mode,underlying,untrained_states[key])
                        if task=='structure':
                            if domain=='maze':
                                f=np.r_[f,row['witness']['hidden_slot'][:2]]
                        else:
                            f=np.r_[f,natural]
                        label,p=predict_mode(trained_probes[task,mode,budget],[f])[0]
                        save(f'probe_{mode}',label,extra={'fitting_groups':budget,'score_vector':p})
    if pending:
        batch=probability(frozen,[r[0] for r in pending],[r[1] for r in pending])
        for (_,_,r),p in zip(pending,batch,strict=True):
            predicted=int(np.argmax(p))
            cf=r.get('counterfactual_expected')
            items.append(r|{'prediction':predicted,'correct':predicted==r['expected'],'score_vector':p.tolist(),
                            'counterfactual_correct':predicted==cf if cf is not None else None})
    if replays:
        device=next(frozen.parameters()).device
        with torch.inference_mode():
            for start in range(0,len(replays),64):
                subset=replays[start:start+64]
                x,m,q=(torch.tensor([row[i] for row in subset],device=device) for i in range(3))
                estimates=frozen(x,m,q[:,None,:])[:,0,:].softmax(-1).cpu().numpy()
                for (_,_,_,r),p in zip(subset,estimates,strict=True):
                    predicted=int(p.argmax())
                    items.append(r|{'prediction':predicted,'correct':predicted==r['expected'],'score_vector':p.tolist()})
    return items,time.monotonic()-started
