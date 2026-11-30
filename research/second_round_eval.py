"""Evaluate unaided execution and frozen diagnosis with a common saved interface."""

from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .corpus import canonical_json, file_hash, write_json
from .diagnosis import fit
from .second_round_data import ALPHABET, graph_from_json, query, table_for, verify
from .second_round_train import rows


PENALTIES = (.001, .01, .1)
DRAWS = (15577, 37289, 80173)
FIT_LABELS = 32
DEV_GATES = {'one_step_accuracy': .80, 'pair_accuracy': .25,
             'strict_diagnosis_group_accuracy': .15, 'shortcut_advantage': .10}


@torch.inference_mode()
def score(model, tokenizer, prompts, batch=96):
    device=next(model.parameters()).device
    distribution,features=[],[]
    for start in range(0,len(prompts),batch):
        chunk=[tokenizer.prompt(x) for x in prompts[start:start+batch]]
        width=max(map(len,chunk))
        if width > model.config.context:
            raise ValueError('test prompt exceeded model context')
        ids=torch.tensor([item+(0,)*(width-len(item)) for item in chunk],device=device)
        last=torch.tensor([len(item)-1 for item in chunk],device=device)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            rep=model.hidden(ids)[torch.arange(len(chunk),device=device),last]
            logits=F.linear(rep,model.token.weight).index_select(-1,tokenizer.answer_ids(device)).float()
        distribution.append(F.softmax(logits,dim=-1).cpu())
        features.append(F.normalize(rep.float(),dim=-1).cpu())
    return torch.cat(distribution),torch.cat(features)


def judgment(scores, answer):
    values=scores.tolist() if hasattr(scores,'tolist') else list(scores)
    maximum=max(values)
    best=[i for i,value in enumerate(values) if value==maximum]
    return {'scores':values,'prediction':best[0] if len(best)==1 else None,
            'tie_count':len(best),'expected':answer,'correct':best==[answer]}


def metrics(items, *, grouped):
    total=Counter()
    groups=defaultdict(list)
    ties=0
    for item in items:
        total['items']+=1
        total['items_correct']+=item['correct']
        ties+=item['tie_count']>1
        if grouped:
            groups[item['group']].append(item['correct'])
    total.update(ties=ties,
                 item_accuracy=total['items_correct']/total['items'] if total['items'] else None)
    if grouped:
        good=sum(all(group) for group in groups.values())
        total.update(groups=len(groups),groups_correct=good,group_accuracy=good/len(groups))
    return dict(total)


def case_features(model,tokenizer,environment,groups,scorer=score):
    full_prompts,hidden_prompts, metadata, reference, shortcuts=[],[],[],[],[]
    for group in groups:
        observed=group['observed']
        for item in group['members']:
            graph=graph_from_json(item['graph'])
            metadata.append({'group':group['group'],'expected':item['label'],'motif':item['motif'],
                             'family':item['family'],'configuration_id':item['configuration_id'],
                             'observed':observed,'depth':item['depth'],'template_family':item['template_family']})
            features=[]
            for (leaf,replacement),expected in zip(group['candidate_changes'],item['candidate_outputs'],strict=True):
                candidate=graph.with_leaf(leaf,replacement)
                full_prompts.append(query(candidate,environment,item['template_family']))
                hidden_prompts.append(query(candidate,environment,item['template_family'],hide_wiring=True))
                features.append(([float(leaf==i) for i in range(4)] + [float(replacement==i) for i in ALPHABET],
                                 [float(v==k) for v in candidate.leaves for k in ALPHABET]
                                 + [float(r==k) for r in candidate.rules for k in range(8)]
                                 + [float(observed==k) for k in ALPHABET]))
            shortcuts.append(features)
            reference.append(item['candidate_outputs'])
    count=len(metadata)
    full_p,full_h=scorer(model,tokenizer,full_prompts)
    hidden_p,hidden_h=scorer(model,tokenizer,hidden_prompts)
    obs=torch.tensor([row['observed'] for row in metadata]).repeat_interleave(3)
    index=torch.arange(count*3)
    p=full_p[index,obs].view(count,3,1)
    hidden=hidden_p[index,obs].view(count,3,1)
    dense=torch.cat((full_h.reshape(count,3,-1),p),dim=-1)
    masked=torch.cat((hidden_h.reshape(count,3,-1),hidden),dim=-1)
    candidate_only=torch.tensor([[pair[0] for pair in candidates] for candidates in shortcuts])
    feature_only=torch.tensor([[pair[1] for pair in candidates] for candidates in shortcuts])
    return metadata,{'readout':dense,'wiring_hidden':masked,'candidate_only':candidate_only,
                     'feature_only':feature_only},p.squeeze(-1),reference


def readout_indices(meta,seed):
    rng=Random(seed)
    families=defaultdict(dict)
    for i,row in enumerate(meta):
        families[row['family']].setdefault(row['group'],[]).append(i)
    if len(families)!=4:
        raise ValueError('expected four readout families')
    selected=[]
    for family,groups in sorted(families.items()):
        group_keys=sorted(groups)
        rng.shuffle(group_keys)
        for i,key in enumerate(group_keys[:FIT_LABELS//4]):
            label=(i+family)%3
            selected.append(next(j for j in groups[key] if meta[j]['expected']==label))
    if len(selected)!=FIT_LABELS:
        raise ValueError('insufficient fitting cases')
    return selected


def evaluate(model,tokenizer,directory,environment,output,*,phase='development',scorer=score):
    if phase not in ('development','confirmation'):
        raise ValueError('unknown scoring phase')
    output.mkdir(parents=True,exist_ok=False)
    bench=json.loads((directory/'manifest.json').read_text())
    records=bench['records']
    allowed=['primitives',phase+'_rewiring',phase+'_diagnosis','fit_diagnosis','validation_diagnosis']
    if phase=='confirmation':
        allowed.append('deeper')
    for key in allowed:
        row=records[key]
        if file_hash(directory/row['file'])!=row['sha256']:
            raise ValueError(f'benchmark input changed: {key}')
    def load(key):
        return rows(directory/records[key]['file'])

    reference=table_for(environment)
    primitives=load('primitives')
    primitive_results={}
    recovered_tables={}
    all_items=[]
    for key in ('lookup_prompt','one_step_prompt'):
        distribution,_=scorer(model,tokenizer,[r[key] for r in primitives])
        scored=[dict(judgment(v,r['expected']),condition=key,kind='trained_pair_recall',
                     configuration_id=r['configuration_id'],rule=r['rule'],inputs=r['inputs'])
                for v,r in zip(distribution,primitives,strict=True)]
        primitive_results[key]=metrics(scored,grouped=False)
        all_items.extend(scored)
        entries={(item['rule'],*item['inputs']):item['prediction'] for item in scored}
        condition='recovered' if key=='lookup_prompt' else 'recovered_one_step'
        recovered_tables[condition]=tuple(tuple(tuple(entries[rule,first,second] for second in ALPHABET)
                                                for first in ALPHABET) for rule in range(8))
    parts=[(pair,m) for pair in load(phase+'_rewiring') for m in pair['members']]
    rendered=[query(graph_from_json(item['graph']),environment,item['template_family']) for _,item in parts]
    predicted,_=scorer(model,tokenizer,rendered)
    composition=[]
    composition_controls=defaultdict(list)
    for prob,(pair,item) in zip(predicted,parts,strict=True):
        graph=graph_from_json(item['graph'])
        gold=verify(graph,environment,reference)
        if gold!=item['expected']:
            raise ValueError('frozen composition reference differs')
        metadata=dict(group=pair['group'],motif=item['motif'],configuration_id=item['configuration_id'],
                      depth=item['depth'],template_family=item['template_family'],kind='composition')
        composition.append({**metadata,**judgment(prob,gold),'condition':'unaided'})
        controls={'reference':gold,**{f'constant_{value}':value for value in ALPHABET}}
        for condition,table in recovered_tables.items():
            try:
                controls[condition]=graph.execute(table)[0]
            except TypeError:
                controls[condition]=None
        for condition,answer in controls.items():
            composition_controls[condition].append({**metadata,'expected':gold,'prediction':answer,
                'tie_count':int(answer is None)+1,'correct':answer==gold,'condition':condition})
    by_motif=defaultdict(list)
    for item in composition:
        by_motif[item['motif']].append(item)
    all_items.extend(composition)
    for sample in composition_controls.values():
        all_items.extend(sample)
    if phase=='confirmation':
        deeper=load('deeper')
        depth_scores,_=scorer(model,tokenizer,[query(graph_from_json(x['graph']),environment,x['template_family'])
                                              for x in deeper])
        deeper_items=[{**judgment(v,r['expected']),'kind':'depth_extrapolation','condition':'unaided',
                       'configuration_id':r['configuration_id'],'motif':r['motif'],'depth':r['depth']}
                      for v,r in zip(depth_scores,deeper,strict=True)]
        all_items.extend(deeper_items)
    else:
        deeper_items=[]

    fit_groups,val_groups,test_groups=map(load,['fit_diagnosis','validation_diagnosis',phase+'_diagnosis'])
    fit_meta,fit_features,_,_=case_features(model,tokenizer,environment,fit_groups,scorer)
    val_meta,val_features,_,_=case_features(model,tokenizer,environment,val_groups,scorer)
    test_meta,test_features,zero,answers=case_features(model,tokenizer,environment,test_groups,scorer)
    fit_labels=torch.tensor([r['expected'] for r in fit_meta])
    val_labels=torch.tensor([r['expected'] for r in val_meta])
    diagnosis={}
    by_case=[]
    cases=[(grp,item) for grp in test_groups for item in grp['members']]
    for case,(grp,item),zero_scores,reference_answers in zip(test_meta,cases,zero,answers,strict=True):
        graph=graph_from_json(item['graph'])
        if [verify(graph.with_leaf(*mod),environment,reference) for mod in grp['candidate_changes']]!=reference_answers:
            raise ValueError('diagnosis labels disagree with active executor')
        oracle=[int(x==grp['observed']) for x in reference_answers]
        per_case={'zero_label':zero_scores,'reference':torch.tensor(oracle),
                  **{f'constant_{i}':torch.tensor([float(j==i) for j in range(3)]) for i in range(3)}}
        for condition,table in recovered_tables.items():
            try:
                routed=[graph.with_leaf(*mod).execute(table)[0] for mod in grp['candidate_changes']]
            except TypeError:
                routed=[None]*len(grp['candidate_changes'])
            per_case[condition]=torch.tensor([int(x==grp['observed']) for x in routed])
        for mode,values in per_case.items():
            by_case.append({**case,**judgment(values,case['expected']),'kind':'diagnosis','condition':mode})
    for name in {x['condition'] for x in by_case}:
        diagnosis[name]=metrics([item for item in by_case if item['condition']==name],grouped=True)
    all_items.extend(by_case)
    for mode in fit_features:
        draw_stats=[]
        for seed in DRAWS:
            selected=readout_indices(fit_meta,seed)
            candidates=[(p,fit(fit_features[mode][selected],fit_labels[selected],p)) for p in PENALTIES]
            chosen,weights=min(candidates,key=lambda row:(F.cross_entropy(val_features[mode]@row[1],val_labels).item(),
                                                        row[0]))
            output_scores=test_features[mode]@weights
            decisions=[{**case,**judgment(v,case['expected']),'condition':mode,'draw':seed,'kind':'diagnosis'}
                       for case,v in zip(test_meta,output_scores,strict=True)]
            all_items.extend(decisions)
            draw_stats.append({'draw':seed,'penalty':chosen,**metrics(decisions,grouped=True)})
        diagnosis[mode]={'draws':draw_stats,'item_accuracy':sum(d['item_accuracy'] for d in draw_stats)/len(DRAWS),
                         'group_accuracy':sum(d['group_accuracy'] for d in draw_stats)/len(DRAWS)}

    compose=metrics(composition,grouped=True)
    comp_reference=metrics(composition_controls['reference'],grouped=True)
    if comp_reference['group_accuracy']!=1 or diagnosis['reference']['group_accuracy']!=1:
        raise ValueError('reference executor failed a scored item')
    strongest=max(diagnosis[name]['group_accuracy'] for name in ('candidate_only','wiring_hidden','feature_only'))
    gate_values={'one_step_accuracy':primitive_results['one_step_prompt']['item_accuracy'],
                 'pair_accuracy':compose['group_accuracy'],
                 'strict_diagnosis_group_accuracy':diagnosis['readout']['group_accuracy'],
                 'shortcut_advantage':diagnosis['readout']['group_accuracy']-strongest}
    gates={key:{'value':gate_values[key],'threshold':threshold,'pass':gate_values[key]>=threshold}
           for key,threshold in DEV_GATES.items()}
    summary={'environment':environment,'phase':phase,'benchmark_sha256':file_hash(directory/'manifest.json'),
             'primitive':primitive_results,'composition':compose,
             'composition_by_motif':{key:metrics(group,grouped=True) for key,group in sorted(by_motif.items())},
             'composition_controls': {key:metrics(val,grouped=True) for key,val in sorted(composition_controls.items())},
             'deeper':metrics(deeper_items,grouped=False) if deeper_items else None,
             'diagnosis':diagnosis,'development_gate':gates,
             'readout_settings':{'fit_labels_per_environment':FIT_LABELS,'draws':DRAWS,'penalties':PENALTIES,
                                 'features':'L2-normalized final decoder hidden state at the final prompt token and the probability of the observed value under the five legal outputs.',
                                 'wiring_hidden':'Same frozen features after removing ordered input clauses.',
                                 'candidate_only':'One-hot changed leaf and replacement level.',
                                 'feature_only':'One-hot post-change leaf values, ordered rule IDs, and observed value. No wiring or model features.',
                                 'tie_scoring':'A tied case is incorrect and cannot contribute to a strictly correct group.'}}
    path=output/'predictions.jsonl'
    path.write_text(''.join(canonical_json(row)+'\n' for row in all_items))
    summary['predictions_sha256']=file_hash(path)
    write_json(output/'summary.json',summary)
    return summary
