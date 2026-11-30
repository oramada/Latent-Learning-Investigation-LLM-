"""Build disjoint later diagnosis and compound-intervention panels for Stage 3."""

import argparse
from collections import defaultdict
from itertools import permutations
import json
from pathlib import Path
from random import Random

from .corpus import file_hash,write_json
from .final_crossed_test import parse_prompt,previous_devices
from .latent_diagnosis_data import group_panel
from .second_round_data import ALPHABET,LEAF_NAMES,query,table_for,verify,write_rows
from .second_round_wiring import graph,motif_code


def independent_prompt(device):
    segments=query(device,'synthetic','worksheet').removesuffix(' Final output:').split('. ')
    head,*clauses=segments
    values=clauses[:4]
    operation_clauses=clauses[4:]
    return '. '.join([head,*[x.removesuffix('.') for x in operation_clauses],*values])+'. Final output:'


def target_panel(name,count,motifs,seen):
    """Select which joint source-setting and connection edit reaches a revealed value."""
    rng=Random(f'fresh compound intervention v1/{name}')
    table=table_for('synthetic')
    out=[]
    for family in range(4):
        rules=[r for r in permutations(range(8),2) if r[-1]//2==family]
        for observed in ALPHABET:
            filled=0
            for _ in range(300000):
                if filled==count//20:
                    break
                motif=rng.choice(motifs)
                pair=rng.choice(rules)
                base_port=rng.randrange(4)
                ports=rng.sample([p for p in range(4) if p!=base_port],3)
                setting_leaf=rng.randrange(4)
                settings=rng.sample(list(ALPHABET),3)
                values=tuple(rng.choices(ALPHABET,k=4))
                assignments=sorted(set(permutations(values)))
                rng.shuffle(assignments)
                labels=defaultdict(dict)
                for leaves in assignments:
                    if leaves[setting_leaf] in settings:
                        continue
                    base=graph(motif,pair,leaves,base_port)
                    before=verify(base,'synthetic',table)
                    if before==observed:
                        continue
                    edits=[graph(motif,pair,leaves,port).with_leaf(setting_leaf,value)
                           for port,value in zip(ports,settings,strict=True)]
                    ids={base.identifier,*[item.identifier for item in edits]}
                    if ids&seen:
                        continue
                    gold=[verify(d,'synthetic',table) for d in edits]
                    if gold.count(observed)!=1:
                        continue
                    winner=gold.index(observed)
                    # Candidate configurations also remain unique across cases within a group.
                    if any(ids&stored[3] for stored in labels[before].values()):
                        continue
                    labels[before].setdefault(winner,(base,edits,gold,ids))
                    if len(labels[before])!=3:
                        continue
                    members=[]
                    order=list(labels[before].items())
                    rng.shuffle(order)
                    for label,(device,variants,outputs,used) in order:
                        seen.update(used)
                        choices=[]
                        for g,answer in zip(variants,outputs,strict=True):
                            familiar=query(g,'synthetic','bench')
                            unfamiliar=independent_prompt(g)
                            lead,*body=unfamiliar.removesuffix(' Final output:').removesuffix('.').split('. ')
                            inverse='. '.join([lead,*body[4:],*body[:4]])+'. Final output:'
                            if (parse_prompt(familiar,'synthetic','bench',4,2)!=g or
                                    parse_prompt(inverse,'synthetic','worksheet',4,2)!=g or
                                    verify(g,'synthetic',table)!=answer):
                                raise ValueError('Compound prompt changed its graph or answer')
                            choices.append({'configuration_id':g.identifier,'expected':answer,
                                            'prompts':{'familiar':familiar,'unfamiliar':unfamiliar}})
                        members.append({'configuration_id':device.identifier,'expected_candidate':label,
                                        'leaves':device.leaves,'rules':device.rules,'inputs':device.inputs,
                                        'candidates':choices})
                    out.append({'group':f'{name}/{len(out):04d}','observed':observed,'before':before,
                                'motif':motif_code(motif),'rule_family':family,
                                'templates':{'familiar':'bench','unfamiliar':'operations-before-sources'},
                                'candidate_ports':ports,'source_leaf':LEAF_NAMES[setting_leaf],
                                'source_settings':settings,'members':members})
                    filled+=1
                    break
            if filled!=count//20:
                raise ValueError(f'Compound target panel support failed for {name}/{family}/{observed}')
    rng.shuffle(out)
    return out


def build(destination):
    from .latent_diagnosis_data import REGIMES
    repo=Path.cwd()
    former=repo/'results/second-round-v1'
    assets=repo/'artifacts/second-round-v1'
    phase2=repo/'artifacts/latent-learning-program-v1/panels'
    old=json.loads((former/'wiring-revision/protocol.json').read_text())
    manifest,seen,_=previous_devices(assets/'wiring-revision-inputs/synthetic.tar.gz',
        old['bundles_sha256']['synthetic'],repo/'results',assets/'candidate-confirmation/synthetic','synthetic')
    for name in REGIMES:
        for line in (phase2/f'{name}.jsonl').open():
            for member in json.loads(line)['members']:
                seen.add(member['configuration_id'])
                seen.update(x['configuration_id'] for x in member['candidates'])
    for line in (repo/'results/final-crossed-test-v1/synthetic.jsonl').open():
        seen.update(r['configuration_id'] for r in json.loads(line)['members'])
    destination.mkdir(exist_ok=False,parents=True)
    table=table_for('synthetic')
    before=len(seen)
    panels={}
    for name,count,source in (
        ('diagnosis-fit',320,'development'),('diagnosis-validation',80,'development'),
        ('diagnosis-primary',320,'confirmation'),('diagnosis-replication',320,'confirmation'),
        ('intervention-fit',320,'development'),('intervention-validation',80,'development'),
        ('intervention-test',320,'confirmation')):
        if name.startswith('diagnosis'):
            groups=group_panel(f'stage3-{name}',count,manifest['motifs'][source],table,seen)
        else:
            groups=target_panel(name,count,manifest['motifs'][source],seen)
        panels[name]={**write_rows(destination/f'{name}.jsonl',groups),'groups':len(groups),'motifs':source}
        print(name,len(groups),'groups',flush=True)
    if len(seen)-before!=sum(p['groups']*12 for p in panels.values()):
        raise ValueError('Later task groups did not remain strictly graph-disjoint')
    write_json(destination/'split_manifest.json',{'records':panels,
               'earlier_diagnosis_split_sha256':file_hash(phase2/'split_manifest.json'),
               'oracle_case_accuracy':1.,'compound_template':'Retain all clauses and move source assignments after the operations.'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination',type=Path)
    build(p.parse_args().destination)
