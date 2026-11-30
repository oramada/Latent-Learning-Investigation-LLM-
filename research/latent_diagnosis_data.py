"""Generate fresh matched diagnosis groups for withheld connection-change targets."""

import argparse
from collections import Counter, defaultdict
from itertools import permutations
import json
from pathlib import Path
from random import Random

from .corpus import file_hash, write_json
from .final_crossed_test import parse_prompt, previous_devices
from .second_round_data import ALPHABET, graph_from_json, query, table_for, verify, write_rows
from .second_round_wiring import graph, motif_code


SEED = 702153
REGIMES = ('fit','validation','pilot','test-familiar','test-unfamiliar','replication-familiar','replication-unfamiliar')
DEFAULTS = (320,80,80,320,320,160,160)


def group_panel(name, count, motifs, table, seen):
    rng = Random(f'{SEED}/connection-diagnosis/{name}')
    targets = dict.fromkeys(((family,goal) for family in range(4) for goal in ALPHABET),count//20)
    if count%20:
        raise ValueError('Panel size must balance root family by observation')
    pairs = {family:[r for r in permutations(range(8),2) if r[-1]//2==family] for family in range(4)}
    groups = []
    trials = Counter()
    while len(groups)<count:
        cells = [key for key,value in targets.items() if value]
        family,goal = rng.choice(cells)
        trials[family,goal] += 1
        if trials[family,goal]>120000:
            raise ValueError(f'Insufficient fresh unique groups in {name}/{family}/{goal}: {len(groups)}/{count}')
        motif = rng.choice(motifs)
        rules = rng.choice(pairs[family])
        base_port = rng.randrange(4)
        ports = [port for port in range(4) if port!=base_port]
        rng.shuffle(ports)
        values = tuple(rng.choices(ALPHABET,k=4))
        assignments = sorted(set(permutations(values)))
        rng.shuffle(assignments)
        buckets = defaultdict(dict)
        for leaves in assignments:
            base = graph(motif,rules,leaves,base_port)
            # A whole group uses the same rules, multiset of source values,
            # ordered candidate edits, starting output, and observed new output.
            before = base.execute(table)[0]
            if before==goal or base.identifier in seen:
                continue
            candidates = [graph(motif,rules,leaves,port) for port in ports]
            gold = [g.execute(table)[0] for g in candidates]
            if gold.count(goal)!=1:
                continue
            active = set([base.identifier,*(g.identifier for g in candidates)])
            if seen.intersection(active):
                continue
            label = gold.index(goal)
            buckets[before].setdefault(label,(base,candidates,gold,active))
            if len(buckets[before])==3:
                triplet = list(buckets[before].items())
                rng.shuffle(triplet)
                index = len(groups)
                templates = {'familiar':('bench','worksheet')[index%2],
                             'unfamiliar':('inspection','service')[(index//2)%2]}
                members = []
                for label,(device,edited,outputs,used) in triplet:
                    seen.update(used)
                    specifications=[]
                    for candidate,answer in zip(edited,outputs,strict=True):
                        renders={role:query(candidate,'synthetic',style) for role,style in templates.items()}
                        for role,prompt in renders.items():
                            decoded=parse_prompt(prompt,'synthetic',templates[role],4,2)
                            if decoded!=candidate or verify(decoded,'synthetic',table)!=answer:
                                raise ValueError('Candidate rendering changed a graph or reference')
                        specifications.append({'configuration_id':candidate.identifier,'expected':answer,'prompts':renders})
                    members.append({'configuration_id':device.identifier,'leaves':device.leaves,
                                    'rules':device.rules,'inputs':device.inputs,
                                    'expected_candidate':label,'candidates':specifications})
                groups.append({'group':f'{name}/{index:04d}','split':name,'motif':motif_code(motif),
                               'rule_family':family,'before':before,'observed':goal,'candidate_ports':ports,
                               'templates':templates,'members':members})
                targets[family,goal]-=1
                break
    return groups


def prepare(repo,out,counts=DEFAULTS):
    previous=repo/'results/second-round-v1'
    confirmation=previous/'confirmation-120-v2'
    assets=repo/'artifacts/second-round-v1'
    dev=json.loads((previous/'wiring-revision/protocol.json').read_text())['bundles_sha256']['synthetic']
    manifest, seen, trained_n=previous_devices(assets/'wiring-revision-inputs/synthetic.tar.gz',dev,
        repo/'results',assets/'candidate-confirmation/synthetic','synthetic')
    old_crossed=repo/'results/final-crossed-test-v1/synthetic.jsonl'
    for line in old_crossed.open():
        seen.update(row['configuration_id'] for row in json.loads(line)['members'])
    occupied=len(seen)
    out.mkdir(parents=True,exist_ok=False)
    specs={}
    for stage,count in zip(REGIMES,counts,strict=True):
        key='train' if stage.endswith('-familiar') else 'confirmation' if stage.endswith('-unfamiliar') else 'development'
        panel=group_panel(stage,count,manifest['motifs'][key],table_for('synthetic'),seen)
        stats=Counter((row['rule_family'],row['observed']) for row in panel)
        if len(stats)!=20 or set(stats.values())!={count//20}:
            raise ValueError('Diagnosis strata lost balance')
        specs[stage]={**write_rows(out/f'{stage}.jsonl',panel),'groups':count,'case_labels':count*3,
                      'motifs':dict(Counter(row['motif'] for row in panel)), 'motif_source':key}
        print(stage,count,'verified groups',flush=True)
    if len(seen)-occupied!=sum(counts)*12:
        raise ValueError('Fresh panels reused a base or edited configuration')
    write_json(out/'split_manifest.json',{'seed':SEED,'records':specs,'prior_seen_ids':occupied,
               'effective_training_devices':trained_n,'exact_device_disjointness':'all base and candidate configurations',
               'parent_training_manifest_sha256':file_hash(confirmation/'manifests/synthetic-training.json'),
               'prior_crossed_panel_sha256':file_hash(old_crossed),'prior_development_archive_sha256':dev,
               'simulator_group_accuracy':1.,'candidate_only_constant_strict_group_accuracy':0.})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--feasibility',action='store_true')
    args=parser.parse_args()
    prepare(Path.cwd(),args.destination,(80,40,40,40,40,20,20) if args.feasibility else DEFAULTS)
