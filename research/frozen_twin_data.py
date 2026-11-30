"""Build disjoint twin panels and freeze their simulator and renderer receipts."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

from .corpus import file_hash,write_json
from .frozen_renderer import FAMILIES,audit,render
from .frozen_twins import RULES, device_case, digest, maze_case, motif_groups, rng_for
from .second_round_data import write_rows
from .frozen_prior_ordered import ROOT

OUT=ROOT/'panels'


def cases(domain,phase,group,count,occupied,device_ids):
    rng=rng_for('frozen learner v1',domain,phase,group)
    choices=motif_groups('synthetic',2)[group] if domain=='device' else None
    families=Counter()
    endpoints=Counter()
    balanced=phase in ('test','repair-test')
    pair_caps=Counter({pair:count//6 for pair in combinations(range(4),2)})
    pair_caps[0,1]+=(count%6)//2
    pair_caps[2,3]+=(count%6)//2
    rows=[]
    prior=set(occupied)
    for attempt in range(count*450):
        if len(rows)==count:
            break
        late_seed=rng.randrange(2**63)
        if domain=='device':
            motif,rules=rng.choice(choices),rng.choice(RULES)
            if balanced:
                ports=list(rng.choice([p for p,n in pair_caps.items() if n]))
                rng.shuffle(ports)
            else:
                ports=rng.sample(range(4),2)
            identities={digest((motif,rules,slot)) for slot in ports}
            if (prior if phase=='train' else occupied)&identities:
                continue
            row=device_case(rng,motif,rules,ports,late_seed,device_ids)
            if row is None:
                continue
            key='structure'
        else:
            row=maze_case(rng,group,late_seed,prior if phase=='train' else occupied)
            if row is None:
                continue
            identities=set(row['witness']['world_sha256'])
            key='effect'
        targets=row['targets'][key]
        target_pair=tuple(sorted(targets))
        if balanced:
            if pair_caps[target_pair]==0:
                continue
            pair_caps[target_pair]-=1
        row['pair']=f'{domain}/{phase}/{group}/{len(rows):05d}'
        row['stratum']=group
        row['world_hashes']=sorted(identities)
        if row['exposure']['ambiguous'][0]!=row['exposure']['ambiguous'][1]:
            raise ValueError('Ambiguous exposed inputs are not byte-identical')
        for task in ('effect','structure') if domain=='device' else ('effect','avoidance'):
            for q in ('question','edited_question') if task=='effect' else ('question',):
                for family in ('canonical',*FAMILIES):
                    prompt=render(domain,row[q],task,family)
                    audit(domain,prompt,row[q],task,family)
        rows.append(row)
        occupied.update(identities)
        if domain=='device' and phase!='train':
            device_ids.update(row['witness']['housing_configurations'])
        endpoints.update(targets)
        families[row['family']]+=1
    if len(rows)!=count:
        raise RuntimeError(f'Could only generate {domain}/{phase}/{group}: {len(rows)}/{count}; counts {endpoints}')
    return rows,{'family_counts':dict(families),'target_counts':dict(endpoints),
                 'ambiguous_ceiling':.5,'informative_ceiling':1.,
                 'distinct_worlds':len({world for row in rows for world in row['world_hashes']})}


def old_device_ids():
    found=set()
    targets=[Path('results/final-crossed-test-v1/synthetic.jsonl')]
    targets.extend(Path('artifacts/latent-learning-program-v1/panels').glob('*.jsonl'))
    targets.extend(Path('artifacts/latent-learning-program-v1/exposure-panels-audited').glob('*.jsonl'))
    targets.extend((ROOT.parent/'latent-learning-program-v1/stage-3/replication-100m/splits').glob('*.jsonl'))
    for path in targets:
        with path.open() as f:
            for line in f:
                for row in json.loads(line)['members']:
                    found.add(row['configuration_id'])
                    found.update(c['configuration_id'] for c in row.get('candidates',[]))
    return found


def build():
    OUT.mkdir(exist_ok=True,parents=True)
    outputs={}
    devices=old_device_ids()
    requests={
        'device':{'test':(('train',160),('confirmation',160)),
                  'repair-test':(('train',80),('confirmation',80)),
                  'dev':(('development',64),),'fit':(('development',72),),'train':(('train',1800),)},
        'maze':{'test':(('depth_first',64),('kruskal',64)),
                'repair-test':(('depth_first',32),('kruskal',32)),
                'dev':(('depth_first',32),('kruskal',32)),
                'fit':(('depth_first',40),('kruskal',40)),
                'train':(('depth_first',768),('kruskal',768))}}
    for domain, phases in requests.items():
        occupied=set()
        for phase,groups in phases.items():
            packed=[]
            summaries={}
            for group,n in groups:
                rows,audit=cases(domain,phase,group,n,occupied,devices)
                packed.extend(rows)
                summaries[group]=audit
                print(domain,phase,group,n,flush=True)
            file=OUT/f'{domain}-{phase}.jsonl'
            outputs[file.stem]=write_rows(file,packed)|{'strata':summaries,'pairs':len(packed)}
    write_json(OUT/'manifest.json',{'data':outputs,'sources':{name:file_hash(Path('research')/name) for name in
              ('frozen_twins.py','frozen_renderer.py','frozen_twin_data.py','second_round_wiring.py',
               'second_round_data.py','synthetic.py')},
              'query_timing':'Commit the shared ambiguous transcript, then draw from simulator-eligible queries with an independent seeded stream.',
              'ambiguity':'Equal weighted twins with identical input and conflicting targets.',
              'novelty':'No generated physical world hash crosses phases. Repeats within the training phase alone are permitted.'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    build()
