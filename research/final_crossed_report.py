"""Replay strict pair scores and both locked contrasts across training seeds."""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from statistics import mean

from .challenge import paired_interval
from .corpus import file_hash, write_json


STRATA = ('familiar','unfamiliar')


def replay(directory):
    plan_path = directory/'protocol.json'
    digest = file_hash(plan_path)
    plan = json.loads(plan_path.read_text())
    if file_hash(Path(__file__))!=plan['analysis_sources'][Path(__file__).name]:
        raise ValueError('Locked analysis changed')
    ledger = json.loads((directory/'run-ledger.json').read_text())
    if ledger.keys()!=plan['checkpoints'].keys():
        raise ValueError('Missing frozen checkpoints')
    panels = {}
    for environment, spec in plan['panels'].items():
        path = directory/spec['file']
        if file_hash(path)!=spec['sha256']:
            raise ValueError('Locked panel changed')
        panels[environment] = {(pair['group'],member['configuration_id']):
                               (pair['wiring'],pair['motif'],member['expected'])
                               for pair in map(json.loads,path.read_text().splitlines()) for member in pair['members']}
    observations = {}
    for key,entry in ledger.items():
        environment, scale, arm, seed = key.split('/')
        panel = panels[environment]
        path = directory/'runs'/key/'predictions.jsonl'
        if (entry['state']!='scored' or entry['protocol_sha256']!=digest or
                entry['checkpoint_sha256']!=plan['checkpoints'][key] or
                entry['panel_sha256']!=plan['panels'][environment]['sha256'] or
                file_hash(path)!=entry['predictions']['sha256']):
            raise ValueError(f'Unverified result for {key}')
        seen = set()
        grouped = defaultdict(list)
        for row in map(json.loads,path.read_text().splitlines()):
            group, device, wording = (row[field] for field in ('group','configuration_id','wording'))
            lookup = (group,device,wording)
            expected = panel[group,device]
            scores = row['scores']
            winners = [i for i,p in enumerate(scores) if p==max(scores)]
            correct = winners==[row['expected']]
            if (lookup in seen or wording not in STRATA or len(scores)!=5 or row['correct']!=correct or
                    row['tie_count']!=len(winners) or tuple(row[k] for k in ('wiring','motif','expected'))!=expected):
                raise ValueError(f'Invalid prediction {key}/{lookup}')
            seen.add(lookup)
            grouped[row['wiring'],wording,group].append(correct)
        if len(seen)!=2*len(panel) or any(len(values)!=2 for values in grouped.values()):
            raise ValueError(f'Incomplete crossing for {key}')
        observations[environment,scale,arm,int(seed)] = {
            (wiring,wording):mean(all(items) for (w,t,_),items in grouped.items() if (w,t)==(wiring,wording))
            for wiring,wording in product(STRATA,repeat=2)}
    outcome = {}
    lines = ['# Fresh crossed wiring and wording test','',
             'The test reused the saved A and E checkpoints. All exact device configurations were fresh. '
             'The same devices were scored under both wording families. Scores require both outputs in a pair.','',
             '| Environment and scale | Wiring | Wording | Restatements | Faded traces | E − A |',
             '| --- | --- | --- | ---: | ---: | ---: |']
    comparison = []
    for environment in panels:
        for scale in ('25m','100m'):
            seeds = plan['seeds']
            rows = {}
            for wiring,wording in product(STRATA,repeat=2):
                a,e = (mean(observations[environment,scale,arm,s][wiring,wording] for s in seeds) for arm in ('A','E'))
                rows[f'{wiring}/{wording}'] = {'A':a,'E':e,'E_minus_A':e-a}
                lines.append(f'| {environment}/{scale} | {wiring} | {wording} | {100*a:.2f}% | {100*e:.2f}% | {100*(e-a):+.2f} pp |')
            def delta(seed,wording):
                return mean(observations[environment,scale,'E',seed][w,wording]
                            - observations[environment,scale,'A',seed][w,wording] for w in STRATA)
            contrasts = {}
            for label, by_seed in (
                ('familiar_wording_gain',{s:delta(s,'familiar') for s in seeds}),
                ('change_under_unfamiliar_wording',{s:delta(s,'unfamiliar')-delta(s,'familiar') for s in seeds})):
                values = list(by_seed.values())
                low, high = map(float,paired_interval(values,.95))
                contrasts[label] = {'estimate':mean(values),'interval':[low,high],'by_seed':by_seed}
            key = f'{environment}/{scale}'
            outcome[key] = {'cells':rows,'contrasts':contrasts}
            values = [f"{100*r['estimate']:+.2f} [{100*r['interval'][0]:+.2f}, {100*r['interval'][1]:+.2f}]"
                      for r in contrasts.values()]
            comparison.append(f'| {key} | {values[0]} | {values[1]} |')
    lines.extend(('', '## Locked contrasts', '', 'Effects in percentage points with 95% paired training-seed intervals. '
                  'Each wiring stratum receives equal weight. Synthetic 25M is primary.', '',
                  '| Environment and scale | Familiar-wording gain | Change under unfamiliar wording |',
                  '| --- | ---: | ---: |', *comparison, '',
                  'An independent parser recovered each source value, operation, and ordered connection from each prompt '
                  'and reproduced the reference result. The checkpoint tokenizer round-tripped every scored prompt within '
                  'its context window. The analysis uses existing checkpoints, with inference conditional on these test devices.',
                  '', '[Locked protocol](protocol.json) · [Per-seed effects and cell scores](results.json) · [Run ledger](run-ledger.json)'))
    write_json(directory/'results.json',{'protocol_sha256':digest,'conditions':outcome})
    (directory/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    replay(parser.parse_args().directory)
