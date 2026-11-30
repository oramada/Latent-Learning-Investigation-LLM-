"""Replay author-weighted behavior and fixed-panel uncertainty."""

from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import t

from .corpus import file_hash, write_json
from .latent_execution_replay import shuffled_reference
from .original_frozen_preflight import ROOT, read

AUTHORS=('A1','A2','A3','A4')
FAMILIES=tuple(f'{author}F{i}' for author in AUTHORS for i in (1,2))
FINAL=ROOT/'confirmation'
METRICS=ROOT/'metrics'


def csv_table(name, rows):
    rows=list(rows)
    if not rows:
        return
    METRICS.mkdir(exist_ok=True)
    names=list(dict.fromkeys(k for row in rows for k in row))
    with (METRICS/name).open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=names,lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def bounds(matrix, motifs):
    matrix=np.asarray(matrix,float)
    effects=matrix.mean(axis=1)
    n=len(effects)
    point=float(effects.mean())
    margin=float(t.ppf(.975,n-1)*np.std(effects,ddof=1)/np.sqrt(n)) if n>1 else None
    generator=np.random.default_rng(250127)
    pairs=matrix.mean(axis=0)
    motifs=np.asarray(motifs)
    bootstrap=np.zeros(10000)
    for motif in sorted(set(motifs)):
        positions=np.flatnonzero(motifs==motif)
        indices=generator.choice(positions,(len(bootstrap),len(positions)),replace=True)
        bootstrap+=pairs[indices].sum(axis=1)
    lo,hi=np.quantile(bootstrap/len(pairs),[.025,.975])
    return {'estimate':point,'seed_low':point-margin if margin is not None else None,
            'seed_high':point+margin if margin is not None else None,'pair_low':float(lo),'pair_high':float(hi)}


def case_groups(rows, panel):
    lookup=defaultdict(dict)
    for row in rows:
        group=row['group']
        identifier=row['configuration_id']
        expected,twin,motif=panel[group][identifier]
        assert row['expected']==expected and row['motif']==motif
        winners=[i for i,score in enumerate(row['scores']) if score==max(row['scores'])]
        assert row['correct']==(winners==[expected])
        assert row['prediction']==(winners[0] if len(winners)==1 else None)
        family=row.get('family',row.get('wording'))
        method=row.get('method','unmodified')
        key=(family,method,group)
        assert twin not in lookup[key]
        lookup[key][twin]=row
    out={}
    for (family,method,group),members in lookup.items():
        assert set(members)=={0,1}
        out[family,method,group]=(members[0],members[1])
    return out


def panel_records():
    locked=read(FINAL/'protocol.json')
    source=FINAL/locked['panel']['file']
    assert file_hash(source)==locked['panel']['sha256']
    with source.open() as handle:
        panel=list(map(json.loads,handle))
    assert len(panel)==160
    ids=[row['group'] for row in panel]
    motifs=[row['motif'] for row in panel]
    expected={row['group']:{m['configuration_id']:(m['expected'],j,row['motif'])
                             for j,m in enumerate(row['members'])} for row in panel}
    return locked,ids,motifs,expected


def behavior():
    lock,groups,motifs,panel=panel_records()
    ledger=read(FINAL/'score-ledger.json')
    assert set(ledger)==set(lock['checkpoints'])
    stats=[]
    authored=[]
    for cohort in ('25m/A','25m/C','25m/E','100m/C'):
        keys=[key for key in sorted(ledger) if f'/{cohort}/' in key]
        assert len(keys)==6
        measurements={}
        for key in keys:
            receipt=ledger[key]
            assert receipt['state']=='scored' and receipt['checkpoint_sha256']==lock['checkpoints'][key]
            assert receipt['protocol_sha256']==file_hash(FINAL/'protocol.json')
            file=FINAL/'runs'/key/'predictions.jsonl'
            assert file_hash(file)==receipt['predictions']['sha256']
            with file.open() as handle:
                pairs=case_groups(map(json.loads,handle),panel)
            for family in ('familiar',*FAMILIES):
                cell=[pairs[family,'unmodified',group] for group in groups]
                strict=np.array([all(r['correct'] for r in pair) for pair in cell],float)
                device=np.array([mean(r['correct'] for r in pair) for pair in cell])
                identical=np.array([a['prediction'] is not None and a['prediction']==b['prediction']
                                    for a,b in cell],float)
                shuffled=shuffled_reference(cell,True,f'{key}/{family}')
                measurements[key,family]=(strict,device,identical,shuffled)
                stats.append(dict(cohort=cohort,seed=key.split('/')[-1],family=family,pairs=len(groups),
                                  strict=float(strict.mean()),device=float(device.mean()),
                                  identical=float(identical.mean()),motif_matched_shuffle=shuffled))
        familiar=np.stack([measurements[key,'familiar'][0] for key in keys])
        scopes={'familiar':('familiar',),'author_equal':FAMILIES}
        scopes|={name:(name,) for name in FAMILIES}
        scopes|={a:tuple(f for f in FAMILIES if f.startswith(a+'F')) for a in AUTHORS}
        scopes|={f'without_{a}':tuple(f for f in FAMILIES if not f.startswith(a+'F')) for a in AUTHORS}
        for scope,families in scopes.items():
            effect=np.stack([np.stack([measurements[key,f][0] for f in families]).mean(axis=0)
                             for key in keys])
            authored.append(dict(cohort=cohort,scope=scope,families=len(families),seeds=len(keys),pairs=len(groups),
                  familiar=float(familiar.mean()),strict=float(effect.mean()),
                  device=mean(float(measurements[key,f][1].mean()) for key in keys for f in families),
                  identical=mean(float(measurements[key,f][2].mean()) for key in keys for f in families),
                  motif_matched_shuffle=mean(measurements[key,f][3] for key in keys for f in families),
                  **bounds(familiar-effect,motifs)))
    csv_table('independent_author_replication.csv',authored)
    csv_table('independent_author_by_seed.csv',stats)
    main=[r for r in authored if r['cohort']=='25m/E']
    primary=next(r for r in main if r['scope']=='author_equal')
    qualified=(primary['estimate']>=0.05 and primary['seed_low']>0 and primary['pair_low']>0
               and all(r['estimate']>0 for r in main if r['scope'] in AUTHORS))
    write_json(METRICS/'replication_decision.json',
               {'primary':primary,'criterion_met':qualified,'all_author_deficits_positive':all(
                   r['estimate']>0 for r in main if r['scope'] in AUTHORS)})
    lines=['# Independent-author replication','',
           'Primary cohort is original synthetic 25M E. Six checkpoint seeds and 160 identical held-out wiring pairs are shared across four isolated AI authors with two families each. Strict accuracy requires both unique digits to match the simulator. The intervals below separate seed and whole-pair uncertainty conditional on the tested wording families.','','| Rendering | Strict accuracy | Device accuracy | Identical answers | Familiar minus wording | 95% seed interval | 95% pair interval |','| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in main:
        if r['scope'] in ('familiar','author_equal',*AUTHORS,*FAMILIES):
            lines.append('| {scope} | {strict:.2%} | {device:.2%} | {identical:.2%} | {estimate:.2%} | [{seed_low:.2%}, {seed_high:.2%}] | [{pair_low:.2%}, {pair_high:.2%}] |'.format(**r))
    lines.extend(['',f'The locked replication criterion was **{"met" if qualified else "not met"}**. '
                       'The CSV includes motif-matched shuffle references, leave-one-author-out estimates and secondary 25M A, 25M C and 100M C behavior. The authors are isolated AI invocations.'])
    (ROOT/'table_1_independent_author_replication.md').write_text('\n'.join(lines)+'\n')
    return primary


if __name__=='__main__':
    behavior()
