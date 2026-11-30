"""Report held-out skills and intervention gates from score receipts."""

from collections import defaultdict
import json
from statistics import mean

import numpy as np

from .corpus import file_hash,write_json
from .original_frozen_preflight import ROOT,read
from .original_frozen_report import AUTHORS,FAMILIES,FINAL,METRICS,bounds,case_groups,csv_table,panel_records
from .original_frozen_selection import read_assay


def intervention_count(records):
    pairs=defaultdict(list)
    for r in records:
        expected=r['target_expected']
        assert (r['prediction']==expected)==r['correct']
        pairs[r['group']].append(r)
    assert all(len(group)==2 for group in pairs.values())
    return {label:fraction for label,fraction in (
        ('pairs',len(pairs)),('members',len(records)),
        ('strict',mean(all(r['correct'] for r in values) for values in pairs.values())),
        ('device',mean(r['correct'] for r in records)),
        ('target_wire',mean(r['wire_target'] for r in records)),
        ('preserved_ports',mean(p['before']==p['after'] for r in records for p in r['protected_ports'])),
        ('mean_edit_norm',mean(r['edit_norm'] for r in records)))}


def run_summary():
    locked,groups,motifs,panel=panel_records()
    chosen=read(ROOT/'development'/'selection.json')
    assert file_hash(ROOT/'development'/'selection.json')==locked['development_selection_sha256']
    ledger=read(FINAL/'assay-ledger.json')
    outputs={key:read_assay(FINAL,key,r) for key,r in ledger.items()}
    assert all(r['protocol_sha256']==file_hash(FINAL/'protocol.json')
               and r['checkpoint_sha256']==locked['checkpoints'][key]
               and r['panel_sha256']==locked['panel']['sha256'] for key,r in ledger.items())
    repair_rows=[]
    probe_rows=[]
    patch_rows=[]
    control_rows=[]
    effect_rows=[]
    decision={}
    score_readback=read(FINAL/'score-ledger.json')
    for scale,arm in (('25m','E'),('100m','C')):
        options=chosen['scales'][scale]
        for site in options['alternatives']:
            for record in site['per_seed']:
                control_rows.append({'scale':scale,'layer':site['layer'],'site':site['site'],
                                     'qualified':site['qualified'],**record})
        keys=[key for key in sorted(outputs) if f'/{scale}/{arm}/' in key]
        if not keys:
            continue
        assert len(keys)==6
        predict={}
        for key in keys:
            records=outputs[key]
            predict[key]=case_groups(records['predictions'],panel)
            index=defaultdict(list)
            for row in records['probes']:
                expected,twin,_=panel[row['group']][row['configuration_id']]
                assert expected==row['final_expected'] and twin==row['twin']
                prob=row['wire_probabilities']
                assert row['wire_correct']==([i for i,p in enumerate(prob) if p==max(prob)]==[row['wire_expected']])
                index[row['family'],row['layer'],row['site'],row['probe']].append(row)
            for (family,layer,site,probe),members in index.items():
                assert len(members)==2*len(groups)
                paired=defaultdict(list)
                for row in members:
                    paired[row['group']].append(row)
                assert all(len(rows)==2 for rows in paired.values())
                for stratum in ('full','both_forward_incorrect'):
                    items=[rows for rows in paired.values() if stratum=='full' or
                           not any(item['forward_correct'] for item in rows)]
                    if not items:
                        continue
                    flat=[r for rows in items for r in rows]
                    counts={f'wire_{wire}_forward_{forward}':sum(
                        r['wire_correct']==wire and r['forward_correct']==forward for r in flat)
                            for wire in (True,False) for forward in (True,False)}
                    probe_rows.append(dict(scale=scale,arm=arm,seed=key.split('/')[-1],scope=stratum,
                        family=family,layer=layer,site=site,probe=probe,pairs=len(items),items=len(flat),
                        strict=mean(all(r['wire_correct'] for r in rows) for rows in items),
                        member=mean(r['wire_correct'] for r in flat),**counts))
            index=defaultdict(list)
            for row in records['interventions']:
                index[row['family'],row['kind'],row['method']].append(row)
            for (family,kind,method),items in index.items():
                patch_rows.append(dict(scale=scale,seed=key.split('/')[-1],family=family,kind=kind,method=method,
                                       **intervention_count(items)))
        # Score worker and assay implementation share the same original answer scorer.
        for key in keys:
            receipt=score_readback[key]
            baseline=FINAL/'runs'/key/'predictions.jsonl'
            assert file_hash(baseline)==receipt['predictions']['sha256']
            with baseline.open() as fh:
                reference=case_groups(map(json.loads,fh),panel)
            for key_group,pair in reference.items():
                for archived,replayed in zip(pair,predict[key][key_group],strict=True):
                    assert archived['prediction']==replayed['prediction']
                    assert np.allclose(archived['scores'],replayed['scores'],rtol=2e-5,atol=2e-6)
        scopes={'author_equal':FAMILIES,'familiar':('familiar',)}
        scopes|={fam:(fam,) for fam in FAMILIES}
        scopes|={a:tuple(f for f in FAMILIES if f.startswith(a+'F')) for a in AUTHORS}
        scopes|={f'without_{a}':tuple(f for f in FAMILIES if not f.startswith(a+'F')) for a in AUTHORS}
        method_names=tuple(dict.fromkeys(('unmodified','deterministic',options['repair']['comparator'],
                            options['repair']['method'],'oracle_graph')))
        focal=options['repair']['method']
        baseline=options['repair']['comparator']
        for scope,families in scopes.items():
            matrices={}
            graphs={}
            for method in method_names:
                matrices[method]=np.array([[mean(all(r['correct'] for r in predict[k][f,method,g]) for f in families)
                                           for g in groups] for k in keys],float)
                if method!='unmodified':
                    graphs[method]=mean(r['decoded_exact'] for k in keys for f in families for g in groups
                                        for r in predict[k][f,method,g])
            repair_rows.append(dic(scope,scale,arm,groups,keys,families,matrices,graphs) |
                {'comparison':baseline,'repair':focal,**bounds(matrices[focal]-matrices[baseline],motifs),
                 'gain_over_original':float((matrices[focal]-matrices['unmodified']).mean())})
        scope_rows=[r for r in repair_rows if r['scale']==scale]
        main=next(r for r in scope_rows if r['scope']=='author_equal')
        worst=min((r for r in scope_rows if r['scope'] in AUTHORS),key=lambda r:r['estimate'])
        fam=next(r for r in scope_rows if r['scope']=='familiar')
        decision[scale]={'repair_target_met':main['estimate']>=.05 and main['seed_low']>0 and main['pair_low']>0,
                         'familiar_regression':fam['gain_over_original']<-.05 or fam['estimate']<-.05,
                         'worst_author':worst['scope'],'worst_author_gain':worst['estimate'],
                         'any_author_regression':worst['estimate']<-.05,
                         'branch_qualified':options['intervention']['qualified']}
        if options['intervention']['qualified']:
            for scope,families in {'familiar':('familiar',),'author_equal':FAMILIES}.items():
                criteria=['within_swap'] if scope=='familiar' else ['within_swap','familiar_swap']
                for method in criteria:
                    sides=[]
                    for test in (method,'identity_sham'):
                        matrix=[]
                        for key in keys:
                            cases=defaultdict(list)
                            for r in outputs[key]['interventions']:
                                if r['kind']=='original' and r['family'] in families and r['method']==test:
                                    cases[r['group'],r['family']].append(r['correct'])
                            assert all(len(item)==2 for item in cases.values())
                            matrix.append([mean(all(cases[g,f]) for f in families) for g in groups])
                        sides.append(np.array(matrix,float))
                    effect_rows.append({'scale':scale,'scope':scope,'method':method,'pairs':len(groups),'seeds':len(keys),
                                        'patch':float(sides[0].mean()),'sham':float(sides[1].mean()),
                                        **bounds(sides[0]-sides[1],motifs)})
    csv_table('heldout_repair.csv',repair_rows)
    csv_table('heldout_port_recovery.csv',probe_rows)
    csv_table('development_causal_controls.csv',control_rows)
    csv_table('heldout_intervention_controls.csv',patch_rows)
    csv_table('heldout_intervention_contrasts.csv',effect_rows)
    write_json(METRICS/'repair_decision.json',decision)
    return repair_rows,probe_rows,control_rows,decision


def dic(scope,scale,arm,groups,keys,families,matrices,graphs):
    return {'scope':scope,'scale':scale,'arm':arm,'pairs':len(groups),'seeds':len(keys),'families':len(families),
            'fit_groups':128,'fit_device_labels':256,'annotated_fit_prompt_renderings':768,
            **{method:float(mat.mean()) for method,mat in matrices.items()},
            **{f'exact_graph_{method}':rate for method,rate in graphs.items()}}


if __name__=='__main__':
    run_summary()
