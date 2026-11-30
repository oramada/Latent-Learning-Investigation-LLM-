"""Apply predeclared development gates before opening the author panel."""

from collections import defaultdict
import gzip
import json
from statistics import mean

from .corpus import file_hash, write_json
from .original_frozen_preflight import ROOT, read

DEV=ROOT/'development'


def read_assay(folder, key, receipt):
    file=folder/'assay-runs'/key/'results.json.gz'
    assert receipt['predictions_sha256']==file_hash(file)
    assert receipt['state']=='scored'
    with gzip.open(file,'rt') as handle:
        return json.load(handle)


def strict(rows, name='correct'):
    pairs=defaultdict(list)
    for row in rows:
        pairs[row['group']].append(row[name])
    assert pairs and all(len(values)==2 for values in pairs.values())
    return mean(all(pair) for pair in pairs.values())


def select():
    plan=read(DEV/'protocol.json')
    ledger=read(DEV/'assay-ledger.json')
    assert set(ledger)==set(plan['checkpoints'])
    records={key:read_assay(DEV,key,row) for key,row in ledger.items()}
    results={}
    for scale in ('25m','100m'):
        models={key:rows for key,rows in records.items() if key.split('/')[1]==scale}
        assert len(models)==2
        candidates=defaultdict(list)
        for key,entry in models.items():
            for layer,site in sorted({(r['layer'],r['site']) for r in entry['interventions']}):
                subset=[r for r in entry['interventions'] if (r['layer'],r['site'])==(layer,site)]
                focal=[r for r in subset if r['kind']=='original']
                foil=[r for r in subset if r['kind']=='foil']
                swap=[r for r in focal if r['method']=='within_swap']
                sham=[r for r in focal if r['method']=='identity_sham']
                width=[r for r in focal if r['method']=='width_matched']
                info={'key':key,'swap':strict(swap),'sham':strict(sham),'width':strict(width),
                    'wire_target':mean(r['wire_target'] for r in swap),
                    'unchanged_protected_ports':mean(q['before']==q['after'] for r in swap
                                                    for q in r['protected_ports']),
                    'foil_baseline':strict([r for r in foil if r['method']=='identity_sham']),
                    'foil_swap':strict([r for r in foil if r['method']=='within_swap'])}
                info['gain_over_sham']=info['swap']-info['sham']
                info['gain_over_width']=info['swap']-info['width']
                info['foil_loss']=info['foil_baseline']-info['foil_swap']
                candidates[layer,site].append(info)
        options=[]
        limits=plan['causal_hurdles']
        for (layer,site),seeds in sorted(candidates.items()):
            mean_result={field:mean(s[field] for s in seeds) for field in seeds[0] if field!='key'}
            # Site qualification is deliberately independent of the held-out author panel.
            qualified=all(r['gain_over_sham']>=limits['minimum_strict_pair_over_sham']
                          and r['gain_over_width']>=limits['minimum_over_width_matched']
                          and r['wire_target']>=limits['minimum_wire_target_rate']
                          and r['unchanged_protected_ports']>=float(limits['minimum_port_preservation'])
                          and r['foil_loss']<=limits['maximum_foil_regression'] for r in seeds)
            options.append(dict(layer=layer,site=site,qualified=qualified,mean=mean_result,per_seed=seeds))
        chosen=max(options,key=lambda row:(row['qualified'],row['mean']['wire_target'],
                                         row['mean']['unchanged_protected_ports'],-row['layer']))
        probe_site={'layer':chosen['layer'],'site':chosen['site']}
        repair={}
        for name in ('alignment_baseline','deterministic','learned_slot_alignment','unmodified','oracle_graph'):
            values=[strict([r for r in entry['predictions']
                            if r['family']==family and r['method']==name])
                    for entry in models.values() for family in ('D1F1','D1F2')]
            repair[name]=mean(values)
        baseline=max(('alignment_baseline','deterministic'),key=repair.__getitem__)
        results[scale]={'intervention':chosen,'alternatives':options,'readout':probe_site,
            'repair':{'method':'learned_slot_alignment','comparator':baseline,
                      'validation_strict':repair},
            'primary_patch_eligibility':'All confirmation pairs. Secondary subsets require both original '
                                        'members incorrect or both familiar donor predictions correct.',
            'qualified_on':'both development seeds passed all directional and specificity thresholds.'}
    output={'development_protocol_sha256':file_hash(DEV/'protocol.json'),'scales':results,
            'confirmation_read_by_selection':False}
    write_json(DEV/'selection.json',output)
    return output


if __name__=='__main__':
    print(json.dumps(select(),indent=2))
