"""Measure the repair on new query phrasing using no held-out test worlds."""

from collections import defaultdict
import json
from statistics import mean

from .corpus import file_hash,write_json
from .frozen_interface import Parser
from .frozen_prior_ordered import ROOT
from .frozen_renderer import NAMES

DEVELOPMENT={
    'device':(
        'The copper setting is {c}. Set amber to {a}; set green to {d}; set blue to {b}. Read the meter.',
        'Give {d} to green, {a} to amber, {b} to blue and {c} to copper. Report the reading.'),
    'maze':(
        'Your destination is {b}. Keep {c} off the route. The departure cell is {a}.',
        'The goal is {b}. Move from {a}. Do not enter {c}.'),

}


def read(path):
    return json.loads(path.read_text())


def run():
    import pyarrow.parquet as pq

    verified=defaultdict(dict)
    ledger=read(ROOT/'pilot-assay'/'run-ledger.json')
    for key,receipt in ledger.items():
        p=ROOT/'pilot-assay'/'predictions'/f'{key}.parquet'
        if receipt['state']!='scored' or file_hash(p)!=receipt['predictions_sha256']:
            raise ValueError('Pilot assay receipt incomplete')
        table=pq.read_table(p,filters=[('task','=','effect'),('evidence','=','informative'),
                                     ('method','in',['full_world_oracle','exact_replay','direct'])])
        rows=table.to_pylist()
        expected=[r for r in rows if (r['method'],r['wording']) in
                  (('full_world_oracle','canonical'),('exact_replay','canonical'),('direct','familiar'))]
        if not expected or not all(r['correct'] for r in expected):
            raise ValueError(f'Mandatory affirmative control failed: {key}')
        verified[key]={'passed':True,'positive_rows':len(expected)}
    comparisons={}
    details=[]
    for domain,templates in DEVELOPMENT.items():
        path=ROOT/'panels'/f'{domain}-dev.jsonl'
        values=[json.loads(line) for line in path.open()]
        parsers={name:Parser(domain,name) for name in ('familiar_only','repair','augmentation_ablation')}
        for case in values:
            query=case['question']
            if domain=='device':
                truth=tuple(query['values'])
                args=truth
            else:
                truth=(query['start'],query['goal'],16)
                args=(NAMES[truth[0]],NAMES[truth[1]],'none')
            for template in templates:
                text=template.format(**dict(zip('abcd',args)))
                details.append({'pair':case['pair'],'domain':domain,'dev_text':text,'expected':truth,
                                'methods':{name:parse.decode(text) for name,parse in parsers.items()}})
        comparisons[domain]={method:mean(row['methods'][method]==row['expected'] for row in details
                                        if row['domain']==domain) for method in parsers}
    write_json(ROOT/'pilot-assay'/'interface_selection.json',{
          'positive_controls':dict(verified),'exact_slot_accuracy_dev':comparisons,'development_items':details,
          'selection_rule':'Prioritize semantic slot repair when familiar direct use succeeds and explicit reordered development slot recovery improves with unchanged world state.'})


if __name__=='__main__':
    run()
