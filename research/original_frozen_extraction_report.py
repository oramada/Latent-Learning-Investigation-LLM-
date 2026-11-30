"""Replay the triggered original-hidden-graph diagnostic."""

from collections import defaultdict
import csv
import gzip
import json
from statistics import mean
from pathlib import Path

from .corpus import file_hash
from .original_frozen_preflight import ROOT,read
from .original_frozen_report import FAMILIES,FINAL,METRICS,case_groups,csv_table,panel_records


def fields(row):
    return (*row['leaves'],*row['rules'],*(port for edge in row['inputs'] for port in edge))


def summarize():
    lock,groups,_,panel=panel_records()
    file=FINAL/'hidden-extraction-protocol.json'
    plan=read(file)
    assert plan['protocol_sha256']==file_hash(FINAL/'protocol.json')
    assert plan['source_sha256']==file_hash(Path('research/original_frozen_hidden_graph.py'))
    with (FINAL/lock['fit']['file']).open() as handle:
        fitted=[fields(member) for line in handle for member in json.loads(line)['members']]
    supported={i:set(values) for i,values in enumerate(zip(*fitted,strict=True))}
    with (FINAL/lock['panel']['file']).open() as handle:
        unsealed=[json.loads(line) for line in handle]
    support={m['configuration_id']:all(val in supported[i] for i,val in enumerate(fields(m)))
             for r in unsealed for m in r['members']}
    per_seed=[]
    ledger=[]
    for key in plan['keys']:
        origin=FINAL/'hidden-extraction'/key
        receipt=read(origin/'receipt.json')
        assert receipt['source_sha256']==plan['source_sha256']
        assert receipt['protocol_sha256']==plan['protocol_sha256']
        assert receipt['checkpoint_sha256']==lock['checkpoints'][key]
        assert receipt['panel_sha256']==lock['panel']['sha256']
        assert file_hash(origin/'results.json.gz')==receipt['sha256']
        with gzip.open(origin/'results.json.gz','rt') as handle:
            rows=json.load(handle)
        assert receipt['rows']==len(rows)
        pairings=case_groups(rows,panel)
        for scope,families in {'familiar':('familiar',),'author_equal':FAMILIES,
                               **{f:(f,) for f in FAMILIES}}.items():
            for method in ('model_hidden_graph','verified_graph'):
                groups_of_cases=[pairings[f,method,g] for f in families for g in groups]
                members=[r for group_rows in groups_of_cases for r in group_rows]
                seen=[r for r in members if support[r['configuration_id']]]
                per_seed.append({'seed':key.split('/')[-1],'scope':scope,'method':method,
                    'pairs':len(groups_of_cases),'devices':len(members),'fit_supported_devices':len(seen),
                    'pair_accuracy':mean(all(r['correct'] for r in rs) for rs in groups_of_cases),
                    'device_accuracy':mean(r['correct'] for r in members),
                    'exact_graph':mean(r['exact_graph'] for r in members),
                    'exact_graph_on_fit_supported_cases':mean(r['exact_graph'] for r in seen) if seen else None})
        ledger.append(('confirmation','hidden_graph_extraction',key,receipt['call_id'],'scored',
                       receipt['gpu'],receipt['seconds']))
    csv_table('original_hidden_graph_extraction.csv',per_seed)
    # Update only the report's supplemental cost rows so the command can be replayed idempotently.
    costs=METRICS/'compute_ledger.csv'
    with costs.open() as handle:
        reader=csv.reader(handle)
        header=next(reader)
        previous=[tuple(row) for row in reader if row[1]!='hidden_graph_extraction']
    with costs.open('w',newline='') as handle:
        writer=csv.writer(handle,lineterminator='\n')
        writer.writerow(header)
        writer.writerows(sorted([*previous,*ledger]))
    return per_seed


if __name__=='__main__':
    out=summarize()
    for method in ('model_hidden_graph','verified_graph'):
        rows=[r for r in out if r['method']==method and r['scope']=='author_equal']
        print(method,'strict',mean(r['pair_accuracy'] for r in rows),
              'exact_graph',mean(r['exact_graph'] for r in rows),
              'fit_supported',rows[0]['fit_supported_devices'])
