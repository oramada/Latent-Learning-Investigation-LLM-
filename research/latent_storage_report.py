"""Replay strict execution and edge results and form paired checkpoint intervals."""

import csv
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean,stdev

import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import t

from .corpus import file_hash,write_json

ROOT=Path('results/latent-learning-program-v1/stage-5')


def save(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay():
    plan=json.loads((ROOT/'run_protocol.json').read_text())
    ledger=json.loads((ROOT/'run-ledger.json').read_text())
    tables=[]
    for seed in plan['checkpoints']:
        path=ROOT/'raw'/f'{seed}.parquet'
        entry=ledger[seed]
        if entry['state']!='scored' or file_hash(path)!=entry['predictions_sha256']:
            raise ValueError('Missing verified checkpoint result')
        tables.append(pq.read_table(path))
    pq.write_table(pa.concat_tables(tables),ROOT/'storage_predictions.parquet',compression='zstd')
    counts=defaultdict(list)
    pairs=defaultdict(list)
    for table in tables:
        for row in table.to_pylist():
            scores=row['scores']
            best=[i for i,v in enumerate(scores) if v==max(scores)]
            if row['correct']!=(best==[row['expected']]) or row['tie_count']!=len(best):
                raise ValueError('Raw predictions do not reproduce the scores')
            for subset in ('all','changed_intermediate') if row['intermediate_changes'] else ('all',):
                k=tuple(row[c] for c in ('seed','endpoint','condition','wiring','wording'))+(subset,)
                counts[k].append(row['correct'])
                pairs[k,row['group']].append(row['correct'])
    grouped=defaultdict(list)
    for (key,_),members in pairs.items():
        if len(members)!=2:
            raise ValueError('Wiring pair lost a member')
        grouped[key].append(all(members))
    aggregates=[dict(zip(('seed','endpoint','condition','wiring','wording','subset'),key))|{
        'cases':len(cases),'correct_cases':sum(cases),'case_accuracy':mean(cases),'pairs':len(grouped[key]),
        'correct_pairs':sum(grouped[key]),'pair_accuracy':mean(grouped[key])} for key,cases in sorted(counts.items())]
    save(ROOT/'storage_by_seed_condition.csv',aggregates)
    comparisons=[
        ('execution','trained_canonical','trained_canonical_control','all'),
        ('execution','trained_canonical','trained_plain','all'),
        ('execution','trained_intermediate','trained_intermediate_control','changed_intermediate'),
        ('execution','trained_intermediate','trained_plain','changed_intermediate'),
        ('execution','trained_relevant_retrieval','trained_irrelevant_retrieval','all'),
        ('execution','untrained_relevant_retrieval','untrained_irrelevant_retrieval','all'),
        ('edge','trained_probe','input_probe','all'),('edge','trained_probe','untrained_probe','all')]
    lookup={(row['seed'],row['endpoint'],row['condition'],row['wiring'],row['wording'],row['subset']):row for row in aggregates}
    contrasts=[]
    seeds=sorted(map(int,plan['checkpoints']))
    for endpoint,left,right,subset in comparisons:
        for wording in ('familiar','unfamiliar'):
            for wiring in ('familiar','unfamiliar'):
                metric='pair_accuracy' if endpoint=='execution' else 'case_accuracy'
                left_rows=[lookup[s,endpoint,left,wiring,wording,subset] for s in seeds]
                right_rows=[lookup[s,endpoint,right,wiring,wording,subset] for s in seeds]
                differences=[a[metric]-b[metric] for a,b in zip(left_rows,right_rows,strict=True)]
                margin=t.ppf(.975,len(seeds)-1)*stdev(differences)/len(seeds)**.5
                center=mean(differences)
                primary=(endpoint,left,right,wording,wiring)==('execution',*plan['primary']['conditions'],
                         plan['primary']['wording'],plan['primary']['wiring'])
                contrasts.append({'analysis':'primary' if primary else 'secondary','endpoint':metric,
                    'left':left,'right':right,'wording':wording,'wiring':wiring,'subset':subset,'seed_count':len(seeds),
                    'pairs_per_seed':left_rows[0]['pairs'],'left_accuracy':mean(row[metric] for row in left_rows),
                    'right_accuracy':mean(row[metric] for row in right_rows),'estimate':center,
                    'low_95':center-margin,'high_95':center+margin})
    save(ROOT/'storage_contrasts.csv',contrasts)
    write_json(ROOT/'storage_summary.json',{'protocol_sha256':file_hash(ROOT/'run_protocol.json'),
        'predictions_sha256':file_hash(ROOT/'storage_predictions.parquet'),'rows':sum(t.num_rows for t in tables),
        'primary':next(row for row in contrasts if row['analysis']=='primary'),'uncertainty':plan['interval']})


if __name__=='__main__':
    replay()
