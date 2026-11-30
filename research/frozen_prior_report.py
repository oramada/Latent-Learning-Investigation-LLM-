"""Verify and tabulate ordered-trace and output-convention continuity checks."""

import csv
from collections import defaultdict
import json
from statistics import mean

from .corpus import file_hash,write_json
from .frozen_prior_ordered import ROOT,CROSSED,OUT


def read(path):
    return json.loads(path.read_text())


def ordered():
    plan=read(OUT/'protocol.json')
    ledger=read(OUT/'run-ledger.json')
    baseline=read(CROSSED/'results.json')['conditions']
    cells=defaultdict(list)
    by_seed=[]
    if set(ledger)!=set(plan['checkpoints']):
        raise ValueError('Incomplete ordered-checkpoint ledger')
    for key,checkpoint in plan['checkpoints'].items():
        entry=ledger[key]
        path=OUT/'runs'/key/'predictions.jsonl'
        if (entry['state']!='scored' or entry['checkpoint_sha256']!=checkpoint or
                entry['predictions']['sha256']!=file_hash(path)):
            raise ValueError(f'Invalid ordered score {key}')
        grouped=defaultdict(list)
        for line in path.open():
            row=json.loads(line)
            winners=[i for i,v in enumerate(row['scores']) if v==max(row['scores'])]
            if row['correct']!=(winners==[row['expected']]):
                raise ValueError('Stored strict score differs from logits')
            grouped[row['wiring'],row['wording'],row['group']].append(row['correct'])
        if len(grouped)!=1280 or any(len(pair)!=2 for pair in grouped.values()):
            raise ValueError(f'Incomplete ordered comparison {key}')
        env,scale,_,seed=key.split('/')
        for wiring in ('familiar','unfamiliar'):
            for wording in ('familiar','unfamiliar'):
                acc=mean(all(v) for (w,t,_),v in grouped.items() if (w,t)==(wiring,wording))
                cells[f'{env}/{scale}',f'{wiring}/{wording}'].append(acc)
                by_seed.append(dict(environment=env,scale=scale,seed=seed,wiring=wiring,wording=wording,ordered=acc))
    output=[]
    for (name,cell),scores in sorted(cells.items()):
        a=baseline[name]['cells'][cell]
        output.append({'cell':f'{name}/{cell}','restated':a['A'],
                       'ordered':mean(scores),'faded':a['E'],'ordered_seed_scores':scores})
    csv_write(ROOT/'stage-0'/'ordered_by_seed.csv',by_seed)
    return output


def csv_write(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def remap(scale):
    import pyarrow.parquet as pq

    previous=ROOT.parent/'latent-learning-program-v1/stage-3'
    old=previous/'readout-confirmation' if scale==25 else previous/'replication-100m/readout'
    new=ROOT/'stage-0'/f'remapped-{scale}m'
    phases={}
    for label,directory in (('original',old),('corrected',new)):
        ledger=read(directory/'run-ledger.json')
        values=defaultdict(list)
        for key,entry in ledger.items():
            if not key.startswith('remapped-'):
                continue
            path=directory/'predictions'/f'{key}.parquet'
            if entry['state']!='scored' or entry['predictions_sha256']!=file_hash(path):
                raise ValueError('Remapping prediction ledger incomplete')
            filters=[('method','=','frozen'),('budget_groups','=',32)]
            for r in pq.read_table(path,filters=filters).to_pylist():
                names=('objective','split','wording','seed','draw','group')
                values[tuple(r[n] for n in names)].append(r['correct'])
        if any(len(v)!=3 for v in values.values()):
            raise ValueError('Remapping group lost a case')
        phases[label]={k:all(v) for k,v in values.items()}
    if phases['original'].keys()!=phases['corrected'].keys():
        raise ValueError('Remapping evaluation changed cases')
    groups=defaultdict(list)
    for key,value in phases['original'].items():
        groups[key[:4]].append((value,phases['corrected'][key]))
    return [{'scale':scale,'objective':task,'panel':panel,'wording':wording,'seed':seed,
             'original':mean(a for a,_ in v),'corrected':mean(b for _,b in v)}
            for (task,panel,wording,seed),v in sorted(groups.items())]


def main():
    o=ordered()
    r=remap(25)+remap(100)
    csv_write(ROOT/'stage-0'/'remap_by_seed.csv',r)
    aggregate=defaultdict(list)
    for row in r:
        aggregate[tuple(row[k] for k in ('scale','objective','panel','wording'))].append(row)
    cells=[{'scale':key[0],'objective':key[1],'panel':key[2],'wording':key[3],
            **{name:mean(row[name] for row in v) for name in ('original','corrected')}}
           for key,v in sorted(aggregate.items())]
    write_json(ROOT/'stage-0'/'controls.json',{'ordered':o,'remapping':cells})
    lines=['# Historical crossed checks','','| Cell | Restated | Ordered | Faded |',
           '| --- | ---: | ---: | ---: |']
    lines.extend('| {cell} | {restated:.2%} | {ordered:.2%} | {faded:.2%} |'.format(**row) for row in o)
    lines.extend(['','| Scale | Objective | Panel | Wording | Original | Corrected |',
                  '| --- | --- | --- | --- | ---: | ---: |'])
    lines.extend('| {scale}M | {objective} | {panel} | {wording} | {original:.2%} | {corrected:.2%} |'.format(**r) for r in cells)
    (ROOT/'stage-0'/'run_summary.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
