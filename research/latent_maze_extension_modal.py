"""Run the audited late-goal maze design on Modal CPU workers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
from pathlib import Path
from random import Random
import sys

import modal

from .corpus import file_hash,write_json
from .latent_maze import ARMS,FEEDBACK,key


APP='rse-latent-maze-reachable-extension-v2'
ROOT=Path('results/latent-learning-program-v1/stage-4')
app=modal.App(APP)
image=modal.Image.debian_slim(python_version='3.12').add_local_dir(Path(__file__).parent,
       remote_path='/opt/latent-maze/research',ignore=['**/__pycache__/**'],copy=True)


@app.function(image=image,cpu=2,memory=4096,timeout=1200,max_containers=8)
def run(plan,batch):
    sys.path.insert(0,'/opt/latent-maze')
    from research.corpus import file_hash
    from research.latent_maze import evaluate,key
    for name,digest in plan['sources'].items():
        if file_hash(Path('/opt/latent-maze/research')/name)!=digest:
            raise ValueError(f'Maze source changed {name}')
    if batch not in plan['batches']:
        raise ValueError('Unregistered maze batch')
    results=[evaluate(seed,batch['family'],batch|{'goal_randomization':plan['goal_randomization'],
              'starts_per_maze':plan['starts_per_maze']}) for seed in batch['seeds']]
    return {'batch':batch,'rows':results,'rows_sha256':key(results)}


def lock():
    rng=Random('locked independent maze worlds latent learning v1')
    seeds=rng.sample(range(20000,999999),72)
    batches=[]
    for task,phase,family,selected in (
        ('reach','development','depth_first',seeds[:4]),
        ('reach','development','frontier',seeds[4:8]),
        ('reach','primary','depth_first',seeds[8:40]),
        ('reach','replication','frontier',seeds[40:72]),
        ('avoid_region','extension','frontier',seeds[40:72])):
        for i in range(0,len(selected),8):
            batches.append({'task':task,'phase':phase,'family':family,'seeds':selected[i:i+8]})
    plan={'locked_at':datetime.now(timezone.utc).isoformat(),'batches':batches,'starts_per_maze':4,
          'goal_randomization':'sealed late-goal candidate selection v1',
          'primary':'coherent_map minus no_exposure on first pre-feedback reach-goal trajectory',
          'structural_secondary':'coherent_map minus disrupted_map at identical exposure counts',
          'uncertainty':'paired maze t intervals, averaging starts within maze, separate primary and replication families',
          'feedback_steps':FEEDBACK,'arms':ARMS,
          'sources':{name:file_hash(Path('research')/name) for name in
                     ('latent_maze.py','latent_maze_modal.py','corpus.py')}}
    write_json(ROOT/'maze_splits.json',plan)


def submit(phase):
    lock_name='extension_v2.json' if phase=='extension-v2' else 'maze_splits.json'
    plan=json.loads((ROOT/lock_name).read_text())
    batches=[(str(i),batch) for i,batch in enumerate(plan['batches']) if batch['phase']==phase]
    worker=modal.Function.from_name(APP,'run')
    directory=ROOT/phase
    directory.mkdir(exist_ok=True)
    path=directory/'run-ledger.json'
    ledger=json.loads(path.read_text()) if path.exists() else {}
    for i,batch in batches:
        if i not in ledger:
            call=worker.spawn(plan,batch)
            ledger[i]={'call_id':call.object_id,'state':'dispatched'}
            write_json(path,ledger)
            print(phase,i,call.object_id,flush=True)
    def observe(i,batch):
        record=modal.FunctionCall.from_id(ledger[i]['call_id']).get()
        if record['batch']!=batch or record['rows_sha256']!=key(record['rows']):
            raise ValueError('Maze result does not match its receipt')
        target=directory/f'batch-{i}.json'
        write_json(target,record)
        return i,{'state':'scored','output_sha256':file_hash(target)}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,result in pool.map(lambda item:observe(*item),[(i,b) for i,b in batches if ledger[i]['state']!='scored']):
            ledger[i].update(result)
            write_json(path,ledger)
            print(phase,i,'scored',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('lock','development','primary','replication','extension','extension-v2'))
    phase=p.parse_args().phase
    if phase=='lock':
        lock()
    else:
        submit(phase)
