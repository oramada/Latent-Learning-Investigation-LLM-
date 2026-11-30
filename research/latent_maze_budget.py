"""Replay fixed logged-memory budgets on two late objectives with a common planner."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

import modal

from .corpus import file_hash,write_json
from .latent_maze_shortcut import inputs

ROOT=Path('results/latent-learning-program-v1')
OUT=ROOT/'stage-7'/'maze-objective-budget'
APP='rse-latent-maze-objective-budget-v1'
app=modal.App(APP)
image=modal.Image.debian_slim(python_version='3.12').add_local_dir(Path(__file__).parent,
       remote_path='/opt/latent-maze/research',ignore=['**/__pycache__/**'],copy=True)


def lock():
    from .latent_maze import key

    OUT.mkdir(parents=True,exist_ok=True)
    files=sorted((ROOT/'stage-4'/'replication').glob('batch-*.json'))
    files+=sorted((ROOT/'stage-4'/'extension-v2').glob('batch-*.json'))
    write_json(OUT/'protocol.json',{
        'locked_at':datetime.now(timezone.utc).isoformat(),'analysis':'exploratory fixed-memory readout',
        'representation':'First B chronological zero-reward transitions, chosen before reveal, with no goal-dependent compression.',
        'budgets':[0,36,72,144,288],'task_roles':{'replication':'reach','extension-v2':'avoid_region'},
        'endpoint':'Success and normalized loss gap versus a true-map agent using the same planner, horizon, starts, and goals.',
        'uncertainty':'Paired spread across independent mazes; both objectives share maze IDs and archived exposure.',
        'files':{str(p.relative_to(ROOT)):{'file_sha256':file_hash(p),'records_sha256':key(inputs(p))}
                 for p in files},'sources':{name:file_hash(Path('research')/name) for name in
                                           ('latent_maze.py','latent_maze_budget.py')}})


@app.function(image=image,cpu=2,memory=2048,timeout=420,max_containers=8)
def run(plan,name,data):
    sys.path.insert(0,'/opt/latent-maze')
    from research.corpus import file_hash
    from research.latent_maze import HORIZON,distance,key,navigate,transition

    for file,digest in plan['sources'].items():
        if file_hash(Path('/opt/latent-maze/research')/file)!=digest:
            raise ValueError('Maze budget worker changed')
    if key(data)!=plan['files'][name]['records_sha256']:
        raise ValueError('Archived world and exposure changed')
    output=[]
    for row in data:
        visible={int(s):{int(a):t for a,t in e.items()} for s,e in row['world'].items()}
        exposure=row['exposure']['coherent_map']
        if key(exposure)!=row['snapshot_event']['snapshot_hashes']['coherent_map']:
            raise ValueError('Earlier snapshot did not match the world replay')
        budgets={b:transition(exposure[:b]) for b in plan['budgets']}
        for start,(goal,blocked) in row['reveal_event']['goal_by_start'].items():
            start=int(start)
            blocked=frozenset(blocked)
            optimum=distance(start,{goal},visible,blocked)
            if not optimum:
                raise ValueError('Oracle reward budget requires a reachable goal')
            for b,graph in [*budgets.items(),('oracle',visible)]:
                path,success=navigate(visible,graph,[],start,goal,blocked,'coherent_map',
                                      f'probe/{row["maze_seed"]}/{start}/0')
                if b=='oracle' and (not success or len(path)!=optimum):
                    raise ValueError('True-map comparator did not take a shortest path')
                output.append({'maze_seed':row['maze_seed'],'start':start,'goal':goal,'blocked':sorted(blocked),
                    'task':plan['task_roles'][name.split('/')[1]],'budget':str(b),'feedback_steps':0,
                    'success':success,'steps':len(path),'oracle_steps':optimum,'actions':[r[3] for r in path],
                    'normalized_gap':((len(path) if success else HORIZON)-optimum)/HORIZON})
    return {'rows':output,'sha256':key(output)}


def submit():
    from .latent_maze import key

    plan=json.loads((OUT/'protocol.json').read_text())
    path=OUT/'run-ledger.json'
    ledger=json.loads(path.read_text()) if path.exists() else {}
    worker=modal.Function.from_name(APP,'run')
    for name,meta in plan['files'].items():
        source=ROOT/name
        if file_hash(source)!=meta['file_sha256']:
            raise ValueError('Maze input artifact changed')
        if name not in ledger:
            call=worker.spawn(plan,name,inputs(source))
            ledger[name]={'call_id':call.object_id,'state':'dispatched'}
            write_json(path,ledger)
    def fetch(name):
        result=modal.FunctionCall.from_id(ledger[name]['call_id']).get()
        if key(result['rows'])!=result['sha256']:
            raise ValueError('Replayed prediction hash changed')
        out=OUT/name.replace('/','-')
        write_json(out,result['rows'])
        return name,file_hash(out)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for name,digest in pool.map(fetch,[k for k,r in ledger.items() if r['state']!='scored']):
            ledger[name].update(state='scored',output_sha256=digest)
            write_json(path,ledger)
            print(name,'scored',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=('lock','submit'))
    {'lock':lock,'submit':submit}[p.parse_args().operation]()
