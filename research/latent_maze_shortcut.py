"""Compare frozen navigation on matched worlds after a post-snapshot edge opens."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
from pathlib import Path
from random import Random
import sys

import modal

from .corpus import file_hash,write_json

APP='rse-latent-maze-shortcut-v1'
ROOT=Path('results/latent-learning-program-v1/stage-4')
app=modal.App(APP)
image=modal.Image.debian_slim(python_version='3.12').add_local_dir(Path(__file__).parent,
       remote_path='/opt/latent-maze/research',ignore=['**/__pycache__/**'],copy=True)


def opens(graph,edge):
    source,action,target=edge
    return {**graph,source:{**graph.get(source,{}),action:target},
            target:{**graph.get(target,{}),(action+2)%4:source}}


def evaluate_shortcut(row):
    from research.latent_maze import HORIZON,distance,key,navigate,neighbors,transition
    world={int(source):{int(action):target for action,target in edges.items()} for source,edges in row['world'].items()}
    exposure=row['exposure']['coherent_map']
    snapshot=row['snapshot_event']
    if snapshot['snapshot_hashes']['coherent_map']!=key(exposure):
        raise ValueError('Frozen experience differs from reveal receipt')
    edges=[(s,a,t) for s,adjacent in world.items() for a,t in neighbors(s).items() if t>s and a not in adjacent]
    result=[]
    saved=transition(exposure)
    for start,(goal,blocked) in row['reveal_event']['goal_by_start'].items():
        if blocked:
            raise ValueError('Shortcut condition requires the registered reach-goal task')
        start=int(start)
        original=distance(start,{goal},world)
        eligible=[edge for edge in edges if distance(start,{goal},opens(world,edge))<=original-2]
        group={'maze_seed':row['maze_seed'],'maze_family':row['maze_family'],'start':start,'goal':goal,
               'eligible_edges':len(eligible),'closed_optimum':original,'snapshot_sha256':key(snapshot)}
        if not eligible:
            result.append(group|{'status':'excluded','reason':'no edge shortens oracle route by two steps'})
            continue
        edge=Random(f'shortcut after reveal v1/{row["maze_seed"]}/{start}').choice(eligible)
        new_world=opens(world,edge)
        optimum=distance(start,{goal},new_world)
        designs={'closed_coherent':(world,saved), 'open_unannounced':(new_world,saved),
                 'open_announced':(new_world,opens(saved,edge)),
                 'open_no_exposure_announced':(new_world,opens({},edge)), 'open_true_map':(new_world,new_world)}
        for arm,(task,model) in designs.items():
            path,success=navigate(task,model,[],start,goal,frozenset(),arm,
                                  f'shortcut matched decisions v1/{row["maze_seed"]}/{start}')
            reference=original if arm=='closed_coherent' else optimum
            if arm=='open_true_map' and (not success or len(path)!=reference):
                raise ValueError('Changed-world reference failed')
            states=[start,*[record[4] for record in path]]
            crossed=any({left,right}=={edge[0],edge[2]} for left,right in zip(states,states[1:]))
            result.append(group|{'arm':arm,'status':'scored','edge':edge,'feedback_steps':0,
                'optimal_steps':reference,'steps':len(path),'success':success,'crossed':crossed,'states':states,
                'first_action':path[0][3] if path else None,
                'normalized_regret':((len(path) if success else HORIZON)-reference)/HORIZON})
    return result


@app.function(image=image,cpu=2,memory=2048,timeout=480,max_containers=8)
def run(plan,source,batch):
    sys.path.insert(0,'/opt/latent-maze')
    from research.corpus import file_hash
    from research.latent_maze import key

    for name,digest in plan['sources'].items():
        if file_hash(Path('/opt/latent-maze/research')/name)!=digest:
            raise ValueError(f'Shortcut worker source differs: {name}')
    if key(batch)!=plan['batches'][source]['data_sha256']:
        raise ValueError('Archived pre-reveal records differ')
    rows=[record for row in batch for record in evaluate_shortcut(row)]
    return {'rows':rows,'rows_sha256':key(rows)}


def inputs(path):
    records=json.loads(path.read_text())['rows']
    return [{k:row[k] for k in ('world','snapshot_event','reveal_event','maze_seed','maze_family')}
            |{'exposure':{'coherent_map':row['exposure']['coherent_map']}} for row in records]


def lock():
    from .latent_maze import key

    output=ROOT/'shortcut'
    output.mkdir(exist_ok=True)
    batches=sorted(ROOT.glob('primary/batch-*.json'))+sorted(ROOT.glob('replication/batch-*.json'))
    write_json(output/'protocol.json',{'locked_at':datetime.now(timezone.utc).isoformat(),'feedback_steps':0,
        'selection':'In an already frozen world, uniformly draw one originally closed bidirectional edge that shortens the true route by at least two steps, after goal and snapshot exist. Exclude starts without an eligible edge.',
        'endpoint':'First-trajectory success and normalized regret, conditional on shortcut eligibility.',
        'contrast':['open_announced','open_unannounced'],
        'uncertainty':'Paired maze t intervals within each family; no claims about cases where no useful edge exists.',
        'batches':{str(p.relative_to(ROOT)):{'archive_sha256':file_hash(p),'data_sha256':key(inputs(p))} for p in batches},
        'sources':{name:file_hash(Path('research')/name) for name in ('latent_maze.py','latent_maze_shortcut.py','corpus.py')}})


def submit():
    from .latent_maze import key

    output=ROOT/'shortcut'
    plan=json.loads((output/'protocol.json').read_text())
    ledger_path=output/'run-ledger.json'
    ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    worker=modal.Function.from_name(APP,'run')
    for source,digests in plan['batches'].items():
        path=ROOT/source
        if file_hash(path)!=digests['archive_sha256']:
            raise ValueError('Shortcut parent maze records differ')
        if source not in ledger:
            call=worker.spawn(plan,source,inputs(path))
            ledger[source]={'call_id':call.object_id,'state':'dispatched'}
            write_json(ledger_path,ledger)
    def receive(source):
        remote=modal.FunctionCall.from_id(ledger[source]['call_id']).get()
        if key(remote['rows'])!=remote['rows_sha256']:
            raise ValueError('Shortcut rows differ from remote receipt')
        target=output/source.replace('/','-')
        write_json(target,remote)
        return source,file_hash(target)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for source,digest in pool.map(receive,[s for s in ledger if ledger[s]['state']!='scored']):
            ledger[source].update(state='scored',file_sha256=digest)
            write_json(ledger_path,ledger)
            print(source,'scored',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=('lock','submit'))
    {'lock':lock,'submit':submit}[p.parse_args().operation]()
