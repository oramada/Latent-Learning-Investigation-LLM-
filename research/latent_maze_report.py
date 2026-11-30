"""Audit maze receipts and replay paired first-episode and adaptation outcomes."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

from .challenge import paired_interval
from .corpus import canonical_json,file_hash,write_json
from .latent_maze import ARMS,FEEDBACK,distance,key


def report(root,phase):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from matplotlib import pyplot as plt

    plan_file=root/('extension_v2.json' if phase=='extension-v2' else 'maze_splits.json')
    plan=json.loads(plan_file.read_text())
    directory=root/phase
    ledger=json.loads((directory/'run-ledger.json').read_text())
    batches={str(i):b for i,b in enumerate(plan['batches']) if b['phase']==phase}
    if ledger.keys()!=batches.keys() or any(r['state']!='scored' for r in ledger.values()):
        raise ValueError('Maze cohort incomplete')
    events,episodes,observations,coverage=[],[],[],[]
    grouped=defaultdict(list)
    for part,batch in batches.items():
        path=directory/f'batch-{part}.json'
        actual=json.loads(path.read_text())
        typed_rows=[]
        for row in actual['rows']:
            world={int(s):{int(a):t for a,t in edges.items()} for s,edges in row['world'].items()}
            reveal=row['reveal_event']
            typed_reveal=reveal|{'goal_by_start':{int(start):pair for start,pair in reveal['goal_by_start'].items()}}
            typed_rows.append(row|{'world':world,'reveal_event':typed_reveal})
        if file_hash(path)!=ledger[part]['output_sha256'] or actual['batch']!=batch or key(typed_rows)!=actual['rows_sha256']:
            raise ValueError('Maze output changed')
        if [row['maze_seed'] for row in actual['rows']]!=batch['seeds']:
            raise ValueError('Maze seed cohort changed')
        for row in actual['rows']:
            world={int(s):{int(a):t for a,t in outs.items()} for s,outs in row['world'].items()}
            seed,family=row['maze_seed'],row['maze_family']
            snap,reveal=row['snapshot_event'],row['reveal_event']
            if (snap['event'],reveal['event'],row['pre_reward'])!=(0,1,0) or reveal['snapshot_event_sha256']!=key(snap):
                raise ValueError('Goal was not revealed after a sealed zero-reward snapshot')
            starts=set(map(int,reveal['goal_by_start']))
            for arm,logs in row['exposure'].items():
                if key(logs)!=snap['snapshot_hashes'][arm] or any(s in starts or t in starts for _,_,s,_,t in logs):
                    raise ValueError('Exposure differs from the saved snapshot or includes a test start')
                observations.extend({'seed':seed,'family':family,'arm':arm,'episode':e,'step':step,
                                     'state':s,'action':a,'successor':t,'external_reward':0}
                                    for e,step,s,a,t in logs)
            events.append({'seed':seed,'family':family,'snapshot':snap,'reveal':reveal})
            coverage.extend({'seed':seed,'family':family,**counts} for counts in row['coverage'])
            cells=set()
            for ep in row['trajectories']:
                arm,budget,start=ep['arm'],ep['feedback_steps'],ep['start']
                goal,blocked=reveal['goal_by_start'][str(start)]
                blocked=set(blocked)
                state=ep['states']
                if (arm,budget,start) in cells or ep['goal']!=goal or ep['success']!=(state[-1]==goal):
                    raise ValueError('Maze episode identity differs')
                cells.add((arm,budget,start))
                optimum=distance(start,{goal},world,blocked)
                if (optimum!=ep['optimal_steps'] or ep['steps']!=len(ep['actions']) or len(state)!=len(ep['actions'])+1
                        or any(world[s].get(a)!=n or n in blocked for s,a,n in zip(state[:-1],ep['actions'],state[1:],strict=True))
                        or (arm=='true_map' and (not ep['success'] or ep['steps']!=optimum))):
                    raise ValueError('Maze path or true-map reference changed')
                episodes.append(ep)
                grouped[seed,arm,budget].append(ep)
            if len(cells)!=len(ARMS)*len(FEEDBACK)*plan['starts_per_maze']:
                raise ValueError('Maze is missing an evaluation cell')
    def scores(seed,arm,budget,name):
        return mean(float(ep[name]) for ep in grouped[seed,arm,budget])
    seeds=sorted({row['maze_seed'] for row in episodes})
    metrics=[]
    for budget in FEEDBACK:
        for arm in ARMS:
            metrics.append({'arm':arm,'feedback_steps':budget,'mazes':len(seeds),
                            'success_rate':mean(scores(s,arm,budget,'success') for s in seeds),
                            'normalized_regret':mean(scores(s,arm,budget,'normalized_regret') for s in seeds)})
    contrasts=[]
    for other in ('no_exposure','disrupted_map'):
        for budget in FEEDBACK:
            difference=[scores(s,'coherent_map',budget,'success')-scores(s,other,budget,'success') for s in seeds]
            low,high=map(float,paired_interval(difference,.95))
            contrasts.append({'contrast':'coherent_map minus '+other,'feedback_steps':budget,'mazes':len(seeds),
                             'starts_per_maze':plan['starts_per_maze'],'estimate':mean(difference),
                             'low_95':low,'high_95':high})
    for filename,rows in [('adaptation_curve.csv',metrics),('primary_contrasts.csv',contrasts),('coverage.csv',coverage)]:
        with (directory/filename).open('w',newline='') as file:
            writer=csv.DictWriter(file,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    for name,rows in [('exploration_trajectories',observations),('post_reveal_episodes',episodes)]:
        pq.write_table(pa.Table.from_pylist(rows),directory/f'{name}.parquet',compression='zstd')
    (directory/'goal_reveal_manifests.jsonl').write_text(''.join(canonical_json(row)+'\n' for row in events))
    fig,ax=plt.subplots(figsize=(8,5))
    for arm in ARMS:
        part=[r for r in metrics if r['arm']==arm]
        ax.plot([r['feedback_steps'] for r in part],[r['success_rate'] for r in part],marker='o',label=arm)
    ax.set(xlabel='Post-reveal interactions',ylabel='Success on a frozen evaluation episode',ylim=(0,1.02))
    ax.legend(fontsize=7,ncols=2)
    fig.tight_layout()
    fig.savefig(directory/'adaptation_curves.pdf')
    plt.close(fig)
    write_json(directory/'manifest.json',{'protocol_sha256':file_hash(plan_file),'phase':phase,'seeds':seeds,
                                          'evaluation_episodes':len(episodes),'logged_exposure_records':len(observations),
                                          'primary':contrasts[0]})
    a,b=contrasts[0],contrasts[len(FEEDBACK)]
    (directory/'run_summary.md').write_text(f'# Late goal maze finished\n\nThe {phase} panel has {len(seeds)} mazes '
         f'and {plan["starts_per_maze"]} starts per maze. The first pre-feedback trajectory gain was '
         f'{100*a["estimate"]:+.2f} percentage points versus no exposure '
         f'[95% paired maze interval {100*a["low_95"]:+.2f}, {100*a["high_95"]:+.2f}] and '
         f'{100*b["estimate"]:+.2f} points versus structure-disrupted exposure '
         f'[{100*b["low_95"]:+.2f}, {100*b["high_95"]:+.2f}]. The true-map reference reached every goal '
         f'by a shortest path. Snapshot and exposure audits verified the zero-reward and held-out start conditions.\n')
    print(canonical_json({'phase':phase,'primary':a,'structure_secondary':b}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('phase',choices=('development','primary','replication','extension','extension-v2'))
    args=parser.parse_args()
    report(args.directory,args.phase)
