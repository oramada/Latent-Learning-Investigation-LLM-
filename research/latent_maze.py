"""Small fixed-dynamics late-goal maze experiment with explicit exposure receipts."""

from collections import Counter, defaultdict, deque
from hashlib import sha256
from random import Random

from .corpus import canonical_json


ACTIONS=((0,1),(1,0),(0,-1),(-1,0))
SIDE=9
EXPOSURE_EPISODES=24
EXPOSURE_STEPS=12
HORIZON=48
FEEDBACK=(0,24,72,144,288)
ARMS=('coherent_map','no_exposure','disrupted_map','passive_map','intrinsic_map',
      'successor','episodic','early_known_goal','true_map')


def key(value):
    return sha256(canonical_json(value).encode()).hexdigest()


def neighbors(state):
    r,c=divmod(state,SIDE)
    return {i:(r+dr)*SIDE+c+dc for i,(dr,dc) in enumerate(ACTIONS)
            if 0<=r+dr<SIDE and 0<=c+dc<SIDE}


def maze(seed,family):
    rng=Random(f'world/{seed}/{family}')
    possible={i:neighbors(i) for i in range(SIDE**2)}
    graph={i:{} for i in possible}
    def connect(s,a,t):
        graph[s][a]=t
        graph[t][(a+2)%4]=s
    visited={0}
    frontier=[0]
    while frontier:
        node=frontier[-1] if family=='depth_first' else rng.choice(frontier)
        options=[(a,t) for a,t in possible[node].items() if t not in visited]
        if not options:
            frontier.remove(node)
            continue
        a,target=rng.choice(options)
        connect(node,a,target)
        frontier.append(target)
        visited.add(target)
    for node,options in possible.items():
        for a,target in options.items():
            if target>node and a not in graph[node] and rng.random()<.18:
                connect(node,a,target)
    return graph


def distance(start,targets,graph,blocked=frozenset()):
    remaining=deque([(start,0)])
    seen={start}
    while remaining:
        state,n=remaining.popleft()
        if state in targets:
            return n
        for neighbor in graph.get(state,{}).values():
            if neighbor not in seen and neighbor not in blocked:
                seen.add(neighbor)
                remaining.append((neighbor,n+1))
    return None


def compass(state,goal):
    y,x=divmod(state,SIDE)
    gy,gx=divmod(goal,SIDE)
    return abs(y-gy)+abs(x-gx)


def observe(world,excluded,seed,strategy,goal=None):
    rng=Random(f'exposure/{seed}/shared')
    seen=Counter()
    starts=[s for s,edges in world.items() if s not in excluded and set(edges.values())-excluded]
    if not starts:
        raise ValueError('Exposure has no legal starts')
    records=[]
    for episode in range(EXPOSURE_EPISODES):
        state=rng.choice(starts)
        for step in range(EXPOSURE_STEPS):
            legal={a:t for a,t in world[state].items() if t not in excluded}
            options=list(legal)
            rng.shuffle(options)
            if strategy=='intrinsic':
                options.sort(key=lambda a:seen[legal[a]])
            elif strategy=='early_known_goal':
                options.sort(key=lambda a:compass(legal[a],goal))
            action=options[0]
            successor=legal[action]
            records.append((episode,step,state,action,successor))
            seen[successor]+=1
            state=successor
    return records


def disrupted(records,seed):
    by_action=defaultdict(list)
    for _,_,_,action,target in records:
        by_action[action].append(target)
    rng=Random(f'disruption/{seed}')
    for targets in by_action.values():
        rng.shuffle(targets)
    return [(episode,step,state,action,by_action[action].pop())
            for episode,step,state,action,_ in records]


def transition(records):
    counts=defaultdict(Counter)
    for _,_,s,a,t in records:
        counts[s,a][t]+=1
    graph=defaultdict(dict)
    for (s,a),items in counts.items():
        graph[s][a]=min(items,key=lambda t:(-items[t],t))
    return graph


def successor_value(model,goal,blocked):
    states=set(model)
    states.update(t for edges in model.values() for t in edges.values())
    states.add(goal)
    values=dict.fromkeys(states,0.)
    for _ in range(32):
        values={s:float(s==goal)+(.90*sum(values[t] for t in edges)/len(edges) if edges else 0.)
                for s in states for edges in [[t for t in model.get(s,{}).values() if t not in blocked]]}
    return values


def episodic_distance(records,goal,blocked):
    best={}
    grouped=defaultdict(list)
    for e,_,s,_,t in records:
        if not grouped[e]:
            grouped[e].append(s)
        grouped[e].append(t)
    for states in grouped.values():
        remaining=None
        for state in reversed(states):
            if state in blocked:
                remaining=None
            elif state==goal:
                remaining=0
            elif remaining is not None:
                remaining+=1
            if remaining is not None:
                best[state]=min(best.get(state,remaining),remaining)
    return best


def navigate(world,model,records,start,goal,blocked,arm,seed,limit=HORIZON):
    rng=Random(seed)
    seen=Counter()
    state=start
    path=[]
    if arm=='successor':
        values=successor_value(model,goal,blocked)
    elif arm=='episodic':
        snippets=episodic_distance(records,goal,blocked)
    for step in range(limit):
        if state==goal:
            break
        legal={a:t for a,t in world[state].items() if t not in blocked}
        if not legal:
            break
        options=list(legal)
        rng.shuffle(options)
        def rank(action):
            nxt=legal[action]
            if arm=='successor':
                expected=-values.get(nxt,0.)
            elif arm=='episodic':
                expected=snippets.get(nxt,HORIZON+1)
            else:
                planned=distance(nxt,{goal},model,blocked)
                expected=planned if planned is not None else HORIZON+1
            return (0 if nxt==goal else 1),expected,seen[nxt],compass(nxt,goal)
        chosen=min(options,key=rank)
        nxt=legal[chosen]
        path.append((0,step,state,chosen,nxt))
        seen[state]+=1
        state=nxt
    return path,state==goal


def evaluate(seed,family,plan):
    world=maze(seed,family)
    chooser=Random(f'starts/{seed}/{family}')
    starts_pool=[s for s,edges in world.items() if len(edges)>=2]
    starts=set(chooser.sample(starts_pool,plan['starts_per_maze']))
    regular=observe(world,starts,f'{seed}/{family}','random')
    intrinsic=observe(world,starts,f'{seed}/{family}','intrinsic')
    scrambled=disrupted(regular,f'{seed}/{family}')
    exposure={'coherent_map':regular,'no_exposure':[],'disrupted_map':scrambled,
              'passive_map':regular,'intrinsic_map':intrinsic,'successor':regular,'episodic':regular}
    if any(s in starts or t in starts for logs in exposure.values() for _,_,s,_,t in logs):
        raise ValueError('Held-out starts entered pre-reward exposure')
    snapshots={arm:key(logs) for arm,logs in exposure.items()}
    snapshot_event={'event':0,'snapshot_hashes':snapshots}
    goal_rng=Random(f"{plan['goal_randomization']}/{seed}/{family}")
    goals={}
    for start in sorted(starts):
        for _ in range(64):
            blocked=frozenset()
            if plan['task']=='avoid_region':
                blocked=frozenset(state for state in goal_rng.sample(list(world),8) if state not in starts)
            eligible=[target for target in world if target not in starts and target not in blocked and
                      (d:=distance(start,{target},world,blocked)) is not None and 4<=d<=HORIZON]
            if eligible:
                break
        else:
            raise ValueError('No eligible late goal after conditional region sampling')
        goals[start]=(goal_rng.choice(eligible),blocked)
    reveals={'event':1,'task':plan['task'],'goal_by_start':{s:[g,sorted(b)] for s,(g,b) in goals.items()},
             'snapshot_event_sha256':key(snapshot_event)}
    trace=[]
    for start,(goal,blocked) in goals.items():
        optimum=distance(start,{goal},world,blocked)
        for arm in ARMS:
            if arm=='early_known_goal':
                experienced=observe(world,starts,f'{seed}/{family}','early_known_goal',goal)
            else:
                experienced=exposure.get(arm,[])
            updates=[]
            cursor=0
            for budget in FEEDBACK:
                while cursor<budget:
                    known=world if arm=='true_map' else transition(experienced+updates)
                    walks,_=navigate(world,known,experienced+updates,start,goal,blocked,arm,
                                     f'feedback/{seed}/{start}/{cursor}',min(HORIZON,budget-cursor))
                    if not walks:
                        raise ValueError('Feedback path has no steps')
                    updates.extend((cursor+EXPOSURE_EPISODES,step,s,a,t) for _,step,s,a,t in walks)
                    cursor+=len(walks)
                known=world if arm=='true_map' else transition(experienced+updates)
                moves,success=navigate(world,known,experienced+updates,start,goal,blocked,arm,
                                       f'probe/{seed}/{start}/{budget}')
                trace.append({'maze_seed':seed,'maze_family':family,'start':start,'goal':goal,'arm':arm,
                              'feedback_steps':budget,'success':success,'optimal_steps':optimum,'steps':len(moves),
                              'first_action':moves[0][3] if moves else None,'actions':[m[3] for m in moves],
                              'states':[start,*[m[4] for m in moves]],
                              'normalized_regret':((len(moves) if success else HORIZON)-optimum)/HORIZON})
    coverage=[]
    true={(s,a,t) for s,edges in world.items() for a,t in edges.items()}
    for arm,logs in exposure.items():
        learned={(s,a,t) for s,edges in transition(logs).items() for a,t in edges.items()}
        coverage.append({'arm':arm,'exposure_count':len(logs),'maze_edges':len(true),'correct_map_edges':len(true&learned),
                         'incorrect_map_edges':len(learned-true),'distinct_visited':len({s for _,_,s,_,_ in logs}),
                         'goal_reachable_in_learned_map':sum(distance(start,{goal},
                             {**transition(logs),start:world[start]},blocked) is not None
                             for start,(goal,blocked) in goals.items())})
    return {'maze_seed':seed,'maze_family':family,'world':world,'snapshot_event':snapshot_event,
            'reveal_event':reveals,'coverage':coverage,'exposure':exposure,'trajectories':trace,
            'pre_reward':0,'test_starts_absent_from_all_goal_free_exposure':True}
