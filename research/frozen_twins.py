"""Deterministic paired device and maze worlds with logged-evidence witnesses."""

from collections import deque
from hashlib import sha256
from itertools import combinations,permutations,product
from random import Random

from .corpus import canonical_json
from .second_round_data import Graph, table_for
from .second_round_wiring import graph as make_device, motif_code, motif_groups

TABLE=table_for('synthetic')
VALUES=tuple(product(range(5),repeat=4))
RULES=tuple(permutations(range(8),2))
SIDE=4
ACTIONS=((0,1),(1,0),(0,-1),(-1,0))
DEVICE_BUDGET=8
MAZE_BUDGET=48
OBJECTIVES=('effect','structure')


def digest(value):
    return sha256(canonical_json(value).encode()).hexdigest()


def rng_for(*key):
    return Random(digest(key))


def device_value(motif,rules,port,x):
    flip,left,bypass=motif
    child=TABLE[rules[0]][x[left]][x[port]]
    a,b=(x[bypass],child) if flip else (child,x[bypass])
    return TABLE[rules[1]][a][b]


def device_candidates(motif,rules,logs):
    return tuple(p for p in range(4)
                 if all(device_value(motif,rules,p,row[:4])==row[4] for row in logs))


def device_case(rng,motif,rules,ports,late_seed,blocked_ids):
    p,q=ports
    agree=[]
    separate=[]
    sample=rng.sample(VALUES,110)
    for x in sample:
        a,b=(device_value(motif,rules,slot,x) for slot in ports)
        (agree if a==b else separate).append((x,a,b))
    if len(agree)<DEVICE_BUDGET or len(separate)<4:
        return
    rng.shuffle(agree)
    base=[x+(a,) for x,a,_ in agree[:DEVICE_BUDGET-1]]
    if device_candidates(motif,rules,base)!=tuple(sorted(ports)):
        return
    old=agree[DEVICE_BUDGET-1]
    decisive,*queries=separate
    ambiguous=base+[old[0]+(old[1],)]
    informative=[base+[decisive[0]+(decisive[1+i],)] for i in range(2)]
    if [device_candidates(motif,rules,x) for x in informative]!=[(p,),(q,)]:
        raise ValueError('Informative device transcript failed the exact oracle')
    public={'motif':motif,'rules':rules,'records':ambiguous}
    sealed=digest(public)
    query_rng=rng_for('late-devices',late_seed,sealed)
    first=query_rng.choice(queries)
    edits=[row for row in queries if row[0]!=first[0] and all(row[i]!=first[i] for i in (1,2))]
    if not edits:
        return
    second=query_rng.choice(edits)
    future=[x for x in sample if x not in {first[0],second[0],*(r[:4] for r in ambiguous),
                                          *(r[:4] for r in informative[0])}]
    proof_ids=set()
    for x in [first[0],second[0],*future[:2]]:
        for slot in ports:
            device=make_device(motif,rules,x,slot)
            if device.execute(TABLE)[0]!=device_value(motif,rules,slot,x):
                raise ValueError('Device executors disagree')
            proof_ids.add(device.identifier)
    if proof_ids&blocked_ids:
        return
    return {'domain':'device','family':motif_code(motif),'public':{'motif':motif,'rules':rules},
            'exposure':{'ambiguous':[ambiguous,ambiguous],'informative':informative},'state_commitment':sealed,
            'question':{'values':first[0],'ordered_gate':0,'ordered_input':1},
            'edited_question':{'values':second[0],'ordered_gate':0,'ordered_input':1},
            'targets':{'effect':list(first[1:]),'structure':list(ports)},
            'edited_targets':{'effect':list(second[1:]),'structure':list(ports)},
            'prediction_trials':[(x,[device_value(motif,rules,slot,x) for slot in ports]) for x in future[:2]],
            'witness':{'housing_configurations':sorted(proof_ids),'ambiguous_candidates':list(sorted(ports)),
                       'informative_candidates':[[p],[q]],'replaced_index':DEVICE_BUDGET-1,
                       'ambiguous_sha256':digest(ambiguous),'informative_sha256':list(map(digest,informative)),
                       'query_draw_seed':late_seed,'irrelevant_input':next(k for k in range(4) if k not in {*ports,motif[1],motif[2]}) if len({*ports,motif[1],motif[2]})<4 else None}}


def adjacent(cell):
    row,col=divmod(cell,SIDE)
    return {a:(row+dy)*SIDE+col+dx for a,(dy,dx) in enumerate(ACTIONS)
            if 0<=row+dy<SIDE and 0<=col+dx<SIDE}


ADJ={cell:adjacent(cell) for cell in range(SIDE**2)}


def connect(world,s,a,t):
    world[s][a]=t
    world[t][(a+2)%4]=s


def tree(rng,family):
    world=[{} for _ in ADJ]
    if family=='depth_first':
        stack=[rng.randrange(len(ADJ))]
        seen=set(stack)
        while stack:
            cell=stack[-1]
            choices=[(a,t) for a,t in ADJ[cell].items() if t not in seen]
            if not choices:
                stack.pop()
                continue
            a,nxt=rng.choice(choices)
            connect(world,cell,a,nxt)
            seen.add(nxt)
            stack.append(nxt)
    elif family=='kruskal':
        root=list(ADJ)
        def find(x):
            while root[x]!=x:
                x=root[x]
            return x
        alternatives=[(s,a,t) for s,options in ADJ.items() for a,t in options.items() if s<t]
        rng.shuffle(alternatives)
        for s,a,t in alternatives:
            u,v=find(s),find(t)
            if u!=v:
                root[u]=v
                connect(world,s,a,t)
    else:
        raise ValueError(f'Unknown maze generator {family}')
    return world


def distance(world,goal,avoid=None):
    d={goal:0}
    queue=deque([goal])
    while queue:
        node=queue.popleft()
        for target in world[node].values():
            if target!=avoid and target not in d:
                d[target]=d[node]+1
                queue.append(target)
    return d


def actions(world,start,goal,avoid=None):
    d=distance(world,goal,avoid)
    if start not in d or start==goal:
        return ()
    return tuple(sorted(a for a,t in world[start].items() if d.get(t)==d[start]-1))


def maze_value(world,s,a):
    return world[s].get(a,s)


def maze_known(logs):
    known={}
    for s,a,t in logs:
        if a not in ADJ[s] or t not in (s,ADJ[s][a]):
            raise ValueError('Impossible observed maze step')
        other=ADJ[s][a]
        for key,value in (((s,a),t),((other,(a+2)%4),s if t!=s else other)):
            if key in known and known[key]!=value:
                raise ValueError('Conflicting observed edge')
            known[key]=value
    return known


def maze_from_observations(logs,s,a,t,edge_open):
    known=maze_known(logs)
    known[s,a]=t if edge_open else s
    known[t,(a+2)%4]=s if edge_open else t
    world=[{} for _ in ADJ]
    for cell,opts in ADJ.items():
        for act,next_cell in opts.items():
            if known[cell,act]==next_cell:
                connect(world,cell,act,next_cell)
    return world


def maze_case(rng,family,late_seed,blocked_ids):
    closed=tree(rng,family)
    candidates=[(s,a,t) for s,ns in ADJ.items() for a,t in ns.items() if s<t and a not in closed[s]]
    rng.shuffle(candidates)
    for s,a,t in candidates:
        opened=[dict(edges) for edges in closed]
        connect(opened,s,a,t)
        paths=[digest(world) for world in (closed,opened)]
        if blocked_ids.intersection(paths):
            continue
        eligible=[(x,g,first[0],second[0]) for x,g in permutations(ADJ,2) if x not in (s,t)
                  and len(first:=actions(closed,x,g))==len(second:=actions(opened,x,g))==1 and first!=second]
        if not eligible:
            continue
        base=[(x,b,maze_value(closed,x,b)) for x,options in ADJ.items() for b in options
              if (x,b) not in ((s,a),(t,(a+2)%4))]
        rng.shuffle(base)
        # One repeat is exchanged for a valid, goal-free action at the hidden edge.
        anchor=rng.choice([row for row in base if row[1]==a])
        first_anchor=rng.choice(base)
        shared=base+[first_anchor]
        amb=shared+[anchor]
        informative=[shared+[(s,a,target)] for target in (s,t)]
        sealed=digest(amb)
        query_rng=rng_for('late-mazes',late_seed,sealed)
        query=query_rng.choice(eligible)
        start,goal,act0,act1=query
        edited=[(start,g,c[0],d[0]) for g in ADJ if g not in (start,goal)
                and len(c:=actions(closed,start,g))==len(d:=actions(opened,start,g))==1
                and (c[0],d[0])!=(act0,act1)]
        avoided=[(v,c[0],d[0]) for v in ADJ if v not in (s,t,start,goal)
                 and len(c:=actions(closed,start,goal,v))==len(d:=actions(opened,start,goal,v))==1 and c!=d]
        if not edited or not avoided:
            continue
        other=query_rng.choice(edited)
        avoidance=query_rng.choice(avoided)
        if any(maze_from_observations(amb,s,a,t,bit)!=world for bit,world in enumerate((closed,opened))):
            raise ValueError('Ambiguous maze observation excludes a twin')
        if any(maze_from_observations(logs,s,a,t,bit)!=world for bit,(logs,world) in
               enumerate(zip(informative,(closed,opened),strict=True))):
            raise ValueError('Informative maze evidence did not identify the world')
        known=maze_known(amb)
        if (s,a) in known or (t,(a+2)%4) in known or set(closed[start])!=set(opened[start]):
            raise ValueError('Maze leaks through an observed transition or start legality')
        if len(amb)!=MAZE_BUDGET or len(known)!=MAZE_BUDGET-2:
            raise ValueError('Incorrect fixed action record count')
        order=[0,1]
        rng.shuffle(order)
        worlds=(closed,opened)
        return {'domain':'maze','family':family,'public':{'side':SIDE},'state_commitment':sealed,
                'exposure':{'ambiguous':[amb,amb],'informative':[informative[i] for i in order]},
                'question':{'start':start,'goal':goal,'avoid':avoidance[0]},
                'edited_question':{'start':start,'goal':other[1],'avoid':avoidance[0]},
                'targets':{'effect':[(act0,act1)[i] for i in order],
                           'structure':[(s,t)[i] for i in order],
                           'avoidance':[avoidance[1+i] for i in order]},
                'edited_targets':{'effect':[other[2+i] for i in order],
                                  'structure':[(s,t)[i] for i in order]},
                'worlds':[worlds[i] for i in order],
                'witness':{'world_sha256':[paths[i] for i in order],'hidden_slot':[s,a,t],
                           'start_actions':sorted(closed[start]),'replaced_index':MAZE_BUDGET-1,
                           'ambiguous_sha256':sealed,'informative_sha256':[digest(informative[i]) for i in order],
                           'informative_candidates':[[i] for i in order],'ambiguous_candidates':[0,1],
                           'query_draw_seed':late_seed}}
