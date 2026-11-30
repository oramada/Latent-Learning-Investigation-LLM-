"""Learn slot assignments from wording alone, independently of world outcomes."""

from itertools import permutations
import re

from .frozen_renderer import LEAVES,NAMES,render
from .frozen_twins import rng_for

REPAIR_DEVICE=(
    'For amber use {a}, for blue use {b}, for copper use {c}, for green use {d}.',
    'Send {d} through green, {a} through amber, {c} through copper and {b} through blue.',
    'Inputs in this run: {b} (blue), {d} (green), {a} (amber), {c} (copper).',
    'Copper receives {c}. Enter {a} on amber. Blue and green get {b} and {d}, respectively.',
)
DEVICE_CLAUSES=('{name} {v}', 'Set {name} to {v}', '{name} receives {v}', 'Send {v} through {name}',
                '{v} ({name})', 'For {name} use setting {v}', '{v} feeds {name}', 'Enter {v} on {name}')
MAZE_CLAUSES=(
    ('Begin at {v}','From {v}','Departure cell is {v}','Your current position is {v}','Start {v}'),
    ('Go to {v}','Reach {v}','Move toward {v}','Target cell is {v}','Destination {v}'),
    ('Keep {v} off the route','Avoid {v}','Excluded cell is {v}','Forbidden cell {v}','{v} is closed'),
)



def slots(text,domain,context=True):
    words=re.findall(r'\w+|[^\w\s]',text.lower())
    markers= {'start','starting','from','depart','departure','begin','current','at','position',
              'go','goal','destination','end','reach','target','toward','avoid','off','forbidden','excluded',
              'clear','closed','detour','visit','none'}
    is_value=(lambda w:w.isdigit()) if domain=='device' else (lambda w:w in NAMES or w=='none')
    hits=[i for i,w in enumerate(words) if is_value(w)]
    if len(hits)!=(4 if domain=='device' else 3):
        return [],[]
    values=[]
    features=[]
    for rank,i in enumerate(hits):
        token=words[i]
        values.append(int(token) if domain=='device' else 16 if token=='none' else NAMES.index(token))
        metadata={f'ordinal:{rank}':1.}
        if context:
            separators={';','.',',','!','?'}
            boundary_left=max((j for j in range(i) if words[j] in separators),default=-1)
            boundary_right=next((j for j in range(i+1,len(words)) if words[j] in separators),len(words))
            for n in range(max(0,i-5),min(len(words),i+6)):
                word=words[n]
                offset=n-i
                if (word in LEAVES if domain=='device' else word in markers) and offset:
                    metadata[f'mark:{word}:{offset}']=1.
                    metadata[f'mark:{word}:{"left" if offset<0 else "right"}']=1./abs(offset)
                    metadata[f'mark:{word}']=1./abs(offset)
                    if boundary_left<n<boundary_right:
                        metadata[f'clause:{word}']=2./abs(offset)
                if offset in (-2,-1,1,2) and not is_value(word):
                    metadata[f'word:{word}:{offset}']=1.
        features.append(metadata)
    return values,features


class Parser:
    def __init__(self,domain,condition):
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.linear_model import LogisticRegression

        self.domain=domain
        self.context=condition!='augmentation_ablation'
        self.vectorizer=DictVectorizer()
        x,y=[],[]
        r=rng_for('frozen-interface-mixed-clauses-v2',domain)
        for _ in range(80):
            if domain=='device':
                vals=r.sample(range(5),4)
                q={'values':vals,'ordered_gate':0,'ordered_input':1}
                args=vals
            else:
                vals=r.sample(range(16),3)
                if r.random()<.5:
                    vals[-1]=16
                q=dict(zip(('start','goal','avoid'),vals))
                args=[NAMES[v] if v<16 else 'none' for v in vals]
            texts=[render(domain,q,'effect' if domain=='device' else 'avoidance','familiar')]
            for j in range(4):
                if domain=='device':
                    pieces=[r.choice(DEVICE_CLAUSES).format(name=name,v=v) for name,v in zip(LEAVES,args,strict=True)]
                    if j==3:
                        sentence=r.choice(REPAIR_DEVICE).format(**dict(zip('abcd',args)))
                    else:
                        r.shuffle(pieces)
                        sentence=r.choice(('; ','. ',', ')).join(pieces)+'.'
                else:
                    pieces=[r.choice(phrases).format(v=v) for phrases,v in zip(MAZE_CLAUSES,args,strict=True)]
                    r.shuffle(pieces)
                    sentence=r.choice(('; ','. ',', ')).join(pieces)+'.'
                texts.append(sentence if condition!='familiar_only' else texts[0])
            for text in texts:
                extracted,features=slots(text,domain,self.context)
                x.extend(features)
                y.extend(vals.index(v) for v in extracted)
        self.classifier=LogisticRegression(max_iter=600,C=3.).fit(self.vectorizer.fit_transform(x),y)

    def decode(self,text):
        values,features=slots(text,self.domain,self.context)
        if not values:
            return None
        scores=self.classifier.predict_log_proba(self.vectorizer.transform(features))
        ordered=max(permutations(range(len(values))),key=lambda perm:sum(scores[i,j] for j,i in enumerate(perm)))
        return tuple(values[i] for i in ordered)
