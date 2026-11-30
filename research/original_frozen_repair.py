"""Development-only rewriting and supervised slot alignment for original devices."""

from collections import defaultdict
from difflib import SequenceMatcher

from .lexicon import lexemes
from .original_frozen_render import EDGES, LEAVES, NODES, ROLES, RULES
from .second_round_data import Graph, query
from .synthetic import RULE_NAMES

KINDS = dict.fromkeys(LEAVES,'digit') | dict.fromkeys(RULES,'rule') | dict.fromkeys(EDGES,'node')
CANDIDATES = {'digit':set('01234'),'rule':set(RULE_NAMES),'node':set(NODES)}


def development_examples(pairs, budget):
    packed = []
    selected = sorted(pairs,key=lambda pair:pair['group'])[:budget]
    for pair in selected:
        for row in pair['members']:
            for family, prompt in row['prompts'].items():
                roles = row['semantic_indices'][family]['roles']
                packed.append((tuple(lexemes(prompt)),{role:pos-1 for role,pos in roles.items()}))
    return packed


def feature(tokens, index, kind):
    values = {'literal-kind':kind}
    for shift in range(-6,7):
        position = index+shift
        word = tokens[position] if 0<=position<len(tokens) else '<boundary>'
        if word in CANDIDATES['digit'] or word in CANDIDATES['rule']:
            word = 'literal'
        values[f'{shift}:{word}'] = 1
    boundaries = {'.',';'}
    for direction in (-1,1):
        for distance in range(1,23):
            position = index+direction*distance
            if not 0<=position<len(tokens) or tokens[position] in boundaries:
                break
            if tokens[position] in {*NODES,'beta','first','second','left','right','ordered','then'}:
                values[f'clause:{direction}:{tokens[position]}'] = 1
    return values


class Rewriters:
    def __init__(self, examples):
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.linear_model import LogisticRegression

        self.vectorizer = DictVectorizer()
        self.exemplar = defaultdict(dict)
        features, labels = [], []
        for tokens, roles in examples:
            mapping={index:role for role,index in roles.items()}
            masked=tuple('#' if word in CANDIDATES['digit'] else '@' if word in CANDIDATES['rule'] else word
                         for word in tokens)
            # Store all labeled copies of observed patterns. Generic node normalization is learned
            # through alignment, with all observation tokens available to both methods.
            generic=tuple('node' if word in CANDIDATES['node'] else word for word in masked)
            self.exemplar[generic][masked] = mapping
            for i,word in enumerate(tokens):
                for kind,choices in CANDIDATES.items():
                    if word in choices:
                        features.append(feature(tokens,i,kind))
                        labels.append(mapping.get(i,'other'))
        self.model=LogisticRegression(C=.3,max_iter=250).fit(self.vectorizer.fit_transform(features),labels)

    def alignment_baseline(self,tokens):
        choices = []
        masked=tuple('#' if word in CANDIDATES['digit'] else '@' if word in CANDIDATES['rule'] else word
                     for word in tokens)
        generic=tuple('node' if word in CANDIDATES['node'] else word for word in masked)
        for reference,variants in self.exemplar.items():
            match = SequenceMatcher(None,reference,generic,autojunk=False)
            alignment={a+i:b+i for a,b,n in match.get_matching_blocks() for i in range(n)}
            available={}
            for variant,mapping in variants.items():
                label=tuple(sorted(mapping.items()))
                available.setdefault(label,[]).append(variant)
            for mapping,spellings in available.items():
                slots = {role:tokens[alignment[i]] for i,role in mapping
                         if i in alignment and tokens[alignment[i]] in CANDIDATES[KINDS[role]]}
                if len(slots)==len(ROLES):
                    choices.append((match.ratio(),spellings,slots))
        if not choices:
            return None
        best=max(row[0] for row in choices)
        finalists=[r for r in choices if r[0]==best]
        if len(finalists)==1:
            return finalists[0][2]
        return max(finalists, key=lambda r:max(SequenceMatcher(None,v,masked,autojunk=False).ratio()
                                               for v in r[1]))[2]


    def predict_slots(self,tokens):
        import numpy as np
        from scipy.optimize import linear_sum_assignment

        candidates, features = [], []
        for j,token in enumerate(tokens):
            for kind,values in CANDIDATES.items():
                if token in values:
                    candidates.append((j,kind))
                    features.append(feature(tokens,j,kind))
        if len(candidates)<len(ROLES):
            return None
        ll=self.model.predict_log_proba(self.vectorizer.transform(features))
        label={x:i for i,x in enumerate(self.model.classes_)}
        matrix=np.full((len(ROLES),len(candidates)),-1e8)
        for i,role in enumerate(ROLES):
            for j,(_,kind) in enumerate(candidates):
                if kind==KINDS[role]:
                    matrix[i,j]=ll[j,label[role]]-ll[j,label['other']]
        rr,cc=linear_sum_assignment(matrix,maximize=True)
        if (matrix[rr,cc]<-1e7).any():
            return None
        return {ROLES[i]:tokens[candidates[j][0]] for i,j in zip(rr,cc,strict=True)}

    def render(self, prompt, method):
        tokens=tuple(lexemes(prompt))
        if method=='alignment_baseline':
            slots=self.alignment_baseline(tokens)
        elif method=='learned_slot_alignment':
            slots=self.predict_slots(tokens)
        else:
            raise ValueError(method)
        if slots is None:
            return None
        edges=[NODES.index(slots[r]) for r in EDGES]
        if max(edges[:2])>=4:
            return None
        rules=tuple(RULE_NAMES.index(slots[r]) for r in RULES)
        graph=Graph(tuple(int(slots[r]) for r in LEAVES),rules,(tuple(edges[:2]),tuple(edges[2:])))
        return graph.identifier,query(graph,'synthetic','bench')


def deterministic(prompt):
    """Rewrite the two known familiar grammars using a literal verified parser."""
    from .final_crossed_test import parse_prompt

    for family in ('bench','worksheet'):
        try:
            graph=parse_prompt(prompt,'synthetic',family,4,2)
        except (ValueError,TypeError):
            continue
        return graph.identifier,query(graph,'synthetic','bench')
    return None
