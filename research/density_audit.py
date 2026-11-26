"""Audit verified fact density and lexical accessibility in the frozen corpora."""

import argparse
import json
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
from pathlib import Path
from statistics import mean, median

from .corpus import file_hash, training_devices, write_json
from .lexicon import (BANK as SYN, PROPOSITIONS, SourceRanker, SyntheticTokenizer,
                      build_control, resolve as syn_resolve)
from .natural import BANK as PHYS, PASSAGES, PhysicsTokenizer, resolve as phys_resolve, control as restatement_control
from .organization import Accessibility, DEFAULT_WINDOWS
from .physics import Apparatus, kinematic_reference, observation, outcome
from .rse import Expander
from .synthetic import INTERNAL, LEAVES, primitive_observations, rule_library, split_motifs


def count_facts(root: Path) -> dict:
    descriptor = json.loads((root/'configuration.json').read_text())
    assets = json.loads((root/'manifest.json').read_text())['files_sha256']
    for key in ('configuration.json','pretraining.jsonl','tokenizer.json','lexicon.json'):
        if file_hash(root/key)!=assets[key]:
            raise ValueError(f'frozen corpus changed: {key}')
    physics = descriptor.get('environment') == 'ordinary-language'
    vocabulary = tuple(json.loads((root/'tokenizer.json').read_text())['vocabulary'])
    if physics:
        tokenizer, bank, resolve = PhysicsTokenizer(vocabulary), PHYS, phys_resolve
        labels = {key: record.definition for key, record in bank.items()}
        sources = {text for _, text in PASSAGES}
    else:
        tokenizer, bank, resolve = SyntheticTokenizer(vocabulary), SYN, syn_resolve
        labels = PROPOSITIONS
        library = rule_library(descriptor['rule_seed'])
        groups = split_motifs(descriptor['motif_split_seed'], descriptor['motifs_per_reserved_split'])
        devices = training_devices(groups['train'], descriptor['training_devices'], descriptor['training_rewires'],
                                   descriptor['training_seed'])
        primitive = {text: (i, a, b, library[i][a][b]) for (i,a,b),text in primitive_observations(library)}
    expander = Expander(bank, tokenizer.encode, resolve, tokenizer.markers)
    ranker = SourceRanker(bank)
    unique = {}
    document_densities = {}
    token_counts = Counter()
    per_depth = Counter()
    edges = Counter()
    branch_overlaps = []
    distances = {'tree': [], 'level': [], 'canonical-rse': [], 'canonical-direct': []}
    for line in (root/'pretraining.jsonl').open():
        row = json.loads(line)
        source = row['source']
        control = {}
        if row['id'].startswith('primitive-'):
            if physics:
                if source not in sources:
                    raise ValueError('unknown instructional passage')
                # The short library text has a verified attribution. Count it as
                # one conservative instructional proposition at this granularity.
                factual = {('instructional passage', source)}
            else:
                factual = {('isolated rule tuple', *primitive[source])}
            selected = expander.select(source, depth=0, budget=0, context=descriptor['context'])
            direct = selected
        else:
            cap = descriptor['auxiliary_budget']
            if physics:
                case = Apparatus(**{key:Q(value) for key,value in row['apparatus'].items()})
                if observation(case,row['source_group']) != source or outcome(case)!=kinematic_reference(case):
                    raise ValueError('scene did not replay verified observations')
                scene = tuple(sorted(row['apparatus'].items()))
                quantities = outcome(case)
                factual = {('physical setting',scene,key,str(getattr(case,key))) for key in case.fields}
                factual |= {('physical output',scene,output,str(value)) for output,value in zip(('speed','stopping distance'), quantities,strict=True)}
                cap = min(cap, 2*len(next(iter(expander.blocks.values())))*len(set(resolve(source))))
            else:
                index = int(row['id'].rsplit('-',1)[1])
                case = devices[index]
                if case.observation(library)!=source:
                    raise ValueError('synthetic source replay changed')
                scene=(case.motif,case.wiring,case.inputs)
                state=case.state(library)
                factual={('leaf value',scene,role,state[role]) for role in LEAVES}
                factual |= {('site rule',scene,role,rule) for role,rule in zip(INTERNAL,case.motif,strict=True)}
                factual |= {('oriented input',scene,role,slot,child) for role in INTERNAL for slot,child in enumerate(case.children(role))}
                factual.add(('queried output',scene,state['root']))
            options = dict(budget=cap,context=descriptor['context'])
            selected = expander.select(source,depth=2,**options)
            direct = expander.direct(source,ranker(source),**options)
            if physics:
                control['restatement'] = (restatement_control(expander,selected,case),set())
            else:
                control['restatement'] = (build_control(expander,selected,case,library,mechanism=False),set())
                enriched = build_control(expander,selected,case,library,mechanism=True)
                tuples = set()
                for i in range(len(enriched.accepted)):
                    role = INTERNAL[i%len(INTERNAL)]
                    a,b = case.children(role)
                    tuples.add(('realized local relation',scene,role,state[a],state[b],state[role]))
                control['mechanism'] = (enriched,tuples)
        per_depth.update(item.depth for item in selected.accepted)
        graph = Accessibility(selected)
        edges[len(graph.dependencies)] += 1
        branches = []
        children = {item.record.sense: set(item.record.links) & graph.lengths.keys() for item in selected.accepted}
        for item in selected.accepted:
            if item.parent is None:
                visited = {item.record.sense}
                pending = list(visited)
                while pending:
                    for neighbor in children[pending.pop()] - visited:
                        visited.add(neighbor)
                        pending.append(neighbor)
                branches.append(visited)
        branch_overlaps.extend(len(left&right)/len(left|right) for left,right in combinations(branches,2))
        for arm, ids in row['arms'].items():
            propositions = set(factual)
            if arm in distances:
                records = direct if arm=='canonical-direct' else selected
                layout=records.order('canonical' if arm.startswith('canonical-') else arm)
                if records.serialize(layout)!=tuple(ids):
                    raise ValueError(f'{arm} token replay changed')
                spans=Accessibility(records)
                positions=spans.spans(layout)
                distances[arm].extend(abs(positions[edge.senses[0]][0]-positions[edge.senses[1]][0])
                                       for edge in spans.dependencies)
                propositions.update(('reusable conceptual definition',labels[item.record.sense]) for item in records.accepted)
            elif arm in control:
                records, added = control[arm]
                if records.serialize(records.order('tree')) != tuple(ids):
                    raise ValueError(f'{arm} control replay changed')
                propositions.update(added)
            else:
                if (*selected.source,selected.eos)!=tuple(ids):
                    raise ValueError(f'{arm} source replay changed')
            unique.setdefault(arm,set()).update(propositions)
            token_counts[arm]+=len(ids)
            document_densities.setdefault(arm,[]).append(len(propositions)/len(ids))
    return {'corpus_sha256':file_hash(root/'manifest.json'),
            'rubric':'Deduplicate scene-scoped checked settings, outputs, wiring and local tuples. Reusable definitions and attributed short passages count once under the frozen lexical identities. Control restatements add no facts. This operational count is not a semantic equivalence oracle.',
            'arms':{arm:{'unique_verified_propositions':len(facts),'tokens':token_counts[arm],
                         'propositions_by_type':dict(Counter(fact[0] for fact in facts)),
                         'unique_corpus_facts_per_token':len(facts)/token_counts[arm],
                         'mean_document_facts_per_token':mean(document_densities[arm])}
                    for arm,facts in unique.items()},
            'selected_records_by_depth':dict(per_depth),'documents_by_lexical_edge_count':dict(edges),
            'mean_selected_branch_jaccard':mean(branch_overlaps),
            'lexical_start_distance':{name:{'observations':len(values),'median':median(values) if values else None,
                                            'p90':sorted(values)[(9*len(values)-1)//10] if values else None,
                                            'within_window':{width:mean(value<width for value in values) if values else None
                                                             for width,_ in DEFAULT_WINDOWS}}
                                      for name,values in distances.items()}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    write_json(args.output,count_facts(args.corpus))


if __name__=='__main__':
    main()
