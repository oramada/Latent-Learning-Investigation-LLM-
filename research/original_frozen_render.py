"""Audit the same graphs across isolated-author prompt families."""

from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
import re
from string import Formatter

from .corpus import file_hash, write_json
from .final_crossed_test import parse_prompt
from .lexicon import lexemes
from .original_frozen_pairs import PANEL_DIR
from .original_frozen_preflight import ROOT
from .second_round_data import ALPHABET, Graph, graph_from_json, node_name, query, table_for, verify, write_rows
from .synthetic import RULE_NAMES

LEAVES = ('amber','blue','copper','green')
RULES = ('alpha_rule','beta_rule')
EDGES = ('alpha_first','alpha_second','beta_first','beta_second')
ROLES = (*LEAVES, *RULES, *EDGES)
NODES = (*LEAVES,'alpha')
MARKER = '{connection_end}'
CUe = 'Final output:'
AUTHORS = ROOT / 'authors'


class Template:
    def __init__(self, pattern):
        fields = [label for _,label,_,_ in Formatter().parse(pattern) if label is not None]
        if Counter(fields) != Counter([*ROLES,'connection_end']) or not pattern.endswith(CUe):
            raise ValueError('Every graph role and the semantic marker must appear once')
        regex = []
        for literal, name, _spec, _conversion in Formatter().parse(pattern):
            regex.append(re.escape(literal))
            if name is not None and name != 'connection_end':
                options = tuple(map(str,ALPHABET)) if name in LEAVES else RULE_NAMES if name in RULES else NODES
                regex.append(f'(?P<{name}>'+'|'.join(options)+')')
        self.pattern = pattern
        self.parser = re.compile(''.join(regex))

    def render(self, graph):
        values = dict(zip(ROLES, (*graph.leaves,*(RULE_NAMES[i] for i in graph.rules),
                                  *(node_name(graph,i) for edge in graph.inputs for i in edge)),strict=True))
        prompt = self.pattern.format(**values, connection_end='')
        decoded = self.parser.fullmatch(prompt)
        if decoded is None:
            raise ValueError('Authored prompt did not round trip')
        leaf_values = tuple(int(decoded[name]) for name in LEAVES)
        rules = tuple(RULE_NAMES.index(decoded[name]) for name in RULES)
        src = [NODES.index(decoded[name]) for name in EDGES]
        parsed = Graph(leaf_values, rules, (tuple(src[:2]),tuple(src[2:])))
        if parsed != graph:
            raise ValueError('Graph or ordered connection changed')
        end = len(tuple(lexemes(self.pattern.split(MARKER)[0].format(**values))))
        positions = {name:1+len(tuple(lexemes(prompt[:decoded.start(name)]))) for name in ROLES}
        if not max(positions['alpha_first'],positions['alpha_second']) < end:
            raise ValueError('Clause end does not include the decisive sources')
        return prompt, positions, end


def familiar_positions(device, family, prompt):
    tokens = tuple(lexemes(prompt))
    changed = []
    for leaf in range(4):
        changed.append(device.with_leaf(leaf,(device.leaves[leaf]+1)%5))
    for gate in range(2):
        rules = list(device.rules)
        rules[gate] = (rules[gate]+1)%8
        changed.append(replace(device,rules=tuple(rules)))
    for gate in range(2):
        for port in range(2):
            base = device.inputs[gate][port]
            limit = 4+gate
            edge = list(device.inputs[gate])
            edge[port] = (base+1)%limit
            inputs = list(device.inputs)
            inputs[gate] = tuple(edge)
            changed.append(replace(device,inputs=tuple(inputs)))
    roles = {}
    for role, counterfactual in zip(ROLES,changed,strict=True):
        foil = tuple(lexemes(query(counterfactual,'synthetic',family)))
        diff = [i+1 for i,(a,b) in enumerate(zip(tokens,foil,strict=True)) if a != b]
        if len(diff) != 1:
            raise ValueError(f'Cannot find single familiar token for {role}')
        roles[role] = diff[0]
    end = next(i for i in range(max(roles['alpha_first'],roles['alpha_second'])+1,len(tokens)+1)
               if tokens[i-1] == '.')
    return roles,end


def pack(phase):
    meta = json.loads((AUTHORS/'tokenizer-preflight.json').read_text())
    vocab = set(meta['vocabulary'][3:])
    raw = json.loads((AUTHORS/'templates.json').read_text())
    final = phase == 'confirmation'
    ids = [name for name in raw if name.startswith('A' if final else 'D')]
    templates = {name:Template(raw[name]) for name in ids}
    statistics = defaultdict(Counter)
    table = table_for('synthetic')

    def add_renderings(item, family):
        device = graph_from_json(item)
        assert verify(device,'synthetic',table) == item['expected']
        text = item['prompts']['familiar']
        assert device == parse_prompt(text,'synthetic',family,4,2)
        roles,end = familiar_positions(device,family,text)
        item['semantic_indices'] = {'familiar':{'roles':roles,'connection_end':end}}
        for name, template in templates.items():
            interpreted, roles, end = template.render(device)
            item['prompts'][name] = interpreted
            item['semantic_indices'][name] = {'roles':roles,'connection_end':end}
        for name,prompt in item['prompts'].items():
            tokens = tuple(lexemes(prompt))
            unknown = sorted(set(tokens)-vocab)
            if unknown or len(tokens)+1 > meta['context']:
                raise ValueError(f'{name}: tokenizer rejected {unknown} at length {len(tokens)+1}')
            sites = item['semantic_indices'][name]
            assert tokens[sites['connection_end']-1] in {'.',';',','}
            sites['pre_answer'] = len(tokens)
            assert tokens[-3:] == ('final','output',':')
            statistics[name][len(tokens)+1] += 1

    source = PANEL_DIR/f'{phase}-graphs.jsonl'
    pairs = [json.loads(line) for line in source.open()]
    all_ids = set()
    for pair in pairs:
        for child in pair['members']:
            for row in (child, child['foil'], child['same_source_donor']):
                add_renderings(row,pair['familiar_family'])
                assert row['configuration_id'] not in all_ids
                all_ids.add(row['configuration_id'])
    destination = PANEL_DIR/f'{phase}.jsonl'
    entry = write_rows(destination,pairs)
    write_json(PANEL_DIR/f'{phase}-render-audit.json',
               {'data':entry,'roles':list(ROLES),'tokenizer_preflight_sha256':file_hash(AUTHORS/'tokenizer-preflight.json'),
                'source_graphs_sha256':file_hash(source),'distinct_configurations':len(all_ids),
                'length_counts':{key:dict(counts) for key,counts in statistics.items()},
                'oov_final':0,'families':ids,'pairs':len(pairs),'exclusions':[]})
    return entry


if __name__ == '__main__':
    import sys
    for name in sys.argv[1:]:
        pack(name)
