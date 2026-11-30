"""Build the split-locked worked-execution benchmark for the second round."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import combinations, permutations, product
import json
from pathlib import Path
from random import Random

from .corpus import canonical_json, file_hash, write_json
from .synthetic import ALPHABET, RULE_NAMES, rule_library


ENVIRONMENTS = ('synthetic', 'authored-text')
TEXT_RULES = ('high selector', 'low selector', 'capped adder', 'absolute difference',
              'first selector', 'second selector', 'mean floor', 'capped multiplier')
TEXT_LAWS = (
    'output the larger input', 'output the smaller input', 'add the inputs up to four',
    'output the absolute difference', 'output the first input', 'output the second input',
    'output the mean rounded down', 'multiply the inputs up to four',
)
LEAF_NAMES = ('amber', 'blue', 'copper', 'green', 'ivory', 'jade', 'ochre', 'rose')
GATE_NAMES = ('alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta', 'eta')
PORTS = tuple(permutations((0, 1, 2, 3)))
BASE_SEED = 3468257
SPLIT_SEEDS = {'synthetic': 162083, 'authored-text': 795043}
TEMPLATES = {'train': ('bench', 'worksheet'), 'development': ('technician',),
             'fit': ('technician',), 'validation': ('technician',),
             'confirmation': ('inspection', 'service')}


def text_op(rule, a, b):
    functions = (max, min, lambda x, y: min(4, x + y), lambda x, y: abs(x - y),
                 lambda x, y: x, lambda x, y: y, lambda x, y: (x + y) // 2,
                 lambda x, y: min(4, x * y))
    return functions[rule](a, b)


def table_for(environment):
    if environment == 'synthetic':
        return rule_library(45239)
    if environment != 'authored-text':
        raise ValueError('unknown benchmark environment')
    return tuple(tuple(tuple(text_op(rule, a, b) for b in ALPHABET) for a in ALPHABET)
                 for rule in range(len(TEXT_RULES)))


@dataclass(frozen=True)
class Graph:
    leaves: tuple[int, ...]
    rules: tuple[int, ...]
    inputs: tuple[tuple[int, int], ...]

    def __post_init__(self):
        if len(self.rules) != len(self.inputs) or not self.rules:
            raise ValueError('expected one input pair per operation')
        if any(value not in ALPHABET for value in self.leaves) or any(not 0 <= rule < 8 for rule in self.rules):
            raise ValueError('invalid input values or operations')
        for index, edge in enumerate(self.inputs):
            if len(edge) != 2 or any(not 0 <= port < len(self.leaves) + index for port in edge):
                raise ValueError('graph must be an ordered acyclic data flow')

    @property
    def depth(self):
        depths = [0] * len(self.leaves)
        for left, right in self.inputs:
            depths.append(1 + max(depths[left], depths[right]))
        return depths[-1]

    @property
    def family(self):
        return self.rules[-1] // 2

    @property
    def motif(self):
        return f'd{self.depth}:' + ','.join(map(str, self.rules))

    @property
    def identifier(self):
        from hashlib import sha256
        return sha256(canonical_json(asdict(self)).encode()).hexdigest()[:24]

    def with_leaf(self, leaf, value):
        return Graph(self.leaves[:leaf] + (value,) + self.leaves[leaf+1:], self.rules, self.inputs)

    def execute(self, table):
        values = list(self.leaves)
        trace = []
        for rule, (left, right) in zip(self.rules, self.inputs, strict=True):
            a, b = values[left], values[right]
            result = table[rule][a][b]
            trace.append((a, b, result))
            values.append(result)
        return values[-1], trace


def graph_from_json(row):
    return Graph(tuple(row['leaves']), tuple(row['rules']), tuple(map(tuple, row['inputs'])))


def verify(graph, environment, table):
    def recursive(node):
        if node < len(graph.leaves):
            return graph.leaves[node]
        gate = node - len(graph.leaves)
        left, right = graph.inputs[gate]
        a, b = recursive(left), recursive(right)
        if environment == 'authored-text':
            return text_op(graph.rules[gate], a, b)
        return table[graph.rules[gate]][a][b]
    actual, _ = graph.execute(table)
    if actual != recursive(len(graph.leaves) + len(graph.rules) - 1):
        raise ValueError('independent reference methods disagree')
    return actual


def wiring_graph(values, rules, wiring):
    return Graph(values, rules, (tuple(wiring[:2]), tuple(wiring[2:]), (4, 5)))


def rule_name(environment, number):
    return (RULE_NAMES if environment == 'synthetic' else TEXT_RULES)[number]


def node_name(graph, node):
    return LEAF_NAMES[node] if node < len(graph.leaves) else GATE_NAMES[node - len(graph.leaves)]


def describe(graph, environment, template, *, hide_wiring=False):
    lead = {
        'bench': 'Device on the bench.',
        'worksheet': 'Record the device.',
        'technician': 'The technician lists the device.',
        'inspection': 'Inspect the device on the bench.',
        'service': 'The service record lists the device.',
    }[template]
    if environment == 'authored-text':
        lead += ' The signal rack uses integer levels zero through four.'
    segments = [lead]
    for index, value in enumerate(graph.leaves):
        name = LEAF_NAMES[index]
        if template in ('worksheet', 'service'):
            segments.append(f'Level {value} enters source {name}.')
        else:
            segments.append(f'Source {name} has level {value}.')
    for i, (rule, (left, right)) in enumerate(zip(graph.rules, graph.inputs, strict=True)):
        name = GATE_NAMES[i]
        operation = rule_name(environment, rule)
        if template in ('technician', 'service'):
            segments.append(f'Operation {operation} runs at node {name}.')
        else:
            segments.append(f'Node {name} runs operation {operation}.')
        if not hide_wiring:
            a, b = node_name(graph, left), node_name(graph, right)
            if template in ('worksheet', 'inspection'):
                segments.append(f'To {name}, connect {a} first and {b} second.')
            else:
                segments.append(f'The first input of {name} is {a} and the second is {b}.')
    return ' '.join(segments)


def query(graph, environment, template, *, hide_wiring=False):
    return describe(graph, environment, template, hide_wiring=hide_wiring) + ' Final output:'


def primitive_rows(environment, table):
    for rule, first, second in product(range(8), ALPHABET, ALPHABET):
        graph = Graph((first, second), (rule,), ((0, 1),))
        name = rule_name(environment, rule)
        lookup = (f'The stage applies rule {name}. Its ordered inputs are {first} then {second}. '
                  'The queried value is output:')
        yield {'rule': rule, 'inputs': [first, second], 'expected': verify(graph, environment, table),
               'lookup_prompt': lookup, 'one_step_prompt': query(graph, environment, 'technician'),
               'graph': asdict(graph), 'configuration_id': graph.identifier, 'motif': graph.motif,
               'kind': 'trained-input-pair recall'}


def motif_splits(environment):
    rng = Random(SPLIT_SEEDS[environment])
    out = defaultdict(list)
    for family in range(4):
        rules = [row for row in permutations(range(8), 3) if row[-1] // 2 == family]
        rng.shuffle(rules)
        out['development'].extend(rules[:12])
        out['confirmation'].extend(rules[12:24])
        out['train'].extend(rules[24:])
    train = out['train']
    full = set(permutations(range(8), 2))
    if any({(row[-1], row[child]) for row in train} != full for child in (0, 1)):
        raise ValueError('motif split removes primitive parent–child coverage')
    return {split: tuple(sorted(rows)) for split, rows in out.items()}


def sample_tree(rng, motif):
    return wiring_graph(tuple(rng.choices(ALPHABET, k=4)), motif, rng.choice(PORTS))


def adjacent(graph, gate, port, leaf):
    edges = list(graph.inputs)
    edge = list(edges[gate])
    edge[port] = leaf
    edges[gate] = tuple(edge)
    return Graph(graph.leaves, graph.rules, tuple(edges))


def metadata(graph, template, table):
    return {'graph': asdict(graph), 'motif': graph.motif, 'configuration_id': graph.identifier,
            'rules': graph.rules, 'depth': graph.depth, 'template_family': template,
            'family': graph.family, 'expected': graph.execute(table)[0]}


def rewiring_pairs(environment, motifs, split, rng, per_outcome_pair):
    table = table_for(environment)
    buckets = {pair: [] for pair in combinations(ALPHABET, 2)}
    seen = set()
    for _ in range(per_outcome_pair * 10 * 200):
        if all(len(rows) == per_outcome_pair for rows in buckets.values()):
            break
        base = sample_tree(rng, rng.choice(motifs))
        gate, port = rng.randrange(2), rng.randrange(2)
        old = base.inputs[gate][port]
        alternative = adjacent(base, gate, port, rng.choice([leaf for leaf in range(4) if leaf != old]))
        target = tuple(sorted(verify(g, environment, table) for g in (base, alternative)))
        if (target[0] == target[1] or len(buckets[target]) == per_outcome_pair
                or any(g.identifier in seen for g in (base, alternative))):
            continue
        template = rng.choice(TEMPLATES[split])
        members = [metadata(g, template, table) for g in (base, alternative)]
        rng.shuffle(members)
        seen.update(row['configuration_id'] for row in members)
        buckets[target].append({'members': members, 'connection': (gate, port)})
    if any(len(rows) != per_outcome_pair for rows in buckets.values()):
        raise ValueError(f'could not balance all rewiring outcomes for {environment}/{split}')
    pairs = [row for rows in buckets.values() for row in rows]
    rng.shuffle(pairs)
    return [dict(row, group=f'{split}/rewire/{i:04d}', split=split) for i, row in enumerate(pairs)]


def diagnosis_groups(environment, motifs, split, rng, per_family):
    table = table_for(environment)
    used = set()
    groups = []
    for family in range(4):
        relevant = [motif for motif in motifs if motif[-1] // 2 == family]
        accepted = 0
        for _ in range(100000):
            if accepted == per_family:
                break
            base = sample_tree(rng, rng.choice(relevant))
            gate, port = rng.randrange(2), rng.randrange(2)
            neighbours = [adjacent(base, gate, port, leaf) for leaf in range(4)]
            if all(g.identifier in used for g in neighbours):
                continue
            possible = [(leaf, value) for leaf, old in enumerate(base.leaves)
                        for value in ALPHABET if value != old]
            changes = rng.sample(possible, 3)
            targets = defaultdict(dict)
            for graph in neighbours:
                if graph.identifier in used:
                    continue
                answers = [graph.with_leaf(*change).execute(table)[0] for change in changes]
                for label, candidate in enumerate(answers):
                    if answers.count(candidate) == 1:
                        targets[candidate].setdefault(label, (graph, answers))
            eligible = [k for k, by_label in targets.items() if len(by_label) == 3]
            if not eligible:
                continue
            observed = rng.choice(eligible)
            selected = list(targets[observed].items())
            if len({graph.identifier for _, (graph, _) in selected}) != 3:
                continue
            template = rng.choice(TEMPLATES[split])
            members = []
            for label, (graph, answers) in selected:
                if [verify(graph.with_leaf(*change), environment, table) for change in changes] != answers:
                    raise ValueError('diagnosis does not replay against the reference executor')
                members.append(dict(metadata(graph, template, table), candidate_outputs=answers, label=label))
                used.add(graph.identifier)
            rng.shuffle(members)
            groups.append({'group': f'{split}/diagnosis/{family}/{accepted:04d}', 'split': split,
                           'observed': observed, 'candidate_changes': changes, 'members': members,
                           'connection': (gate, port)})
            accepted += 1
        if accepted != per_family:
            raise ValueError(f'could not build balanced diagnosis groups for {environment}/{split}/{family}')
    return groups


def deeper_test(environment, motifs, rng, count):
    table = table_for(environment)
    rows = []
    seen = set()
    while len(rows) < count:
        left, right = rng.sample(motifs, 2)
        graph = Graph(tuple(rng.choices(ALPHABET, k=8)),
                      (left[0], left[1], right[0], right[1], left[2], right[2], rng.randrange(8)),
                      ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13)))
        expected = verify(graph, environment, table)
        if graph.identifier in seen or sum(x['expected'] == expected for x in rows) >= count // 5:
            continue
        seen.add(graph.identifier)
        rows.append(dict(metadata(graph, rng.choice(TEMPLATES['confirmation']), table),
                         split='confirmation', group=f'confirmation/deeper/{len(rows):04d}'))
    return rows


def write_rows(path, rows):
    with path.open('w') as stream:
        for row in rows:
            stream.write(canonical_json(row) + '\n')
    return {'file': path.name, 'sha256': file_hash(path), 'rows': len(rows)}


def corpus(environment, output, *, train_devices=30000):
    table = table_for(environment)
    rng = Random(BASE_SEED + SPLIT_SEEDS[environment])
    motifs = motif_splits(environment)
    output.mkdir(parents=True, exist_ok=False)
    records = {}
    records['primitives'] = write_rows(output/'primitives.jsonl', list(primitive_rows(environment, table)))
    seen = set()
    train = []
    # First cover every motif and vary leaf values and graph order.
    while len(train) < train_devices:
        motif = motifs['train'][len(train) % len(motifs['train'])]
        graph = sample_tree(rng, motif)
        if rng.random() < .5:
            gate, port, leaf = rng.randrange(2), rng.randrange(2), rng.randrange(4)
            graph = adjacent(graph, gate, port, leaf)
        if graph.identifier in seen:
            continue
        seen.add(graph.identifier)
        row = metadata(graph, TEMPLATES['train'][len(train) % 2], table)
        if verify(graph, environment, table) != row['expected']:
            raise ValueError('training execution failed audit')
        train.append(dict(row, split='train', group=f'train/{len(train):06d}'))
    records['train'] = write_rows(output/'train.jsonl', train)
    phases = {'train': train}
    for phase in ('development','confirmation'):
        pairs = rewiring_pairs(environment, motifs[phase], phase, rng, 32)
        phases[phase] = [member for pair in pairs for member in pair['members']]
        records[phase+'_rewiring'] = write_rows(output/f'{phase}-rewiring.jsonl', pairs)
    for phase in ('fit','validation','development','confirmation'):
        key = 'confirmation' if phase == 'confirmation' else 'development'
        groups = diagnosis_groups(environment, motifs[key], phase, rng, 16 if phase != 'confirmation' else 32)
        phases.setdefault(phase, []).extend(member for group in groups for member in group['members'])
        records[phase+'_diagnosis'] = write_rows(output/f'{phase}-diagnosis.jsonl', groups)
        # Reserve every scored variant as well as every base graph from later groups.
        for group in groups:
            for member in group['members']:
                graph = graph_from_json(member['graph'])
                phases[phase].extend(metadata(graph.with_leaf(*change), member['template_family'], table)
                                     for change in group['candidate_changes'])
    deeper = deeper_test(environment, motifs['confirmation'], rng, 300)
    records['deeper'] = write_rows(output/'confirmation-deeper.jsonl', deeper)
    train_ids = {r['configuration_id'] for r in train}
    training_motifs = {r['motif'] for r in train}
    confirm_ids = {r['configuration_id'] for r in phases['confirmation']}
    dev_ids = {r['configuration_id'] for phase in ('development','fit','validation') for r in phases[phase]}
    if train_ids & (confirm_ids | dev_ids) or confirm_ids & dev_ids:
        raise ValueError('a device or candidate variant overlaps train/dev/confirmation')
    if training_motifs & {r['motif'] for r in phases['confirmation'] + phases['development']}:
        raise ValueError('canonical rule motif overlaps training')
    # Group IDs alone are insufficient for model selection split independence.
    for first, second in combinations(('fit', 'validation', 'development'), 2):
        if {r['configuration_id'] for r in phases[first]} & {r['configuration_id'] for r in phases[second]}:
            raise ValueError(f'configuration overlap between {first} and {second}')
    write_json(output/'reference-laws.json', {'environment': environment, 'tables': table,
                                             'law_descriptions': TEXT_LAWS if environment=='authored-text' else None})
    manifest = {'environment': environment, 'seed': BASE_SEED+SPLIT_SEEDS[environment],
                'canonical_motif': 'Depth and topologically ordered gate-rule IDs, ignoring leaf aliases, template and wiring. The rule sequence is assigned to exactly one experimental phase.',
                'train_devices': train_devices, 'motifs': motifs, 'templates': TEMPLATES,
                'records': records, 'reference_laws_sha256': file_hash(output/'reference-laws.json'),
                'coverage': {phase: {
                    'records_including_candidate_variants': len(rows),
                    'by_depth': dict(Counter(r['depth'] for r in rows)),
                    'by_family': dict(Counter(r['family'] for r in rows)),
                    'by_expected_value': dict(Counter(r['expected'] for r in rows)),
                    'by_template': dict(Counter(r['template_family'] for r in rows)),
                } for phase, rows in phases.items()}, 'audited_reference': True}
    write_json(output/'manifest.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--train-devices', type=int, default=30000)
    args = parser.parse_args()
    if args.train_devices < 1000:
        parser.error('the locked benchmark needs at least 1,000 training devices per environment')
    for environment in ENVIRONMENTS:
        made = corpus(environment, args.output/environment, train_devices=args.train_devices)
        print(json.dumps({'environment': environment, 'records': made['records']}, indent=2))


if __name__ == '__main__':
    main()
