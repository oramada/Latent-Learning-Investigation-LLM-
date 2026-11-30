"""Build and verify a development-only crossed-wiring diagnostic."""

import argparse
import hashlib
import json
from pathlib import Path
from random import Random


FAMILIES = {
    'belt-drive-routing': ('drive pulley', 'relay pulley', 'dial', 'belt', 'turns'),
    'optical-fiber-routing': ('lamp', 'fiber junction', 'indicator', 'fiber', 'lights up'),
    'pneumatic-routing': ('inlet valve', 'intermediate port', 'gauge', 'tube', 'rises'),
}
SOURCE_NAMES = ('Birch', 'Cedar', 'Elm', 'Maple', 'Oak', 'Pine', 'Willow', 'Yew')
RELAY_NAMES = ('Copper', 'Glass', 'Iron', 'Nickel', 'Steel', 'Tin', 'Zinc')
OUTPUT_NAMES = ('East', 'North', 'South', 'West', 'Central', 'Upper', 'Lower')


def network_paths(rows: list[list[str]]) -> dict[str, str]:
    edges = dict(rows)
    if len(edges) != 6 or len(set(edges.values())) != 6:
        raise ValueError('the six connections must form three disjoint paths')
    starts = edges.keys() - set(edges.values())
    if len(starts) != 3 or any(edges[start] not in edges for start in starts):
        raise ValueError('each path must begin at an input and pass through a relay')
    paths = {start: edges[edges[start]] for start in starts}
    if len(set(paths.values())) != 3 or any(end in edges for end in paths.values()):
        raise ValueError('each path must terminate at its own output')
    return paths


def correct_endpoint(row: dict) -> str:
    proof = row['reference']
    edges = proof['routing_edges']
    paths = network_paths(edges)
    query = proof['routing_query']
    if row['kind'] == 'transfer':
        return next(source for source, end in paths.items() if end == query)
    if row['kind'] == 'primitive':
        return dict(edges)[query]
    if row['kind'] == 'composition':
        return paths[query]
    raise ValueError('unknown routing diagnostic item kind')


def verify_routing_item(row: dict) -> None:
    endpoint = correct_endpoint(row)
    options = row['reference']['routing_options']
    correct = row['label']
    inputs, relays, outputs, _, _ = FAMILIES[row['family']]
    noun = {'primitive': relays, 'composition': outputs, 'transfer': inputs}[row['kind']]
    if (len(set(options)) != 3 or not 0 <= correct < 3 or options[correct] != endpoint
            or row['options'] != [f'The {noun} {name}.' for name in options]):
        raise ValueError(f'inconsistent routing options or answer: {row["id"]}')
    wiring = row['reference']['routing_edges']
    if (row['context'] != describe(row['family'], wiring)
            or row['question'] != question(row['family'], row['kind'], row['reference']['routing_query'])):
        raise ValueError(f'inconsistent routing context or question: {row["id"]}')


def describe(family: str, edges: list[list[str]]) -> str:
    inputs, relays, outputs, connection, action = FAMILIES[family]
    input_edges = [f'A {connection} connects {inputs} {a} to {relays} {b}.' for a, b in edges[:3]]
    relay_edges = [f'A second {connection} connects {relays} {a} to {outputs} {b}.' for a, b in edges[3:]]
    opening = f'Each {outputs} {action} whenever its connected {inputs} is active and stays inactive otherwise.'
    return ' '.join([opening, *input_edges, *relay_edges])


def question(family: str, kind: str, name: str) -> str:
    inputs, relays, outputs, _, action = FAMILIES[family]
    return {
        'transfer': f'Only the {outputs} {name} {action}. Exactly one {inputs} is active. Which one?',
        'primitive': f'Which {relays} is directly connected to {inputs} {name}?',
        'composition': f'If only {inputs} {name} is active, which {outputs} {action}?',
    }[kind]


def simulate_signal(edges: list[list[str]], source: str, output: str) -> bool:
    reached = {source}
    while True:
        next_reached = reached | {end for start, end in edges if start in reached}
        if reached == next_reached:
            return output in reached
        reached = next_reached


def group_rows(family: str, group: int, rng: Random) -> list[dict]:
    inputs, relays, outputs, _, _ = FAMILIES[family]
    source = rng.sample(SOURCE_NAMES, 3)
    relays_used = rng.sample(RELAY_NAMES, 3)
    display = rng.sample(OUTPUT_NAMES, 3)
    base = f'routing:{family}:{group:04d}'
    first = [[a, b] for a, b in sorted(zip(source, relays_used, strict=True))]
    display_options = rng.sample(source, 3)
    template = list(display)
    rng.shuffle(template)
    triples = [template[i:] + template[:i] for i in range(3)]
    dial = rng.choice(display)
    active = rng.choice(source)

    def build(kind, suffix, connections, query, names, noun):
        row = {'family': family, 'id': f'{base}/{suffix}', 'group': base, 'kind': kind,
               'context': describe(family, connections), 'question': question(family, kind, query),
               'options': [f'The {noun} {name}.' for name in names],
               'reference': {'routing_edges': connections, 'routing_query': query, 'routing_options': names}}
        row['label'] = names.index(correct_endpoint(row))
        verify_routing_item(row)
        return row

    rows = []
    for i, order in enumerate(triples):
        edges = first + [[a, b] for a, b in sorted(zip(relays_used, order, strict=True))]
        rows.append(build('transfer', f'crossed-{i}', edges, dial, display_options, inputs))
        if i == 0:
            rows.append(build('primitive', 'direct', edges, active, rng.sample(relays_used, 3), relays))
            rows.append(build('composition', 'two-hop', edges, active, rng.sample(display, 3), outputs))
    audit_transfer_group([row for row in rows if row['kind'] == 'transfer'])
    return rows


def audit_transfer_group(rows: list[dict]) -> None:
    if (len(rows) != 3 or len({row['question'] for row in rows}) != 1
            or len({tuple(row['options']) for row in rows}) != 1
            or {row['label'] for row in rows} != {0, 1, 2}
            or len({row['context'] for row in rows}) != 3):
        raise ValueError('crossed wiring must change the label at fixed outcome and candidates')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--groups', type=int, default=96)
    parser.add_argument('--seed', type=int, default=83957)
    args = parser.parse_args()
    if args.groups < 1:
        parser.error('positive group count required')
    rng = Random(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / 'development.jsonl'
    signatures = set()
    rows = []
    for family in FAMILIES:
        for group in range(args.groups):
            examples = group_rows(family, group, rng)
            for row in examples:
                signature = (row['context'], row['question'])
                if signature in signatures:
                    raise ValueError('duplicate question and context in development routing panel')
                signatures.add(signature)
            rows.extend(examples)
    with path.open('x') as file:
        for row in rows:
            file.write(json.dumps(row, separators=(',', ':')) + '\n')
    manifest = {
        'scope': 'Stage II-B development-only routing diagnostic with independently verified path answers',
        'seed': args.seed, 'families': list(FAMILIES), 'groups_per_family': args.groups,
        'records': len(rows), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'group_structure': 'One primitive question, one two-hop question and three fixed-outcome wiring counterfactuals with identical ordered candidates',
    }
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
