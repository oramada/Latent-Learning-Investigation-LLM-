"""Create fresh original-generator targets and a disjoint foil/donor inventory."""

from collections import Counter
from itertools import combinations, permutations
import json
from pathlib import Path
from random import Random
import re

from .corpus import file_hash, write_json
from .final_crossed_test import parse_prompt, previous_devices
from .original_frozen_preflight import CROSSED, ROOT
from .second_round_data import ALPHABET, graph_from_json, query, table_for, verify, write_rows
from .second_round_wiring import graph, motif_code

TABLE = table_for('synthetic')
PANEL_DIR = ROOT / 'panels'
SIZES = {'confirmation':160, 'development-fit':128, 'development-validation':64}
DIGITS = re.compile(rb'(?<![0-9a-f])[0-9a-f]{24}(?![0-9a-f])')


def prior_inventory():
    assets = Path('artifacts/second-round-v1')
    earlier = json.loads(Path('results/second-round-v1/wiring-revision/protocol.json').read_text())
    digest = earlier['bundles_sha256']['synthetic']
    manifest, occupied, training = previous_devices(assets/'wiring-revision-inputs/synthetic.tar.gz',
        digest, Path('results'), assets/'candidate-confirmation/synthetic', 'synthetic')
    search = [CROSSED, Path('results/frozen-learner-neurips-v1/panels'),
              Path('results/latent-learning-program-v1'), Path('artifacts/latent-learning-program-v1')]
    receipts = {}
    for directory in search:
        for file in directory.rglob('*'):
            if file.suffix not in ('.json','.jsonl') or not file.is_file():
                continue
            data = file.read_bytes()
            ids = {token.decode() for token in DIGITS.findall(data)}
            if ids:
                receipts[str(file)] = {'file_sha256':file_hash(file),'id_literals':len(ids)}
                occupied.update(ids)
    return manifest, occupied, training, receipts


def render(device, family):
    prompt = query(device, 'synthetic', family)
    decoded = parse_prompt(prompt, 'synthetic', family, len(device.leaves), len(device.rules))
    if decoded != device:
        raise ValueError('Familiar engineering renderer changed device')
    return prompt


def device_record(device, expected, family):
    return {'configuration_id':device.identifier, 'expected':expected, 'leaves':device.leaves,
            'rules':device.rules, 'inputs':device.inputs,
            'decisive_gate':0, 'decisive_port':1, 'decisive_source':device.inputs[0][1],
            'prompts':{'familiar':render(device,family)}}


def choose_controls(devices, labels, occupied, rng):
    ports = [device.inputs[0][1] for device in devices]
    options = [*ALPHABET]
    rng.shuffle(options)
    for val in options:
        anchor = devices[0].leaves
        # In the foil the two competing sources carry the same value.
        foil = [g.with_leaf(ports[0], val).with_leaf(ports[1], val) for g in devices]
        foil_values = [verify(g,'synthetic',TABLE) for g in foil]
        forbidden = occupied | {g.identifier for g in devices}
        if len(set(foil_values)) != 1 or any(g.identifier in forbidden for g in foil):
            continue
        blocked = forbidden | {g.identifier for g in foil}
        same_source = []
        for g,y in zip(devices, labels, strict=True):
            unused = set(range(len(anchor))) - {port for edge in g.inputs for port in edge}
            donors = [g.with_leaf(leaf,x) for leaf in sorted(unused) for x in ALPHABET if x != anchor[leaf]]
            donors = [d for d in donors if d.identifier not in blocked]
            if not donors:
                break
            donor = rng.choice(donors)
            if verify(donor,'synthetic',TABLE) != y:
                raise ValueError('Unused-source donor changed the reference')
            same_source.append(donor)
            blocked.add(donor.identifier)
        if len(same_source) == 2:
            return foil, foil_values, same_source
    return None


def generate(phase, count, motifs, occupied, familiar):
    rng = Random(f'original-frozen-device-v1/{phase}')
    motifs = list(motifs)
    rng.shuffle(motifs)
    motif_quota = Counter(tuple(motifs[i % len(motifs)]) for i in range(count))
    output_quota = Counter()
    port_quota = Counter()
    source_counts = Counter()
    pairing = sorted(combinations(ALPHABET,2))
    output_cap = {k:count//len(pairing)+(i<count%len(pairing)) for i,k in enumerate(pairing)}
    stages = 2
    operators = tuple(permutations(range(8), stages))
    rows = []
    for _ in range(900000):
        available = [m for m,n in motif_quota.items() if n]
        if not available:
            break
        motif = rng.choice(available)
        leaves = tuple(rng.choices(ALPHABET, k=4))
        rules = rng.choice(operators)
        alternatives = list(combinations(range(4),2))
        rng.shuffle(alternatives)
        alternatives.sort(key=lambda pp:source_counts[pp[0]]+source_counts[pp[1]]+2*port_quota[pp])
        for alt in alternatives:
            ports = list(alt)
            rng.shuffle(ports)
            devices = [graph(motif,rules,leaves,p) for p in ports]
            if occupied.intersection(g.identifier for g in devices):
                continue
            labels = [verify(g,'synthetic',TABLE) for g in devices]
            output_pair = tuple(sorted(labels))
            if labels[0] == labels[1] or output_quota[output_pair] >= output_cap[output_pair]:
                continue
            found = choose_controls(devices, labels, occupied, rng)
            if found is None:
                continue
            foils, foil_values, donors = found
            ids = [g.identifier for g in (*devices,*foils,*donors)]
            if len(set(ids)) != 6 or occupied.intersection(ids):
                raise ValueError('Control configurations overlap')
            family = familiar[len(rows) % len(familiar)]
            members = [device_record(g,y,family) for g,y in zip(devices,labels,strict=True)]
            for item, foil, y, donor in zip(members, foils, foil_values, donors, strict=True):
                item['foil'] = device_record(foil,y,family)
                item['same_source_donor'] = device_record(donor,item['expected'],family)
            assert sum(a!=b for a,b in zip((p for edge in devices[0].inputs for p in edge),
                                             (p for edge in devices[1].inputs for p in edge),strict=True)) == 1
            rows.append({'group':f'{phase}/{len(rows):04d}', 'motif':motif_code(motif),
                         'wiring':'unfamiliar' if phase == 'confirmation' else 'development',
                         'familiar_family':family, 'members':members})
            occupied.update(ids)
            source_counts.update(ports)
            port_quota[alt] += 1
            output_quota[output_pair] += 1
            motif_quota[motif] -= 1
            break
    if len(rows) != count:
        raise ValueError(f'Could only make {len(rows)} pairs for {phase}. Quota left {motif_quota}')
    return rows, {'motifs':dict(Counter(r['motif'] for r in rows)), 'sources':dict(source_counts),
                  'ordered_gate_input':'alpha second', 'exact_graph_ids':6*len(rows),
                  'unordered_output_pairs':{'/'.join(map(str,k)):v for k,v in sorted(output_quota.items())}}


def build():
    PANEL_DIR.mkdir(exist_ok=True, parents=True)
    data, occupied, effective_training, source_receipts = prior_inventory()
    census = len(occupied)
    panels = {}
    for phase, count in SIZES.items():
        tag = 'confirmation' if phase == 'confirmation' else 'development'
        rows, balance = generate(phase,count,data['motifs'][tag],occupied,data['templates']['train_and_development'])
        file = PANEL_DIR/f'{phase}-graphs.jsonl'
        panels[phase] = write_rows(file,rows) | {'balance':balance, 'pairs':count}
    write_json(PANEL_DIR/'graph-lock.json',
               {'allocated_pairs':panels,'prior_ids':census, 'effective_training_ids':effective_training,
                'additional_prior_paths':source_receipts,
                'generator_sha256':file_hash(Path(__file__)),
                'status':'Graph allocation only. Final prompts and author assignments are not sealed.'})


if __name__ == '__main__':
    build()
