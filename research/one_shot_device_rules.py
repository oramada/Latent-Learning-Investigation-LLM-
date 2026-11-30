"""Freeze and score a single checkpoint's rule-supplied synthetic device diagnostic."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import permutations, product
import json
from pathlib import Path
from random import Random

from .corpus import canonical_json, file_hash, training_devices, write_json
from .lexicon import SyntheticTokenizer
from .synthetic import (ALPHABET, LEAVES, RULE_NAMES, Device, draw_devices, rule_library,
                        split_motifs, validate_library)


CHECKPOINT = '8f97a2a96ab4f61bef8dcaed5b0ec05213706e48d4e63aeb118709d5f02c835c'
CONDITIONS = ('unaided', 'recovered_rules', 'inapplicable_rules', 'simulator')
PAIR_SEED = 316278193
BOOTSTRAP_SEED = 1583831
PAIRS_PER_MOTIF = 8
BOOTSTRAP_DRAWS = 20000
SESOI = 0.05
WIRINGS = tuple(permutations(LEAVES))


class RewiredDevice(Device):
    """Permit one leaf to feed two ports and retain the original simulator and renderer."""

    def __post_init__(self):
        Device(self.motif, LEAVES, self.inputs)
        if len(self.wiring) != 4 or not set(self.wiring) <= set(LEAVES) or len(set(self.wiring)) != 3:
            raise ValueError('expected exactly one duplicated and one unused leaf')


def load_device(record):
    motif, wiring, inputs = (tuple(record[k]) for k in ('motif', 'wiring', 'inputs'))
    cls = Device if len(set(wiring)) == 4 else RewiredDevice
    return cls(motif, wiring, inputs)


def ordered_values(device):
    by_leaf = dict(zip(LEAVES, device.inputs, strict=True))
    return tuple(by_leaf[leaf] for leaf in device.wiring)


def direct_output(device, table):
    a, b, c, d = ordered_values(device)
    root, left, right = device.motif
    return table[root][table[left][a][b]][table[right][c][d]]


def explain_table(rules, table):
    return 'Left input 0 1 2 3 4. Right input 0 1 2 3 4.\n' + '\n'.join(
        f'Rule {RULE_NAMES[rule]}: '
        + '; '.join(' '.join(str(value) for value in row) for row in table[rule]) + '.'
        for rule in rules
    )


def historical_devices(artifacts, source, prior):
    exposed, files, training_configs = set(), {}, []
    for corpus in sorted(artifacts.glob('synthetic-development-*')):
        config_file = corpus / 'configuration.json'
        if not config_file.is_file():
            continue
        config = json.loads(config_file.read_text())
        if 'motif_split_seed' not in config:
            continue
        manifest = json.loads((corpus / 'manifest.json').read_text())
        for name in ('configuration.json', 'pretraining.jsonl', 'training-world.json'):
            path = corpus / name
            files[path.relative_to(artifacts).as_posix()] = file_hash(path)
            if files[path.relative_to(artifacts).as_posix()] != manifest['files_sha256'][name]:
                raise ValueError(f'prior training data differs from archive: {path}')
        motifs = split_motifs(config['motif_split_seed'], config['motifs_per_reserved_split'])
        world = json.loads((corpus / 'training-world.json').read_text())
        if (tuple(map(tuple, world['train_motifs'])) != motifs['train']
                or world['rule_tables'] != json.loads(json.dumps(rule_library(config['rule_seed'])))):
            raise ValueError(f'training world replay differs: {corpus}')
        train = training_devices(motifs['train'], config['training_devices'],
                                 config['training_rewires'], config['training_seed'])
        training_configs.append(train)
        exposed.update(train)
        exposed.update(draw_devices(motifs['development'], config['development_cases'],
                                   config['development_device_seed']))

    archived_panels = [p for d in sorted(artifacts.glob('synthetic-development-*'))
                       for p in sorted(d.glob('development-*.jsonl'))]
    heldout = artifacts / 'held-out-data-v1'
    test_panel = heldout / 'synthetic/items.jsonl'
    test_manifest = json.loads((heldout / 'manifest.json').read_text())['datasets']['synthetic']['files_sha256']
    if file_hash(test_panel) != test_manifest['items.jsonl']:
        raise ValueError('earlier held-out item archive differs from its manifest')
    for path in [*archived_panels, test_panel]:
        files[path.relative_to(artifacts).as_posix()] = file_hash(path)
        if path.parent == source and files[path.relative_to(artifacts).as_posix()] != prior['development_files'][path.name]:
            raise ValueError('worked-rule audit panel identity changed')
        with path.open() as stream:
            for row in map(json.loads, stream):
                for name in ('case', 'rewired'):
                    case = row.get(name)
                    if not case:
                        continue
                    device = load_device(case['device'])
                    exposed.add(device)
                    for change in case.get('alternatives', []):
                        values = list(device.inputs)
                        values[LEAVES.index(change['leaf'])] = change['value']
                        exposed.add(Device(device.motif, device.wiring, tuple(values)))
    return exposed, files, training_configs


def freeze(root, output):
    artifacts = root / 'artifacts'
    source = artifacts / 'synthetic-development-role-calibration-v4'
    checkpoint = artifacts / 'competence-v4/2730-mechanism/checkpoint-003600.pt'
    prior_file = artifacts / 'composition-routing-audit-v4.json'
    prior = json.loads(prior_file.read_text())
    run = json.loads((output / 'run.json').read_text())
    provenance = json.loads((output / 'checkpoint-provenance.json').read_text())
    context = run['model']['context']
    if (prior['checkpoint_sha256'] != CHECKPOINT or provenance['checkpoint_sha256'] != CHECKPOINT
            or file_hash(checkpoint) != CHECKPOINT
            or run['corpus_manifest_sha256'] != file_hash(source / 'manifest.json')
            or file_hash(output / 'tokenizer.json') != file_hash(source / 'tokenizer.json')):
        raise ValueError('wrong frozen worked-rule checkpoint or tokenizer')
    config = json.loads((source / 'configuration.json').read_text())
    library = rule_library(config['rule_seed'])
    validate_library(library)
    recovered = tuple(tuple(map(tuple, rule)) for rule in prior['learned_table'])
    validate_library(recovered)
    history, history_files, training_configs = historical_devices(artifacts, source, prior)
    split = split_motifs(config['motif_split_seed'], config['motifs_per_reserved_split'])
    motifs = sorted(set(split['development']) | set(split['test']))
    if set(motifs) & {device.motif for corpus in training_configs for device in corpus}:
        raise ValueError('a candidate motif entered earlier training')
    old_settings = {(d.motif, d.inputs) for d in history}
    old_signatures = {(d.motif, ordered_values(d)) for d in history}
    used_signatures = set(old_signatures)
    tokenizer = SyntheticTokenizer(tuple(json.loads((output / 'tokenizer.json').read_text())['vocabulary']))
    rng = Random(PAIR_SEED)
    rows = []
    for motif in motifs:
        inactive = sorted(rng.sample(sorted(set(range(len(RULE_NAMES))) - set(motif)), len(motif)))
        blocks = {'recovered_rules': explain_table(sorted(motif), recovered),
                  'inapplicable_rules': explain_table(inactive, recovered)}
        settings = [v for v in product(ALPHABET, repeat=len(LEAVES)) if (motif, v) not in old_settings]
        rng.shuffle(settings)
        added = 0
        for values in settings:
            wirings = list(WIRINGS)
            rng.shuffle(wirings)
            accepted = False
            for wiring in wirings:
                base = Device(motif, wiring, values)
                if (motif, ordered_values(base)) in used_signatures:
                    continue
                changes = [(port, leaf) for port in range(4) for leaf in LEAVES if leaf != wiring[port]]
                rng.shuffle(changes)
                for port, leaf in changes:
                    changed = wiring[:port] + (leaf,) + wiring[port + 1:]
                    alternate = RewiredDevice(motif, changed, values)
                    if ((motif, ordered_values(alternate)) in used_signatures
                            or base.state(library)['root'] == alternate.state(library)['root']):
                        continue
                    members = [('standard', base), ('single_edge_redirect', alternate)]
                    rng.shuffle(members)
                    draws = []
                    for topology, device in members:
                        answer = device.state(library)['root']
                        if (device in history or answer != direct_output(device, library)):
                            raise ValueError('unexpected exposure collision or simulator disagreement')
                        prompt = device.describe()
                        prompts = {'unaided': prompt, **{arm: block + '\n' + prompt
                                                         for arm, block in blocks.items()}}
                        lengths = {arm: len(tokenizer.encode(text)) for arm, text in prompts.items()}
                        if (lengths != {'unaided': 75, 'recovered_rules': 190, 'inapplicable_rules': 190}
                                or max(lengths.values()) >= context):
                            raise ValueError('prompt no longer fits the frozen tokenizer or context')
                        draws.append({'topology': topology, 'device': asdict(device), 'expected': answer,
                                      'prompts': prompts, 'prompt_tokens': lengths})
                        used_signatures.add((motif, ordered_values(device)))
                    rows.append({'pair_id': f'{len(rows):04d}', 'motif': list(motif), 'redirected_port': port,
                                 'applicable_rules': sorted(motif), 'inapplicable_rules': inactive,
                                 'members': draws})
                    accepted = True
                    break
                if accepted:
                    break
            added += accepted
            if added == PAIRS_PER_MOTIF:
                break
        if added != PAIRS_PER_MOTIF:
            raise ValueError(f'not enough novel pairs for motif {motif}')
    rng.shuffle(rows)
    panel = output / 'panel.jsonl'
    with panel.open('x') as handle:
        for row in rows:
            handle.write(canonical_json(row) + '\n')
    write_json(output / 'rule-tables.json', {'reference': library, 'previously_recovered': recovered,
                                           'prior_audit_sha256': file_hash(prior_file)})
    protocol = {
        'scope': 'One frozen checkpoint and one preregistered synthetic-device diagnostic',
        'panel_sha256': file_hash(panel), 'checkpoint': provenance,
        'tokenizer_sha256': file_hash(output / 'tokenizer.json'), 'pairs': PAIRS_PER_MOTIF * len(motifs),
        'pairs_per_motif': PAIRS_PER_MOTIF, 'distinct_motifs': len(motifs), 'generation_seed': PAIR_SEED,
        'freshness': {'historical_devices_after_candidate_expansion': len(history),
                      'excluded_motif_and_leaf_settings': len(old_settings),
                      'excluded_motif_and_ordered_leaf_values': len(old_signatures),
                      'prior_files_sha256': history_files, 'motifs_reserved_from_training': True},
        'rewiring': 'Redirect one ordered leaf-to-gate port to another existing leaf. The standard tree uses all four leaves. The redirected graph uses one twice and leaves one unused. Randomize member order.',
        'rule_block': 'Prefix the unchanged device description with complete 5x5 tables for the three applicable rules or three distinct inapplicable rules. For each rule, rows index the left input and columns index the right input, both in 0 to 4 order. Rule blocks are shared within each pair.',
        'gold_labels': 'The original Device.state simulator and a direct table execution agree on both distinct final values.',
        'precision_and_scoring': 'CUDA BF16 autocast as in the original probe. Take the highest next-token logit among digits 0 to 4, breaking a tie by the lowest digit. Use identical batch size 96 in all model conditions, with no padding or truncation.',
        'conditions': CONDITIONS,
        'primary': 'Fraction of pairs with both devices correct.',
        'secondary': 'Device accuracy and accuracy by the standard or redirected topology.',
        'placebo_comparison': 'Compare the inapplicable block with the unaided model descriptively.',
        'primary_contrasts': ['recovered_rules minus unaided', 'recovered_rules minus inapplicable_rules'],
        'smallest_effect_of_interest': SESOI, 'bootstrap_seed': BOOTSTRAP_SEED, 'bootstrap_draws': BOOTSTRAP_DRAWS,
        'intervals': 'Paired percentile intervals resampling all pairs in each motif as one cluster. Report nominal 95% for all contrasts and Bonferroni 97.5% for each primary contrast.',
        'chance': {'device': 0.20, 'pair_under_independent_uniform_guessing': 0.04},
        'rule_table_sha256': file_hash(output / 'rule-tables.json'),
    }
    write_json(output / 'protocol.json', protocol)
    return protocol


def summarize(predictions, protocol):
    by_pair = defaultdict(list)
    for row in predictions:
        by_pair[row['pair_id']].append(row)
    if (len(by_pair) != protocol['pairs'] or any(len(rows) != 2 for rows in by_pair.values())):
        raise ValueError('prediction set does not match the frozen pairing')
    metrics = {}
    per_motif = defaultdict(Counter)
    for arm in CONDITIONS:
        correct = [row['predictions'][arm] == row['expected'] for row in predictions]
        paired = [all(row['predictions'][arm] == row['expected'] for row in rows)
                  for rows in by_pair.values()]
        for rows, both in zip(by_pair.values(), paired, strict=True):
            per_motif[tuple(rows[0]['motif'])][arm] += both
        topology = {}
        for name in ('standard', 'single_edge_redirect'):
            subset = [row for row in predictions if row['topology'] == name]
            topology[name] = {'correct': sum(row['predictions'][arm] == row['expected'] for row in subset),
                              'total': len(subset)}
        metrics[arm] = {'correct_pairs': sum(paired), 'pairs': len(paired),
                        'pair_accuracy': sum(paired) / len(paired),
                        'correct_devices': sum(correct), 'devices': len(correct),
                        'device_accuracy': sum(correct) / len(correct), 'by_topology': topology}
    contrasts = (('recovered_rules', 'unaided'), ('recovered_rules', 'inapplicable_rules'),
                 ('inapplicable_rules', 'unaided'))
    blocks = [per_motif[key] for key in sorted(per_motif)]
    if len(blocks) != protocol['distinct_motifs']:
        raise ValueError('missing motif clusters')
    rng = Random(BOOTSTRAP_SEED)
    samples = [[] for _ in contrasts]
    for _ in range(BOOTSTRAP_DRAWS):
        drawn = rng.choices(blocks, k=len(blocks))
        for (a, b), values in zip(contrasts, samples, strict=True):
            values.append(sum(block[a] - block[b] for block in drawn) / protocol['pairs'])
    effects = {}
    for (a, b), values in zip(contrasts, samples, strict=True):
        values.sort()
        def interval(alpha):
            return [values[int((len(values)-1) * alpha / 2)], values[int((len(values)-1) * (1-alpha/2))]]
        effects[f'{a}_minus_{b}'] = {
            'difference': metrics[a]['pair_accuracy']-metrics[b]['pair_accuracy'],
            'paired_95_percent_interval': interval(.05),
        }
        if a == 'recovered_rules':
            effects[f'{a}_minus_{b}']['familywise_95_percent_interval'] = interval(.025)
    return {'conditions': metrics, 'paired_pair_accuracy_contrasts': effects,
            'per_motif_correct_pairs': {','.join(map(str, key)): dict(row) for key,row in sorted(per_motif.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    protocol = freeze(Path.cwd(), args.output)
    print(json.dumps({k: protocol[k] for k in ('pairs', 'distinct_motifs', 'panel_sha256',
                                               'smallest_effect_of_interest')}, indent=2))


if __name__ == '__main__':
    main()
