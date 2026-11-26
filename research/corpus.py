"""Generate and audit the synthetic development corpus before neural training."""

import argparse
import hashlib
import json
import statistics
import tempfile
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
from itertools import islice
from pathlib import Path
from random import Random

from .lexicon import (ANCHORS, BANK, PROPOSITIONS, SourceRanker, SyntheticTokenizer, build_control, resolve)
from .organization import Accessibility, DEFAULT_WINDOWS
from .rse import Expander
from .synthetic import (Device, diagnose, draw_devices, matched_diagnoses, oracle, primitive_observations,
                        rule_library, split_motifs, validate_devices, validate_library)

ARMS = ('ordinary', 'restatement', 'tree', 'level', 'canonical-rse', 'canonical-direct', 'mechanism')
ROOT = Path(__file__).resolve().parents[1]


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(',', ':'))


def digest(value) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def file_hash(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def training_devices(motifs, count: int, rewire_count: int, seed: int) -> tuple[Device, ...]:
    if not 0 <= rewire_count <= count - rewire_count or count - rewire_count < len(motifs):
        raise ValueError('training device count must cover all motifs and requested rewires')
    rng = Random(seed)
    devices = dict.fromkeys(next(draw_devices((motif,), 1, rng.getrandbits(64))) for motif in motifs)
    extras = draw_devices(motifs, count, rng.getrandbits(64))
    while len(devices) < count - rewire_count:
        devices.setdefault(next(extras), None)
    for original in rng.sample(list(devices), len(devices)):
        if len(devices) == count:
            break
        wiring = original.wiring[2:] + original.wiring[:2]
        counterpart = Device(original.motif, wiring, original.inputs)
        devices.setdefault(counterpart, None)
    if len(devices) != count:
        raise AssertionError('could not produce the requested deterministic rewiring pairs')
    all_devices = list(devices)
    rng.shuffle(all_devices)
    return tuple(all_devices)


def _quantiles(values: list[int]) -> dict[str, float | int | None]:
    if not values:
        return dict(count=0, median=None, p90=None, max=None)
    sorted_values = sorted(values)
    return dict(count=len(values), median=statistics.median(sorted_values),
                p90=sorted_values[(9 * len(sorted_values) + 9) // 10 - 1], max=sorted_values[-1])


def _propagate_audit(selection, direct) -> dict:
    def exposed(record):
        return sorted(PROPOSITIONS[item.record.sense] for item in record.accepted)
    expanded = {item.record.sense: item.depth for item in selection.accepted}
    direct_ids = {item.record.sense for item in direct.accepted}
    return {
        'first_hop_propositions': sorted(PROPOSITIONS[sense] for sense, depth in expanded.items() if depth == 1),
        'second_hop_propositions': sorted(PROPOSITIONS[sense] for sense, depth in expanded.items() if depth == 2),
        'direct_retrieval_propositions': exposed(direct),
        'recursion_only': sorted(expanded.keys() - direct_ids),
        'shared_primitive_observations_supply': 'all 25 inputs and outputs for each of eight isolated rules',
        'prefix_explicit': 'four leaf values, all stage rules and ordered wiring, queried role, factual output',
        'remaining_inference': 'evaluate candidate changes through both composed gates and compare with the observed output',
    }


def build(config: dict, output: Path) -> dict:
    if config['status'] != 'development':
        raise ValueError('this command generates only development inputs')
    if set(config['development_partitions']) != {'labels', 'validation', 'audit'}:
        raise ValueError('need disjoint label, validation and audit partitions')
    if sum(config['development_partitions'].values()) != config['development_cases']:
        raise ValueError('development partition sizes must sum to the requested case count')
    tokenizer = SyntheticTokenizer.build()
    expander = Expander(BANK, tokenizer.encode, resolve, tokenizer.markers)
    ranker = SourceRanker(BANK)
    motifs = split_motifs(config['motif_split_seed'], config['motifs_per_reserved_split'])
    library = rule_library(config['rule_seed'])
    simulator = validate_library(library)
    train = training_devices(motifs['train'], config['training_devices'], config['training_rewires'], config['training_seed'])
    dev = tuple(draw_devices(motifs['development'], config['development_cases'], config['development_device_seed']))
    simulator['training'] = validate_devices(train, library)
    simulator['development'] = validate_devices(dev, library)
    if simulator['training']['ordered_pairs_by_site'] != [64, 64]:
        raise AssertionError('exact training corpus must retain ordered rule-pair coverage')
    forbidden = set(motifs['development'] + motifs['test'])
    if {item.motif for item in train} & forbidden:
        raise AssertionError('reserved rule motif leaked into the pretraining configurations')
    ordinary = [text for _, text in primitive_observations(library)]
    ordinary_ids = [expander.select(text, depth=0, budget=0, context=config['context']).serialize(())
                    for text in ordinary]
    if len(set(ordinary_ids)) != simulator['primitive_input_pairs']:
        raise AssertionError('primitive token observations are incomplete or collide')
    lengths = {arm: Counter(map(len, ordinary_ids)) for arm in ARMS}
    moved_documents = 0
    moved_token_positions = 0
    available_order_positions = 0
    distances = {order: [] for order in ('tree', 'level')}
    links = {order: [] for order in distances}
    counts = Counter()
    auxiliary_lengths = Counter()
    stats = {}
    lexical_audits = Counter()
    lexical_examples = {}
    rank_layouts = {}
    gold = None
    path = output / 'pretraining.jsonl'
    with path.open('w', encoding='utf-8') as handle:
        for index, (text, tokens) in enumerate(zip(ordinary, ordinary_ids)):
            handle.write(canonical_json({'id': f'primitive-{index}', 'source': text,
                                         'arms': dict.fromkeys(ARMS, tokens)}) + '\n')
        for index, device in enumerate(train):
            source = device.observation(library)
            args = dict(budget=config['auxiliary_budget'], context=config['context'])
            recursive = expander.select(source, depth=config['depth'], **args)
            direct = expander.direct(source, ranker(source), **args)
            if recursive.auxiliary_tokens != direct.auxiliary_tokens:
                counts['unmatched_selection_lengths'] += 1
                continue
            try:
                restatement = build_control(expander, recursive, device, library, mechanism=False)
                mechanism = build_control(expander, recursive, device, library, mechanism=True)
            except ValueError:
                counts['unmatched_control_lengths'] += 1
                continue
            tree, level = (recursive.serialize(recursive.order(order)) for order in ('tree', 'level'))
            paired = {
                'ordinary': recursive.serialize(recursive.order('level'))[:len(recursive.source)] + (recursive.eos,),
                'tree': tree, 'level': level,
                'canonical-rse': recursive.serialize(recursive.order('canonical')),
                'canonical-direct': direct.serialize(direct.order('canonical')),
                'restatement': restatement.serialize(restatement.order('tree')),
                'mechanism': mechanism.serialize(mechanism.order('tree')),
            }
            if Counter(tree) != Counter(level) or len({len(paired[arm]) for arm in ARMS if arm != 'ordinary'}) != 1:
                raise AssertionError('paired token-multiset or length mismatch')
            for arm, token_ids in paired.items():
                if token_ids[:len(recursive.source)] != recursive.source or token_ids[-1] != recursive.eos:
                    raise AssertionError(f'changed source boundary in {arm}')
                lengths[arm][len(token_ids)] += 1
            scorer = Accessibility(recursive)
            emitted = {item.record.sense for item in recursive.accepted}
            counts['recursive_record_overlap'] += len(emitted.intersection(item.record.sense for item in direct.accepted))
            counts['recursive_records'] += len(recursive.accepted)
            counts['direct_records'] += len(direct.accepted)
            counts['restatement_records'] += len(restatement.accepted)
            for label, selection in (('recursive', recursive), ('direct', direct)):
                counts[f'{label}_rejected_records'] += sum(event.action == 'skip_budget' for event in selection.events)
            moved_documents += tree != level
            moved_token_positions += sum(a != b for a, b in zip(tree, level))
            available_order_positions += len(tree)
            auxiliary_lengths[recursive.auxiliary_tokens] += 1
            for order in distances:
                positions = scorer.spans(recursive.order(order))
                distances[order].extend(abs(positions[item.parent][0] - positions[item.record.sense][0])
                                        for item in recursive.accepted if item.parent is not None)
                links[order].extend(abs(positions[item.record.sense][0] - positions[link][0])
                                    for item in recursive.accepted for link in set(item.record.links) & emitted)
            key = canonical_json((recursive.order('tree'), direct.order('canonical')))
            if key not in lexical_examples:
                lexical_examples[key] = _propagate_audit(recursive, direct)
                winner = scorer.optimize(seeds=config['organizer_seeds'], swap_cap=config['organizer_swap_cap'])
                optimum, _ = scorer.exact()
                rank_layouts[key] = {'scores': {name: str(score) for name, score in winner.baseline_scores},
                                     'chosen': winner.layout, 'score': str(winner.score), 'swaps': winner.swaps,
                                     'exact_score': str(optimum), 'gap': str(optimum - winner.score)}
            lexical_audits[key] += 1
            counts['retained_devices'] += 1
            if gold is None:
                gold = {'source': source, 'resolved': resolve(source), 'arm_tokens': paired,
                        'record_blocks': {item.record.sense: item.tokens for item in recursive.accepted},
                        'restatement_block_texts': [item.record.definition for item in restatement.accepted],
                        'mechanism_block_texts': [item.record.definition for item in mechanism.accepted]}
            handle.write(canonical_json({'id': f'device-{index}', 'source': source, 'arms': paired}) + '\n')
    if moved_documents == 0 or counts['retained_devices'] != len(train):
        raise AssertionError(f'development configuration does not preserve coverage or induce an order contrast: {counts}')
    stats['pretraining'] = {
        'primitive_documents': len(ordinary), 'counts': dict(counts), 'eligible_fraction': counts['retained_devices'] / len(train),
        'auxiliary_tokens': dict(auxiliary_lengths), 'documents_with_order_changes': moved_documents,
        'order_changed_document_fraction': moved_documents / counts['retained_devices'],
        'order_changed_token_positions': moved_token_positions,
        'total_paired_device_tokens': available_order_positions,
        'order_changed_token_fraction': moved_token_positions / available_order_positions,
        'placement_distances': {order: _quantiles(data) for order, data in distances.items()},
        'lexical_distances': {order: _quantiles(data) for order, data in links.items()},
        'arms': {arm: {'documents': sum(histogram.values()), 'tokens': sum(k * v for k, v in histogram.items()),
                       'length_counts': dict(histogram)} for arm, histogram in lengths.items()},
    }
    stats['development'] = _write_development(output, config, dev, library)
    stats['simulator'] = simulator
    stats['lexical_audit'] = [{'documents': lexical_audits[key], 'exposure': exposure,
                               'organization': rank_layouts[key]} for key, exposure in lexical_examples.items()]
    stats['phase'] = 'development only'
    write_json(output / 'configuration.json', config)
    write_json(output / 'corpus-statistics.json', stats)
    write_json(output / 'golden-production-example.json', gold)
    write_json(output / 'lexicon.json', {sense: {**asdict(record), 'proposition': PROPOSITIONS[sense],
                                                'source': 'synthetic device equations in manuscript section 6.3'}
                                         for sense, record in BANK.items()})
    write_json(output / 'tokenizer.json', {'kind': 'synthetic grammar regex', 'vocabulary': tokenizer.vocabulary})
    write_json(output / 'resolver.json', {'anchors': ANCHORS, 'policy': 'left-to-right unambiguous synthetic grammar'})
    write_json(output / 'training-world.json', {'rule_tables': library, 'train_motifs': motifs['train'],
                                               'development_motifs': motifs['development']})
    payloads = sorted(output.iterdir())
    manifest = {
        'schema_version': 1, 'config_sha256': digest(config), 'reference_commit': config['reference_commit'],
        'record_schema': '<R> ID <D> definition <L> ID <I> ID ... </R>',
        'selection_policy': 'breadth-first accept whole blocks, skip non-fitting records',
        'serialization': ('tree', 'level', 'canonical', 'organizer'),
        'ranker': 'BM25 k1=1.2 b=0.75, unique source lexemes, stable ID tie break',
        'window_distribution': [(size, str(weight)) for size, weight in DEFAULT_WINDOWS],
        'files_sha256': {file.name: file_hash(file) for file in payloads},
        'implementation_sha256': {file.name: file_hash(file) for file in sorted((ROOT / 'research').glob('*.py'))
                                  if file.name in {'corpus.py', 'rse.py', 'organization.py', 'synthetic.py', 'lexicon.py'}},
    }
    write_json(output / 'manifest.json', manifest)
    return stats


def _write_development(output: Path, config: dict, devices: tuple[Device, ...], library) -> dict:
    rng = Random(config['development_candidate_seed'])
    results = {}
    used = set(devices)
    index = 0
    ordered_parts = ('labels', 'validation', 'audit')
    iterator = iter(devices)
    for partition in ordered_parts:
        label_counts = Counter()
        stats = Counter()
        with (output / f'development-{partition}.jsonl').open('w', encoding='utf-8') as handle:
            for device in islice(iterator, config['development_partitions'][partition]):
                diagnosis = diagnose(device, library, rng)
                if oracle(diagnosis, library) != diagnosis.label:
                    raise AssertionError('simulator could not solve its generated diagnosis')
                matched = matched_diagnoses(diagnosis, library) if partition == 'audit' else None
                if matched is not None and matched.device in used:
                    matched = None
                if matched is not None:
                    if (oracle(matched, library) != matched.label or diagnosis.label == matched.label
                            or any(diagnosis.prompt(change, hide_wiring=True) != matched.prompt(change, hide_wiring=True)
                                   for change in diagnosis.alternatives)):
                        raise AssertionError('rewiring matched pair violates outcome/candidate invariants')
                    used.add(matched.device)
                    stats['rewiring_pairs'] += 1
                label_counts[diagnosis.label] += 1
                stats['cases'] += 1
                handle.write(canonical_json({'id': f'development-{index}', 'case': asdict(diagnosis),
                                             'rewired': asdict(matched) if matched is not None else None}) + '\n')
                index += 1
        results[partition] = {**stats, 'label_positions': dict(label_counts)}
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs' / 'synthetic-development-v1.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output = args.output.resolve()
    if output.exists():
        parser.error('output already exists; use a new artifact directory')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.corpus-', dir=output.parent) as temporary:
        staging = Path(temporary) / 'payload'
        staging.mkdir()
        stats = build(config, staging)
        staging.rename(output)
    print(json.dumps({'output': str(output), 'pretraining': stats['pretraining'],
                      'development': stats['development']}, indent=2))


if __name__ == '__main__':
    main()
