"""Pretraining-free prediction registration and paired challenge summaries."""

import argparse
import json
import statistics
import time
import tracemalloc
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from random import Random

from .challenge_baselines import bandwidth_layout
from .corpus import digest, file_hash, write_json
from .organization import Accessibility
from .rse import Accepted, Record, Selection


@dataclass(frozen=True)
class ChallengeConfig:
    frozen_development_manifest: str
    abstention: str
    practical_tie: float
    random_seeds: tuple[int, ...]
    swap_cap: int
    bootstrap_seed: int
    bootstrap_draws: int
    confidence: float = 0.95

    def __post_init__(self):
        marker = self.frozen_development_manifest
        if len(marker) != 64 or any(letter not in '0123456789abcdef' for letter in marker):
            raise ValueError('a valid SHA-256 digest of the frozen development protocol is required')
        if Fraction(self.abstention) < 0 or self.practical_tie < 0 or self.swap_cap < 0:
            raise ValueError('thresholds and swap cap must be nonnegative')
        if self.bootstrap_draws < 100 or not 0 < self.confidence < 1:
            raise ValueError('invalid uncertainty configuration')


def _selection(row) -> Selection:
    items = tuple(Accepted(Record(item['id'], '', tuple(item['links'])), tuple(item['tokens']),
                           item['parent'], item['depth']) for item in row['records'])
    accepted = set()
    for item in items:
        if item.record.sense in accepted or (item.parent is not None and item.parent not in accepted) or not item.tokens:
            raise ValueError('records must contain distinct IDs and precede their children in acceptance order')
        accepted.add(item.record.sense)
    selection = Selection(tuple(row['source_tokens']), items, (), row['auxiliary_budget'], row['eos_id'])
    if selection.auxiliary_tokens > selection.effective_budget:
        raise ValueError('accepted records exceed the declared auxiliary budget')
    return selection


def _direction(value, threshold) -> str:
    if value > threshold:
        return 'tree'
    if value < -threshold:
        return 'level'
    return 'tie'


def _layout_options(selected: Selection, config: ChallengeConfig):
    scorer = Accessibility(selected)
    baseline = scorer.baselines(config.random_seeds)
    baseline['bandwidth_bfs'] = bandwidth_layout(scorer)
    optimized = scorer.optimize(seeds=config.random_seeds, swap_cap=config.swap_cap)
    return scorer, {**baseline, 'optimized': optimized.layout}, optimized


def _register_suffix_probe(config: ChallengeConfig, corpus: dict, source: Path, destination: Path) -> dict:
    if file_hash(source) != corpus['suffix_probe_sha256']:
        raise ValueError('suffix probe source changed')
    cases = 0
    with source.open() as rows, destination.open('x') as output:
        for line in rows:
            row = json.loads(line)
            selected = _selection(row)
            if not selected.auxiliary_tokens:
                raise ValueError('suffix scoring requires nonempty augmented spans')
            _, options, _ = _layout_options(selected, config)
            tokens = {arm: selected.serialize(order) for arm, order in options.items()}
            output.write(json.dumps({'id': row['id'], 'source_tokens': len(selected.source), 'arms': tokens},
                                    sort_keys=True, separators=(',', ':')) + '\n')
            cases += 1
    if cases != corpus['suffix_probe_count']:
        raise ValueError('suffix probe count changed')
    return {'cases': cases, 'sha256': file_hash(destination)}


def register(config: ChallengeConfig, bundle: dict, root: Path, output: Path) -> dict:
    """Write predictions and complete-block layouts from audited selections and split provenance."""
    if output.exists():
        raise FileExistsError(output)
    if bundle['development_manifest_sha256'] != config.frozen_development_manifest:
        raise ValueError('corpus bundle does not name the declared frozen development protocol')
    splits = bundle['splits']
    if set(splits) != {'development', 'held_out'} or not splits['held_out']:
        raise ValueError('challenge needs distinct development and held-out corpora')
    for field in ('source_groups', 'configuration_families'):
        available = {split: set().union(*(set(corpus[field]) for corpus in items)) for split, items in splits.items()}
        if any(not members for members in available.values()) or available['held_out'] & available['development']:
            raise ValueError(f'partition missing groups or leaking {field}')
    held_out = {item['corpus_id']: item for item in splits['held_out']}
    targets = bundle['targets']
    if len(held_out) != len(splits['held_out']) or not targets or len(targets) != len({item['target_id'] for item in targets}):
        raise ValueError('duplicate or missing challenge targets and corpus IDs')
    if set(held_out) != {target['corpus_id'] for target in targets}:
        raise ValueError('all registered held-out corpora must appear in the target set')
    output.mkdir(parents=True, exist_ok=False)
    summaries = {}
    for corpus_id, corpus in held_out.items():
        if not corpus_id or corpus_id in {'.', '..'} or Path(corpus_id).name != corpus_id:
            raise ValueError('corpus ID must be a simple filename stem')
        input_path = root / corpus['records_file']
        if file_hash(input_path) != corpus['records_sha256']:
            raise ValueError('selected record artifact hash mismatch')
        scores = defaultdict(Fraction)
        configurations = set()
        zero_graphs = documents = exact_documents = 0
        exact_gap = Fraction()
        started = time.perf_counter()
        tracemalloc.start()
        destination = output / f'{corpus_id}.jsonl'
        try:
            with input_path.open() as source, destination.open('w') as handle:
                for line in source:
                    row = json.loads(line)
                    if row['id'] in configurations:
                        raise ValueError('duplicate source document in corpus')
                    if (row['source_group'] not in corpus['source_groups']
                            or row['configuration_family'] not in corpus['configuration_families']):
                        raise ValueError('document groups disagree with the corpus split declaration')
                    configurations.add(row['id'])
                    selected = _selection(row)
                    scorer, layouts, optimized = _layout_options(selected, config)
                    values = dict(optimized.baseline_scores) | {'optimized': optimized.score,
                                                                  'bandwidth_bfs': scorer.score(layouts['bandwidth_bfs'])}
                    arms = {name: selected.serialize(layout) for name, layout in layouts.items()}
                    reference = Counter(arms['tree'])
                    if any(Counter(tokens) != reference or tokens[:len(selected.source)] != selected.source
                           for tokens in arms.values()):
                        raise AssertionError('layout changed the information or auxiliary token accounting')
                    for name, value in values.items():
                        scores[name] += value
                    row_gap = None
                    if len(selected.accepted) <= 6:
                        exact_documents += 1
                        gap = scorer.exact()[0] - optimized.score
                        exact_gap += gap
                        row_gap = str(gap)
                    zero_graphs += not scorer.dependencies
                    documents += 1
                    handle.write(json.dumps({'id': row['id'], 'arms': arms, 'orders': layouts,
                                             'exact_score_gap': row_gap, 'strict_swaps': optimized.swaps,
                                             'accessibility': {name: str(value) for name, value in values.items()}},
                                            sort_keys=True, separators=(',', ':')) + '\n')
        finally:
            _, peak_memory = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        if not documents:
            raise ValueError('held-out corpus cannot be empty')
        scores = {name: value / documents for name, value in scores.items()}
        direction = _direction(scores['tree'] - scores['level'], Fraction(config.abstention))
        summaries[corpus_id] = {'documents': documents, 'empty_dependency_graphs': zero_graphs,
                                'mean_scores': {name: str(value) for name, value in scores.items()},
                                'prediction': 'abstain' if direction == 'tie' else direction,
                                'exact_checked_documents': exact_documents,
                                'mean_exact_gap': str(exact_gap / exact_documents) if exact_documents else None,
                                'organizer_elapsed_seconds': time.perf_counter() - started,
                                'organizer_peak_python_traced_bytes': peak_memory,
                                'selected_records_sha256': corpus['records_sha256'],
                                'serialized_sha256': file_hash(destination), 'families': corpus['configuration_families'],
                                'source_groups': corpus['source_groups']}
        if 'tokenizer_sha256' in corpus:
            summaries[corpus_id]['tokenizer_sha256'] = corpus['tokenizer_sha256']
        if 'suffix_probe_sha256' in corpus:
            summaries[corpus_id]['suffix_probe'] = _register_suffix_probe(
                config, corpus, root / corpus['suffix_probe_file'], output / f'{corpus_id}-suffix-probe.jsonl')
    report = {'schema_version': 1, 'registered_at_utc': datetime.now(timezone.utc).isoformat(),
              'configuration': asdict(config), 'bundle_sha256': digest(bundle), 'corpora': summaries,
              'predictions': [{**target, 'winner': summaries[target['corpus_id']]['prediction']}
                              for target in targets]}
    if 'run_protocol' in bundle:
        report['run_protocol'] = bundle['run_protocol']
    report['registration_sha256'] = digest(report)
    write_json(output / 'registration.json', report)
    return report


def paired_interval(values: list[float], coverage: float) -> tuple[float, float] | None:
    if len(values) < 2:
        return None
    from scipy.stats import t
    mean = statistics.mean(values)
    radius = t.ppf((1 + coverage) / 2, len(values) - 1) * statistics.stdev(values) / len(values) ** 0.5
    return mean - radius, mean + radius


def score(registration: dict, observed: dict) -> dict:
    expected_hash = digest({name: value for name, value in registration.items() if name != 'registration_sha256'})
    if expected_hash != registration['registration_sha256'] or observed['registration_sha256'] != expected_hash:
        raise ValueError('observation plan is unpaired or registration hash changed')
    config = ChallengeConfig(**registration['configuration'])
    prediction = {target['target_id']: target for target in registration['predictions']}
    if len(observed['results']) != len(prediction) or set(prediction) != {row['target_id'] for row in observed['results']}:
        raise ValueError('all registered targets must have a report')
    analyses = []
    for report in observed['results']:
        target = prediction[report['target_id']]
        required = registration['corpora'][target['corpus_id']]['mean_scores'].keys()
        blocks = report['paired_blocks']
        if len(blocks) < 2 or len({block['block_id'] for block in blocks}) != len(blocks):
            raise ValueError('challenge needs at least two uniquely named paired blocks per target')
        for block in blocks:
            if set(block['accuracy']) != required or any(not 0 <= value <= 1 for value in block['accuracy'].values()):
                raise ValueError('challenge must report every preregistered layout and valid accuracies')
            if (block['serialized_sha256'] != registration['corpora'][target['corpus_id']]['serialized_sha256']
                    or datetime.fromisoformat(block['training_started_at_utc']) <= datetime.fromisoformat(registration['registered_at_utc'])):
                raise ValueError('model training must use the registered corpus and follow the prediction timestamp')
        differences = [block['accuracy']['tree'] - block['accuracy']['level'] for block in blocks]
        gap = statistics.mean(differences)
        confidence_interval = paired_interval(differences, config.confidence)
        empirical_sign = _direction(gap, config.practical_tie)
        lower, higher = confidence_interval
        if lower > config.practical_tie:
            conclusion = 'tree'
        elif higher < -config.practical_tie:
            conclusion = 'level'
        elif lower >= -config.practical_tie and higher <= config.practical_tie:
            conclusion = 'tie'
        else:
            conclusion = 'inconclusive'
        mean_accuracy = {arm: statistics.mean(block['accuracy'][arm] for block in blocks) for arm in required}
        best = max(mean_accuracy.values())
        name = target['winner']
        suffix_nll = None
        if all(block.get('suffix_nll') for block in blocks):
            gaps = [block['suffix_nll']['level'] - block['suffix_nll']['tree'] for block in blocks]
            suffix_nll = {'paired_level_minus_tree': statistics.mean(gaps),
                          'paired_interval': paired_interval(gaps, config.confidence),
                          'point_winner': _direction(statistics.mean(gaps), 0)}
        label_target = None
        if all(block.get('label_target') for block in blocks):
            label_target = {arm: {key: statistics.mean(block['label_target'][arm][key] for block in blocks)
                                  for key in ('mean_capped_labels', 'fraction_attained')} for arm in required}
        analyses.append({'target_id': target['target_id'], 'corpus_id': target['corpus_id'], 'prediction': name,
                         'continuous_paired_gap': gap, 'paired_interval': confidence_interval, 'point_winner': empirical_sign,
                         'interval_conclusion': conclusion, 'mean_accuracy': mean_accuracy,
                         'predicted_layout_regret': best - mean_accuracy[name] if name != 'abstain' else None,
                         'optimized_layout_regret': best - mean_accuracy['optimized'],
                         'suffix_probe': suffix_nll, 'label_target': label_target})
    categories = Counter()
    for row in analyses:
        predicted, actual = row['prediction'], row['point_winner']
        label = 'abstained' if predicted == 'abstain' else 'tie' if actual == 'tie' else 'correct' if predicted == actual else 'wrong'
        row['classification'] = label
        categories[label] += 1
    n = len(analyses)
    coverage = n - categories['abstained']
    family_sets = {row['corpus_id']: set(registration['corpora'][row['corpus_id']]['families']) for row in analyses}
    source_sets = {name: set(registration['corpora'][name].get('source_groups', [])) for name in family_sets}
    independent = (all(source_sets.values()) and
                   not any(left & right for groups in (family_sets, source_sets)
                           for left, right in combinations(groups.values(), 2)))
    resolved = Counter()
    for row in analyses:
        predicted, conclusion = row['prediction'], row['interval_conclusion']
        label = ('inconclusive' if conclusion == 'inconclusive' else 'tie' if conclusion == 'tie'
                 else 'abstained' if predicted == 'abstain' else 'correct' if predicted == conclusion else 'wrong')
        row['interval_classification'] = label
        resolved[label] += 1
    by_corpus = defaultdict(list)
    for row in analyses:
        by_corpus[row['corpus_id']].append(float(row['classification'] == 'correct'))
    families = [statistics.mean(values) for values in by_corpus.values()]
    interval = None
    if independent and len(families) >= 2:
        rng = Random(config.bootstrap_seed)
        samples = sorted(statistics.mean(rng.choices(families, k=len(families))) for _ in range(config.bootstrap_draws))
        alpha = (1 - config.confidence) / 2
        interval = [samples[int(alpha * len(samples))], samples[min(len(samples) - 1, int((1 - alpha) * len(samples)))]]
    return {'targets': analyses, 'classification_fraction': {name: categories[name] / n
                                                             for name in ('correct', 'wrong', 'tie', 'abstained')},
            'interval_classification_fraction': {key: resolved[key] / n
                                                 for key in ('correct', 'wrong', 'tie', 'abstained', 'inconclusive')},
            'coverage': coverage / n, 'conditional_accuracy': categories['correct'] / coverage if coverage else None,
            'family_bootstrap_correct_fraction_interval': interval,
            'inconclusive_targets': sum(row['interval_conclusion'] == 'inconclusive' for row in analyses)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_subparsers(dest='command', required=True)
    pre = cli.add_parser('register')
    pre.add_argument('--config', type=Path, required=True)
    pre.add_argument('--bundle', type=Path, required=True)
    pre.add_argument('--output', type=Path, required=True)
    post = cli.add_parser('score')
    post.add_argument('--registration', type=Path, required=True)
    post.add_argument('--observed', type=Path, required=True)
    post.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    if args.command == 'register':
        config = ChallengeConfig(**json.loads(args.config.read_text()))
        report = register(config, json.loads(args.bundle.read_text()), args.bundle.parent, args.output)
        print(report['registration_sha256'])
    else:
        report = score(json.loads(args.registration.read_text()), json.loads(args.observed.read_text()))
        write_json(args.output, report)
        print(json.dumps({name: value for name, value in report.items() if name != 'targets'}, indent=2))


if __name__ == '__main__':
    main()
