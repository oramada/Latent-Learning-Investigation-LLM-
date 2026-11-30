"""Reconcile the local and published BabyLM reference predictions item by item."""

import argparse
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

from .stage_ii_b_bank import digest


def compare(gold: Path, local: Path, published: Path, checkpoints: str = 'nominal 2M words') -> dict:
    paired = (json.loads(local.read_text()), json.loads(published.read_text()))
    groups = {}
    item_count = 0
    ambiguous = 0
    for dataset in sorted(gold.glob('*.jsonl')):
        uid = dataset.stem
        choices = [{row['id']: row['pred'] for row in model[uid]['predictions']} for model in paired]
        gold_items = {}
        with dataset.open() as file:
            for index, line in enumerate(file):
                item = json.loads(line)
                if item['UID'] != uid:
                    raise ValueError(f'BLiMP category does not match its source file {dataset}')
                # The evaluator numbers the fast subset in file order.
                identity = f'{uid}_{index}'
                gold_items[identity] = item['sentence_good'], item['sentence_bad']
        if any(set(predictions) != set(gold_items) for predictions in choices):
            raise ValueError(f'incomplete or mismatched BLiMP item IDs in {uid}')
        counts = Counter()
        for identity, options in gold_items.items():
            a, b = (predictions[identity] for predictions in choices)
            if a not in options or b not in options:
                raise ValueError(f'prediction does not match sentence pair {identity}')
            if options[0] == options[1]:
                counts['identical_candidates'] += 1
                continue
            local_correct, published_correct = a == options[0], b == options[0]
            counts['both_correct'] += local_correct and published_correct
            counts['local_only'] += local_correct and not published_correct
            counts['published_only'] += published_correct and not local_correct
            counts['both_wrong'] += not local_correct and not published_correct
        n = len(gold_items)
        item_count += n
        ambiguous += counts['identical_candidates']
        scored = n - counts['identical_candidates']
        groups[uid] = {'items': n, 'gold_sha256': digest(dataset),
                       'local_accuracy': (counts['both_correct'] + counts['local_only']) / scored,
                       'published_accuracy': (counts['both_correct'] + counts['published_only']) / scored,
                       **counts}
    if set(groups) != set(paired[0]) or set(groups) != set(paired[1]):
        raise ValueError('BLiMP evaluation categories differ')
    local_macro = sum(group['local_accuracy'] for group in groups.values()) / len(groups)
    published_macro = sum(group['published_accuracy'] for group in groups.values()) / len(groups)
    return {'scope': 'paired BabyLM reference evaluation on a common official fast BLiMP bundle',
            'checkpoints': checkpoints, 'items': item_count, 'categories': len(groups),
            'excluded_identical_candidate_pairs': ambiguous,
            'prediction_hashes': {'local': digest(local), 'published': digest(published)},
            'local_macro': local_macro, 'published_macro': published_macro,
            'local_minus_published_percentage_points': (local_macro - published_macro) * 100,
            'by_category': groups}


def reported_accuracy(path: Path) -> Decimal:
    accuracy = re.findall(r'^### AVERAGE ACCURACY\r?\n([0-9]+(?:\.[0-9]+)?)\s*$', path.read_text(), re.MULTILINE)
    if len(accuracy) != 1 or not Decimal(0) <= Decimal(accuracy[0]) <= Decimal(100):
        raise ValueError(f'evaluator must report a single valid aggregate accuracy: {path}')
    return Decimal(accuracy[0])


def reproduction_audit(settings: dict, reports: list[Path], language: list[Path]) -> dict:
    local, published = (json.loads(path.read_text()) for path in language)
    pairing = ('dataset_sha256', 'model_config_sha256', 'source_tokens', 'max_per_source')
    if any(local[key] != published[key] for key in pairing) or local['source_tokens'] < 1:
        raise ValueError('local and published reference do not share the same NLL evaluation inputs')
    local_tokens = {name: (cell['tokens'], cell['examples']) for name, cell in local['by_source'].items()}
    published_tokens = {name: (cell['tokens'], cell['examples']) for name, cell in published['by_source'].items()}
    if local_tokens != published_tokens or len(local_tokens) != 6:
        raise ValueError('shared development source token counts differ')
    nll_values = [Decimal(str(cell['overall_nats_per_source_token'])) for cell in (local, published)]
    if any(not value.is_finite() or value < 0 for value in nll_values):
        raise ValueError('expected finite nonnegative source losses')
    blimp_values = [reported_accuracy(path) for path in reports]
    nll_gap = abs(nll_values[0] - nll_values[1])
    blimp_gap = abs(blimp_values[0] - blimp_values[1])
    nll_tolerance = Decimal(str(settings['shared_source_nll']['max_absolute_difference_nats_per_source_token']))
    blimp_tolerance = Decimal(str(settings['shared_fast_blimp']['max_absolute_reported_accuracy_difference_percentage_points']))
    return {
        'local_checkpoint_sha256': local['weights_sha256'],
        'published_checkpoint_sha256': published['weights_sha256'],
        'common_eval_input': {key: local[key] for key in pairing},
        'by_source_exposure': local_tokens,
        'source_nll': {'local': float(nll_values[0]), 'published': float(nll_values[1]),
                       'absolute_difference': float(nll_gap), 'threshold': float(nll_tolerance),
                       'within_tolerance': nll_gap <= nll_tolerance},
        'official_fast_blimp': {'local': float(blimp_values[0]), 'published': float(blimp_values[1]),
                                'absolute_difference_points': float(blimp_gap), 'threshold': float(blimp_tolerance),
                                'within_tolerance': blimp_gap <= blimp_tolerance},
        'both_within_tolerance': nll_gap <= nll_tolerance and blimp_gap <= blimp_tolerance,
        'language_metrics_sha256': [digest(path) for path in language],
        'official_reports_sha256': [digest(path) for path in reports],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gold', type=Path)
    parser.add_argument('local_predictions', type=Path)
    parser.add_argument('published_predictions', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--checkpoints', default='nominal 2M words')
    parser.add_argument('--gate-settings', type=Path)
    parser.add_argument('--official-reports', nargs=2, type=Path, metavar=('LOCAL', 'PUBLISHED'))
    parser.add_argument('--language-metrics', nargs=2, type=Path, metavar=('LOCAL', 'PUBLISHED'))
    args = parser.parse_args()
    optional = (args.gate_settings, args.official_reports, args.language_metrics)
    if any(optional) and not all(optional):
        parser.error('require the gate configuration, both raw official reports, and both NLL metrics')
    result = compare(args.gold, args.local_predictions, args.published_predictions, args.checkpoints)
    if args.gate_settings is not None:
        if result['categories'] != 67 or result['items'] != 13_400:
            raise ValueError('final checkpoint audit requires the full pinned official fast BLiMP subsets')
        settings = json.loads(args.gate_settings.read_text())['final_reference_reproduction']
        result['reproduction'] = reproduction_audit(settings, args.official_reports, args.language_metrics)
        result['reproduction']['settings_sha256'] = digest(args.gate_settings)
        result['reproduction']['final_gate_applicable'] = args.checkpoints == settings['checkpoint']
        result['reproduction']['final_gate_pass'] = (result['reproduction']['both_within_tolerance']
                                                     if result['reproduction']['final_gate_applicable'] else None)
    with args.output.open('x') as file:
        json.dump(result, file, indent=2)
        file.write('\n')
    print(json.dumps({key: result[key] for key in ('items', 'local_macro', 'published_macro',
                                                  'local_minus_published_percentage_points')}))


if __name__ == '__main__':
    main()
