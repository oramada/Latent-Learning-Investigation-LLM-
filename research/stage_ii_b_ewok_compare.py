"""Verify and pair two sets of official fast EWoK predictions."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .stage_ii_b_bank import digest


def predictions(path: Path) -> dict:
    reports = json.loads(path.read_text())
    result = {}
    for domain, report in reports.items():
        items = report['predictions']
        result[domain] = {item['id']: item['pred'] for item in items}
        if len(result[domain]) != len(items):
            raise ValueError(f'duplicate item in {domain}: {path}')
    return result


def compare(gold: Path, left: Path, right: Path, official_reports: tuple[Path, Path]) -> dict:
    models = (predictions(left), predictions(right))
    files = sorted(gold.glob('*.jsonl'))
    domains = {path.stem for path in files}
    if not domains or any(domains != model.keys() for model in models):
        raise ValueError('EWoK prediction domains do not match the supplied files')
    outcomes = {(True, True): 'both_correct', (True, False): 'left_only_correct',
                (False, True): 'right_only_correct', (False, False): 'both_wrong'}
    by_domain = {}
    totals = Counter()
    for dataset in files:
        domain = dataset.stem
        choices = [model[domain] for model in models]
        counts = Counter(dict.fromkeys(outcomes.values(), 0))
        identifiers = set()
        with dataset.open() as file:
            for index, line in enumerate(file):
                item = json.loads(line)
                identity = f'{domain}_{index}'
                identifiers.add(identity)
                if item['Domain'] != domain or any(identity not in table for table in choices):
                    raise ValueError(f'incomplete or mismatched EWoK item: {identity}')
                # The pinned evaluator pairs the first target with both context alternatives.
                options = [item[context] + ' ' + item['Target1'] for context in ('Context1', 'Context2')]
                answers = tuple(table[identity] for table in choices)
                if any(answer not in options for answer in answers) or options[0] == options[1]:
                    raise ValueError(f'invalid or ambiguous EWoK alternatives: {identity}')
                counts[outcomes[tuple(answer == options[0] for answer in answers)]] += 1
        if not identifiers or any(identifiers != table.keys() for table in choices):
            raise ValueError(f'incomplete or mismatched EWoK predictions for {domain}')
        by_domain[domain] = dict(counts)
        totals.update(counts)

    n = sum(totals.values())
    correct = [totals['both_correct'] + totals[f'{side}_only_correct'] for side in ('left', 'right')]
    accuracy = [100 * count / n for count in correct]
    for path, expected in zip(official_reports, accuracy, strict=True):
        _, separator, tail = path.read_text().partition('### AVERAGE ACCURACY\n')
        if not separator or abs(float(tail.strip()) - expected) > .005000001:
            raise ValueError(f'official EWoK aggregate does not match the raw predictions: {path}')
    return {'scope': 'Paired public development predictions from the pinned fast EWoK decoder.',
            'items': n, 'domains': len(domains), 'totals': dict(totals),
            'correct': dict(zip(('left', 'right'), correct, strict=True)),
            'accuracy_percent': dict(zip(('left', 'right'), accuracy, strict=True)), 'by_domain': by_domain,
            'gold_sha256': {path.name: digest(path) for path in files},
            'predictions_sha256': {'left': digest(left), 'right': digest(right)},
            'official_reports_sha256': dict(zip(('left', 'right'), map(digest, official_reports), strict=True))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('gold', 'left', 'right', 'left_report', 'right_report', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = compare(args.gold, args.left, args.right, (args.left_report, args.right_report))
    with args.output.open('x') as output:
        json.dump(report, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
