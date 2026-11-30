"""Reconstruct official COMPS development accuracy from raw predictions."""

import argparse
import json
from pathlib import Path
from statistics import mean

from .stage_ii_b_bank import digest


SUBSETS = {'comps_base.jsonl': 'base', 'comps_wugs.jsonl': 'wugs',
           'comps_wugs_dist-before.jsonl': 'wugs_dist_before',
           'comps_wugs_dist-in-between.jsonl': 'wugs_dist_in_between'}


def verify(gold: Path, predictions: Path, report: Path) -> dict:
    raw = json.loads(predictions.read_text())
    if set(raw) != set(SUBSETS.values()):
        raise ValueError('prediction file does not cover the official COMPS subsets')
    by_subset, file_hashes = {}, {}
    for filename, subset in SUBSETS.items():
        source = gold / filename
        file_hashes[filename] = digest(source)
        entries = raw[subset]['predictions']
        choices = {item['id']: item['pred'] for item in entries}
        if len(choices) != len(entries):
            raise ValueError(f'duplicate predictions in {subset}')
        correct = 0
        rows = 0
        with source.open() as opening:
            for index, line in enumerate(opening):
                item = json.loads(line)
                identity = f'{subset}_{index}'
                alternatives = [item[key] + ' ' + item['property_phrase']
                                for key in ('prefix_acceptable', 'prefix_unacceptable')]
                choice = choices.get(identity)
                if choice not in alternatives or alternatives[0] == alternatives[1]:
                    raise ValueError(f'missing, incompatible, or ambiguous COMPS prediction {identity}')
                rows += 1
                correct += choice == alternatives[0]
        if not rows or rows != len(choices):
            raise ValueError(f'prediction count disagrees with the source for {subset}')
        by_subset[subset] = {'items': rows, 'correct': correct, 'accuracy_percent': 100 * correct / rows}

    body = report.read_text()
    detail, heading, average = body.partition('### AVERAGE ACCURACY\n')
    _, uid_heading, subset_text = detail.partition('### UID ACCURACY\n')
    if not heading or not uid_heading:
        raise ValueError('official report is missing the COMPS accuracy breakdown')
    official_subsets = {key: float(value) for key, value in
                        (line.split(': ', 1) for line in subset_text.splitlines() if line.strip())}
    if official_subsets != {name: round(result['accuracy_percent'], 2) for name, result in by_subset.items()}:
        raise ValueError('official COMPS subset scores disagree with the raw predictions')

    macro = mean(row['accuracy_percent'] for row in by_subset.values())
    if float(average.strip()) != round(macro, 2):
        raise ValueError('official COMPS macro accuracy disagrees with the raw predictions')
    items = sum(row['items'] for row in by_subset.values())
    correct = sum(row['correct'] for row in by_subset.values())
    return {'scope': 'Independent replay of the pinned official full COMPS development scores.',
            'items': items, 'correct': correct, 'macro_accuracy_percent': macro,
            'micro_accuracy_percent': 100 * correct / items, 'by_subset': by_subset,
            'gold_sha256': file_hashes, 'predictions_sha256': digest(predictions),
            'official_report_sha256': digest(report)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('gold', 'predictions', 'report', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    verification = verify(args.gold, args.predictions, args.report)
    with args.output.open('x') as output:
        json.dump(verification, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
