"""Audit the Stage II-B development task gates with paired group resampling."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

from .stage_ii_b_bank import digest


VARIANTS = ('full', 'candidate-only', 'wiring-ablated')


def interval(samples: list[float], tail: float) -> list[float]:
    ordered = sorted(samples)
    last = len(ordered) - 1
    return [ordered[int(tail * last)], ordered[-1 - int(tail * last)]]


def credit(scores: list[float], correct: int) -> float:
    best = max(scores)
    return float(scores[correct] == best) / scores.count(best)


def metrics(families: dict[str, list[tuple[float, ...]]], rng: Random | None = None) -> tuple[float, ...]:
    contrasts = []
    for groups in families.values():
        sample = groups if rng is None else rng.choices(groups, k=len(groups))
        contrasts.append(tuple(mean(column) for column in zip(*sample, strict=True)))
    return tuple(mean(column) for column in zip(*contrasts, strict=True))


def audit(result: dict, oracle: dict, panel: list[dict], settings: dict, simple_control: dict | None = None) -> dict:
    if len({row['id'] for row in panel}) != len(panel):
        raise ValueError('duplicate development items')
    group_limit = result['groups_limit_per_family']
    selected = defaultdict(set)
    rows = {}
    for row in panel:
        groups_in_family = selected[row['family']]
        if group_limit is not None and len(groups_in_family) >= group_limit and row['group'] not in groups_in_family:
            continue
        groups_in_family.add(row['group'])
        rows[row['id']] = row
    outcomes = {kind: defaultdict(dict) for kind in ('primitive', 'composition')}
    seen = set()
    for record in result['predictions']:
        row = rows[record['id']]
        key = (record['id'], record['variant'])
        if key in seen or record['variant'] not in VARIANTS:
            raise ValueError('duplicate or unexpected prediction')
        seen.add(key)
        if record['expected'] != row['label']:
            raise ValueError('model evaluation and panel labels differ')
        if record['correct'] != (record['predicted'] == row['label']):
            raise ValueError('inconsistent correctness flag')
        if record['variant'] == 'full' and row['kind'] in outcomes:
            outcomes[row['kind']][row['family']].setdefault(row['group'], []).append(float(record['correct']))
    expected = {(item_id, variant) for item_id, row in rows.items() for variant in VARIANTS
                if row['kind'] != 'primitive' or variant != 'wiring-ablated'}
    if seen != expected:
        raise ValueError('development prediction panel is incomplete')
    groups = {
        kind: {family: [(mean(items),) for items in grouped.values()]
               for family, grouped in families.items()}
        for kind, families in outcomes.items()
    }
    readout = result['frozen_readout']
    if readout['labels_per_family'] != settings['fit_labels_per_family']:
        raise ValueError('development readout label count differs from the gate')
    oracle_readout = oracle.get('frozen_readout', oracle)
    if (oracle_readout['labels_per_family'] != readout['labels_per_family']
            or oracle_readout['split_seed'] != readout['split_seed']
            or oracle_readout['families'].keys() != readout['families'].keys()):
        raise ValueError('oracle and model readout settings differ')
    readout_variants = VARIANTS
    shortcut = None
    if simple_control is not None:
        shortcut = simple_control['frozen_readout']
        if (simple_control['groups_limit_per_family'] != group_limit
                or shortcut['labels_per_family'] != readout['labels_per_family']
                or shortcut['split_seed'] != readout['split_seed']
                or shortcut['families'].keys() != readout['families'].keys()):
            raise ValueError('lexical shortcut and model readout settings differ')
        readout_variants = (*VARIANTS, 'simple-input')
    groups['transfer'] = {}
    oracle_accuracy = {}
    for family, fold in readout['families'].items():
        oracle_fold = oracle_readout['families'][family]
        if any(fold[k] != oracle_fold[k] for k in ('fit_ids', 'validation_ids', 'audit_ids')):
            raise ValueError('oracle and model were evaluated on different readout splits')
        scores = [fold['variants'][variant]['scores'] for variant in VARIANTS]
        if shortcut is not None:
            control_fold = shortcut['families'][family]
            if any(fold[k] != control_fold[k] for k in ('fit_ids', 'validation_ids', 'audit_ids')):
                raise ValueError('lexical shortcut and model used different readout splits')
            scores.append(control_fold['variants']['simple-input']['scores'])
        per_group = defaultdict(list)
        for item_id, *values in zip(fold['audit_ids'], *scores, strict=True):
            item = rows[item_id]
            if item['kind'] != 'transfer' or item['family'] != family:
                raise ValueError('readout audit contains the wrong item kind or family')
            per_group[item['group']].append(tuple(credit(value, item['label']) for value in values))
        if any(len(items) != 3 for items in per_group.values()):
            raise ValueError('counterfactual triplet incomplete')
        groups['transfer'][family] = [tuple(mean(column) for column in zip(*items, strict=True))
                                      for items in per_group.values()]
        oracle_accuracy[family] = oracle_fold['variants']['full']['accuracy']
    if any(families.keys() != readout['families'].keys() or any(not cases for cases in families.values())
           for families in groups.values()):
        raise ValueError('all gate outcomes require every readout family')

    rng = Random(settings['bootstrap_seed'])
    tail = settings['familywise_alpha'] / 6
    report = {}
    for kind, families in groups.items():
        point = metrics(families)
        resampled = [metrics(families, rng) for _ in range(settings['bootstrap_draws'])]
        if kind == 'transfer':
            difference = point[0] - max(point[1:])
            bounds = interval([values[0] - max(values[1:]) for values in resampled], tail)
            passes = bounds[0] > 0 and difference >= settings['minimum_shortcut_advantage']
            report[kind] = {'accuracy': dict(zip(readout_variants, point, strict=True)), 'advantage': difference}
        else:
            bounds = interval([values[0] for values in resampled], tail)
            passes = bounds[0] > 1 / 3 and (kind == 'primitive' or point[0] >= settings['minimum_composition'])
            report[kind] = {'accuracy': point[0], 'chance': 1 / 3}
        report[kind].update({'interval': bounds, 'pass': passes,
                             'groups_per_family': {family: len(cases) for family, cases in families.items()}})
    oracle_pass = min(oracle_accuracy.values()) >= settings['minimum_oracle_accuracy']
    return {'checks': report, 'oracle_accuracy_by_family': oracle_accuracy, 'oracle_pass': oracle_pass,
            'model_task_gate_pass': oracle_pass and all(check['pass'] for check in report.values()),
            'interval_scope': 'Approximate paired group bootstrap within fixed development families and one trained checkpoint. This does not estimate across-training-seed uncertainty.'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('settings', type=Path)
    parser.add_argument('panel', type=Path)
    parser.add_argument('scores', type=Path)
    parser.add_argument('oracle', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--simple-control', type=Path, help='Include a matched text-only lexical shortcut')
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text())
    result = json.loads(args.scores.read_text())
    oracle = json.loads(args.oracle.read_text())
    panel_hash = digest(args.panel)
    if result['panel_sha256'] != panel_hash or oracle.get('panel_sha256', panel_hash) != panel_hash:
        raise ValueError('competence audit panel hash mismatch')
    panel = [json.loads(line) for line in args.panel.read_text().splitlines()]
    shortcut = None
    if args.simple_control is not None:
        shortcut = json.loads(args.simple_control.read_text())
        if shortcut['panel_sha256'] != panel_hash:
            raise ValueError('lexical shortcut used a different task panel')
    response = audit(result, oracle, panel, settings, shortcut)
    response.update({'scope': 'Stage II-B development task sensitivity; upstream reproduction is a separate gate',
                     'panel_sha256': panel_hash, 'scores_sha256': digest(args.scores),
                     'oracle_sha256': digest(args.oracle), 'settings_sha256': digest(args.settings),
                     'simple_control_sha256': digest(args.simple_control) if args.simple_control is not None else None,
                     'settings': settings})
    with args.output.open('x') as file:
        json.dump(response, file, indent=2)
        file.write('\n')


if __name__ == '__main__':
    main()
