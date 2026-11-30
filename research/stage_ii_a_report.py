"""Verify and summarize a complete Stage II-A run and replay its saved decisions."""

import argparse
import gzip
import hashlib
import json
from fractions import Fraction
from itertools import accumulate
from math import isclose, isfinite, lcm, log, sqrt
from pathlib import Path

from .masked_exposure import Layout, Scores, Summary, Transcript
from .stage_ii_a_data import Target, read_panel, rng_for, worlds


def digest(path: Path) -> str:
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def reference_summary(layout: Layout, transcript: Transcript, q: int) -> Summary:
    recovered: list[set[int]] = [set() for _ in layout.share_counts]
    for observation in transcript:
        tagged = dict(zip(layout.positions[observation.start:observation.start + layout.window],
                          observation.values, strict=True))
        for i, count in enumerate(layout.share_counts):
            if all((i, j) in tagged for j in range(count)):
                recovered[i].add(sum(tagged[i, j] for j in range(count)) % q)
    if any(len(values) > 1 for values in recovered):
        raise ValueError('inconsistent complete exposures in trace')
    return tuple(next(iter(values), None) for values in recovered)


def verify_ideal(target: Target, registered: dict) -> None:
    """Verify the registered curves via subset inversion instead of union recursion."""
    bits = 1 << len(target.weights)
    weight_total = lcm(*(w.denominator for w in target.weights))
    weights = tuple(int(w * weight_total) for w in target.weights)
    for name, layout in zip(('first', 'second'), target.layouts, strict=True):
        positions = [[p for p, tag in enumerate(layout.positions) if tag is not None and tag[0] == i]
                     for i in range(len(weights))]
        bounds = [(min(indices), max(indices)) for indices in positions]
        counts = [0] * bits
        for start in range(layout.start_count):
            mask = sum(1 << i for i, (lo, hi) in enumerate(bounds)
                       if start <= lo and hi < start + layout.window)
            counts[mask] += 1
        # Probability that the union is contained in a set is the product of
        # the probabilities that each independent window stays in that set.
        for i in range(len(weights)):
            bit = 1 << i
            for mask in range(bits):
                if mask & bit:
                    counts[mask] += counts[mask ^ bit]
        counts = [x**target.n for x in counts]
        for i in range(len(weights)):
            bit = 1 << i
            for mask in range(bits):
                if mask & bit:
                    counts[mask] -= counts[mask ^ bit]
        totals = dict.fromkeys(target.budgets, 0)
        for mask, mass in enumerate(counts):
            if not mass:
                continue
            known = sum(w for i, w in enumerate(weights) if mask & (1 << i))
            remaining = sorted((w for i, w in enumerate(weights) if not mask & (1 << i)), reverse=True)
            for k in totals:
                totals[k] += mass * (known + sum(remaining[:k]))
        denom = layout.start_count**target.n * weight_total * target.q
        observed = {str(k): str(Fraction(1, target.q) + Fraction((target.q - 1) * total, denom))
                    for k, total in totals.items()}
        if observed != registered[name]:
            raise ValueError(f'ideal curve does not match independent enumeration for {target.name}/{name}')
    for budget, gap in registered['gap'].items():
        exact = Fraction(registered['first'][budget]) - Fraction(registered['second'][budget])
        if exact != Fraction(gap):
            raise ValueError(f'ideal gap does not match the layout curves for {target.name}')


def replay_decoding(summary: Summary, scores: Scores, decoded: Summary, q: int) -> None:
    for _, row, guess in zip(summary, scores, decoded, strict=True):
        if (len(row) != q or any(not isfinite(p) or not 0 <= p <= 1 for p in row)
                or not isclose(sum(row), 1, rel_tol=1e-6, abs_tol=1e-6)):
            raise ValueError('invalid simplex row in saved scores')
        if guess is not None and (not isinstance(guess, int) or not 0 <= guess < q):
            raise ValueError('invalid decoded alphabet value')
        nearest_uniform = sum((p - 1 / q)**2 for p in row)
        distances = [sum((p - (a == y))**2 for a, p in enumerate(row)) for y in range(q)]
        actual_distance = nearest_uniform if guess is None else distances[guess]
        rounding_tolerance = 2 * abs(sum(row) - 1) / q + 1e-12
        if actual_distance > min(nearest_uniform, *distances) + rounding_tolerance:
            raise ValueError('saved decoder did not choose a nearest code')
        largest = max(row)
        expected = row.index(largest) if 2 * largest > 1 + 1 / q else None
        if guess != expected:
            raise ValueError('decoder did not use the registered tie rule')


def replay_policy(summary: Summary, library: tuple[int, ...], order: list[int], budget: int,
                  query: int, saved_history: list) -> int:
    queried = [i for i in order if summary[i] is None][:budget]
    queried += [0] * (budget - len(queried))
    if saved_history != [[i, library[i]] for i in queried]:
        raise ValueError('saved query history does not follow the registered policy')
    if summary[query] is not None:
        return summary[query]
    return library[query] if query in queried else 0


def replay_trace(path: Path, target: Target, root: int, block: int, count: int,
                 claims: int, alpha: float, test: dict) -> None:
    d = len(target.weights)
    order = sorted(range(d), key=lambda i: (-target.weights[i], i))
    denominator = lcm(*(w.denominator for w in target.weights))
    thresholds = tuple(accumulate(w * denominator for w in target.weights))
    queries = rng_for(root, target.name, 'test', str(block), 'query')
    random = rng_for(root, target.name, 'test', str(block), 'policy-control')
    budgets = tuple(map(str, target.budgets))
    counts = dict.fromkeys(budgets, 0)
    hits = [counts.copy(), counts.copy()]
    reference = [counts.copy(), counts.copy()]
    controls = {name: counts.copy() for name in ('constant', 'no-transcript-topk', 'uniform-random')}
    stream = worlds(target, root, 'test', count, block=block)
    with gzip.open(path, 'rt') as records:
        for unit, (world, line) in enumerate(zip(stream, records, strict=True)):
            row = json.loads(line)
            ticket = queries.randrange(denominator)
            query = sum(ticket >= upper for upper in thresholds)
            truth = world.library[query]
            if (row['unit'], row['query'], row['answer']) != (unit, query, truth):
                raise ValueError(f'{path} unit {unit} does not match the registered query law')
            random_values = tuple(random.randrange(target.q) for _ in range(d))
            random_order = random.sample(range(d), d)
            for k, key in zip(target.budgets, budgets, strict=True):
                controls['constant'][key] += truth == 0
                controls['no-transcript-topk'][key] += query in order[:k] or truth == 0
                controls['uniform-random'][key] += query in random_order[:k] or random_values[query] == truth
            arms = zip(target.layouts, world.transcripts, row['transcripts'], row['arms'], strict=True)
            for i, (layout, transcript, saved_obs, arm) in enumerate(arms):
                if saved_obs != [{'start': item.start, 'values': list(item.values)} for item in transcript]:
                    raise ValueError(f'{path} unit {unit} differs from its seeded public exposure')
                summary = reference_summary(layout, transcript, target.q)
                exact = [[1 / target.q if y is None else float(y == a) for a in range(target.q)]
                         for y in summary]
                if arm['codes'] != exact:
                    raise ValueError(f'{path} unit {unit} has an incorrect exact posterior')
                decoded = tuple(arm['decoded'])
                replay_decoding(summary, arm['scores'], decoded, target.q)
                for k, key in zip(target.budgets, budgets, strict=True):
                    if k == 0:
                        score = arm['scores'][query]
                        y = score.index(max(score))
                    else:
                        y = replay_policy(decoded, world.library, order, k, query, arm['histories'][key])
                    ref = replay_policy(summary, world.library, order, k, query, arm['reference_histories'][key])
                    correct, ref_correct = y == truth, ref == truth
                    if (arm['correct'][key], arm['reference_correct'][key]) != (correct, ref_correct):
                        raise ValueError(f'{path} unit {unit} has an incorrect policy result')
                    hits[i][key] += correct
                    reference[i][key] += ref_correct
    radius = 2 * sqrt(log(2 * claims / alpha) / (2 * count))
    for key in budgets:
        gap = (hits[0][key] - hits[1][key]) / count
        expected = {'first': hits[0][key] / count, 'second': hits[1][key] / count,
                    'reference': [arm[key] / count for arm in reference],
                    'controls': {name: rows[key] / count for name, rows in controls.items()},
                    'gap': gap, 'interval': [max(-1, gap - radius), min(1, gap + radius)]}
        if test[key] != expected:
            raise ValueError(f'{path} aggregates differ from its individual decisions at budget {key}')


def check_audit(target: Target, registered: dict, audit: dict, count: int,
                claims: int, alpha: float, margin: float) -> None:
    """Recompute the registered confidence bounds from the saved diagnostics."""
    delta = sqrt(log(claims / alpha) / (2 * count))
    deficits = []
    for arm in audit['audit']:
        errors = arm['coordinate_excess']
        weighted = sum(float(w) * e for w, e in zip(target.weights, errors, strict=True))
        unweighted = sum(errors)
        mismatch = arm['whole_summary_error']
        event_count = mismatch * count
        if (any(not isfinite(e) or not 0 <= e <= 2 for e in errors)
                or not 0 <= mismatch <= 1 or not isclose(event_count, round(event_count))):
            raise ValueError('saved error diagnostics are outside the registered range')
        weighted_upper = min(2, weighted + 2 * delta)
        total_range = 2 * len(errors)
        unweighted_upper = min(total_range, unweighted + total_range * delta)
        mismatch_upper = min(1, mismatch + delta)
        zero = min(1, 2 * weighted_upper)
        positive = min(mismatch_upper, 4 * target.q / (target.q - 1) * unweighted_upper)
        expected = {
            'weighted_excess': weighted, 'unweighted_excess': unweighted,
            'weighted_upper': weighted_upper, 'unweighted_upper': unweighted_upper,
            'whole_summary_upper': mismatch_upper,
            'zero_label_deficit_upper': zero, 'positive_label_deficit_upper': positive,
        }
        if any(not isclose(value, arm[key], rel_tol=1e-12, abs_tol=1e-12)
               for key, value in expected.items()):
            raise ValueError('saved confidence bounds differ from the registered procedure')
        deficits.append((zero, positive))
    first, second = deficits
    if set(audit['certificate']) != set(registered['gap']):
        raise ValueError('audit label budgets differ from the registered law')
    for key, gap_text in registered['gap'].items():
        gap = float(Fraction(gap_text))
        positive_budget = key != '0'
        low, high = max(-1, gap - first[positive_budget]), min(1, gap + second[positive_budget])
        direction = 'first' if low > 0 else 'second' if high < 0 else None
        equivalent = low >= -margin and high <= margin
        cert = audit['certificate'][key]
        if (cert['exact_ideal_gap'] != gap_text or cert['direction'] != direction
                or cert['equivalent'] != equivalent
                or cert['abstains'] != (direction is None and not equivalent)
                or cert['pretraining_free_ideal_choice'] != int(gap < 0)
                or any(not isclose(value, endpoint, rel_tol=1e-12, abs_tol=1e-12)
                       for value, endpoint in zip((low, high), cert['interval'], strict=True))):
            raise ValueError('saved certificate differs from the registered decision rule')


def verified_run(directory: Path, design: Path | None = None) -> dict:
    registration = json.loads((directory / 'registration.json').read_text())
    audits = json.loads((directory / 'pretest-audit-sha256.json').read_text())
    verified_trials = 0
    if design is not None:
        if registration['design_sha256'] != digest(design):
            raise ValueError('trace replay requires the exact registered design')
        root, panel = read_panel(design)
        targets = {t.name: t for t in panel}
        settings = registration['settings']
        for target in panel:
            verify_ideal(target, registration['ideal'][target.name])
    expected = {f'{target}/block-{block}/{family}'
                for target in registration['ideal']
                for block in registration['settings']['blocks']
                for family in registration['families']}
    if set(audits) != expected:
        raise ValueError('pretest manifest differs from the registered family')
    comparisons = {}
    for key in sorted(expected):
        folder = directory / key
        audit_path = folder / 'audit.json'
        if digest(audit_path) != audits[key]:
            raise ValueError(f'audit hash mismatch for {key}')
        audit = json.loads(audit_path.read_text())
        test = json.loads((folder / 'test.json').read_text())
        trace = folder / 'test-traces.jsonl.gz'
        if digest(trace) != test['traces_sha256']:
            raise ValueError(f'test trace hash mismatch for {key}')
        name, block, family = key.split('/')
        if family == 'reference':
            provenance = {}
        elif family == 'finite':
            fit_file = folder / 'fit.json'
            if digest(fit_file) != audit['predictor']['fit_sha256']:
                raise ValueError(f'finite fit hash mismatch for {key}')
            provenance = {'finite_fit': json.loads(fit_file.read_text())}
        else:
            training = folder / 'training.json'
            if digest(training) != audit['predictor']['training_record_sha256']:
                raise ValueError(f'training record hash mismatch for {key}')
            provenance = json.loads(training.read_text())
            checkpoints = [digest(folder / f'arm-{i}.pt') for i in range(2)]
            if checkpoints != provenance['checkpoint_sha256'] or checkpoints != audit['predictor']['checkpoint_sha256']:
                raise ValueError(f'checkpoint mismatch for {key}')
        target = registration['ideal'][name]
        if audit['ideal'] != [target['first'], target['second']] or set(test['test']) != set(target['gap']):
            raise ValueError(f'exact law or test budgets differ from registration for {key}')
        if design is not None:
            check_audit(targets[name], target, audit, settings['audit_n'],
                        registration['claims'], settings['alpha'], settings['equivalence_margin'])
            replay_trace(trace, targets[name], root, int(block.removeprefix('block-')),
                         settings['test_n'], registration['claims'], settings['alpha'], test['test'])
            verified_trials += settings['test_n']
        comparisons[key] = {**audit, **test, **provenance}
    return {'registration': registration, 'pretest_audit_sha256': audits,
            'replayed_test_pairs': verified_trials, 'comparisons': comparisons}


def summarize(run: dict) -> dict:
    settings = run['registration']['settings']
    targets = run['registration']['ideal']
    groups = {}
    for key, row in run['comparisons'].items():
        target, _, family = key.split('/')
        for budget, cert in row['certificate'].items():
            group_key = (targets[target]['panel'], family, 'zero' if budget == '0' else 'positive')
            out = groups.setdefault(group_key, {
                'comparisons': 0, 'direction': 0, 'equivalent': 0, 'abstained': 0,
                'direction_confirmed': 0, 'direction_opposite': 0,
                'independent_interval_disjoint': 0, 'actual_regret_sum': 0.0,
                'pretraining_choice_observed_win': 0, 'pretraining_choice_observed_loss': 0,
                'pretraining_choice_observed_tie': 0,
            })
            out['comparisons'] += 1
            out['direction'] += cert['direction'] is not None
            out['equivalent'] += cert['equivalent']
            out['abstained'] += cert['abstains']
            actual = row['test'][budget]
            low, high = actual['interval']
            a, b = cert['interval']
            out['independent_interval_disjoint'] += high < a or low > b
            actual_direction = 'first' if low > 0 else 'second' if high < 0 else None
            if cert['direction'] is not None and actual_direction is not None:
                out['direction_confirmed'] += cert['direction'] == actual_direction
                out['direction_opposite'] += cert['direction'] != actual_direction
            oriented = (1 if cert['pretraining_free_ideal_choice'] == 0 else -1) * actual['gap']
            outcome = 'win' if oriented > 0 else 'loss' if oriented < 0 else 'tie'
            out[f'pretraining_choice_observed_{outcome}'] += 1
            out['actual_regret_sum'] += max(0, -oriented)
    resource = {}
    for row in run['comparisons'].values():
        for train in row.get('training', []):
            total = resource.setdefault(train['objective'], dict.fromkeys(
                ('runs', 'seconds', 'transcript_tokens', 'ema_forward_tokens',
                 'supervised_coordinate_codes', 'next_token_targets'), 0))
            total['runs'] += 1
            total['seconds'] += train['train_seconds']
            for key in ('transcript_tokens', 'ema_forward_tokens',
                        'supervised_coordinate_codes', 'next_token_targets'):
                total[key] += train[key]
    summary = []
    for (panel, family, budget), metrics in sorted(groups.items()):
        summary.append({'panel': panel, 'family': family, 'budget': budget,
                        'descriptive_mean_regret': metrics['actual_regret_sum'] / metrics['comparisons'],
                        **{k: v for k, v in metrics.items() if k != 'actual_regret_sum'}})
    return {'blocks': settings['blocks'], 'audit_libraries_per_block': settings['audit_n'],
            'replayed_test_pairs': run['replayed_test_pairs'],
            'test_libraries_per_block': settings['test_n'], 'training_resources': resource,
            'independent_check_seconds': {
                'audit': sum(row['audit_seconds'] for row in run['comparisons'].values()),
                'test_and_trace': sum(row['test_seconds'] for row in run['comparisons'].values()),
            },
            'zero_label_ideal_gaps': {name: float(Fraction(row['gap']['0']))
                                      for name, row in targets.items()},
            'panel_results': summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--design', type=Path, help='Replay test traces using the registered design')
    args = parser.parse_args()
    archive = verified_run(args.run, args.design)
    summary = summarize(archive)
    args.archive.mkdir(parents=True, exist_ok=False)
    for name, data in (('run-ledger.json', archive), ('summary.json', summary)):
        (args.archive / name).write_text(json.dumps(data, indent=2) + '\n')


if __name__ == '__main__':
    main()
