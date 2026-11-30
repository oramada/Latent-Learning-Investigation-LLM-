"""Audit fixed Stage II-A predictors and execute their independent test policies."""

import argparse
import gzip
import json
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from itertools import islice
from math import lcm, log, sqrt
from pathlib import Path

from .masked_exposure import (
    Layout, Scores, Transcript, argmax, decode, posterior, recover, recovered_counts, topk_run,
)
from .stage_ii_a_data import Target, WorldPair, read_panel, rng_for, worlds

Predictor = Callable[[Layout, Transcript], Scores]


def scored_pairs(target: Target, predictors: Sequence[Predictor], stream: Iterator[WorldPair]
                 ) -> Iterator[tuple[WorldPair, tuple[Scores, Scores]]]:
    while batch := tuple(islice(stream, 256)):
        arms = []
        for arm, (layout, predictor) in enumerate(zip(target.layouts, predictors, strict=True)):
            transcripts = tuple(row.transcripts[arm] for row in batch)
            score_many = getattr(predictor, 'score_many', None)
            if score_many is None:
                arms.append(tuple(predictor(layout, t) for t in transcripts))
            else:
                arms.append(tuple(score_many(layout, transcripts)))
        for world, first, second in zip(batch, *arms, strict=True):
            yield world, (first, second)


@dataclass(frozen=True, slots=True)
class FinitePredictor:
    observations: int | None
    confidence: Fraction

    def __call__(self, layout: Layout, transcript: Transcript, q: int) -> Scores:
        exact = posterior(recover(layout, q, transcript[:self.observations]), q)
        c = float(self.confidence)
        return tuple(tuple((1 - c) / q + c * value for value in row) for row in exact)

    def population_excess(self, target: Target, layout: Layout) -> Fraction:
        """Separate missed full exposures from softened scores on retained exposures."""
        n = target.n if self.observations is None else min(target.n, self.observations)
        gain = Fraction(target.q - 1, target.q)
        masks = layout.recovered_masks()
        total = Fraction()
        for i, weight in enumerate(target.weights):
            miss = Fraction(sum(not bool(mask & (1 << i)) for mask in masks), len(masks))
            retained = 1 - miss**n
            total += weight * (miss**n - miss**target.n + retained * (1 - self.confidence)**2)
        return gain * total

    def population_mismatch(self, target: Target, layout: Layout) -> Fraction:
        n = target.n if self.observations is None else min(target.n, self.observations)
        # With confidence at most 1/2 every coordinate decodes to uniform.
        keep = n if self.confidence > Fraction(1, 2) else 0
        masks = recovered_counts(layout, keep)
        tail = recovered_counts(layout, target.n - keep)
        failures = sum(a * b for before, a in masks.items() for after, b in tail.items()
                       if after & ~before)
        return Fraction(failures, layout.start_count**target.n)


FINITE_CLASS = (FinitePredictor(0, Fraction(0)), FinitePredictor(1, Fraction(19, 20)),
                FinitePredictor(2, Fraction(17, 20)), FinitePredictor(None, Fraction(13, 20)))


def fit_finite(target: Target, root: int, count: int, block: int) -> tuple[FinitePredictor, dict]:
    """Select a finite-class predictor using only training worlds and Brier outcomes."""
    risk = [Fraction()] * len(FINITE_CLASS)
    uniform_risk = Fraction(target.q - 1, target.q)
    for world in worlds(target, root, 'train', count, block=block):
        for layout, transcript in zip(target.layouts, world.transcripts, strict=True):
            for index, model in enumerate(FINITE_CLASS):
                known = recover(layout, target.q, transcript[:model.observations])
                # Each known coordinate must have the true value by construction.
                coverage = sum(w for w, value in zip(target.weights, known, strict=True)
                               if value is not None)
                risk[index] += uniform_risk * (1 - coverage + coverage * (1 - model.confidence)**2)
    chosen = min(range(len(risk)), key=risk.__getitem__)
    population = [sum(m.population_excess(target, layout) for layout in target.layouts) / 2
                  for m in FINITE_CLASS]
    return FINITE_CLASS[chosen], {
        'selected': chosen,
        'family': [{'observation_limit': m.observations, 'confidence': str(m.confidence)}
                   for m in FINITE_CLASS],
        'training_libraries': count,
        'train_brier': [str(value / (2 * count)) for value in risk],
        'population_excess': list(map(str, population)),
        'population_minimum_excess': str(min(population)),
        'optimization_deficit': 0,
    }


def upper(mean: float, bound: float, count: int, claims: int, alpha: float) -> float:
    return min(bound, mean + bound * sqrt(log(claims / alpha) / (2 * count)))


def verdict(ideal_gap: float, deficits: Sequence[float], margin: float) -> dict:
    low = max(-1, ideal_gap - deficits[0])
    high = min(1, ideal_gap + deficits[1])
    equivalent = -margin <= low and high <= margin
    direction = 'first' if low > 0 else 'second' if high < 0 else None
    return {'interval': [low, high], 'direction': direction, 'equivalent': equivalent,
            'abstains': direction is None and not equivalent}


def _diagnostic(scores: Scores, ideal_scores: Scores, summary: tuple) -> tuple[tuple, bool]:
    predicted = decode(scores)
    errors = tuple(sum((p - exact)**2 for p, exact in zip(row, code, strict=True))
                   for row, code in zip(scores, ideal_scores, strict=True))
    return errors, predicted != summary


def collect_audit(target: Target, predictors: Sequence[Predictor], root: int,
                  split: str, count: int, block: int, claims: int, alpha: float) -> list[dict]:
    d = len(target.weights)
    coordinate = [[0.0] * d for _ in target.layouts]
    misses = [0, 0]
    stream = worlds(target, root, split, count, block=block)
    for world, paired_scores in scored_pairs(target, predictors, stream):
        for arm, (layout, transcript, scores) in enumerate(
                zip(target.layouts, world.transcripts, paired_scores, strict=True)):
            summary = recover(layout, target.q, transcript)
            errors, mismatch = _diagnostic(scores, posterior(summary, target.q), summary)
            misses[arm] += mismatch
            for i, error in enumerate(errors):
                coordinate[arm][i] += error
    result = []
    for arm, totals in enumerate(coordinate):
        e_i = [value / count for value in totals]
        weight_error = sum(float(w) * error for w, error in zip(target.weights, e_i, strict=True))
        sum_error = sum(e_i)
        mismatch = misses[arm] / count
        u_weight = upper(weight_error, 2, count, claims, alpha)
        u_sum = upper(sum_error, 2 * d, count, claims, alpha)
        u_mismatch = upper(mismatch, 1, count, claims, alpha)
        result.append({
            'coordinate_excess': e_i, 'weighted_excess': weight_error, 'unweighted_excess': sum_error,
            'whole_summary_error': mismatch, 'weighted_upper': u_weight, 'unweighted_upper': u_sum,
            'whole_summary_upper': u_mismatch,
            'zero_label_deficit_upper': min(1, 2 * u_weight),
            'positive_label_deficit_upper': min(u_mismatch, 4 * target.q / (target.q - 1) * u_sum),
        })
    return result


@dataclass(frozen=True, slots=True)
class EvaluatedArm:
    scores: Scores
    codes: Scores
    decoded: tuple[int | None, ...]
    histories: dict[int, tuple[tuple[int, int], ...]]
    reference_histories: dict[int, tuple[tuple[int, int], ...]]
    correct: dict[int, bool]
    reference_correct: dict[int, bool]


def collect_test(target: Target, predictors: Sequence[Predictor], root: int,
                 split: str, count: int, block: int, claims: int, alpha: float,
                 traces: Path | None = None) -> dict:
    query = rng_for(root, target.name, split, str(block), 'query')
    controls_rng = rng_for(root, target.name, split, str(block), 'policy-control')
    denominator = lcm(*(w.denominator for w in target.weights))
    thresholds = []
    for weight in target.weights:
        thresholds.append((thresholds[-1] if thresholds else 0) + int(weight * denominator))
    hits = [dict.fromkeys(target.budgets, 0) for _ in target.layouts]
    reference = [dict.fromkeys(target.budgets, 0) for _ in target.layouts]
    controls = {name: dict.fromkeys(target.budgets, 0)
                for name in ('constant', 'no-transcript-topk', 'uniform-random')}
    trace_file = None
    if traces is not None:
        trace_file = gzip.open(traces, 'xt', compresslevel=3) if traces.suffix == '.gz' else traces.open('x')
    try:
        stream = worlds(target, root, split, count, block=block)
        for index, (world, paired_scores) in enumerate(scored_pairs(target, predictors, stream)):
            paired = []
            for layout, transcript, scores in zip(target.layouts, world.transcripts, paired_scores,
                                                  strict=True):
                decoded = decode(scores)
                true_summary = recover(layout, target.q, transcript)
                ask = world.library.__getitem__
                runs = {k: topk_run(decoded, target.weights, k, ask) for k in target.budgets if k}
                oracle = {k: topk_run(true_summary, target.weights, k, ask) for k in target.budgets}
                paired.append((scores, decoded, true_summary, runs, oracle))
            d = len(target.weights)
            empty = (None,) * d
            no_transcript = {k: topk_run(empty, target.weights, k, world.library.__getitem__)
                             for k in target.budgets}
            random_values = tuple(controls_rng.randrange(target.q) for _ in range(d))
            random_indices = controls_rng.sample(range(d), d)
            # Histories for both layouts and all budgets precede the shared IID query.
            ticket = query.randrange(denominator)
            j = next(i for i, end in enumerate(thresholds) if ticket < end)
            truth = world.library[j]
            for k in target.budgets:
                controls['constant'][k] += truth == 0
                controls['no-transcript-topk'][k] += no_transcript[k].predictions[j] == truth
                controls['uniform-random'][k] += (j in random_indices[:k] or random_values[j] == truth)
            trace_arms = []
            for arm, (scores, decoded, true_summary, runs, oracle) in enumerate(paired):
                correct = {0: argmax(scores[j]) == truth}
                correct.update({k: run.predictions[j] == truth for k, run in runs.items()})
                reference_correct = {k: run.predictions[j] == truth for k, run in oracle.items()}
                for k in target.budgets:
                    hits[arm][k] += correct[k]
                    reference[arm][k] += reference_correct[k]
                if trace_file is not None:
                    trace_arms.append(asdict(EvaluatedArm(
                        scores, posterior(true_summary, target.q), decoded,
                        {k: run.history for k, run in runs.items()},
                        {k: run.history for k, run in oracle.items()}, correct, reference_correct,
                    )))
            if trace_file is not None:
                print(json.dumps({'unit': index, 'query': j, 'answer': truth,
                                  'transcripts': [[asdict(obs) for obs in arm]
                                                  for arm in world.transcripts],
                                  'arms': trace_arms}, separators=(',', ':')), file=trace_file)
    finally:
        if trace_file is not None:
            trace_file.close()
    radius = 2 * sqrt(log(2 * claims / alpha) / (2 * count))
    result = {}
    for k in target.budgets:
        gap = (hits[0][k] - hits[1][k]) / count
        result[k] = {'first': hits[0][k] / count, 'second': hits[1][k] / count,
                     'reference': [arm[k] / count for arm in reference],
                     'controls': {name: hits[k] / count for name, hits in controls.items()},
                     'gap': gap, 'interval': [max(-1, gap - radius), min(1, gap + radius)]}
    return result


def evaluate(target: Target, predictors: Sequence[Predictor], root: int, *, block: int,
             audit_n: int, test_n: int, claims: int, alpha: float, margin: float,
             development: bool = False, traces: Path | None = None) -> dict:
    audit_label, test_label = ('development', 'development') if development else ('audit', 'test')
    # Even the development diagnostics use separate worlds for budgets and behavior.
    audit_root = rng_for(root, 'development-audit-root').getrandbits(128) if development else root
    audit = collect_audit(target, predictors, audit_root, audit_label, audit_n, block, claims, alpha)
    report = certificate_report(target, audit, margin)
    actual = collect_test(target, predictors, root, test_label, test_n, block, claims, alpha, traces)
    return {**report, 'test': actual}


def certificate_report(target: Target, audit: Sequence[dict], margin: float) -> dict:
    ideal = target.ideal()
    intervals = {}
    for k in target.budgets:
        limits = [arm['zero_label_deficit_upper' if k == 0 else 'positive_label_deficit_upper']
                  for arm in audit]
        gap = ideal[0][k] - ideal[1][k]
        chosen = 0 if gap >= 0 else 1
        intervals[k] = {
            **verdict(float(gap), limits, margin),
            'exact_ideal_gap': str(gap),
            'pretraining_free_ideal_choice': chosen,
            'ideal_regret': '0',
            'upper_bound_on_actual_regret': limits[chosen],
        }
    return {'ideal': [{k: str(v) for k, v in arm.items()} for arm in ideal],
            'audit': audit, 'certificate': intervals}


def population_certificate(target: Target, predictor: FinitePredictor, margin: float) -> dict:
    """Use exact population budgets where the predictor family admits enumeration."""
    exact = [
        {'zero_label_deficit_upper': float(min(1, 2 * predictor.population_excess(target, layout))),
         'positive_label_deficit_upper': float(predictor.population_mismatch(target, layout))}
        for layout in target.layouts
    ]
    return certificate_report(target, exact, margin)['certificate']


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('design', type=Path)
    parser.add_argument('--target', action='append')
    parser.add_argument('--count', type=int, default=256)
    args = parser.parse_args()
    if args.count < 1:
        parser.error('--count must be positive')
    root, panel = read_panel(args.design)
    chosen = [target for target in panel if args.target is None or target.name in args.target]
    if not chosen or args.target and set(args.target) != {target.name for target in chosen}:
        parser.error('unknown target')
    claims = 2 * sum(6 + len(target.budgets) for target in chosen)
    report = {}
    for target in chosen:
        finite, fit = fit_finite(target, root, args.count, 0)

        def reference(layout, transcript):
            return posterior(recover(layout, target.q, transcript), target.q)

        def fitted(layout, transcript):
            return finite(layout, transcript, target.q)

        report[target.name] = {'finite_fit': fit}
        for name, predictor in (('reference', reference), ('finite', fitted)):
            report[target.name][name] = evaluate(
                target, (predictor, predictor), root, block=0, audit_n=args.count,
                test_n=args.count, claims=claims, alpha=.05, margin=.02, development=True,
            )
            population = FinitePredictor(None, Fraction(1)) if name == 'reference' else finite
            report[target.name][name]['exact_population_certificate'] = population_certificate(
                target, population, .02)
    print(json.dumps({'split': 'development', 'library_count_per_split': args.count,
                      'confidence_claims': claims, 'targets': report}, indent=2))


if __name__ == '__main__':
    main()
