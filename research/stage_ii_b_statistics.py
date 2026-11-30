"""Power and simultaneous paired inference for declared Stage II-B contrasts."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import nct, t

from .stage_ii_b_bank import digest


def paired_power(blocks: int, effect: float, standard_deviation: float, alpha: float, contrasts: int) -> float:
    if blocks < 2 or contrasts < 1 or standard_deviation <= 0 or effect <= 0 or not 0 < alpha < 1:
        raise ValueError('power needs a positive paired effect, deviation, family size and at least two blocks')
    dof = blocks - 1
    critical = t.isf(alpha / (2 * contrasts), dof)
    noncentrality = effect * math.sqrt(blocks) / standard_deviation
    # Reflect the lower tail to avoid an unstable CDF at negative t and large noncentrality.
    return float(nct.sf(critical, dof, -noncentrality) + nct.sf(critical, dof, noncentrality))


def required_blocks(effect: float, standard_deviation: float, alpha: float, contrasts: int,
                    desired_power: float, minimum: int, maximum: int) -> dict:
    if not 0 < desired_power < 1 or not 2 <= minimum <= maximum:
        raise ValueError('invalid power target or independent block range')
    attainable = paired_power(maximum, effect, standard_deviation, alpha, contrasts)
    if attainable < desired_power:
        return {'target_attainable': False, 'blocks': None, 'maximum_blocks': maximum, 'attainable_power': attainable}
    lo, hi = minimum, maximum
    while lo < hi:
        trial = (lo + hi) // 2
        if paired_power(trial, effect, standard_deviation, alpha, contrasts) >= desired_power:
            hi = trial
        else:
            lo = trial + 1
    return {'target_attainable': True, 'blocks': lo, 'maximum_blocks': maximum,
            'attainable_power': paired_power(lo, effect, standard_deviation, alpha, contrasts)}


def family_macro(observations: dict, families: set[str], draws: set[str]) -> float:
    if set(observations) != families:
        raise ValueError('observed analysis families disagree with the declaration')
    for values in observations.values():
        if set(values) != draws or any(not 0 <= number <= 1 for number in values.values()):
            raise ValueError('a readout draw is missing or its measured accuracy is invalid')
    return mean(mean(values.values()) for values in observations.values())


def simultaneous_intervals(plan: dict, raw_scores: dict) -> dict:
    blocks, cells = plan['block_ids'], set(plan['cells'])
    families, draws = set(plan['families']), set(plan['readout_draw_ids'])
    if (len(blocks) < 2 or len(set(blocks)) != len(blocks) or set(blocks) != set(raw_scores)
            or not cells or not families or not draws):
        raise ValueError('analysis requires all independent blocks, cells, families and declared readout draws')
    if any(set(raw_scores[seed]) != cells for seed in blocks):
        raise ValueError('an independent block has the wrong cell set')
    normalized = {seed: {cell: family_macro(observations, families, draws)
                         for cell, observations in raw_scores[seed].items()} for seed in blocks}
    declared = plan['contrasts']
    alpha = plan['alpha']
    m = sum(item['confirmatory'] is True for item in declared.values())
    eq, meaningful = plan['equivalence_margin'], plan['meaningful_gain']
    if not m or not 0 < alpha < 1 or not 0 < eq < 1 or not 0 <= meaningful < 1:
        raise ValueError('invalid contrast family or decision thresholds')
    result = {}
    for name, specification in declared.items():
        weights = specification['weights']
        if (not set(weights) <= cells or not math.isclose(sum(weights.values()), 0, abs_tol=1e-10)
                or not any(weights.values()) or not isinstance(specification['confirmatory'], bool)):
            raise ValueError(f'invalid paired contrast: {name}')
        differences = {seed: math.fsum(normalized[seed][cell] * weight for cell, weight in weights.items())
                       for seed in blocks}
        point, sd = mean(differences.values()), stdev(differences.values())
        tests = m if specification['confirmatory'] else 1
        critical = t.isf(alpha / (2 * tests), len(blocks) - 1)
        radius = critical * sd / math.sqrt(len(blocks))
        low, high = point - radius, point + radius
        result[name] = {
            'confirmatory': specification['confirmatory'], 'confidence_level': 1 - alpha / tests,
            'seed_level_differences': differences, 'estimate': point, 'paired_standard_deviation': sd,
            'interval': [low, high], 'zero_sample_variance': sd == 0,
            'direction_positive': sd > 0 and low > 0, 'direction_harmful': sd > 0 and high < 0,
            'meaningful_gain': sd > 0 and low > meaningful,
            'practical_equivalence': sd > 0 and low >= -eq and high <= eq,
        }
    return {'blocks': len(blocks), 'confirmatory_family_size': m, 'family_macro_block_scores': normalized,
            'contrasts': result, 'uncertainty_unit': 'independent paired model-training blocks'}


def paired_crossings(plan: dict, scores: dict) -> dict:
    """Evaluate two accuracy curves on a shared finite resource grid in each block."""
    grid, blocks, draws = (plan[key] for key in ('resource_grid', 'block_ids', 'readout_draw_ids'))
    left, right = plan['cells']
    target, alpha = plan['accuracy_target'], plan['alpha']
    if (not grid or any(not math.isfinite(cost) or cost < 0 for cost in grid)
            or any(a >= b for a, b in zip(grid, grid[1:]))):
        raise ValueError('expected a finite strictly increasing common resource grid')
    if (not blocks or not draws or len(set(blocks)) != len(blocks) or len(set(draws)) != len(draws)
            or set(blocks) != scores.keys() or left == right or not 0 < target <= 1 or not 0 < alpha < 1):
        raise ValueError('invalid crossing analysis declaration or block identities')

    cap = grid[-1]
    differences = {}
    observed = {}
    attained = {left: [], right: []}
    for block in blocks:
        block_data = scores[block]
        if block_data.keys() != {left, right} or any(values.keys() != set(draws) for values in block_data.values()):
            raise ValueError(f'unmatched crossing cells or readout draws in block {block}')
        block_details = {}
        for cell in (left, right):
            observations = block_data[cell]
            cell_details = {}
            for draw in draws:
                curve = observations[draw]
                if len(curve) != len(grid) or any(not 0 <= value <= 1 for value in curve):
                    raise ValueError(f'invalid accuracy curve in block {block}, cell {cell}, draw {draw}')
                crossing = next((cost for cost, accuracy in zip(grid, curve, strict=True) if accuracy >= target), None)
                cell_details[draw] = {'first_crossing': crossing, 'right_censored': crossing is None,
                                      'capped_crossing': cap if crossing is None else crossing}
            block_details[cell] = cell_details
            attained[cell].append(mean(not detail['right_censored'] for detail in cell_details.values()))
        observed[block] = block_details
        differences[block] = mean(block_details[left][draw]['capped_crossing']
                                  - block_details[right][draw]['capped_crossing'] for draw in draws)

    estimate = mean(differences.values())
    deviation = stdev(differences.values()) if len(blocks) > 1 else None
    interval = None
    if deviation:
        radius = t.isf(alpha / 2, len(blocks) - 1) * deviation / math.sqrt(len(blocks))
        interval = [estimate - radius, estimate + radius]
    return {'resource_unit': plan['resource_unit'], 'resource_grid': grid, 'accuracy_target': target,
            'paired_cells_left_minus_right': [left, right], 'first_crossings': observed,
            'observed_attainment_frequency': {cell: mean(values) for cell, values in attained.items()},
            'block_capped_differences': differences, 'mean_capped_difference': estimate,
            'paired_standard_deviation': deviation, 'interval': interval, 'confidence_level': 1 - alpha,
            'uncertainty_unit': 'independent paired model-training blocks'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    power = commands.add_parser('power')
    power.add_argument('--effect', type=float, required=True)
    power.add_argument('--paired-sd', type=float, required=True)
    power.add_argument('--family-size', type=int, required=True)
    power.add_argument('--alpha', type=float, default=.05)
    power.add_argument('--power', type=float, default=.8)
    power.add_argument('--minimum-blocks', type=int, default=6)
    power.add_argument('--maximum-blocks', type=int, required=True)
    analysis = commands.add_parser('intervals')
    analysis.add_argument('plan', type=Path)
    analysis.add_argument('scores', type=Path)
    analysis.add_argument('output', type=Path)
    crossings = commands.add_parser('crossings')
    crossings.add_argument('plan', type=Path)
    crossings.add_argument('scores', type=Path)
    crossings.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.action == 'power':
        result = required_blocks(args.effect, args.paired_sd, args.alpha, args.family_size,
                                 args.power, args.minimum_blocks, args.maximum_blocks)
        print(json.dumps(result, indent=2))
    else:
        plan = json.loads(args.plan.read_text())
        scores = json.loads(args.scores.read_text())
        evaluator = simultaneous_intervals if args.action == 'intervals' else paired_crossings
        result = evaluator(plan, scores)
        result.update({'plan_sha256': digest(args.plan), 'raw_scores_sha256': digest(args.scores)})
        with args.output.open('x') as file:
            json.dump(result, file, indent=2)
            file.write('\n')


if __name__ == '__main__':
    main()
