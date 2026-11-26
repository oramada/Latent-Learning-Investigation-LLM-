"""Development-only paired-block planning under the intended simultaneous interval rule."""

import argparse
import json
import math
from pathlib import Path

from scipy.stats import nct, t

from .corpus import file_hash, write_json


def blocks_for_effect(effect: float, noise: float, power: float, *, alpha: float = 0.05 / 6,
                      minimum: int = 6, maximum: int = 500) -> dict:
    if not 0 < effect < 1 or noise <= 0 or not 0 < power < 1 or not 0 < alpha < 1:
        raise ValueError('invalid study planning parameters')
    if not 2 <= minimum <= maximum:
        raise ValueError('invalid independent block range')
    for count in range(minimum, maximum + 1):
        critical = t.ppf(1 - alpha / 2, count - 1)
        shift = effect * math.sqrt(count) / noise
        achieved = nct.cdf(-critical, count - 1, shift) + nct.sf(critical, count - 1, shift)
        half_width = critical * noise / math.sqrt(count)
        if achieved >= power:
            return {'blocks': count, 'power': achieved, 'nominal_half_width': half_width}
    return {'blocks': None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--synthetic', type=Path, required=True)
    parser.add_argument('--ordinary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--effect', type=float, default=0.05)
    parser.add_argument('--label-budget', type=int, default=32)
    parser.add_argument('--power', type=float, default=0.8)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    scales = (0.02, 0.04, 0.06, 0.08)
    tables = []
    for environment, path in (('synthetic', args.synthetic), ('ordinary-language', args.ordinary)):
        series = json.loads(path.read_text())['paired_contrasts']
        evidence = {}
        for name, checkpoints in series.items():
            if name == 'sensitivity':
                continue
            latest = checkpoints[str(max(map(int, checkpoints)))]
            contrast = latest['paired'][str(args.label_budget)]
            evidence[name] = {'pilot_sd': contrast['standard_deviation'], 'pilot_paired_gap': contrast['mean'],
                              'training_blocks': len(latest['per_block'])}
        tables.append({'environment': environment, 'source_sha256': file_hash(path), 'descriptive_variance': evidence})
    report = {'phase': 'development planning sensitivity grid', 'illustrative_minimum_effect': args.effect,
              'illustrative_label_budget': args.label_budget, 'desired_power': args.power, 'per_contrast_alpha': 0.05 / 6,
              'assumption': 'independent Gaussian paired-block differences with common contrast-specific variance',
              'variance_evidence': tables,
              'scenarios': [{'assumed_paired_sd': noise, **blocks_for_effect(args.effect, noise, args.power)} for noise in scales],
              'limitations': 'two pilot blocks per condition give unstable variance estimates; the scenarios are not a locked final plan'}
    write_json(args.output, report)
    print(json.dumps(report['scenarios'], indent=2))


if __name__ == '__main__':
    main()
