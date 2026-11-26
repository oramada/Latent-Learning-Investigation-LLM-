"""Summarize measured resource use and explicitly identify unavailable costs."""

import argparse
import json
from pathlib import Path

from .corpus import file_hash, write_json


def summarize_runs(root: Path) -> dict:
    runs = []
    for run_file in sorted(root.glob('*/run.json')):
        directory = run_file.parent
        manifest = json.loads(run_file.read_text())
        result_path = directory / 'result.json'
        if not result_path.exists():
            continue
        result = json.loads(result_path.read_text())
        lines = [json.loads(line) for line in (directory / 'training.jsonl').read_text().splitlines()]
        if len(lines) != result['steps']:
            raise ValueError(f'training log does not cover {directory.name}')
        positions = sum(line['processed_positions'] for line in lines)
        time_key = 'total_training_wall_seconds'
        seconds = result.get(time_key, result['seconds_since_resume'])
        checkpoint_bytes = sum(path.stat().st_size for path in directory.glob('checkpoint-*.pt'))
        runs.append({'run': directory.name, 'arm': manifest['arm'], 'parameters': manifest['parameter_count'],
                     'processed_positions': positions, 'emitted_tokens': result['emitted_tokens'],
                     'loss_target_tokens': result['loss_target_tokens'], 'estimated_parameter_flops': 6 * manifest['parameter_count'] * positions,
                     'single_device_elapsed_gpu_hours': seconds / 3600, 'checkpoint_bytes': checkpoint_bytes,
                     'wall_time_includes_checkpointing': True,
                     'manifest_sha256': file_hash(run_file)})
    modes = sorted({run['arm'] for run in runs})
    metrics = ('processed_positions', 'emitted_tokens', 'loss_target_tokens', 'estimated_parameter_flops',
               'single_device_elapsed_gpu_hours', 'checkpoint_bytes')
    return {'runs': runs, 'totals_by_arm': {arm: {key: sum(run[key] for run in runs if run['arm'] == arm) for key in metrics}
                                           for arm in modes},
            'flops_accounting': '6 times parameter count times processed positions, excluding explicit attention arithmetic',
            'unavailable': ['device energy and occupancy', 'upstream definition authoring and verification time',
                            'downstream human labeling effort', 'development CPU-hours', 'readout fitting cost']}


def break_even_fixed_target(*, reusable_cost: float, baseline_per_use: float, treatment_per_use: float,
                            baseline_attained: bool, treatment_attained: bool, use_count: int) -> dict:
    if min(reusable_cost, baseline_per_use, treatment_per_use) < 0 or use_count < 1:
        raise ValueError('costs and reuse count must be valid')
    if not baseline_attained or not treatment_attained:
        return {'comparable': False, 'reason': 'one or both runs were censored below the common performance target'}
    import math
    savings = baseline_per_use - treatment_per_use
    return {'comparable': True, 'net_savings_per_use': savings, 'net_savings_at_use_count': use_count * savings - reusable_cost,
            'first_weak_break_even_use': max(1, math.ceil(reusable_cost / savings)) if savings > 0 else
            1 if savings == reusable_cost == 0 else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    result = summarize_runs(args.runs)
    if not result['runs']:
        parser.error('no completed runs found')
    write_json(args.output, result)
    print(json.dumps(result['totals_by_arm'], indent=2))


if __name__ == '__main__':
    main()
