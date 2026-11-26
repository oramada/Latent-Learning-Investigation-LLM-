"""Verify matched source exposure and summarize the development-only order scaling study."""

import argparse
import json
import statistics
from pathlib import Path

from .analysis import _curve_differences, validate_training
from .corpus import file_hash, write_json
from .resources import summarize_runs


def summarize(root: Path, config: dict) -> dict:
    arms = config['arms']
    seeds = config['init_and_batch_seeds']
    step = str(config['steps'])
    if arms != ['tree', 'level']:
        raise ValueError('order scaling expects the two paired traversal arms')
    output = {}
    reference = None
    for scale in config['scales_millions_nominal']:
        folder = root / f'{scale}m'
        audited = validate_training(folder, arms, seeds)
        exposures = [tuple(audited[f'{seed}-{arm}'][field] for field in ('emitted_tokens', 'loss_target_tokens', 'processed_positions'))
                     for seed in seeds for arm in arms]
        if reference is None:
            reference = exposures
        elif exposures != reference:
            raise ValueError('model scales altered effective training exposure')
        resources = summarize_runs(folder)
        points = []
        for seed in seeds:
            trials = {}
            measurements = {}
            for arm in arms:
                path = folder / 'diagnosis' / f'{seed}-{arm}.json'
                report = json.loads(path.read_text())['results'][step]
                trials[arm] = report['curves']['full']
                measurements[arm] = {'checkpoint_sha256': report['checkpoint_sha256'],
                                     'mean_accuracy': trials[arm]['mean_accuracy'], 'result_sha256': file_hash(path)}
            scores = _curve_differences(trials['tree'], trials['level'])
            points.append({'seed': seed, 'arms': measurements, **scores})
        output[scale] = {'blocks': points, 'compute': resources,
                         'parameters': resources['runs'][0]['parameters'],
                         'average_gap_by_labels': {budget: statistics.mean(point['paired_gaps'][budget] for point in points)
                                                   for budget in config['readout_labels']}}
    return {'phase': 'ordinary-language development smoke study', 'scales_millions_nominal': output,
            'independent_blocks_per_scale': len(seeds), 'update_steps': config['steps'], 'same_real_and_padded_tokens': True}


def plot(data: dict, destination: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, axis = plt.subplots(figsize=(4.8, 3.2), layout='constrained')
    scales = sorted(data['scales_millions_nominal'].values(), key=lambda row: row['parameters'])
    parameters = [row['parameters'] / 1e6 for row in scales]
    for budget in sorted(scales[0]['average_gap_by_labels']):
        axis.plot(parameters, [100 * row['average_gap_by_labels'][budget] for row in scales], marker='o',
                  linewidth=1.1, markersize=3, label=str(budget))
    axis.axhline(0, color='#35383c', linewidth=0.8, linestyle=':')
    axis.set_xscale('log')
    axis.set_xticks(parameters, [f'{size:.0f}M' for size in parameters])
    axis.set_ylabel('Subtree − level accuracy (percentage points)')
    axis.set_xlabel('Model parameters')
    axis.set_title('Ordinary-language scaling on development cases')
    axis.legend(title='Labeled examples', frameon=False, fontsize=8)
    axis.spines[['top', 'right']].set_visible(False)
    for extension in ('.pdf', '.svg'):
        fig.savefig(destination.with_suffix(extension))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    result = summarize(args.root, json.loads(args.config.read_text()))
    write_json(args.output, result)
    plot(result, args.output.with_name('scaling-figure'))
    print(args.output)


if __name__ == '__main__':
    main()
