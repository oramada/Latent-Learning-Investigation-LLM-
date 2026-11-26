"""Render the winner challenge and account for measured training cost."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .corpus import file_hash, write_json


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def report(registration: Path, evaluation: Path, runs: Path, output: Path) -> dict:
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    locked = read(registration)
    scores = read(evaluation / 'challenge-summary.json')
    raw = read(evaluation / 'observed.json')
    if raw['registration_sha256'] != locked['registration_sha256']:
        raise ValueError('wrong challenge registration')
    by_target = {row['target_id']: row for row in locked['predictions']}
    rows = list(scores['targets'])
    rows.sort(key=lambda row: (row['corpus_id'], by_target[row['target_id']]['scale'],
                               by_target[row['target_id']]['evaluation']['task_id']))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(7.8, 5.3), constrained_layout=True)
    band = 100 * locked['configuration']['practical_tie']
    ax.axvspan(-band, band, color='#EEF1F4', zorder=0)
    ax.axvline(0, c='#606970', ls='--', lw=0.8)
    colors = {'tree': '#236895', 'level': '#A35123', 'tie': '#47755E', 'inconclusive': '#77777B'}
    labels = []
    for index, row in enumerate(rows):
        lower, upper = row['paired_interval']
        central = row['continuous_paired_gap']
        target = by_target[row['target_id']]
        task = int(target['evaluation']['task_id'].split('-')[1]) + 1
        labels.append(f'{row["corpus_id"].capitalize()} · {target["scale"]}M · Task {task}')
        ax.errorbar(central * 100, index, xerr=[[(central - lower) * 100], [(upper - central) * 100]],
                    fmt='o', markersize=3.5, capsize=3, color=colors[row['interval_conclusion']])
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel('Subtree minus level diagnosis accuracy (percentage points)\nPaired 95% intervals')
    for extension in ('pdf', 'svg'):
        fig.savefig(output / f'winner-challenge.{extension}')
    plt.close(fig)

    planned = {}
    actual = {}
    for key, target in {(item['corpus_id'], item['scale']): item for item in by_target.values()}.items():
        corpus_id, scale = key
        directory = runs / corpus_id / str(scale)
        profile = read(directory / 'preflight.json')
        measurements = defaultdict(list)
        for seed in target['evaluation']['seeds']:
            for arm in locked['corpora'][corpus_id]['mean_scores']:
                path = directory / f'{seed}-{arm}'
                result = read(path / 'result.json')
                logs = [json.loads(line) for line in (path / 'training.jsonl').read_text().splitlines()]
                padded_positions = sum(row['processed_positions'] for row in logs)
                measurements[arm].append({'elapsed_training_seconds': result['total_training_wall_seconds'],
                                          'emitted_tokens': result['emitted_tokens'], 'padded_positions': padded_positions,
                                          'approximate_parameter_flops': 6 * profile['parameters'] * padded_positions,
                                          'checkpoint_bytes': sum(file.stat().st_size for file in path.glob('checkpoint-*.pt'))})
        key_id = f'{corpus_id}/{scale}'
        planned[key_id] = profile['projection']
        actual[key_id] = measurements
    all_arms = [block for model in actual.values() for blocks in model.values() for block in blocks]
    performance = []
    for row in rows:
        label_target = row['label_target']
        shared = {}
        if label_target:
            for name, data in label_target.items():
                shared[name] = {'fraction_attained': data['fraction_attained'],
                                'mean_capped_labels': data['mean_capped_labels']}
        performance.append({'target_id': row['target_id'], 'attainment': shared})
    gpu_hours = sum(row['elapsed_training_seconds'] for row in all_arms) / 3600
    plan = locked['run_protocol']
    return {'registration_sha256': locked['registration_sha256'], 'scores_sha256': file_hash(evaluation / 'challenge-summary.json'),
            'per_family_prediction': {key: row['prediction'] for key, row in locked['corpora'].items()},
            'training_gpu_hours_elapsed': gpu_hours, 'checkpoint_bytes': sum(row['checkpoint_bytes'] for row in all_arms),
            'approximate_parameter_flops': sum(row['approximate_parameter_flops'] for row in all_arms),
            'fixed_target_accuracy': plan['target_accuracy'], 'fixed_budget_attainment': performance,
            'same_compute_cost_observations': actual, 'preflight_projections': planned,
            'organizer_elapsed_seconds': {key: row['organizer_elapsed_seconds'] for key, row in locked['corpora'].items()},
            'resource_limits': ['causal pairings hold padded positions fixed within each scale',
                                'parameter FLOPs exclude attention and evaluation',
                                'energy and upstream human authoring effort are unavailable',
                                'capped targets with incomplete attainment cannot establish practical break-even savings']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('registration', 'evaluation', 'runs', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'challenge-report.json', report(args.registration, args.evaluation, args.runs, args.output))


if __name__ == '__main__':
    main()
