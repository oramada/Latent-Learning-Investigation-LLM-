"""Render registered primary contrasts and matched learning curves."""

import argparse
import json
from pathlib import Path
from statistics import mean

from .corpus import file_hash, write_json


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def paired_curves(results: Path, plan: dict) -> dict:
    output = {}
    for name, details in plan['environments'].items():
        key = 'synthetic' if name == 'synthetic' else 'ordinary'
        by_arm = {}
        for arm in details['training_arm_names']:
            reports = [read(results / f'{key}-{seed}-{arm}.json') for seed in details['seeds']]
            trajectory = {}
            for step in map(str, details['checkpoints']):
                records = [report[step] for report in reports]
                tokens = records[0]['emitted_tokens']
                if any(row['emitted_tokens'] != tokens for row in records):
                    raise ValueError('learning curves require common exposures across blocks')
                by_budget = {str(budget): mean(row['diagnosis']['mean_accuracy'][str(budget)] for row in records)
                             for budget in details['label_grid']}
                trajectory[step] = {'emitted_tokens': tokens, 'mean_accuracy_by_budget': by_budget}
            by_arm[arm] = trajectory
        output[name] = by_arm
    return output


def render(registration: Path, results: Path, destination: Path) -> dict:
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    plan = read(registration)
    primary = read(results / 'confirmatory-results.json')
    if primary['registration_sha256'] != file_hash(registration):
        raise ValueError('results belong to another registration')
    curves = paired_curves(results, plan)
    threshold = plan['design']['minimum_meaningful_accuracy_difference']
    contrasts = primary['results']
    estimands = []
    for name, rows in contrasts.items():
        for contrast, row in rows.items():
            lower, upper = row['interval']
            estimands.append({'environment': name, 'contrast': contrast, **row,
                              'interval_within_meaningful_effect_band': lower > -threshold and upper < threshold,
                              'interval_excludes_zero': lower > 0 or upper < 0})
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(6.8, 3.5), constrained_layout=True)
    ax.axvspan(-threshold * 100, threshold * 100, color='#EDF1F3', zorder=0)
    ax.axvline(0, c='#69747B', lw=1, ls='--')
    labels = []
    for i, row in enumerate(estimands):
        lower, upper = row['interval']
        color = '#236895' if row['environment'] == 'synthetic' else '#A35123'
        ax.errorbar(row['mean'] * 100, i, xerr=[[(row['mean'] - lower) * 100], [(upper - row['mean']) * 100]],
                    color=color, fmt='o', capsize=3, ms=4)
        labels.append(f'{row["environment"].capitalize()} · {row["contrast"]}')
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel('Paired accuracy difference (percentage points)\n99.17% two-sided intervals')
    for extension in ('pdf', 'svg'):
        fig.savefig(destination / f'primary-contrasts.{extension}')
    plt.close(fig)

    colors = dict(zip(('ordinary', 'restatement', 'tree', 'level', 'canonical-rse', 'canonical-direct', 'mechanism'),
                      ('#53575B', '#917227', '#236895', '#5E4A91', '#508A71', '#A35123', '#A03E6B'), strict=True))
    fig, axes = plt.subplots(1, len(curves), figsize=(9, 3.6), sharey=True, constrained_layout=True)
    for ax, (name, by_arm) in zip(axes, curves.items(), strict=True):
        details = plan['environments'][name]
        ax.set_title(name.capitalize())
        ax.axhline(1 / 3, c='#69747B', lw=0.8, ls='--')
        for arm, trajectory in by_arm.items():
            points = trajectory[str(details['checkpoint_step'])]['mean_accuracy_by_budget']
            budgets = sorted(map(int, points))
            ax.plot(budgets, [points[str(n)] for n in budgets], marker='o', ms=3, color=colors[arm], label=arm)
        ax.set(xscale='log', xlabel='Labeled training cases', ylim=(0, 1))
        ax.set_xticks(details['label_grid'], [str(n) for n in details['label_grid']])
        ax.legend(fontsize=7, loc='upper right', frameon=False)
    axes[0].set_ylabel('Held-out diagnosis accuracy')
    for extension in ('pdf', 'svg'):
        fig.savefig(destination / f'label-budget-curves.{extension}')
    plt.close(fig)
    return {'registration_sha256': file_hash(registration), 'primary': estimands,
            'paired_mean_learning_curves': curves, 'secondary_capped_label_savings': primary['secondary_capped_label_savings']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('registration', 'results', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = render(args.registration, args.results, args.output)
    write_json(args.output / 'study-summary.json', report)


if __name__ == '__main__':
    main()
