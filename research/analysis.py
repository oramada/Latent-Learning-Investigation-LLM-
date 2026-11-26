"""Audit paired runs and summarize development curves and planned paired effects."""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import torch

from .challenge import paired_interval
from .corpus import file_hash, write_json

CONTRASTS = {'content': ('tree', 'restatement'), 'selection': ('canonical-rse', 'canonical-direct'),
             'order': ('tree', 'level'), 'sensitivity': ('mechanism', 'restatement')}


def validate_training(root: Path, arms: list[str], seeds: list[int]) -> dict:
    audited = {}
    for seed in seeds:
        signatures = {}
        reference_weights = None
        for arm in arms:
            run = root / f'{seed}-{arm}'
            configuration = json.loads((run / 'run.json').read_text())
            with (run / 'training.jsonl').open() as handle:
                steps = [json.loads(line) for line in handle]
            if len(steps) != configuration['training']['steps'] or steps[-1]['step'] != len(steps):
                raise ValueError(f'incomplete run: {run.name}')
            keys = ('step', 'source_indices_sha256', 'processed_positions', 'lr', 'emitted_tokens', 'loss_target_tokens')
            signature = [tuple(step[key] for key in keys) for step in steps]
            signatures[arm] = signature
            model = torch.load(run / 'checkpoint-000000.pt', map_location='cpu', weights_only=True)['model']
            if reference_weights is None:
                reference_weights = model
            elif model.keys() != reference_weights.keys() or any(not torch.equal(value, reference_weights[key])
                                                                  for key, value in model.items()):
                raise AssertionError(f'different initial weights within block: {run.name}')
            audited[run.name] = {'processed_positions': sum(step['processed_positions'] for step in steps),
                                 'emitted_tokens': steps[-1]['emitted_tokens'],
                                 'loss_target_tokens': steps[-1]['loss_target_tokens'],
                                 'elapsed_training_seconds': steps[-1]['seconds_since_resume'],
                                 'run_manifest_sha256': file_hash(run / 'run.json')}
        reference = signatures['tree']
        for arm, signature in signatures.items():
            paired = signature == reference if arm != 'ordinary' else [row[:4] for row in signature] == [row[:4] for row in reference]
            if not paired:
                raise AssertionError(f'paired batch schedule differs: {seed}-{arm}')
    return audited


def _curve_differences(treatment: dict, baseline: dict) -> dict:
    if len(treatment['draws']) != len(baseline['draws']):
        raise AssertionError('paired arms used different numbers of readout draws')
    per_grid = defaultdict(list)
    savings = []
    for first, second in zip(treatment['draws'], baseline['draws']):
        if first['draw_seed'] != second['draw_seed'] or len(first['curve']) != len(second['curve']):
            raise AssertionError('different downstream draw seeds or checkpoint grids')
        for a, b in zip(first['curve'], second['curve']):
            if a['labels'] != b['labels'] or a['sample_sha256'] != b['sample_sha256']:
                raise AssertionError('paired arms used different downstream labeled sets')
            per_grid[a['labels']].append(a['accuracy'] - b['accuracy'])
        if 'capped_labels' in first and 'capped_labels' in second:
            savings.append(second['capped_labels'] - first['capped_labels'])
    values = {'paired_gaps': {labels: statistics.mean(items) for labels, items in per_grid.items()}}
    if savings:
        values['mean_capped_label_savings'] = statistics.mean(savings)
    return values


def pilot(root: Path, config: dict, audit_baselines: dict) -> dict:
    seeds = config['init_and_batch_seeds']
    arms = config['arms']
    training = validate_training(root, arms, seeds)
    keys = {arm: [json.loads((root / 'diagnosis' / f'{seed}-{arm}.json').read_text()) for seed in seeds] for arm in arms}
    factual = {}
    for arm in arms:
        for seed in seeds:
            measurement = json.loads((root / 'factual' / f'{seed}-{arm}.json').read_text())
            factual[f'{seed}-{arm}'] = {name: value for name, value in measurement.items()
                                       if name in {'factual', 'interchange', 'results'}}
    steps = range(0, config['steps'] + 1, config['checkpoint_every'])
    score = {}
    for arm, blocks in keys.items():
        score[arm] = {step: {section: {budget: [block['results'][str(step)]['curves'][section]['mean_accuracy'][str(budget)]
                                              for block in blocks] for budget in config['label_budgets']}
                             for section in ('full', 'candidate-only', 'wiring-ablated')} for step in steps}
    comparisons = {}
    for name, (first, second) in CONTRASTS.items():
        if first not in keys or second not in keys:
            continue
        comparisons[name] = {}
        for step in steps:
            per_block = [_curve_differences(a['results'][str(step)]['curves']['full'], b['results'][str(step)]['curves']['full'])
                         for a, b in zip(keys[first], keys[second])]
            comparisons[name][step] = {'per_block': per_block, 'paired': {}}
            for budget in config['label_budgets']:
                values = [block['paired_gaps'][budget] for block in per_block]
                comparisons[name][step]['paired'][budget] = {'mean': statistics.mean(values),
                                                             'standard_deviation': statistics.stdev(values)}
    return {'phase': config['phase'], 'training': training, 'curves': score, 'paired_contrasts': comparisons,
            'non_neural_baseline_mean_accuracy': {mode: values['mean_accuracy'] for mode, values in audit_baselines['results'].items()},
            'factual_and_interchange': factual}


def confirmatory(registered: dict, measured: dict) -> dict:
    """Estimate the six registered accuracy differences with paired-block t intervals."""
    environments = ('synthetic', 'ordinary-language')
    if set(registered) != set(environments) or set(measured) != set(environments):
        raise ValueError('the full study needs both registered environments')
    intervals = {}
    coverage = 1 - 0.05 / 6
    for environment in environments:
        rules = registered[environment]
        data = measured[environment]
        if (data['checkpoint_tokens'] != rules['checkpoint_tokens'] or data['label_budget'] != rules['label_budget']
                or data['panel_sha256'] != rules['panel_sha256']):
            raise ValueError('measured checkpoint, label budget or panel differs from registration')
        blocks = data['blocks']
        if len(blocks) < 2 or set(blocks) != set(rules['blocks']):
            raise ValueError('measured block set differs from registration')
        intervals[environment] = {}
        for name in ('content', 'selection', 'order'):
            treatment, reference = CONTRASTS[name]
            gains = []
            for block in blocks.values():
                values = block[treatment]
                comparator = block[reference]
                if (set(values) != set(comparator) or set(values) != set(rules['draws'])
                        or any(not 0 <= datum <= 1 for datum in (*values.values(), *comparator.values()))):
                    raise ValueError('unpaired or invalid readout draws')
                gains.append(statistics.mean(values[key] - comparator[key] for key in values))
            low, high = paired_interval(gains, coverage)
            intervals[environment][name] = {'mean': statistics.mean(gains), 'interval': (low, high),
                                            'confidence': coverage, 'independent_blocks': len(gains),
                                            'paired_gaps': gains, 'half_width': (high - low) / 2}
    return intervals


def figure(summary: dict, config: dict, output: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    curves = summary['curves']
    budgets = config['label_budgets']
    checkpoint = config['steps']
    colors = {'ordinary': '#283144', 'tree': '#23679c', 'level': '#d48118', 'restatement': '#656d75',
              'mechanism': '#3a8762', 'canonical-rse': '#853b76', 'canonical-direct': '#517b26'}
    labels = {'ordinary': 'Ordinary text', 'tree': 'Subtree', 'level': 'Level order', 'restatement': 'Restatement',
              'mechanism': 'Mechanism-enriched', 'canonical-rse': 'Canonical RSE', 'canonical-direct': 'Canonical direct'}
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), layout='constrained')
    for arm, values in curves.items():
        table = values[checkpoint]['full']
        means = [statistics.mean(table[budget]) for budget in budgets]
        axes[0].plot(budgets, means, marker='o', markersize=3, linewidth=1.4, label=labels.get(arm, arm), color=colors.get(arm))
        for points in zip(*(table[budget] for budget in budgets)):
            axes[0].plot(budgets, points, alpha=0.28, linewidth=0.8, color=colors.get(arm))
    axes[0].set_xscale('log', base=2)
    axes[0].set_xticks(budgets, [str(budget) for budget in budgets])
    axes[0].set_xlabel('Labeled diagnosis examples')
    axes[0].set_ylabel('Diagnosis accuracy')
    axes[0].axhline(1 / 3, linestyle=':', color='#24292d', linewidth=0.8)
    axes[0].legend(frameon=False, fontsize=7, loc='lower right')
    axes[0].set_title('Frozen readout at the final checkpoint')
    measurements = sorted(summary['factual_and_interchange'].items())
    if 'factual_accuracy_for_alignment' in config:
        panels = ('primitives', 'held_out_composition', 'swap_prompt_factual')
        for index, (tag, result) in enumerate(measurements):
            arm = tag.split('-', 1)[1]
            x_values = [x + 0.035 * (index - 3.5) for x in range(len(panels))]
            axes[1].scatter(x_values, [result['factual'][panel]['accuracy'] for panel in panels],
                            color=colors[arm], s=20, alpha=0.78)
        axes[1].set_xticks(range(len(panels)), ['Isolated\nprimitives', 'Reserved\ncompositions', 'Swap-format\nprompt'])
        axes[1].axhline(0.2, linestyle=':', color='#24292d', linewidth=0.8)
        axes[1].axhline(config['factual_accuracy_for_alignment'], linestyle='--', color='#656d75', linewidth=0.8)
        axes[1].set_ylim(0.10, 0.45)
        axes[1].set_title('Factual checks for activation interchange')
        title = 'Synthetic development pilot'
    else:
        panels = ('source_recall', 'reserved_composition')
        for index, (tag, result) in enumerate(measurements):
            arm = tag.split('-', 1)[1]
            x_values = [x + 0.035 * (index - (len(measurements) - 1) / 2) for x in range(len(panels))]
            axes[1].scatter(x_values, [result['results'][panel]['rates']['joint_correct'] for panel in panels],
                            color=colors[arm], s=20, alpha=0.78)
        axes[1].set_xticks(range(len(panels)), ['Source recall', 'Reserved compositions'])
        axes[1].set_title('Speed and stopping distance both correct')
        title = 'Ordinary-language development study'
    axes[1].set_ylabel('Factual accuracy')
    for axis in axes:
        axis.spines[['top', 'right']].set_visible(False)
    fig.suptitle(title, fontsize=11)
    for extension in ('.pdf', '.svg'):
        fig.savefig(output.with_suffix(extension))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--baselines', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    config = json.loads(args.config.read_text())
    baselines = json.loads(args.baselines.read_text())
    summary = pilot(args.pilot, config, baselines)
    write_json(args.output, summary)
    figure(summary, config, args.output.with_name('development-pilot-figure'))
    print(str(args.output))


if __name__ == '__main__':
    main()
