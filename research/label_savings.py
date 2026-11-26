"""Capped label savings and attainment at registered checkpoints."""

from statistics import mean

from .challenge import paired_interval

COMPARATORS = {'content': ('tree', 'restatement'), 'selection': ('canonical-rse', 'canonical-direct'),
               'order': ('tree', 'level')}


def _crossing(draw: dict, grid: tuple[int, ...], target: float) -> tuple[int, bool]:
    rows = draw['curve']
    if tuple(point['labels'] for point in rows) != grid:
        raise ValueError('readout differed from the registered label grid')
    hit = next((point['labels'] for point in rows if point['accuracy'] >= target), None)
    return (grid[-1], False) if hit is None else (hit, True)


def summarize(blocks: dict, *, grid: tuple[int, ...], target: float, draws: tuple[int, ...]) -> dict:
    """Average readout draws first, using separately initialized blocks for uncertainty."""
    if len(blocks) < 2 or not draws or not grid or tuple(sorted(set(grid))) != grid or not 0 < target <= 1:
        raise ValueError('invalid blocks, draws, grid, or accuracy target')
    required = {arm for pair in COMPARATORS.values() for arm in pair}
    if any(set(block) != set(next(iter(blocks.values()))) or not required <= block.keys() for block in blocks.values()):
        raise ValueError('incomplete or inconsistent arms')
    arm_results = {arm: {} for arm in next(iter(blocks.values()))}
    caps = {}
    for block_id, block in blocks.items():
        shared_samples = None
        caps[block_id] = {}
        for arm, curve in block.items():
            ordered = curve['draws']
            if tuple(row['draw_seed'] for row in ordered) != draws:
                raise ValueError('readout seeds differed from registration')
            samples = [[point['sample_sha256'] for point in row['curve']] for row in ordered]
            if shared_samples is None:
                shared_samples = samples
            elif samples != shared_samples:
                raise ValueError('paired arms used different label samples')
            crossings = [_crossing(draw, grid, target) for draw in ordered]
            caps[block_id][arm] = mean(value for value, _ in crossings)
            arm_results[arm][block_id] = {
                'attainment_rate': mean(int(hit) for _, hit in crossings),
                'accuracy_at_cap': mean(row['curve'][-1]['accuracy'] for row in ordered),
                'draw_crossings': [{'capped_labels': value, 'attained': hit} for value, hit in crossings],
            }
    contrasts = {}
    for name, (treatment, reference) in COMPARATORS.items():
        gaps = {block: values[reference] - values[treatment] for block, values in caps.items()}
        contrasts[name] = {'mean_capped_label_savings': mean(gaps.values()),
                           'descriptive_95_percent_paired_interval': paired_interval(list(gaps.values()), 0.95),
                           'paired_block_savings': gaps}
    for arm, measurements in arm_results.items():
        fraction = mean(block['attainment_rate'] for block in measurements.values())
        arm_results[arm] = {'attainment_rate': fraction, 'fraction_censored': 1 - fraction,
                            'accuracy_at_cap': mean(block['accuracy_at_cap'] for block in measurements.values()),
                            'blocks': measurements}
    return {'target_accuracy': target, 'label_cap': grid[-1], 'arms': arm_results, 'contrasts': contrasts}
