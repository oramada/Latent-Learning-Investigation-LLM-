"""Replay the ordinary/subtree cost schedules around an observed GPT-2 checkpoint."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from .stage_ii_b_bank import digest
from .stage_ii_b_cost import DenseCost, update_arithmetic
from .stage_ii_b_objective import LatentObjective
from .stage_ii_b_profile import setup
from .stage_ii_b_train import (
    accumulation_stream, batch_training_operations, batches, limited_batches, open_examples, plan_token_horizon,
)


def snapshot(step, units, operations):
    return {
        'steps': step, 'units': dict(units), 'operations': dict(operations),
        'estimated_operation_total': operations.total(),
    }


def replay_policy(inputs, policy, plan, cost, marker, arithmetic, settings, caps, *, final_emitted=None):
    units = Counter()
    totals = {objective: Counter() for objective in arithmetic}
    snapshots = {objective: {} for objective in arithmetic}
    stream = accumulation_stream(
        inputs, plan['accumulate_scored'], plan['batch'],
        lambda _epoch, tokens, _metadata: len(tokens), length_bucket=plan['length_bucket'],
    )
    for step, (microbatches, scored) in enumerate(stream, 1):
        documents = [row for _, batch in microbatches for row in batch]
        group = {
            'examples': len(documents),
            'scored_tokens': scored,
            'emitted_tokens': sum(len(tokens) + 1 for tokens, _ in documents),
            'source_tokens': sum(metadata['source_tokens'] for _, metadata in documents),
            'padded_forward_positions': sum(
                len(batch) * max(len(tokens) for tokens, _ in batch) for _, batch in microbatches
            ),
        }
        for objective, base_operations in arithmetic.items():
            operations = totals[objective]
            update = Counter(base_operations)
            for terms in batch_training_operations(microbatches, cost, settings[objective], marker):
                update.update(terms)
            increments = {
                'equal_emitted': (units['emitted_tokens'], group['emitted_tokens']),
                'equal_estimated_operations': (operations.total(), update.total()),
            }
            for name, (used, added) in increments.items():
                if name not in caps or name in snapshots[objective] or used + added <= caps[name]:
                    continue
                if step == 1:
                    raise ValueError(f'{name} cannot accommodate the first {policy}-{objective} update')
                snapshots[objective][name] = snapshot(step - 1, units, operations)
            operations.update(update)
        units.update(group)
        if all(saved.keys() == caps.keys() for saved in snapshots.values()):
            break
    else:
        if final_emitted is None or units['emitted_tokens'] != final_emitted or not final_emitted:
            raise ValueError('training stream ended before all resource caps')
        for objective, operations in totals.items():
            snapshots[objective]['equal_emitted'] = snapshot(step, units, operations)
    return {f'{policy}-{objective}': record for objective, record in snapshots.items()}


def replay(args) -> dict:
    plan = json.loads(args.plan.read_text())
    if plan['architecture'] != 'gpt2' or len(plan['seeds']) != 1:
        raise ValueError('replay requires the single-seed GPT-2 calibration plan')
    ledger = json.loads(args.resource_ledger.read_text())
    observed = ledger['milestones'][str(args.cap)]
    caps = {'equal_emitted': args.cap, 'equal_estimated_operations': sum(observed['estimated_operations'].values())}
    marker = json.loads(args.bank.read_text())['marker_ids'][0]
    model, _ = setup('gpt2', args.model_config, marker, reduced=False)
    latent = LatentObjective(model)
    cost = DenseCost.from_config('gpt2', model.config)
    base_size = sum(p.numel() for p in model.parameters())
    latent_size = sum(p.numel() for p in latent.parameters() if p.requires_grad)
    moving_average_size = sum(p.numel() for p in latent.parameters() if not p.requires_grad)
    del latent, model, _
    arithmetic = {
        'ntp': update_arithmetic(base_size, 0),
        'hybrid': update_arithmetic(base_size + latent_size, moving_average_size),
    }
    span, prediction_weight, variance_weight = 16, .1, 0
    settings = {
        objective: SimpleNamespace(
            objective=objective, seed=plan['seeds'][0], span=span, source_only=False,
            match_control_views=False, prediction_weight=prediction_weight, variance_weight=variance_weight,
        )
        for objective in arithmetic
    }
    started = time.monotonic()
    offsets = open_examples(args.data, {'O', 'T'})
    cells = {}
    terminal = args.cap == plan['budget']['target']
    for policy in ('O', 'T'):
        batch_args = args.data, offsets, policy, plan['seeds'][0], plan['batch']
        group_caps = {'equal_estimated_operations': caps['equal_estimated_operations']} if terminal else caps
        cells.update(replay_policy(batches(*batch_args), policy, plan, cost, marker, arithmetic, settings, group_caps))
        if terminal:
            steps, end_size, emitted = plan_token_horizon(batches(*batch_args), args.cap)
            final = replay_policy(
                limited_batches(batches(*batch_args), steps, end_size), policy, plan, cost, marker, arithmetic,
                settings, {'equal_emitted': args.cap}, final_emitted=emitted,
            )
            for cell, result in final.items():
                cells[cell].update(result)
    for mode, row in cells['O-ntp'].items():
        if terminal and mode == 'equal_estimated_operations':
            continue
        if (row['steps'] != observed['checkpoint']['step'] or row['operations'] != observed['estimated_operations']
                or any(value != observed['training_units'][name] for name, value in row['units'].items())):
            raise ValueError(f'{mode} does not reproduce the observed ordinary checkpoint')
    report = {
        'scope': 'Deterministic full-size GPT-2 cost replay for the prospective O/T baseline and hybrid cells on the development release. This run performs no model updates.',
        'originating_ordinary_checkpoint_sha256': observed['checkpoint_sha256'],
        'data_sha256': digest(args.data), 'model_config_sha256': digest(args.model_config),
        'bank_manifest_sha256': digest(args.bank), 'seed': plan['seeds'][0],
        'settings': {'batch': plan['batch'], 'accumulate_scored': plan['accumulate_scored'],
                     'length_bucket': plan['length_bucket'], 'span': span,
                     'prediction_weight': prediction_weight, 'variance_weight': variance_weight},
        'common_caps': caps, 'evaluated_cells': cells,
        'limitations': 'All budgets stop at completed optimizer groups. Operation counts are estimates under the recorded dense model, and this replay measures no training wall time or held-out outcomes.',
        'analysis_wall_seconds': time.monotonic() - started,
    }
    if terminal:
        report['terminal_schedule'] = (
            'At the end of the emitted-token schedule, a truncated document stream can leave a shorter '
            'final optimizer group. The separate estimated-operation cap uses the untruncated document '
            'stream and ends at its last full optimizer group.'
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'data', 'bank', 'model_config', 'resource_ledger', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--cap', type=int, default=30_000_000)
    args = parser.parse_args()
    if args.cap <= 0 or args.output.exists():
        parser.error('a positive cap and fresh output file are required')
    report = replay(args)
    with args.output.open('x') as file:
        json.dump(report, file, indent=2)
        file.write('\n')


if __name__ == '__main__':
    main()
