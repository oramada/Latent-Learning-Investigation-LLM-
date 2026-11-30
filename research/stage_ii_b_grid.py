"""Run a configuration-backed, paired Stage II-B development grid."""

import argparse
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

from .stage_ii_b_bank import digest
from .stage_ii_b_target_controls import SHUFFLED, TARGET_CONTROLS
from .stage_ii_b_train import OBJECTIVES, POLICIES


BUDGET_FLAGS = {
    'optimizer_steps': '--steps', 'emitted_tokens': '--tokens', 'source_tokens': '--source-tokens',
    'scored_tokens': '--scored-tokens', 'estimated_operations': '--flops',
}


def write_json(path: Path, data: dict) -> None:
    partial = path.with_suffix('.partial')
    partial.write_text(json.dumps(data, indent=2) + '\n')
    partial.replace(path)


def verify_cell(path: Path, policy: str, objective: str, seed: int, architecture: str,
                data_hash: str) -> dict:
    row = json.loads((path / 'run.json').read_text())
    observed = (row['policy'], row['objective'], row['seed'], row['architecture'], row['dataset_sha256'])
    if observed != (policy, objective, seed, architecture, data_hash):
        raise ValueError(f'grid cell identity mismatch: {path}')
    if row['checkpoint_sha256'] != digest(path / 'last.pt') or row['log_sha256'] != digest(path / 'training.jsonl'):
        raise ValueError(f'grid cell checkpoint or log mismatch: {path}')
    return row


def resume_arguments(destination: Path) -> list[str]:
    if not destination.exists():
        return []
    if (destination / 'resume.pt').is_file():
        return ['--resume']
    if (initial := destination / 'initial.pt').is_file():
        return ['--resume-from', str(initial)]
    raise ValueError(f'incomplete cell has no durable training checkpoint: {destination}')


def run_cell(command: list[str], destination: Path, device: str, retries: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    path = destination.with_suffix('.log')
    for attempt in range(retries + 1):
        extra = resume_arguments(destination)
        with path.open('a') as log:
            log.write(f'\nTraining attempt {attempt + 1}, resume arguments {extra!r}\n')
            log.flush()
            offset = log.tell()
            result = subprocess.run([*command, *extra], stdout=log, stderr=subprocess.STDOUT)
        if result.returncode == 0:
            return
        with path.open('rb') as log:
            log.seek(offset)
            output = log.read().lower()
        allocation_failure = b'cuda' in output and b'out of memory' in output
        if attempt == retries or not device.startswith('cuda') or not allocation_failure:
            raise subprocess.CalledProcessError(result.returncode, result.args)
        print(f'CUDA allocation failure in {destination.name}; retrying the same settings after 60 seconds', flush=True)
        time.sleep(60)


def run_grid(args) -> dict:
    plan = json.loads(args.plan.read_text())
    policies, objectives, seeds = (plan[k] for k in ('policies', 'objectives', 'seeds'))
    if (any(not values or len(set(values)) != len(values) for values in (policies, objectives, seeds))
            or not set(policies) <= set(POLICIES) or not set(objectives) <= set(OBJECTIVES)):
        raise ValueError('grid requires distinct and valid policies, objectives and seeds')
    if SHUFFLED in objectives and len(set(objectives) & {'hybrid', *TARGET_CONTROLS}) > 1 \
            and not plan.get('match_control_views', False):
        raise ValueError('paired shuffle comparisons require the same singleton-view policy')
    budget = plan['budget']
    if budget['target'] <= 0 or budget['unit'] not in BUDGET_FLAGS:
        raise ValueError('grid requires a positive and supported resource cap')
    retries = plan.get('cuda_oom_retries', 0)
    if type(retries) is not int or retries < 0:
        raise ValueError('CUDA retry count must be a nonnegative integer')
    implementation = Path(__file__).parent
    identity = {
        'configuration': plan, 'training_data_sha256': digest(args.data),
        'bank_manifest_sha256': digest(args.bank), 'model_config_sha256': digest(args.model_config),
        'device': args.device, 'implementation_sha256': {name: digest(implementation / name) for name in (
            'stage_ii_b_grid.py', 'stage_ii_b_train.py', 'stage_ii_b_accumulation.py', 'stage_ii_b_cost.py',
            'stage_ii_b_replicas.py', 'stage_ii_b_objective.py', 'stage_ii_b_target_controls.py')},
    }
    manifest = args.output / 'grid-identity.json'
    if manifest.exists():
        if identity != json.loads(manifest.read_text()):
            raise ValueError('existing grid identity differs from the requested run')
    else:
        write_json(manifest, identity)
    cells = {}
    architecture = plan['architecture']
    data_hash = identity['training_data_sha256']
    cross_objective_stream = budget['unit'] != 'estimated_operations'
    common = [sys.executable, '-u', '-m', 'research.stage_ii_b_train', str(args.data), str(args.bank),
              str(args.model_config)]
    flags = ['--architecture', architecture, '--device', args.device, BUDGET_FLAGS[budget['unit']],
             str(budget['target'])]
    for key in ('batch', 'accumulate_scored', 'learning_rate', 'span', 'ema',
                'prediction_weight', 'variance_weight', 'checkpoint_every'):
        if key in plan:
            flags.extend((f'--{key.replace("_", "-")}', str(plan[key])))
    for key in ('deterministic', 'source_only', 'match_control_views', 'length_bucket', 'dry_run_size', 'pilot_size'):
        if plan.get(key, False):
            flags.append(f'--{key.replace("_", "-")}')
    for cap in budget.get('checkpoint_caps', []):
        flags.extend(('--checkpoint-at-budget', str(cap)))
    for policy in policies:
        flags.extend(('--eligible', policy))
    for seed in seeds:
        block = {}
        for policy in policies:
            for objective in objectives:
                label = f'{policy}-{objective}'
                destination = args.output / f'seed-{seed}' / label
                if not (destination / 'run.json').exists():
                    command = [*common, str(destination), *flags, '--policy', policy,
                               '--objective', objective, '--seed', str(seed)]
                    run_cell(command, destination, args.device, retries)
                row = verify_cell(destination, policy, objective, seed, architecture, data_hash)
                if row['requested_budget'] != budget['target'] or row['realized_budget'] > budget['target']:
                    raise ValueError(f'grid cell exceeded its requested resource cap: {destination}')
                block[label] = row
                print(f'verified seed {seed} {label}: {row["realized_budget"]} {budget["unit"]}', flush=True)
        if len({row['initialization_sha256'] for row in block.values()}) != 1:
            raise ValueError(f'backbone initialization differed within paired seed {seed}')
        if cross_objective_stream:
            for policy in policies:
                for name in ('stream_sha256', 'view_stream_sha256'):
                    if len({block[f'{policy}-{objective}'][name] for objective in objectives}) != 1:
                        raise ValueError(f'within-policy {name} differed in seed {seed} policy {policy}')
        if set(objectives) & set(TARGET_CONTROLS):
            for policy in policies:
                paired = [block[f'{policy}-{name}'] for name in objectives if name != 'ntp']
                for key in ('stream_sha256', 'view_stream_sha256', 'units', 'estimated_operations'):
                    if any(row[key] != paired[0][key] for row in paired[1:]):
                        raise ValueError(f'unmatched latent control {key} in seed {seed} policy {policy}')
        cells[str(seed)] = block
    if len({next(iter(block.values()))['initialization_sha256'] for block in cells.values()}) != len(seeds):
        raise ValueError('independent grid seeds produced duplicate initialization')
    result = {'scope': 'Paired Stage II-B development. Held-out tasks are unavailable to this runner.',
              'grid_identity_sha256': digest(manifest), 'cells': cells}
    write_json(args.output / 'grid-results.json', result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('bank', type=Path)
    parser.add_argument('model_config', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'grid.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_grid(args)


if __name__ == '__main__':
    main()
