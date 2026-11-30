"""Run the locked Stage II-B BERT companion cells on Modal."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import modal


ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT / 'artifacts/stage-ii-b-development-companion-v1/frozen/research'
VOLUME_NAME = 'rse-stage-ii-b-bert-t-hybrid-v1'
SEED = 1783756324
volume = modal.Volume.from_name(VOLUME_NAME)
image = (
    modal.Image.debian_slim(python_version='3.12')
    .apt_install('zstd')
    .pip_install('torch==2.11.0+cu130', extra_index_url='https://download.pytorch.org/whl/cu130')
    .pip_install('transformers==4.57.3')
    .add_local_dir(FROZEN, remote_path='/opt/rse/research', ignore=['**/__pycache__/**'])
)
app = modal.App('rse-stage-ii-b-bert-companion')


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def copy_atomic(source, destination):
    partial = destination.with_suffix('.partial')
    shutil.copyfile(source, partial)
    partial.replace(destination)


def write_json(destination, value):
    partial = destination.with_suffix('.partial')
    partial.write_text(json.dumps(value, indent=2) + '\n')
    partial.replace(destination)


def verify_terminal(folder, expected_initialization, policy='T', objective='hybrid'):
    row = json.loads((folder / 'run.json').read_text())
    if ((row['architecture'], row['policy'], row['objective'], row['seed'])
            != ('bert', policy, objective, SEED)
            or row['initialization_sha256'] != expected_initialization
            or row['requested_budget'] != 100000000
            or not 0 < row['realized_budget'] <= row['requested_budget']
            or row['realized_budget'] != row['units']['emitted_tokens']
            or row['auxiliary_enabled'] != (objective == 'hybrid')
            or (row['units']['ema_forward_tokens'] > 0) != row['auxiliary_enabled']):
        raise ValueError('terminal outputs do not match the locked BERT companion cell')
    expected = {'last.pt': row['checkpoint_sha256'], 'training.jsonl': row['log_sha256'],
                'initial.pt': row['initial_checkpoint_sha256']}
    if set(row['budget_milestones']) != {'10000000', '30000000', '100000000'}:
        raise ValueError('completed cell lacks the three locked resource checkpoints')
    expected.update((item['file'], item['sha256']) for item in row['budget_milestones'].values())
    if any(digest(folder / name) != checksum for name, checksum in expected.items()):
        raise ValueError('completed cell file differs from the training ledger')
    return row


def publish_manifest(destination, metadata):
    metadata['terminal_run_sha256'] = digest(destination / 'run.json')
    write_json(destination / 'cloud-execution.json', metadata)
    manifest = {path.name: {'sha256': digest(path), 'bytes': path.stat().st_size}
                for path in sorted(destination.iterdir())
                if path.is_file() and path.name != 'download-manifest.json'}
    write_json(destination / 'download-manifest.json', manifest)
    volume.commit()


@app.function(image=image, cpu=4, memory=8192, timeout=900, volumes={'/rse': volume})
def recover_ordinary_terminal(training_call_id):
    """Publish the original terminal files alongside the durable checkpoint archive."""
    mount = Path('/rse')
    output = mount / 'companion-output/O-hybrid'
    recovered = output / 'scratch-recovery'
    baseline = json.loads((mount / 'inputs/baseline.json').read_text())
    metadata = json.loads((output / 'cloud-start.json').read_text())
    for name in ('last.pt', 'run.json'):
        copy_atomic(recovered / name, output / name)
    row = verify_terminal(output, baseline['initialization_sha256'], 'O', 'hybrid')
    final = row['budget_milestones']['100000000']
    if (digest(output / 'resume.pt') != final['sha256']
            or row['dataset_sha256'] != metadata['data_sha256']):
        raise ValueError('recovered final BERT files disagree with the durable checkpoint or input')
    metadata.update(training_call_id=training_call_id, recovered_terminal_publication=True)
    publish_manifest(output, metadata)
    return row


@app.function(image=image, gpu='H100!', cpu=6, memory=24576, timeout=8 * 3600,
              volumes={'/rse': volume}, max_containers=2)
def train(policy, objective):
    import torch
    import transformers

    os.environ['OMP_NUM_THREADS'] = '4'
    torch.set_num_threads(4)
    sys.path.insert(0, '/opt/rse')
    from research import stage_ii_b_train as trainer

    start = time.monotonic()
    if (policy, objective) not in {('O', 'hybrid'), ('T', 'ntp')}:
        raise ValueError('cell is outside the remaining BERT training plan')
    arm = f'{policy}-{objective}'
    mount, scratch = Path('/rse'), Path('/tmp/rse-training')
    inputs, durable = mount / 'inputs', mount / 'companion-output' / arm
    scratch.mkdir(exist_ok=True)
    durable.mkdir(parents=True, exist_ok=True)
    local = scratch / arm
    grid = json.loads((inputs / 'grid-identity.json').read_text())
    base = json.loads((inputs / 'baseline.json').read_text())
    plan = grid['configuration']
    if plan['architecture'] != 'bert' or plan['seeds'] != [SEED]:
        raise ValueError('wrong study block uploaded to Modal')
    for filename, expected in [('model.json', grid['model_config_sha256']),
                               ('bank.json', grid['bank_manifest_sha256']),
                               ('baseline-initial.pt', base['initial_checkpoint_sha256'])]:
        if digest(inputs / filename) != expected:
            raise ValueError(f'wrong input bytes: {filename}')
    for name, checksum in grid['implementation_sha256'].items():
        if digest(Path('/opt/rse/research') / name) != checksum:
            raise ValueError(f'cloud training implementation differs: {name}')
    if (torch.__version__ != '2.11.0+cu130' or transformers.__version__ != '4.57.3'
            or 'H100' not in torch.cuda.get_device_name(0)):
        raise ValueError('unexpected GPU or software environment')
    metadata = {
        'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
        'cuda': torch.version.cuda, 'transformers': transformers.__version__,
        'grid_identity_sha256': digest(inputs / 'grid-identity.json'),
        'baseline_run_sha256': digest(inputs / 'baseline.json'),
        'data_sha256': grid['training_data_sha256'],
    }
    handoff = mount / 'handoff' / arm
    resume = json.loads((handoff / 'handoff.json').read_text()) if policy == 'O' else None
    if resume is not None:
        for name, expected in resume['files'].items():
            if digest(handoff / name) != expected:
                raise ValueError(f'cloud handoff differs from the local checkpoint: {name}')
        metadata['local_handoff'] = resume
    print(json.dumps({**metadata, 'cell': arm}), flush=True)
    write_json(durable / 'cloud-start.json', metadata)
    volume.commit()
    if (durable / 'run.json').is_file():
        return verify_terminal(durable, base['initialization_sha256'], policy, objective)

    data = scratch / 'train.jsonl'
    subprocess.run(['zstd', '-d', str(inputs / 'train.jsonl.zst'), '-o', str(data)], check=True)
    if digest(data) != grid['training_data_sha256']:
        raise ValueError('decoded training release does not match the locked grid')
    initial = torch.load(inputs / 'baseline-initial.pt', map_location='cpu', weights_only=True)
    if initial['step'] != 0 or any(initial['units'].values()):
        raise ValueError('paired initial weights contain training progress')
    fresh = trainer.fresh_replica

    def paired_replica(*args, **kwargs):
        backbone, feature = fresh(*args, **kwargs)
        matches = trainer.weights_hash(backbone) == base['initialization_sha256']
        backbone.load_state_dict(initial['model'], strict=True)
        torch.set_rng_state(initial['cpu_rng'])
        if trainer.weights_hash(backbone) != base['initialization_sha256']:
            raise ValueError('paired initial weights do not match the baseline ledger')
        print(f'paired initial weights verified; native CPU initialization match: {matches}', flush=True)
        metadata['native_cpu_initialization_matches'] = matches
        return backbone, feature

    save = trainer.persist_resume

    def checkpoint(path, **state):
        save(path, **state)
        for item in state['milestones'].values():
            archived = durable / item['file']
            if not archived.exists():
                source = path.parent / item['file']
                if not source.exists() and item['step'] == state['step']:
                    source = path
                copy_atomic(source, archived)
        log = local / 'training.jsonl'
        if log.is_file():
            copy_atomic(log, durable / log.name)
        copy_atomic(path, durable / path.name)
        write_json(durable / 'cloud-progress.json', {
            'step': state['step'], 'emitted_tokens': state['units']['emitted_tokens'],
            'training_seconds': state['elapsed'],
        })
        volume.commit()
        print(f"durable checkpoint at update {state['step']} with {state['units']['emitted_tokens']} tokens",
              flush=True)

    flags = ['--architecture', 'bert', '--device', 'cuda', '--tokens', str(plan['budget']['target']),
             '--policy', policy, '--objective', objective, '--seed', str(SEED)]
    for key in ('batch', 'accumulate_scored', 'learning_rate', 'variance_weight', 'checkpoint_every'):
        flags.extend((f'--{key.replace("_", "-")}', str(plan[key])))
    for key in ('deterministic', 'length_bucket'):
        if plan[key]:
            flags.append(f'--{key.replace("_", "-")}')
    for cap in plan['budget']['checkpoint_caps']:
        flags.extend(('--checkpoint-at-budget', str(cap)))
    for eligible_policy in plan['policies']:
        flags.extend(('--eligible', eligible_policy))
    original_inputs = (data, inputs / 'bank.json', inputs / 'model.json')
    if resume is not None:
        # The frozen trainer includes these exact absolute names in the checkpoint identity.
        original_inputs = tuple(Path(resume['launch_arguments'][key]) for key in
                                ('data', 'bank_manifest', 'model_config'))
        for link, destination in zip(original_inputs, (data, inputs / 'bank.json', inputs / 'model.json'),
                                     strict=True):
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(destination)
        if not (durable / 'initial.pt').is_file():
            for name in resume['files']:
                copy_atomic(handoff / name, durable / name)
            volume.commit()
    if (durable / 'initial.pt').is_file():
        local.mkdir()
        for pattern in ('*.pt', 'training*.jsonl'):
            for path in durable.glob(pattern):
                shutil.copyfile(path, local / path.name)
        flags += ['--resume'] if (local / 'resume.pt').is_file() else [
            '--resume-from', str(local / 'initial.pt')]
    trainer.fresh_replica = paired_replica
    trainer.persist_resume = checkpoint
    sys.argv = ['stage_ii_b_train', *map(str, original_inputs), str(local), *flags]
    trainer.main()

    row = verify_terminal(local, base['initialization_sha256'], policy, objective)
    for path in sorted(local.iterdir()):
        if path.name != 'run.json' and path.is_file():
            copy_atomic(path, durable / path.name)
    metadata['container_wall_seconds'] = time.monotonic() - start
    copy_atomic(local / 'run.json', durable / 'run.json')
    publish_manifest(durable, metadata)
    return row
