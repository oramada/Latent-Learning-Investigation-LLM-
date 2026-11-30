"""Run the frozen Stage II-B development evaluations on a Modal H100."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import modal

from research.stage_ii_b_modal import ROOT, digest, image, volume, write_json, copy_atomic


FROZEN = ROOT / 'artifacts/stage-ii-b-development-companion-evaluations-v1/frozen/research'
app = modal.App('rse-stage-ii-b-bert-evaluation')
evaluation_image = (
    image.add_local_file(ROOT / 'research/stage_ii_b_modal.py', remote_path='/root/research/stage_ii_b_modal.py')
    .add_local_dir(FROZEN, remote_path='/opt/rse-evaluation/research', ignore=['**/__pycache__/**'])
)


@app.function(image=evaluation_image, gpu='H100!', cpu=6, memory=16384, timeout=2 * 3600,
              volumes={'/rse': volume}, max_containers=1)
def evaluate(arm, input_sha256):
    import torch

    volume.reload()
    device = torch.cuda.get_device_name(0)
    if 'H100' not in device:
        raise ValueError('evaluation must use the same H100 device class for every BERT cell')
    mount = Path('/rse')
    inputs = mount / 'evaluation-inputs'
    runs = {
        'O-ntp': inputs / 'O-ntp', 'T-hybrid': mount / 'output',
        'O-hybrid': mount / 'companion-output/O-hybrid',
        'T-ntp': mount / 'companion-output/T-ntp',
    }
    run = runs[arm]
    manifest = inputs / 'input-manifest.json'
    if digest(manifest) != input_sha256:
        raise ValueError('evaluation input manifest changed')
    checksums = json.loads(manifest.read_text())
    if any(digest(inputs / name) != sha256 for name, sha256 in checksums.items()):
        raise ValueError('evaluation input file changed')
    record = json.loads((run / 'run.json').read_text())
    policy, objective = arm.split('-')
    if (record['architecture'], record['policy'], record['objective'], record['requested_budget']) != (
            'bert', policy, objective, 100_000_000):
        raise ValueError('evaluation input has the wrong BERT cell identity')
    env = {**os.environ, 'PYTHONPATH': '/opt/rse-evaluation', 'NVIDIA_TF32_OVERRIDE': '0',
           'OMP_NUM_THREADS': '3', 'MKL_NUM_THREADS': '3'}
    durable = mount / 'evaluation-output' / arm
    durable.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        if arm == 'O-ntp':
            baseline = work / 'baseline'
            baseline.mkdir()
            parts = sorted((run / 'checkpoint-parts').glob('part-*'))
            if not parts:
                raise ValueError('ordinary BERT baseline transfer is incomplete')
            with (baseline / 'last.pt').open('wb') as checkpoint:
                for part in parts:
                    with part.open('rb') as chunk:
                        shutil.copyfileobj(chunk, checkpoint)
            (baseline / 'run.json').symlink_to(run / 'run.json')
            run = baseline
        export = work / 'export'
        commands = [
            ['stage_ii_b_export', run, inputs / 'tokenizer', export],
            ['stage_ii_b_language_eval', export, inputs / 'release', work / 'language.json',
             '--backend', 'masked', '--max-per-source', '16', '--device', 'cuda'],
        ]
        if arm != 'O-ntp':
            commands[0] += ['--budget-checkpoint', '100000000']
        for panel in ('numeric', 'routing'):
            scores = work / f'{panel}.json'
            source = inputs / panel
            commands.extend([
                ['stage_ii_b_task_eval', export, source, scores, '--backend', 'masked',
                 '--groups', '64', '--fit-labels', '32', '--batch', '12', '--device', 'cuda'],
                ['stage_ii_b_gates', inputs / 'gate.json', source / 'development.jsonl', scores,
                 source / 'oracle.json', work / f'{panel}-gate.json',
                 '--simple-control', source / 'shortcut.json'],
            ])
        with (work / 'execution.log').open('w') as log:
            for module, *arguments in commands:
                print(f'{arm} {module}', flush=True)
                try:
                    subprocess.run([sys.executable, '-u', '-m', f'research.{module}',
                                    *map(str, arguments)], env=env, stdout=log,
                                   stderr=subprocess.STDOUT, check=True)
                except subprocess.CalledProcessError:
                    log.flush()
                    print((work / 'execution.log').read_text()[-4000:], flush=True)
                    raise
        copy_atomic(export / 'source-checkpoint.json', work / 'source-checkpoint.json')
        files = {path.name: digest(path) for path in sorted(work.iterdir()) if path.is_file()}
        for name in files:
            copy_atomic(work / name, durable / name)
        summary = {'arm': arm, 'run_sha256': digest(run / 'run.json'), 'files': files,
                   'scoring_device': device, 'torch': str(torch.__version__),
                   'input_manifest_sha256': input_sha256, 'resource_units': record['units'],
                   'gate_passes': {panel: json.loads((work / f'{panel}-gate.json').read_text())[
                       'model_task_gate_pass'] for panel in ('numeric', 'routing')}}
        write_json(durable / 'evaluation-manifest.json', summary)
        volume.commit()
    return summary


@app.function(image=evaluation_image, gpu='H100!', cpu=6, memory=16384, timeout=1800,
              volumes={'/rse': volume}, max_containers=1)
def evaluate_smollm2_ordinary_numeric(input_sha256, run_sha256, checkpoint_sha256):
    """Fill the numerical-panel gap for the reused SmolLM2 ordinary cell."""
    import torch

    volume.reload()
    device = torch.cuda.get_device_name(0)
    if 'H100' not in device:
        raise ValueError('SmolLM2 development evaluation expected an H100')
    mount = Path('/rse')
    inputs = mount / 'smollm2-numeric-inputs'
    panel = mount / 'evaluation-inputs/numeric'
    settings = mount / 'evaluation-inputs/gate.json'
    manifest = inputs / 'input-manifest.json'
    if digest(manifest) != input_sha256:
        raise ValueError('SmolLM2 upload manifest changed')
    checksums = json.loads(manifest.read_text())
    pinned_panels = json.loads((mount / 'evaluation-inputs/input-manifest.json').read_text())
    if (any(digest(inputs / name) != sha for name, sha in checksums.items())
            or any(digest(panel / name) != pinned_panels[f'numeric/{name}'] for name in
                   ('development.jsonl', 'manifest.json', 'oracle.json', 'shortcut.json'))
            or digest(settings) != pinned_panels['gate.json']):
        raise ValueError('SmolLM2 model or frozen numerical panel failed its integrity check')
    run = json.loads((inputs / 'run.json').read_text())
    source = json.loads((inputs / 'export/source-checkpoint.json').read_text())
    identity = (run['architecture'], run['policy'], run['objective'], run['seed'], run['requested_budget'])
    if (identity != ('smollm2', 'O', 'ntp', 464495042, 100_000_000)
            or digest(inputs / 'run.json') != run_sha256 or source['source_run_sha256'] != run_sha256
            or source['source_checkpoint_sha256'] != checkpoint_sha256
            or checkpoint_sha256 != run['budget_milestones']['100000000']['sha256']):
        raise ValueError('export does not come from the locked SmolLM2 terminal checkpoint')
    durable = mount / 'evaluation-output/smollm2/O-ntp'
    durable.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'PYTHONPATH': '/opt/rse-evaluation', 'NVIDIA_TF32_OVERRIDE': '0',
           'OMP_NUM_THREADS': '3', 'MKL_NUM_THREADS': '3'}
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        model = work / 'export'
        shutil.copytree(inputs / 'export', model)
        parts = sorted((inputs / 'checkpoint-parts').glob('part-*'))
        with (model / 'model.safetensors').open('wb') as file:
            for part in parts:
                with part.open('rb') as chunk:
                    shutil.copyfileobj(chunk, file)
        if digest(model / 'model.safetensors') != source['model_sha256']:
            raise ValueError('reassembled SmolLM2 export differs from the original weights')
        scores, decision = work / 'numeric.json', work / 'numeric-gate.json'
        commands = [
            ['stage_ii_b_task_eval', model, panel, scores, '--backend', 'causal', '--groups', '64',
             '--fit-labels', '32', '--batch', '12', '--device', 'cuda'],
            ['stage_ii_b_gates', settings, panel / 'development.jsonl', scores, panel / 'oracle.json',
             decision, '--simple-control', panel / 'shortcut.json'],
        ]
        print(f'Scoring the verified SmolLM2 export on {device}', flush=True)
        with (work / 'execution.log').open('w') as log:
            for module, *args in commands:
                try:
                    subprocess.run([sys.executable, '-u', '-m', f'research.{module}', *map(str, args)],
                                   env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                except subprocess.CalledProcessError:
                    log.flush()
                    print((work / 'execution.log').read_text()[-4000:], flush=True)
                    raise
        copy_atomic(model / 'source-checkpoint.json', work / 'source-checkpoint.json')
        files = {p.name: digest(p) for p in sorted(work.iterdir()) if p.is_file()}
        for name in files:
            copy_atomic(work / name, durable / name)
        summary = {'architecture': 'smollm2', 'arm': 'O-ntp', 'scoring_device': device,
                   'run_sha256': run_sha256, 'checkpoint_sha256': checkpoint_sha256,
                   'input_manifest_sha256': input_sha256, 'files': files,
                   'gate_passes': {'numeric': json.loads(decision.read_text())['model_task_gate_pass']}}
        write_json(durable / 'evaluation-manifest.json', summary)
        volume.commit()
    return summary
