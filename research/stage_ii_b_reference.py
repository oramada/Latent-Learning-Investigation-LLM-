"""Prepare and launch the pinned BabyLM Strict GPT-2 reference run."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path


def sha256(path: Path) -> str:
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def upstream_checkout(root: Path, name: str, pin: dict) -> Path:
    path = root / name
    if not path.exists():
        subprocess.run(['git', 'clone', '--no-checkout', pin['repo'], str(path)], check=True)
        subprocess.run(['git', 'checkout', '--detach', pin['revision']], cwd=path, check=True)
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=path, text=True).strip()
    if head != pin['revision']:
        raise ValueError(f'unexpected upstream revision for {name}')
    subprocess.run(['git', 'diff', '--exit-code', 'HEAD'], cwd=path, check=True)
    return path / pin['directory']


def inputs(root: Path, upstream: Path, pin: dict) -> tuple[Path, Path, str]:
    corpus = pin['repo'].rsplit('/', 1)[-1]
    return root / 'raw' / corpus, upstream / 'data' / corpus, corpus


def check_raw(raw: Path, expected: dict) -> dict:
    exact = {}
    for name, size in expected.items():
        path = raw / name
        if path.stat().st_size != size:
            raise ValueError(f'published source size differs for {name}')
        exact[name] = {'bytes': size, 'sha256': sha256(path)}
    return exact


def prepare(root: Path, upstream: Path, pin: dict) -> None:
    from huggingface_hub import snapshot_download

    raw, staged, corpus = inputs(root, upstream, pin)
    if staged.exists():
        raise FileExistsError(f'cleaning would overwrite {staged}')
    expected = pin['source_bytes']
    snapshot_download(pin['repo'], repo_type='dataset', revision=pin['revision'],
                      local_dir=raw, allow_patterns=[*expected, 'README.md'])
    check_raw(raw, expected)
    staged.mkdir(parents=True)
    for name in expected:
        shutil.copyfile(raw / name, staged / name)
    env = dict(os.environ, RAYON_NUM_THREADS=os.environ.get('RAYON_NUM_THREADS', '12'))
    for script in ('clean_dataset.py', 'train_tokenizer.py'):
        subprocess.run([sys.executable, '-u', script, corpus], cwd=upstream, env=env, check=True)


def training_manifest(root: Path, upstream: Path, setup: dict) -> dict:
    raw, clean, corpus = inputs(root, upstream, setup['primary_corpus'])
    source = check_raw(raw, setup['primary_corpus']['source_bytes'])
    config_path = upstream / 'configs' / corpus / 'config.json'
    model = json.loads(config_path.read_text())
    if tuple(model[key] for key in ('n_layer', 'n_head', 'n_embd', 'vocab_size')) != (12, 12, 768, 16384):
        raise ValueError('local model configuration differs from pinned tokenizer recipe')
    tokenizer = upstream / 'tokenizers' / corpus / 'tokenizer.json'
    return {
        'setup': setup, 'official_config_sha256': sha256(upstream / 'config.yaml'),
        'raw_sources': source, 'cleaned_sources': {name: sha256(clean / name) for name in source},
        'tokenizer_sha256': sha256(tokenizer), 'model_config_sha256': sha256(config_path),
        'model_config': model,
        'packages': {p: metadata.version(p) for p in (
            'torch', 'numpy', 'pandas', 'transformers', 'tokenizers', 'huggingface-hub', 'wandb',
        )},
        'telemetry': 'disabled',
        'training': 'unmodified pinned upstream training.py from fresh model parameters',
    }


def train(root: Path, upstream: Path, setup: dict) -> None:
    manifest = training_manifest(root, upstream, setup)
    run = setup['reference_run']
    corpus = setup['primary_corpus']['repo'].rsplit('/', 1)[-1]
    base = root / 'reference-experiments'
    experiment = base / run['local_experiment']
    if experiment.exists():
        raise FileExistsError(f'run already exists at {experiment}')
    args = [sys.executable, '-u', 'training.py', '--dataset', corpus,
            '--base_folder', str(base), '--experiment_name', run['local_experiment']]
    for key in ('seed', 'words_per_epoch', 'n_epochs', 'batch_size', 'datapoint_length'):
        args.extend([f'--{key}', str(run[key])])
    with (root / 'reference-launch.json').open('x') as file:
        manifest['arguments'] = args[2:]
        json.dump(manifest, file, indent=2)
        file.write('\n')
    env = dict(os.environ, WANDB_MODE='disabled')
    subprocess.run(args, cwd=upstream, env=env, check=True)


def export_checkpoint(upstream: Path, corpus: str, checkpoint: Path, destination: Path) -> None:
    import torch
    from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

    config = GPT2Config.from_pretrained(upstream / 'configs' / corpus, local_files_only=True)
    model = GPT2LMHeadModel(config)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    tokenizer = AutoTokenizer.from_pretrained(upstream / 'tokenizers' / corpus, local_files_only=True)
    destination.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(destination, safe_serialization=True)
    tokenizer.save_pretrained(destination)
    provenance = {
        'checkpoint_sha256': sha256(checkpoint),
        'weights_sha256': sha256(destination / 'model.safetensors'),
        'parameters': sum(p.numel() for p in model.parameters()),
    }
    (destination / 'source-checkpoint.json').write_text(json.dumps(provenance, indent=2) + '\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'train', 'export'))
    parser.add_argument('setup', type=Path)
    parser.add_argument('artifacts', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--destination', type=Path)
    args = parser.parse_args()
    root = args.artifacts.resolve()
    root.mkdir(parents=True, exist_ok=True)
    setup = json.loads(args.setup.read_text())
    upstream = upstream_checkout(root, 'babylm-baselines', setup['baseline_code'])
    upstream_checkout(root, 'babylm-eval', setup['evaluation_code'])
    if args.action == 'prepare':
        prepare(root, upstream, setup['primary_corpus'])
    elif args.action == 'train':
        train(root, upstream, setup)
    else:
        if args.checkpoint is None or args.destination is None:
            parser.error('export requires --checkpoint and --destination')
        corpus = setup['primary_corpus']['repo'].rsplit('/', 1)[-1]
        export_checkpoint(upstream, corpus, args.checkpoint, args.destination)


if __name__ == '__main__':
    main()
