"""Freeze the six-contrast study from development evidence and train its paired blocks."""

import argparse
import fcntl
import json
import shutil
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch

from .corpus import ARMS, digest, file_hash, write_json
from .exposure_plan import plan as plan_exposure
from .train import Corpus, TrainConfig, profile, train

ENVIRONMENTS = {'synthetic': 'synthetic', 'ordinary-language': 'ordinary'}


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def arms_for(environment: str) -> list[str]:
    return [arm for arm in ARMS if environment == 'synthetic' or arm != 'mechanism']


def freeze(design_path: Path, artifacts: Path, held_out: Path, output: Path, device) -> None:
    design = read(design_path)
    release_file = held_out / 'manifest.json'
    release = read(release_file)
    # Only the published release metadata is needed at registration.
    decision = {'status': 'locked before final evaluation', 'schema_version': 1,
                'primary_interval': 'paired t, 1 - 0.05/6', 'design': design,
                'design_sha256': file_hash(design_path), 'held_out_release_sha256': file_hash(release_file),
                'environments': {}}
    if set(design['expected_environments']) != ENVIRONMENTS.keys() or len(set(design['seeds'])) != len(design['seeds']):
        raise ValueError('invalid environment set or duplicated seeds')
    # Keep output paths relative to registration for portability within the workspace.
    for name, key in ENVIRONMENTS.items():
        settings = design['expected_environments'][name]
        corpus_path = artifacts / settings['corpus']
        corpus = Corpus.load(corpus_path)
        release_data = release['datasets'][key]
        if release_data['development_manifest_sha256'] != corpus.manifest_id:
            raise ValueError('development corpus differs from published held-out release')
        audit_path = artifacts / settings['shortcut_audit']
        shortcut_max = max(value for mode in read(audit_path)['results'].values()
                           for value in mode['mean_accuracy'].values())
        if not shortcut_max < settings['target_accuracy'] <= 1:
            raise ValueError('label-efficiency target must exceed the development baselines')
        profile_config = TrainConfig(seed=design['seeds'][0], batch=design['training_batch'],
                                     steps=settings['steps'], checkpoint_every=settings['checkpoint_every'],
                                     warmup_steps=design['warmup_steps'])
        exposures = plan_exposure(corpus_path, profile_config.batch, 0, 0, profile_config.steps)
        checkpoints = [0, *range(profile_config.checkpoint_every, profile_config.steps + 1,
                                  profile_config.checkpoint_every)]
        by_step = {point['step']: point['emitted_tokens_by_arm'] for point in exposures['common_exposure_checkpoints']}
        if checkpoints[-1] != profile_config.steps or any(step not in by_step for step in checkpoints[1:]):
            raise ValueError('checkpoints must align across shuffled source schedules')
        arms = arms_for(name)
        if set(corpus.documents[0]) != set(arms):
            raise ValueError('corpus does not contain all registered treatment arms')
        measured = profile(corpus, profile_config, device, 5, 24, blocks=len(design['seeds']),
                           arms=len(arms), scale=design['model_scale'])
        parameters = measured['parameters']
        # FP32 model and AdamW's two FP32 moments. Allow space for archive overhead.
        bytes_per_run = (4 + 12 * (len(checkpoints) - 1)) * parameters
        decision['environments'][name] = {
            'training_corpus': str(corpus_path.resolve().relative_to(output.parent.resolve())),
            'training_runs': f'confirmatory-v1/{key}',
            'corpus_sha256': corpus.manifest_id, 'panel_sha256': digest(release_data['files_sha256']),
            'seeds': design['seeds'], 'draws': design['draws'], 'label_grid': settings['label_grid'],
            'label_budget': design['label_budget'], 'target_accuracy': settings['target_accuracy'],
            'regularization_grid': design['regularization_grid'], 'checkpoints': checkpoints,
            'checkpoint_step': profile_config.steps, 'checkpoint_tokens': by_step[profile_config.steps]['tree'],
            'emitted_tokens_by_checkpoint': by_step, 'batch': design['inference_batch'], 'parameters': parameters,
            'training_arm_names': arms, 'training_settings': asdict(profile_config),
            'shortcut_development_maximum': shortcut_max, 'shortcut_audit_sha256': file_hash(audit_path),
            'profile': measured, 'estimated_checkpoint_bytes': int(bytes_per_run * 1.02) * len(arms) * len(design['seeds']),
        }
    estimated = sum(info['estimated_checkpoint_bytes'] for info in decision['environments'].values())
    decision['estimated_checkpoint_bytes'] = estimated
    if shutil.disk_usage(output.parent).free < estimated + 8 * 1024**3:
        raise OSError('insufficient space for registered checkpoints plus evaluation artifacts')
    decision['registered_at_utc'] = datetime.now(timezone.utc).isoformat()
    # Exclusive creation catches an accidental rerun without replacing the locked plan.
    with output.open('x') as handle:
        json.dump(decision, handle, sort_keys=True, indent=2)
        handle.write('\n')
    print(f'registration {file_hash(output)}', flush=True)


def execute(registration: Path, device) -> None:
    locked = read(registration)
    if locked['status'] != 'locked before final evaluation':
        raise ValueError('expected a locked confirmatory registration')
    registration_sha = file_hash(registration)
    parent = registration.parent
    study_root = parent / 'confirmatory-v1'
    study_root.mkdir(exist_ok=True)
    with (study_root / '.training.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        loaded = {}
        # Load and verify training corpora first, with no held-out data path available.
        for name, details in locked['environments'].items():
            corpus = Corpus.load(parent / details['training_corpus'])
            if corpus.manifest_id != details['corpus_sha256']:
                raise ValueError('locked corpus changed')
            loaded[name] = corpus
        for seed in locked['design']['seeds']:
            for name in ('ordinary-language', 'synthetic'):
                details = locked['environments'][name]
                if seed not in details['seeds']:
                    raise ValueError('common seed list changed after registration')
                settings = TrainConfig(**{**details['training_settings'], 'seed': seed})
                for arm in details['training_arm_names']:
                    path = parent / details['training_runs'] / f'{seed}-{arm}'
                    if file_hash(registration) != registration_sha:
                        raise ValueError('study registration changed during training')
                    if not (path / 'result.json').is_file() and shutil.disk_usage(parent).free < 8 * 1024**3:
                        raise OSError('study has reached its storage reserve')
                    result = train(loaded[name], settings, device, arm, path, preflight=details['profile'],
                                   purpose=f'confirmatory study {registration_sha}', resume=path.exists(),
                                   scale=locked['design']['model_scale'])
                    planned = details['emitted_tokens_by_checkpoint'][str(settings.steps)][arm]
                    if result['emitted_tokens'] != planned:
                        raise ValueError(f'token exposure differed from registration for {path}')
                    print(f'{name} {seed} {arm}: {result["emitted_tokens"]} tokens', flush=True)
        write_json(study_root / 'training-complete.json', {'registration_sha256': registration_sha,
                                                                       'blocks': len(locked['design']['seeds'])})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    register = commands.add_parser('freeze')
    register.add_argument('--design', type=Path, required=True)
    register.add_argument('--artifacts', type=Path, required=True)
    register.add_argument('--held-out', type=Path, required=True)
    job = commands.add_parser('train')
    for command in (register, job):
        command.add_argument('--registration', type=Path, required=True)
        command.add_argument('--device', default='cuda')
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(1)
    if args.command == 'freeze':
        freeze(args.design, args.artifacts, args.held_out, args.registration, device)
    else:
        execute(args.registration, device)


if __name__ == '__main__':
    main()
