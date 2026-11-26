"""Register and run the independent ordinary-language winner challenge."""

import argparse
import json
import shutil
from pathlib import Path

import torch

from .challenge import ChallengeConfig, register
from .corpus import file_hash, write_json
from .train import Corpus, TrainConfig, model_config, profile, train
from .model import Decoder


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def freeze(data: Path, settings: Path, development: Path, output: Path) -> dict:
    run = read(settings)
    if output.exists():
        raise FileExistsError(output)
    manifest = data / 'data-manifest.json'
    development_metadata = development / 'metadata.json'
    dev = read(development_metadata)
    plan = {'settings_sha256': file_hash(settings), 'data_manifest_sha256': file_hash(manifest),
            'development_evidence_sha256': file_hash(development_metadata), **run}
    config = ChallengeConfig(file_hash(development_metadata), run['abstention'], run['practical_tie'],
                             tuple(run['random_seeds']), run['swap_cap'], run['bootstrap_seed'], run['bootstrap_draws'])
    targets = []
    corpora = []
    storage_bytes = 0
    for name, corpus in read(manifest)['corpora'].items():
        workspace = data / name
        vocab = tuple(read(workspace / 'tokenizer.json')['vocabulary'])
        context = read(workspace / 'configuration.json')['context']
        documents = corpus['documents']
        if run['steps'] * run['batch'] % documents:
            raise ValueError('checkpoint is not common across corpus schedule seeds')
        if file_hash(workspace / 'lexicon.json') != corpus['lexicon_sha256']:
            raise ValueError('predefined world lexicon changed before registration')
        epochs = run['steps'] * run['batch'] // documents
        proxy = Corpus((), '', vocab, context, ())
        arms_count = 7 + len(run['random_seeds'])
        for scale in run['scales']:
            model = Decoder(model_config(proxy, scale))
            params = sum(parameter.numel() for parameter in model.parameters())
            del model
            storage_bytes += params * 8 * arms_count * len(run['seeds'])
            for task, details in corpus['tasks'].items():
                targets.append({'target_id': f'{name}-{scale}-{task}', 'corpus_id': name, 'scale': scale,
                                'label_budget': run['label_budget'],
                                'evaluation': {'environment': 'ordinary-language', 'task_id': task,
                                               'case_format': 'authored-text-v1', 'seeds': run['seeds'],
                                               'label_grid': run['label_grid'], 'draws': run['draws'],
                                               'regularization_grid': run['regularization_grid'],
                                               'target_accuracy': run['target_accuracy'], 'batch': run['inference_batch'],
                                               'parameter_count': params, 'checkpoint_step': run['steps'],
                                               'checkpoint_tokens': epochs * corpus['statistics']['emitted_tokens'],
                                               'panel_files_sha256': details['panel_files_sha256']}})
        corpora.append({**corpus, 'suffix_probe_file': f'{name}/suffix-probe-records.jsonl'})
    plan['estimated_checkpoint_bytes'] = int(storage_bytes * 1.02)
    bundle = {'development_manifest_sha256': config.frozen_development_manifest,
              'splits': {'development': [{'source_groups': dev['source_groups'],
                                          'configuration_families': dev['configuration_families']}],
                         'held_out': corpora},
              'targets': targets, 'run_protocol': plan}
    return register(config, bundle, data, output)


def execute(data: Path, registration: Path, output: Path, device) -> None:
    info = read(registration)
    plan = info['run_protocol']
    if file_hash(data / 'data-manifest.json') != plan['data_manifest_sha256']:
        raise ValueError('challenge data manifest changed')
    output.mkdir(exist_ok=True, parents=True)
    seen = set()
    prepared = []
    for target in info['predictions']:
        corpus_id, scale = target['corpus_id'], target['scale']
        if (corpus_id, scale) in seen:
            continue
        seen.add((corpus_id, scale))
        corpus = Corpus.load_registered(data / corpus_id, registration, corpus_id)
        arm_names = list(info['corpora'][corpus_id]['mean_scores'])
        root = output / corpus_id / str(scale)
        root.mkdir(exist_ok=True, parents=True)
        profile_path = root / 'preflight.json'
        settings = dict(batch=plan['batch'], steps=plan['steps'], checkpoint_every=plan['steps'], warmup_steps=plan['warmup_steps'])
        if not profile_path.is_file():
            measured = profile(corpus, TrainConfig(seed=plan['seeds'][0], **settings), device, 5, 24,
                               blocks=len(plan['seeds']), arms=len(arm_names), scale=scale)
            write_json(profile_path, measured)
        measured = read(profile_path)
        if measured['parameters'] != target['evaluation']['parameter_count']:
            raise ValueError('model scale differs from registration')
        prepared.append((target, corpus, arm_names, root, settings, measured))
    iterations = sum(len(arms) * len(plan['seeds']) for _, _, arms, _, _, _ in prepared)
    preflight = {'registration_sha256': info['registration_sha256'], 'planned_runs': iterations,
                 'estimated_checkpoint_bytes': plan['estimated_checkpoint_bytes'],
                 'aggregate_estimated_parameter_flops': sum(row[-1]['projection']['rough_parameter_flops'] for row in prepared),
                 'aggregate_estimated_training_gpu_hours': sum(row[-1]['projection']['training_gpu_hours'] for row in prepared),
                 'profiles': {f'{target["corpus_id"]}/{target["scale"]}': measured
                              for target, _, _, _, _, measured in prepared}}
    write_json(output / 'preflight-summary.json', preflight)
    for target, corpus, arm_names, root, settings, measured in prepared:
        corpus_id, scale = target['corpus_id'], target['scale']
        for seed in plan['seeds']:
            for arm in arm_names:
                run_path = root / f'{seed}-{arm}'
                if not (run_path / 'result.json').is_file() and shutil.disk_usage(output).free < 2 * 1024**3:
                    raise OSError('challenge run reached the two-GiB storage reserve')
                result = train(corpus, TrainConfig(seed=seed, **settings), device, arm, run_path,
                               preflight=measured, purpose='registered winner prediction challenge',
                               resume=run_path.exists(), scale=scale, archive_weights_only=True)
                if result['emitted_tokens'] != target['evaluation']['checkpoint_tokens']:
                    raise ValueError('registered token count differs from completed run')
                print(f'{corpus_id} {scale} {seed} {arm}: {result["emitted_tokens"]} tokens', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'train'))
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--settings', type=Path)
    parser.add_argument('--development', type=Path)
    parser.add_argument('--runs', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == 'freeze':
        if not args.settings or not args.development:
            parser.error('registration requires frozen settings and development evidence')
        info = freeze(args.data, args.settings, args.development, args.registration.parent)
        print(info['registration_sha256'])
    else:
        if not args.runs:
            parser.error('challenge training requires a run directory')
        execute(args.data, args.registration, args.runs, torch.device('cuda'))


if __name__ == '__main__':
    main()
