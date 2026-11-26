"""Evaluate an already locked full study against the separately stored diagnosis labels."""

import argparse
import json
from pathlib import Path

import torch

from .analysis import confirmatory, validate_training
from .corpus import digest, file_hash, write_json
from .diagnosis import (Panel, _model, from_json, frozen_features, label_curve, load_panel)
from .study import ENVIRONMENTS
from .label_savings import summarize as label_savings
from .lexicon import SyntheticTokenizer
from .natural import ORDINARY_ARMS, PhysicsTokenizer, deserialize_diagnosis


def load_reserved(path: Path, hashes: dict, *, physics: bool, decoder=None) -> Panel:
    for name, checksum in hashes.items():
        if file_hash(path / name) != checksum:
            raise ValueError('held-out panel hash mismatch')
    decode = decoder or (deserialize_diagnosis if physics else from_json)
    items = (path / 'items.jsonl').read_text().splitlines()
    labels = (path / 'labels.jsonl').read_text().splitlines()
    if len(items) != len(labels) or not items:
        raise ValueError('incomplete held-out panel')
    ids, cases, pairs = [], [], []
    for item_text, label_text in zip(items, labels):
        item, label = json.loads(item_text), json.loads(label_text)
        if (item['id'] != label['id'] or 'label' in item['case'] or label['case'] not in range(3)
                or (item['rewired'] is None) != (label['rewired'] is None)
                or (label['rewired'] is not None and (label['rewired'] not in range(3)
                                                    or 'label' in item['rewired']))):
            raise ValueError('held-out items and labels are not paired')
        ids.append(item['id'])
        cases.append(decode({**item['case'], 'label': label['case']}))
        if item['rewired'] is not None:
            pairs.append((len(cases) - 1, len(cases)))
            ids.append(item['id'] + '-rewired')
            cases.append(decode({**item['rewired'], 'label': label['rewired']}))
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate case IDs')
    return Panel(tuple(ids), tuple(cases), tuple(pairs))


def audit_environment(plan: dict, root: Path, panels_path: Path, registration_sha: str, *, physics: bool) -> dict:
    """Verify both experiments before opening any held-out panel items or labels."""
    data_key = 'ordinary' if physics else 'synthetic'
    metadata = json.loads((panels_path / 'manifest.json').read_text())['datasets'][data_key]
    corpus = root / plan['training_corpus']
    runs = root / plan['training_runs']
    if (file_hash(corpus / 'manifest.json') != plan['corpus_sha256']
            or metadata['development_manifest_sha256'] != plan['corpus_sha256']):
        raise ValueError('study uses data outside its registered release')
    if digest(metadata['files_sha256']) != plan['panel_sha256']:
        raise ValueError('study panel differs from its registered release')
    arms = list(ORDINARY_ARMS) if physics else list(ORDINARY_ARMS) + ['mechanism']
    if set(arms) != set(plan['training_arm_names']):
        raise ValueError('protocol is missing manuscript treatment arms')
    files = json.loads((corpus / 'manifest.json').read_text())['files_sha256']
    dev_assets = ['tokenizer.json', 'development-labels.jsonl', 'development-validation.jsonl']
    for filename in dev_assets:
        if file_hash(corpus / filename) != files[filename]:
            raise ValueError(f'frozen development artifact changed: {filename}')
    seeds = plan['seeds']
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        raise ValueError('need independent paired blocks')
    budgets = tuple(plan['label_grid'])
    draws = tuple(plan['draws'])
    checkpoints = tuple(plan['checkpoints'])
    if (plan['label_budget'] not in budgets or plan['checkpoint_step'] not in checkpoints
            or checkpoints[0] != 0 or not draws or not 1 / 3 < plan['target_accuracy'] < 1):
        raise ValueError('final readout and checkpoint grid is incomplete')
    train_schedules = validate_training(runs, arms, seeds)
    for seed in seeds:
        for arm in arms:
            manifest = json.loads((runs / f'{seed}-{arm}' / 'run.json').read_text())
            settings = {**plan['training_settings'], 'seed': seed}
            if (manifest['corpus_manifest_sha256'] != plan['corpus_sha256']
                    or manifest['parameter_count'] != plan['parameters'] or manifest['training'] != settings
                    or manifest['arm'] != arm or manifest['purpose'] != f'confirmatory study {registration_sha}'
                    or manifest['profile_sha256'] != digest(plan['profile'])):
                raise ValueError('training manifest differs from the final study registration')
            run = runs / f'{seed}-{arm}'
            with (run / 'training.jsonl').open() as lines:
                logged = {row['step']: row['emitted_tokens'] for line in lines if (row := json.loads(line))}
            for step in checkpoints:
                if not (run / f'checkpoint-{step:06d}.pt').is_file():
                    raise ValueError(f'missing registered checkpoint {step} for {run.name}')
                if step and logged.get(step) != plan['emitted_tokens_by_checkpoint'][str(step)][arm]:
                    raise ValueError(f'wrong exposure at checkpoint {step} for {run.name}')
    return train_schedules


def score_environment(plan: dict, root: Path, panels_path: Path, destination: Path,
                      device: torch.device, *, physics: bool) -> tuple[dict, dict]:
    data_key = 'ordinary' if physics else 'synthetic'
    metadata = json.loads((panels_path / 'manifest.json').read_text())['datasets'][data_key]
    corpus = root / plan['training_corpus']
    runs = root / plan['training_runs']
    arms = plan['training_arm_names']
    seeds, budgets, draws = plan['seeds'], tuple(plan['label_grid']), tuple(plan['draws'])
    checkpoints = plan['checkpoints']
    tokenizer = (PhysicsTokenizer if physics else SyntheticTokenizer)(tuple(
        json.loads((corpus / 'tokenizer.json').read_text())['vocabulary']))
    reserved = load_reserved(panels_path / data_key, metadata['files_sha256'], physics=physics)
    panes = (load_panel(corpus / 'development-labels.jsonl', physics=physics),
             load_panel(corpus / 'development-validation.jsonl', physics=physics), reserved)
    indices = [set(panel.ids) for panel in panes]
    if any(left & right for index, left in enumerate(indices) for right in indices[index + 1:]):
        raise ValueError('readout training, validation, and evaluation IDs overlap')
    final_points = {}
    checkpoint_curves = {}
    readout = dict(budgets=budgets, draws=draws, penalties=tuple(plan['regularization_grid']),
                   target=plan['target_accuracy'], raw=True)
    for seed in seeds:
        final_points[str(seed)] = {}
        checkpoint_curves[str(seed)] = {}
        initialization_curve = None
        for arm in arms:
            run = runs / f'{seed}-{arm}'
            all_results = {}
            for step in checkpoints:
                checkpoint = run / f'checkpoint-{step:06}.pt'
                model, state = _model(run, checkpoint, device)
                expected_tokens = plan['emitted_tokens_by_checkpoint'][str(step)][arm] if step else 0
                if state['step'] != step or state['emitted_tokens'] != expected_tokens:
                    raise ValueError('checkpoint does not match the registered step and token exposure')
                # The blind audit verifies bit-identical initial weights across arms in a block.
                # Reuse the paired readout at initialization with its original label draws.
                reused = step == 0 and initialization_curve is not None
                if reused:
                    result = initialization_curve
                else:
                    features = tuple(frozen_features(model, pane, tokenizer, batch=plan['batch'], device=device) for pane in panes)
                    result = label_curve(panes, features, **readout)
                    if step == 0:
                        initialization_curve = result
                all_results[step] = {'emitted_tokens': state['emitted_tokens'], 'checkpoint_sha256': file_hash(checkpoint),
                                     'diagnosis': result, 'reused_paired_initialization_curve': reused}
                if step == plan['checkpoint_step']:
                    points = {str(repeat['draw_seed']): next(point['accuracy'] for point in repeat['curve']
                                                            if point['labels'] == plan['label_budget'])
                              for repeat in result['draws']}
                    final_points[str(seed)][arm] = points
                    checkpoint_curves[str(seed)][arm] = result
            write_json(destination / f'{data_key}-{seed}-{arm}.json', all_results)
    return {'checkpoint_tokens': plan['checkpoint_tokens'], 'label_budget': plan['label_budget'],
            'panel_sha256': plan['panel_sha256'], 'blocks': final_points}, label_savings(
                checkpoint_curves, grid=budgets, target=plan['target_accuracy'], draws=draws)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--held-out-release', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--cpu-threads', type=int, default=1)
    args = parser.parse_args()
    plan = json.loads(args.registration.read_text())
    manifest_path = args.held_out_release / 'manifest.json'
    if (plan['status'] != 'locked before final evaluation' or file_hash(manifest_path) != plan['held_out_release_sha256']
            or plan['primary_interval'] != 'paired t, 1 - 0.05/6'):
        parser.error('evaluation requires a locked final protocol and matching data release')
    if args.output.exists():
        parser.error('output already exists')
    if set(plan['environments']) != ENVIRONMENTS.keys() or args.cpu_threads < 1:
        parser.error('both registered environments and a positive CPU thread count are required')
    torch.set_num_threads(args.cpu_threads)
    registration_sha = file_hash(args.registration)
    root = args.registration.parent
    schedules = {name: audit_environment(details, root, args.held_out_release, registration_sha,
                                         physics=name == 'ordinary-language')
                 for name, details in plan['environments'].items()}
    args.output.mkdir(parents=True, exist_ok=False)
    sources = ('final_evaluation.py', 'analysis.py', 'diagnosis.py', 'label_savings.py', 'model.py')
    implementation = {name: file_hash(Path(__file__).with_name(name)) for name in sources}
    write_json(args.output / 'training-audit.json', {'registration_sha256': registration_sha, 'schedules': schedules,
                                                     'evaluator_implementation_sha256': implementation,
                                                     'torch_version': str(torch.__version__), 'cpu_threads': args.cpu_threads})
    if args.audit_only:
        return
    device = torch.device(args.device)
    estimate, measured, savings = {}, {}, {}
    for name in ENVIRONMENTS:
        details = plan['environments'][name]
        estimate[name] = {**details, 'blocks': list(map(str, details['seeds'])), 'draws': list(map(str, details['draws']))}
        measured[name], savings[name] = score_environment(details, root, args.held_out_release, args.output,
                                                         device, physics=name == 'ordinary-language')
    write_json(args.output / 'confirmatory-results.json', {'registration_sha256': file_hash(args.registration),
                                                         'results': confirmatory(estimate, measured),
                                                         'training_audits': schedules,
                                                         'secondary_capped_label_savings': savings})
    print(args.output / 'confirmatory-results.json')


if __name__ == '__main__':
    main()
