"""Register and run the locked Stage II-A comparison family."""

import argparse
import fcntl
import hashlib
import json
import time
from collections.abc import Iterator
from dataclasses import asdict
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import torch

from .masked_exposure import posterior, recover
from .stage_ii_a_audit import (
    FINITE_CLASS, FinitePredictor, certificate_report, collect_audit, collect_test,
    fit_finite, population_certificate,
)
from .stage_ii_a_data import Target, read_panel, reference_report
from .stage_ii_a_neural import OBJECTIVES, FrozenPredictor, TrainConfig, train_arm

FAMILIES = ('reference', 'finite', *OBJECTIVES)
SOURCE = ('masked_exposure.py', 'model.py', 'stage_ii_a_audit.py', 'stage_ii_a_data.py',
          'stage_ii_a_neural.py', 'stage_ii_a_run.py')


def checksum(path: Path) -> str:
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def write_json(path: Path, record: dict, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    if exclusive:
        path.hardlink_to(temporary)
        temporary.unlink()
    else:
        temporary.replace(path)


def plan(design: Path, targets: tuple[Target, ...]) -> dict:
    design_record = json.loads(design.read_text())
    if design_record.get('split') != 'held-out':
        raise ValueError('expected the held-out design')
    settings = design_record['run']
    blocks = settings['blocks']
    if (not isinstance(blocks, list) or len(set(blocks)) != len(blocks)
            or len(blocks) < 2 or min(settings['audit_n'], settings['test_n'], settings['finite_n']) < 1
            or not 0 < settings['alpha'] < 1 or not 0 < settings['equivalence_margin'] < 1):
        raise ValueError('invalid locked family or sample sizes')
    if any(t.n < 1 for t in targets):
        raise ValueError('the matched latent arm requires at least one observation')
    training = asdict(TrainConfig(**settings['training']))
    claims = len(blocks) * len(FAMILIES) * sum(6 + len(t.budgets) for t in targets)
    source_dir = Path(__file__).resolve().parent
    return {
        'design_sha256': checksum(design),
        'source_sha256': {name: checksum(source_dir / name) for name in SOURCE},
        'settings': settings, 'training': training, 'families': FAMILIES, 'claims': claims,
        'bounds': ('three one-sided upper bounds per arm and a paired two-sided behavioral '
                   'interval per budget, using a common Bonferroni family'),
        'certification': ('strict directional sign and practical equivalence reported independently; '
                          'abstain when neither property is established'),
        'cohorts': 'fresh IID paired worlds independently keyed by target, block and split',
        'ideal': reference_report(targets),
    }


def work_units(targets: tuple[Target, ...], blocks: list[int],
               directory: Path) -> Iterator[tuple[Target, int, str, Path]]:
    for target in targets:
        for block in blocks:
            for family in FAMILIES:
                yield target, block, family, directory / target.name / f'block-{block}' / family


def ensure_training(target: Target, block: int, family: str, folder: Path,
                    root: int, config: TrainConfig, device: torch.device) -> dict:
    path = folder / 'training.json'
    if path.exists():
        record = json.loads(path.read_text())
        for arm, expected in enumerate(record.get('checkpoint_sha256', [])):
            if checksum(folder / f'arm-{arm}.pt') != expected:
                raise ValueError(f'checkpoint changed for {folder}')
        return record
    checkpoints = [folder / f'arm-{arm}.pt' for arm in range(2)]
    records = []
    for arm, checkpoint in enumerate(checkpoints):
        if checkpoint.exists():
            record = FrozenPredictor(target, checkpoint, device).record
        else:
            partial = checkpoint.with_suffix('.partial')
            if partial.exists():
                partial.unlink()
            record = train_arm(target, root, block, arm, family, config, device, partial)
            partial.replace(checkpoint)
        if ((record['target'], record['block'], record['objective'], record['arm'])
                != (target.name, block, family, arm) or record['config'] != asdict(config)):
            raise ValueError(f'checkpoint belongs to a different training run: {checkpoint}')
        records.append(record)
    if records[0]['initialization_sha256'] != records[1]['initialization_sha256']:
        raise ValueError('unmatched layout initialization')
    result = {'checkpoint_sha256': [checksum(p) for p in checkpoints], 'training': records}
    write_json(path, result)
    return result


def frozen_pair(target: Target, block: int, family: str, folder: Path, root: int,
                settings: dict, device: torch.device):
    if family == 'reference':
        def exact(layout, transcript):
            return posterior(recover(layout, target.q, transcript), target.q)
        return (exact, exact), {}
    if family == 'finite':
        model, record = fit_finite(target, root, settings['finite_n'], block)
        write_json(folder / 'fit.json', record)

        def fitted(layout, transcript):
            return model(layout, transcript, target.q)
        return (fitted, fitted), {'fit_sha256': checksum(folder / 'fit.json')}
    record = json.loads((folder / 'training.json').read_text())
    paths = [folder / f'arm-{arm}.pt' for arm in range(2)]
    if [checksum(path) for path in paths] != record['checkpoint_sha256']:
        raise ValueError(f'checkpoint changed for {folder}')
    return tuple(FrozenPredictor(target, path, device) for path in paths), {
        'checkpoint_sha256': record['checkpoint_sha256'],
        'training_record_sha256': checksum(folder / 'training.json'),
    }


def check_matched_objectives(targets: tuple[Target, ...], blocks: list[int], directory: Path) -> None:
    for target in targets:
        for block in blocks:
            records = []
            for family in OBJECTIVES:
                file = directory / target.name / f'block-{block}' / family / 'training.json'
                records.extend(json.loads(file.read_text())['training'])
            matching = ('initialization_sha256', 'transcript_tokens', 'paired_training_libraries',
                        'supervised_coordinate_codes', 'steps')
            if any(len({row[field] for row in records}) != 1 for field in matching):
                raise ValueError(f'unmatched objective training for {target.name} block {block}')


def execute(directory: Path, targets: tuple[Target, ...], root: int, registration: dict,
            device: torch.device) -> None:
    settings = registration['settings']
    blocks = settings['blocks']
    claims = registration['claims']
    config = TrainConfig(**registration['training'])
    for target, block, family, folder in work_units(targets, blocks, directory):
        if family in OBJECTIVES:
            ensure_training(target, block, family, folder, root, config, device)
        if family == OBJECTIVES[-1]:
            print(f'trained {target.name} block {block}', flush=True)
    check_matched_objectives(targets, blocks, directory)
    for target, block, family, folder in work_units(targets, blocks, directory):
        audit_file = folder / 'audit.json'
        if audit_file.exists():
            continue
        predictors, provenance = frozen_pair(target, block, family, folder, root, settings, device)
        start = time.perf_counter()
        audit = collect_audit(target, predictors, root, 'audit', settings['audit_n'], block,
                              claims, settings['alpha'])
        report = certificate_report(target, audit, settings['equivalence_margin'])
        if family in ('reference', 'finite'):
            model = FinitePredictor(None, Fraction(1))
            if family == 'finite':
                model = FINITE_CLASS[json.loads((folder / 'fit.json').read_text())['selected']]
            report['exact_population_certificate'] = population_certificate(
                target, model, settings['equivalence_margin'])
        write_json(audit_file, {**report, 'predictor': provenance,
                               'audit_seconds': time.perf_counter() - start})
        if family == OBJECTIVES[-1]:
            print(f'audited {target.name} block {block}', flush=True)
    audit_hashes = {str(folder.relative_to(directory)): checksum(folder / 'audit.json')
                    for _, _, _, folder in work_units(targets, blocks, directory)}
    frozen_path = directory / 'pretest-audit-sha256.json'
    if frozen_path.exists() and json.loads(frozen_path.read_text()) != audit_hashes:
        raise ValueError('audit differs from the frozen pretest manifest')
    if not frozen_path.exists():
        write_json(frozen_path, audit_hashes)
    for target, block, family, folder in work_units(targets, blocks, directory):
        if (folder / 'test.json').exists():
            continue
        predictors, provenance = frozen_pair(target, block, family, folder, root, settings, device)
        audit = json.loads((folder / 'audit.json').read_text())
        if audit['predictor'] != provenance:
            raise ValueError(f'test predictor differs from the audited predictor: {folder}')
        start = time.perf_counter()
        partial = folder / 'test-traces-partial.jsonl.gz'
        partial.unlink(missing_ok=True)
        actual = collect_test(target, predictors, root, 'test', settings['test_n'], block, claims,
                              settings['alpha'], partial)
        trace = folder / 'test-traces.jsonl.gz'
        partial.replace(trace)
        write_json(folder / 'test.json', {'test': actual, 'traces_sha256': checksum(trace),
                                         'test_seconds': time.perf_counter() - start})
        if family == OBJECTIVES[-1]:
            print(f'tested {target.name} block {block}', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('register', 'execute'))
    parser.add_argument('design', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    root, targets = read_panel(args.design)
    registration = plan(args.design, targets)
    registration['execution_runtime'] = {
        'torch': str(torch.__version__), 'torch_cuda_build': torch.version.cuda, 'device': args.device,
    }
    frozen = args.output / 'registration.json'
    if args.action == 'register':
        args.output.mkdir(parents=True, exist_ok=False)
        registration['registered_at_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(frozen, registration, exclusive=True)
    else:
        stored = json.loads(frozen.read_text())
        registration['registered_at_utc'] = stored['registered_at_utc']
        if stored != json.loads(json.dumps(registration)):
            raise ValueError('code, design or settings differ from preregistration')
        with (args.output / 'execution.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute(args.output, targets, root, registration, torch.device(args.device))


if __name__ == '__main__':
    main()
