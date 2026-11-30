"""Complete a development factorial from a verified ordinary-text calibration."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .stage_ii_b_bank import digest
from .stage_ii_b_grid import verify_cell, write_json


def prepare(args) -> Path:
    baseline = args.baseline.resolve(strict=True)
    identity_path = baseline / 'grid-identity.json'
    result_path = baseline / 'grid-results.json'
    identity = json.loads(identity_path.read_text())
    result = json.loads(result_path.read_text())
    ordinary = identity['configuration']
    if (ordinary['policies'], ordinary['objectives'], len(ordinary['seeds'])) != (['O'], ['ntp'], 1):
        raise ValueError('expected a single ordinary baseline')
    if ordinary['budget']['unit'] != 'emitted_tokens' or ordinary.get('source_only'):
        raise ValueError('expected an emitted-token baseline using full documents')
    if (identity['device'] != args.device or identity['training_data_sha256'] != digest(args.data)
            or identity['bank_manifest_sha256'] != digest(args.bank)
            or identity['model_config_sha256'] != digest(args.model_config)
            or result['grid_identity_sha256'] != digest(identity_path)):
        raise ValueError('baseline grid inputs or result identity differ')
    local_implementation = Path(__file__).parent
    for name, expected in identity['implementation_sha256'].items():
        if digest(local_implementation / name) != expected:
            raise ValueError(f'local implementation does not match baseline: {name}')

    eligibility = json.loads(args.eligibility.read_text())
    common = eligibility['contrasts']['primary_OT']
    if (eligibility['training_release_sha256'] != identity['training_data_sha256']
            or set(common['policies']) != {'O', 'T'}
            or common['pooled']['examples'] != eligibility['overall']['examples']):
        raise ValueError('baseline reuse requires identical full-release O and T eligibility')

    seed, = ordinary['seeds']
    cell_path = baseline / f'seed-{seed}' / 'O-ntp'
    row = verify_cell(cell_path, 'O', 'ntp', seed, ordinary['architecture'],
                      identity['training_data_sha256'])
    caps = set(map(str, ordinary['budget'].get('checkpoint_caps', [])))
    if (row != result['cells'][str(seed)]['O-ntp'] or row['auxiliary_enabled']
            or row['eligible_policies'] != ['O'] or row['eligible_examples_in_dataset'] != common['pooled']['examples']
            or row['requested_budget'] != ordinary['budget']['target']
            or row['learning_rate_progress_unit'] != 'emitted_tokens'
            or set(row['budget_milestones']) != caps):
        raise ValueError('ordinary cell does not match the completed baseline ledger')

    plan = {**ordinary, 'policies': ['O', 'T'], 'objectives': ['ntp', 'hybrid'],
            'variance_weight': 0.0,
            'scope': 'Single-block, emitted-token-matched development sensitivity factorial. No held-out evaluations.'}
    provenance = {'baseline_grid_identity_sha256': digest(identity_path),
                  'baseline_grid_results_sha256': digest(result_path),
                  'eligibility_sha256': digest(args.eligibility),
                  'common_document_count': common['pooled']['examples'],
                  'common_document_ids_sha256': common['eligible_id_sha256'],
                  'baseline_run_sha256': digest(cell_path / 'run.json'),
                  'plan': plan}
    seed_dir = args.output / f'seed-{seed}'
    seed_dir.mkdir(parents=True, exist_ok=True)
    reused = seed_dir / 'O-ntp'
    if reused.is_symlink() and reused.resolve(strict=True) == cell_path:
        pass
    else:
        reused.symlink_to(cell_path, target_is_directory=True)
    plan_path = args.output / 'companion-plan.json'
    for path, record in ((plan_path, plan), (args.output / 'baseline-provenance.json', provenance)):
        if path.exists():
            if json.loads(path.read_text()) != record:
                raise ValueError(f'companion-grid provenance changed: {path}')
        else:
            write_json(path, record)
    return plan_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'data', 'bank', 'model_config', 'eligibility', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    plan = prepare(args)
    if not args.prepare_only:
        subprocess.run([sys.executable, '-u', '-m', 'research.stage_ii_b_grid', str(plan),
                        str(args.data), str(args.bank), str(args.model_config), str(args.output),
                        '--device', args.device], check=True)


if __name__ == '__main__':
    main()
