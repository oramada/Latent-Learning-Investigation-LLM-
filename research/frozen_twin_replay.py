"""Rescore the released checkpoints."""

import argparse
import json

from .corpus import file_hash
from .frozen_prior_ordered import ROOT


def run(key, panel, target, device):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    from .frozen_learner import Learner
    from .frozen_twin_eval import evaluate

    plan = json.loads((ROOT / 'confirmation-assay' / 'run_protocol.json').read_text())
    spec = plan['checkpoints'][key]
    weights = ROOT / 'reproduction' / 'checkpoints' / f'{key}.pt'
    if file_hash(weights) != spec['checkpoint_sha256']:
        raise ValueError(f'Checkpoint hash mismatch for {key}')
    for source, expected in plan['source_hashes'].items():
        if file_hash(ROOT.parents[1] / 'research' / source) != expected:
            raise ValueError(f'Sealed scoring source changed: {source}')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    model = Learner(spec['domain'], **spec['settings']).to(device).eval()
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    torch.manual_seed(spec['seed'])
    random = Learner(spec['domain'], **spec['settings']).to(device).eval()

    def load(role):
        entry = plan['data'][f"{spec['domain']}-{role}"]
        path = ROOT / 'panels' / entry['file']
        if file_hash(path) != entry['sha256']:
            raise ValueError(f'Panel hash mismatch: {path}')
        with path.open() as handle:
            return list(map(json.loads, handle))

    predictions, seconds = evaluate(model, load('fit'), load(panel), random,
                                    plan['wordings'][panel], plan['budgets'], spec['seed'],
                                    repair_panel=panel == 'repair-test')
    fields = sorted({field for row in predictions for field in row})
    columns = [{field:row.get(field) for field in fields} | {'dataset':panel} for row in predictions]
    pq.write_table(pa.Table.from_pylist(columns), target, compression='zstd')
    print(f'{len(columns)} rows in {seconds:.2f}s · {file_hash(target)}')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('checkpoint')
    cli.add_argument('panel', choices=('test','repair-test'))
    cli.add_argument('target')
    cli.add_argument('--device', default='cuda')
    args = cli.parse_args()
    run(args.checkpoint, args.panel, args.target, args.device)
