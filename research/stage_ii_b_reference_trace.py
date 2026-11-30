"""Verify completed epochs and resource counts from the pinned BabyLM training run."""

import argparse
import json
import math
from pathlib import Path
import re

import torch

from .stage_ii_b_bank import digest


LOSS = re.compile(r'Epoch (\d+); train loss: (\S+)')
FINISH = re.compile(r'100%\|[^|]+\|\s*(\d+)/(\d+) \[([\d:]+)<00:00,')


def progress_epochs(log: Path, updates: int) -> list[tuple[float, int]]:
    epochs = []
    elapsed = None
    with log.open() as lines:
        for line in lines:
            finish = FINISH.match(line)
            if finish and int(finish[1]) == int(finish[2]) == updates:
                elapsed = sum(int(component) * 60 ** i for i, component in
                              enumerate(reversed(finish[3].split(':'))))
            loss = LOSS.fullmatch(line.strip())
            if loss:
                number, value = int(loss[1]), float(loss[2])
                if elapsed is None or number != len(epochs) or not math.isfinite(value):
                    raise ValueError('missing or mismatched epoch progress in the pinned reference log')
                epochs.append((value, elapsed))
                elapsed = None
    return epochs


def verify(experiment: Path, log: Path, exposure: dict, count: int) -> dict:
    per_epoch = exposure['per_epoch']
    updates = per_epoch['optimizer_steps']
    logged = progress_epochs(log, updates)
    if not 1 <= count <= exposure['epochs_requested'] or len(logged) < count:
        raise ValueError('the requested run prefix has no complete progress record')
    results = []
    for epoch, (loss, seconds) in enumerate(logged[:count]):
        metrics = experiment / 'logging' / f'epoch_{epoch}_metrics.pth'
        checkpoint = experiment / 'checkpoints' / f'epoch_{epoch}'
        scheduler, model = (checkpoint / f'latest_{kind}.pt' for kind in ('scheduler', 'student'))
        actual = torch.load(scheduler, map_location='cpu', weights_only=True)['last_epoch']
        measured = torch.load(metrics, map_location='cpu', weights_only=True)['loss']
        if actual != (epoch + 1) * updates or float(measured) != loss:
            raise ValueError(f'training epoch {epoch} does not match the pinned schedule and metric')
        results.append({'epoch_zero_based': epoch, 'cumulative_optimizer_updates': actual,
                        'mean_training_loss_nats': loss, 'progress_bar_wall_seconds': seconds,
                        'epoch_metrics_sha256': digest(metrics), 'epoch_scheduler_sha256': digest(scheduler),
                        'epoch_backbone_sha256': digest(model)})
    totals = {key: per_epoch[key] * count for key in ('optimizer_steps', 'content_tokens',
                                                      'emitted_tokens_including_bos_eos',
                                                      'scored_positions_including_eos')}
    totals['progress_bar_wall_seconds'] = sum(row['progress_bar_wall_seconds'] for row in results)
    return {'scope': 'Completed BabyLM reference epoch prefix, verified against upstream logs and states.',
            'completed_epochs': count, 'requested_epochs': exposure['epochs_requested'],
            'totals': totals, 'epochs': results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('experiment', 'log', 'exposure', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--epochs', type=int, required=True)
    args = parser.parse_args()
    report = verify(args.experiment, args.log, json.loads(args.exposure.read_text()), args.epochs)
    report['exposure_sha256'] = digest(args.exposure)
    temporary = args.output.with_suffix('.partial')
    temporary.write_text(json.dumps(report, indent=2) + '\n')
    temporary.replace(args.output)


if __name__ == '__main__':
    main()
