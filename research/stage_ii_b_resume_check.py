"""Compare uninterrupted and resumed development paths on a declared device."""

import argparse
import json
import os
import select
import subprocess
import sys
from pathlib import Path


def equal(a, b) -> bool:
    import torch

    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def check(args) -> dict:
    import torch

    args.output.mkdir(parents=True, exist_ok=False)
    settings = [('gpt2', 'ntp', args.gpt2), ('gpt2', 'hybrid', args.gpt2), ('bert', 'hybrid', args.bert)]
    report = {}
    for architecture, objective, configuration in settings:
        label = f'{architecture}-{objective}'
        first = args.output / f'{label}-uninterrupted'
        second = args.output / f'{label}-resumed'
        command = [sys.executable, '-m', 'research.stage_ii_b_train', str(args.data),
                   str(args.bank), str(configuration)]
        if args.accumulation:
            target = '150' if architecture == 'bert' else '1000'
            schedule = ['--tokens', '8000', '--accumulate-scored', target, '--variance-weight', '0',
                        '--checkpoint-at-tokens', '1000', '--checkpoint-at-tokens', '8000']
            interval = '1'
        else:
            schedule = ['--steps', '4']
            interval = '2'
        flags = ['--architecture', architecture, '--policy', 'T', '--objective', objective, *schedule,
                 '--batch', '2', '--checkpoint-every', interval, '--dry-run-size', '--deterministic',
                 '--device', args.device]
        with (args.output / f'{label}.log').open('x') as logfile:
            for destination, extra in ((first, []), (second, ['--stop-after', '2']), (second, ['--resume'])):
                subprocess.run([*command, str(destination), *flags, *extra],
                               stdout=logfile, stderr=subprocess.STDOUT, check=True)
        a, b = [torch.load(p / 'resume.pt', weights_only=True, map_location='cpu') for p in (first, second)]
        if a['step'] <= 2:
            raise ValueError(f'{label} ended before the proposed restart')
        for field in ('step', 'model', 'latent', 'optimizer', 'scheduler', 'cpu_rng', 'cuda_rng', 'units',
                      'stream_sha256', 'view_stream_sha256', 'teacher_stream_sha256', 'milestones', 'operations'):
            if not equal(a[field], b[field]):
                raise ValueError(f'{label} disagrees after resume in {field}')
        report[label] = {'steps': a['step'], 'resumed_from': 2, 'backbone_tensors': len(a['model']),
                         'latent_tensors': len(a['latent'] or {}), 'exact_state': True,
                         'units': a['units'], 'milestones': a['milestones'], 'operations': a['operations']}
        if args.accumulation:
            initial = torch.load(first / 'initial.pt', weights_only=True, map_location='cpu')
            if initial['step'] != 0 or initial['units']['emitted_tokens'] != 0:
                raise ValueError('initial checkpoint stores exposure')
            for item in a['milestones'].values():
                left, right = [torch.load(path / item['file'], weights_only=True, map_location='cpu')
                               for path in (first, second)]
                for field in ('model', 'latent', 'optimizer', 'scheduler', 'stream_sha256',
                              'view_stream_sha256', 'teacher_stream_sha256'):
                    if not equal(left[field], right[field]):
                        raise ValueError(f'{label} differs at token checkpoint {item["file"]}: {field}')
        print(f'{label}: exact state on {args.device}', flush=True)
    result = {'device': args.device, 'scored_accumulation': args.accumulation, 'checks': report}
    (args.output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('bank', type=Path)
    parser.add_argument('gpt2', type=Path)
    parser.add_argument('bert', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--accumulation', action='store_true', help='Check the scored-token accumulation path')
    parser.add_argument('--wait-for-pilot', type=int, help='Wait for this pilot evaluator PID to release its device')
    args = parser.parse_args()
    if args.wait_for_pilot is not None:
        pilot = Path(f'/proc/{args.wait_for_pilot}/cmdline')
        if b'stage-ii-b-pilot-v1/evaluation.log' not in pilot.read_bytes():
            raise ValueError('expected the running Stage II-B pilot evaluation supervisor')
        fd = os.pidfd_open(args.wait_for_pilot)
        try:
            select.select([fd], [], [])
        finally:
            os.close(fd)
    check(args)


if __name__ == '__main__':
    main()
