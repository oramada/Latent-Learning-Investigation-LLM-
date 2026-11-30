"""Profile real Stage II-B batches with counted forward and backward FLOPs."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode
from transformers import GPT2Config, GPT2LMHeadModel

from .stage_ii_b_bank import digest
from .stage_ii_b_cost import DenseCost, update_arithmetic
from .stage_ii_b_objective import LatentObjective, collate, ntp_terms, select_view
from .stage_ii_b_replicas import bert_prefix, bert_terms, fresh_replica


def real_batch(path: Path, policy: str, lo: int, hi: int, limit: int, *, eligible_view=None):
    output = []
    has_view = False
    with path.open() as rows:
        for line in rows:
            row = json.loads(line)
            ids = row['token_ids'].get(policy)
            if ids is not None and lo <= len(ids) + 1 <= hi:
                meta = row['sidecar']
                available = eligible_view is None or eligible_view(ids, meta)
                if len(output) == limit - 1 and not (has_view or available):
                    continue
                output.append((ids, meta))
                has_view |= available
                if len(output) == limit:
                    return output
    raise ValueError('too few eligible rows in the requested context-length bucket')


def setup(architecture: str, shape: Path, marker: int, reduced: bool):
    if architecture != 'gpt2':
        return fresh_replica(architecture, shape, marker, smoke=reduced)
    config = GPT2Config.from_json_file(shape)
    config.vocab_size = marker + 5
    if reduced:
        config.n_layer, config.n_embd, config.n_head = 2, 64, 4
    model = GPT2LMHeadModel(config)
    return model, model


def profile(args) -> dict:
    torch.manual_seed(41)
    device = torch.device(args.device)
    marker = json.loads(args.bank.read_text())['marker_ids'][0]
    def eligible_view(ids, meta):
        return select_view(ids, meta, marker, seed=41, epoch=0, length=16) is not None

    examples = real_batch(args.data, args.policy, args.min_length, args.max_length, args.batch,
                          eligible_view=eligible_view)
    model, feature = setup(args.architecture, args.shape, marker, args.reduced)
    implementation = getattr(args, 'attention_implementation', None)
    if implementation is not None:
        model.set_attn_implementation(implementation)
    model.to(device).train()
    latent = LatentObjective(feature).to(device) if args.hybrid else None
    parameters = list(model.parameters())
    if latent is not None:
        parameters.extend(p for p in latent.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(parameters, lr=5e-5, weight_decay=0)
    batch = collate(examples, bos=1, eos=2, record_marker=marker, seed=41, epoch=0,
                    length=16, source_only=False, device=device)
    bert = args.architecture == 'bert'
    if latent is not None and batch.view_rows.numel() == 0:
        raise ValueError('profile batch has no eligible latent targets')

    def update(counter=None):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            if bert:
                base, scored, *_ = bert_terms(model, batch, examples, policy=args.policy, seed=41,
                                              epoch=0, record_marker=marker)
            else:
                base, hidden, _ = ntp_terms(feature, batch)
                scored = sum(len(ids) for ids, _ in examples)
            base_forward = None if counter is None else counter.get_total_flops()
            loss = base
            if latent is not None:
                if bert:
                    predicted, penalty, _ = latent.from_context(batch, bert_prefix(feature, batch))
                else:
                    predicted, penalty, _ = latent(batch, hidden)
                loss = loss + .1 * predicted + .1 * penalty
            all_forward = None if counter is None else counter.get_total_flops()
        loss.backward()
        all_forward_backward = None if counter is None else counter.get_total_flops()
        nn.utils.clip_grad_norm_(parameters, 1)
        optimizer.step()
        if latent is not None:
            latent.update_target(feature, .99)
        return base_forward, all_forward, all_forward_backward, scored

    update()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(args.repeats):
        started = time.perf_counter()
        update()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - started)
    with FlopCounterMode(display=False) as counter:
        base, forward, forward_backward, scored = update(counter)
    operators = {str(operator): count for operator, count in counter.get_flop_counts()['Global'].items()}
    emitted = sum(len(ids) + 1 for ids, _ in examples)
    views = batch.view_rows.numel() if latent is not None else 0
    prefix = int(batch.contexts.max()) + 1 if bert and views else 0
    costs = DenseCost.from_config(args.architecture, model.config).microbatch(
        len(examples), batch.ids.shape[1] if bert else batch.target_mask.shape[1], views, 16, prefix)
    step_arithmetic = update_arithmetic(sum(p.numel() for p in parameters),
                                        0 if latent is None else sum(p.numel() for p in latent.parameters()
                                                                     if not p.requires_grad))
    return {
        'scope': 'engineering profile on a fixed real-text batch',
        'architecture': args.architecture, 'shape_sha256': digest(args.shape),
        'policy': args.policy, 'hybrid': args.hybrid, 'reduced_shape': args.reduced,
        'attention_implementation': model.config._attn_implementation,
        'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device),
        'context_bucket': [args.min_length, args.max_length],
        'dataset_sha256': digest(args.data), 'example_ids': [meta['id'] for _, meta in examples],
        'batch_lengths': [len(ids) + 1 for ids, _ in examples],
        'eligible_view_count': batch.view_rows.numel(),
        'emitted_tokens': emitted, 'scored_targets': scored,
        'ema_forward_tokens': views * 16, 'encoder_prefix_length': prefix,
        'estimated_dense_operations': costs, 'estimated_step_arithmetic': step_arithmetic,
        'relative_dense_total_difference': (sum(costs.values()) - forward_backward) / forward_backward,
        'counted_operations_by_operator': operators,
        'counted_flops': {'base_forward': base, 'additional_forward': forward - base,
                          'backward': forward_backward - forward, 'total_forward_backward': forward_backward},
        'measured_update_seconds': times, 'median_tokens_per_second': emitted / statistics.median(times),
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None,
        'limitations': 'Operation-counter FLOPs omit unsupported kernels and optimizer/EMA arithmetic. Timing includes the optimizer and EMA update and may reflect concurrent work.',
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('architecture', choices=('gpt2', 'smollm2', 'bert'))
    parser.add_argument('shape', type=Path)
    parser.add_argument('bank', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--policy', choices=('O', 'T'), default='T')
    parser.add_argument('--hybrid', action='store_true')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--min-length', type=int, default=1)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--reduced', action='store_true')
    parser.add_argument('--attention-implementation', choices=('eager', 'sdpa'),
                        help='Override attention only to diagnose coverage of the FLOP counter')
    args = parser.parse_args()
    if args.batch < 1 or args.repeats < 1 or not 2 <= args.max_length <= 512 or args.min_length > args.max_length:
        parser.error('invalid profile batch parameters')
    if args.output.exists():
        parser.error('profile already exists')
    result = profile(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as file:
        json.dump(result, file, indent=2)
        file.write('\n')
    print(json.dumps({key: result[key] for key in ('architecture', 'counted_flops', 'median_tokens_per_second')}))


if __name__ == '__main__':
    main()
