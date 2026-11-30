"""Compare the development base objectives with the published model classes."""

import argparse
import json
import time
from pathlib import Path

import torch

from .stage_ii_b_bank import digest
from .stage_ii_b_objective import collate, ntp_terms
from .stage_ii_b_profile import real_batch, setup
from .stage_ii_b_replicas import PAD_ID, bert_terms, masked_example


def causal_pair(model, feature, batch):
    candidate, _, _ = ntp_terms(feature, batch)
    labels = torch.full_like(batch.ids, -100)
    labels[:, 1:] = batch.ids[:, 1:].masked_fill(~batch.target_mask, -100)
    reference = model(input_ids=batch.ids, labels=labels, use_cache=False).loss
    return candidate, reference, int(batch.target_mask.sum())


def masked_pair(model, batch, examples, marker, policy, seed):
    candidate, counted, *_ = bert_terms(model, batch, examples, policy=policy, seed=seed,
                                        epoch=0, record_marker=marker)
    inputs = torch.full_like(batch.ids, PAD_ID)
    labels = torch.full_like(inputs, -100)
    attention = torch.zeros_like(inputs)
    for i, (tokens, metadata) in enumerate(examples):
        corrupted, targets = masked_example(policy, tokens, metadata, epoch=0, seed=seed, record_marker=marker)
        length = len(corrupted)
        inputs[i, :length] = torch.tensor(corrupted, device=batch.ids.device)
        labels[i, :length] = torch.tensor(targets, device=batch.ids.device)
        attention[i, :length] = 1
    if counted != int((labels != -100).sum()) or counted == 0:
        raise ValueError('the canonical masked loss saw a different target set')
    reference = model(input_ids=inputs, attention_mask=attention, labels=labels).loss
    return candidate, reference, counted


def audit(args) -> dict:
    started = time.perf_counter()
    device = torch.device(args.device)
    bank = json.loads(args.bank.read_text())
    marker, eos = bank['marker_ids'][0], bank['marker_ids'][-1]
    torch.manual_seed(args.seed)
    model, feature = setup(args.architecture, args.shape, marker, reduced=False)
    model.to(device).eval()
    params = [p for p in model.parameters() if p.requires_grad]
    results = {}
    for policy, lo, hi in [('O', 129, 254), ('T', 257, 384)]:
        examples = real_batch(args.data, policy, lo, hi, 2)
        batch = collate(examples, bos=1, eos=eos, record_marker=marker, seed=args.seed,
                        epoch=0, length=16, source_only=False, device=device)
        if args.architecture == 'bert':
            observed, native, count = masked_pair(model, batch, examples, marker, policy, args.seed)
        else:
            observed, native, count = causal_pair(model, feature, batch)
        torch.testing.assert_close(observed, native, rtol=1e-5, atol=2e-6)
        actual = torch.autograd.grad(observed, params)
        expected = torch.autograd.grad(native, params)
        max_gradient_delta = 0.
        for candidate, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(candidate, reference, rtol=1e-4, atol=3e-6)
            max_gradient_delta = max(max_gradient_delta, float((candidate - reference).abs().max()))
        results[policy] = {'examples': [meta['id'] for _, meta in examples], 'scored_positions': count,
                           'source_lengths': [meta['source_tokens'] for _, meta in examples],
                           'emitted_lengths': [len(tokens) + 1 for tokens, _ in examples],
                           'development_loss': float(observed.detach()), 'native_loss': float(native.detach()),
                           'parameter_tensors_checked': len(params), 'max_gradient_delta': max_gradient_delta}
        del actual, expected, observed, native
    return {'scope': 'Full-size objective parity on pinned real development text with fresh weights and dropout disabled',
            'architecture': args.architecture, 'device': args.device, 'seed': args.seed,
            'model_config_sha256': digest(args.shape), 'dataset_sha256': digest(args.data),
            'parameters': sum(p.numel() for p in params),
            'torch': str(torch.__version__), 'cells': results, 'seconds': time.perf_counter() - started}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('architecture', choices=('gpt2', 'smollm2', 'bert'))
    parser.add_argument('shape', type=Path)
    parser.add_argument('bank', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=4121)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('require a new output path')
    result = audit(args)
    with args.output.open('x') as file:
        json.dump(result, file, indent=2)
        file.write('\n')


if __name__ == '__main__':
    main()
