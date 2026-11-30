"""Compute plain-language NLL on a hashed Stage II-B development split."""

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

from .stage_ii_b_bank import ADDED_MARKERS, digest
from .stage_ii_b_replicas import PAD_ID, masked_example


def examples(path: Path, max_per_source: int | None, *, masked: bool = False):
    seen = Counter()
    with path.open() as file:
        for line in file:
            row = json.loads(line)
            info = row['sidecar']
            if max_per_source is not None and seen[info['source']] >= max_per_source:
                continue
            plain = row['token_ids']['O']
            if info['source_tokens'] != len(plain) - 1:
                raise ValueError('plain-language evaluation requires source tokens and one EOS')
            seen[info['source']] += 1
            if masked:
                yield plain, info
            else:
                yield plain[:-1], info['source']


def score(model, stream, *, batch_size: int, device: torch.device) -> tuple[dict, int, int]:
    bos, eos = model.config.bos_token_id, model.config.eos_token_id
    if not isinstance(bos, int) or not isinstance(eos, int):
        raise ValueError('the language model requires integer BOS and EOS IDs')
    totals = defaultdict(lambda: {'loss': 0.0, 'tokens': 0, 'examples': 0})
    padded = 0
    batches = 0
    with torch.inference_mode():
        while batch := list(islice(stream, batch_size)):
            width = max(len(tokens) for tokens, _ in batch)
            inputs = torch.tensor([[bos, *tokens[:-1], *([eos] * (width - len(tokens)))]
                                   for tokens, _ in batch], device=device)
            targets = torch.tensor([[*tokens, *([eos] * (width - len(tokens)))]
                                    for tokens, _ in batch], device=device)
            mask = torch.tensor([[True] * len(tokens) + [False] * (width - len(tokens))
                                 for tokens, _ in batch], device=device)
            logits = model(input_ids=inputs, use_cache=False).logits
            losses = F.cross_entropy(logits.float().transpose(1, 2), targets, reduction='none')
            results = (losses * mask).sum(dim=1).cpu().tolist()
            for (tokens, source), value in zip(batch, results, strict=True):
                totals[source]['loss'] += value
                totals[source]['tokens'] += len(tokens)
                totals[source]['examples'] += 1
            padded += mask.numel() - int(mask.sum())
            batches += 1
    return totals, padded, batches


def score_masked(model, stream, *, batch_size: int, device: torch.device,
                 marker: int, seed: int) -> tuple[dict, int, int]:
    totals = defaultdict(lambda: {'loss': 0., 'tokens': 0, 'examples': 0, 'source_input_tokens': 0})
    padded = batches = 0
    with torch.inference_mode():
        while batch := list(islice(stream, batch_size)):
            width = max(len(tokens) + 1 for tokens, _ in batch)
            inputs, labels, attention = [], [], []
            for tokens, meta in batch:
                corrupted, expected = masked_example('O', tokens, meta, epoch=0, seed=seed, record_marker=marker)
                tail = width - len(corrupted)
                inputs.append(corrupted + [PAD_ID] * tail)
                labels.append(expected + [-100] * tail)
                attention.append([1] * len(corrupted) + [0] * tail)
                padded += tail
            logits = model(input_ids=torch.tensor(inputs, device=device),
                           attention_mask=torch.tensor(attention, device=device)).logits
            targets = torch.tensor(labels, device=device)
            losses = F.cross_entropy(logits.float().transpose(1, 2), targets, reduction='none').sum(dim=1)
            for (_, meta), value, count in zip(batch, losses.tolist(), (targets != -100).sum(dim=1).tolist(), strict=True):
                row = totals[meta['source']]
                row['loss'] += value
                row['tokens'] += count
                row['examples'] += 1
                row['source_input_tokens'] += meta['source_tokens']
            batches += 1
    return totals, padded, batches


def evaluate(args) -> dict:
    dataset = args.release / 'development.jsonl'
    manifest = json.loads((args.release / 'manifest.json').read_text())
    dataset_hash = digest(dataset)
    if dataset_hash != manifest['splits']['development']['sha256']:
        raise ValueError('development source bytes differ from the release manifest')
    start = time.perf_counter()
    device = torch.device(args.device)
    masked = getattr(args, 'backend', 'causal') == 'masked'
    model_class = AutoModelForMaskedLM if masked else AutoModelForCausalLM
    model = model_class.from_pretrained(args.model, local_files_only=True)
    model.to(device).eval()
    stream = examples(dataset, args.max_per_source, masked=masked)
    if masked:
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        marker = tokenizer.convert_tokens_to_ids(ADDED_MARKERS[0])
        if marker != model.config.vocab_size - len(ADDED_MARKERS) or tokenizer.pad_token_id != PAD_ID:
            raise ValueError('masked evaluation requires the shared Stage II-B tokenizer and record marker')
        totals, padded, batch_count = score_masked(model, stream, batch_size=args.batch, device=device,
                                                  marker=marker, seed=args.mask_seed)
    else:
        totals, padded, batch_count = score(model, stream, batch_size=args.batch, device=device)
    if not totals or any(row['tokens'] == 0 for row in totals.values()):
        raise ValueError('every retained development source must have scored tokens')
    loss_sum = sum(row['loss'] for row in totals.values())
    tokens = sum(row['tokens'] for row in totals.values())
    token_nll = loss_sum / tokens
    nll_key = 'nats_per_masked_source_token' if masked else 'nats_per_source_token'
    perplexity_key = 'masked_target_perplexity' if masked else 'perplexity'
    by_source = {}
    for domain, row in sorted(totals.items()):
        mean = row['loss'] / row['tokens']
        by_source[domain] = {**row, nll_key: mean, perplexity_key: math.exp(mean)}
    mean = sum(row[nll_key] for row in by_source.values()) / len(by_source)
    outcome = ({'mask_seed': args.mask_seed, 'masked_source_tokens': tokens,
                'source_input_tokens': sum(row['source_input_tokens'] for row in totals.values()),
                'overall_nats_per_masked_source_token': token_nll, 'overall_masked_target_perplexity': math.exp(token_nll),
                'source_macro_nats_per_masked_token': mean} if masked else
               {'source_tokens': tokens, 'overall_nats_per_source_token': token_nll,
                'overall_perplexity': math.exp(token_nll), 'source_macro_nats_per_token': mean})
    return {
        'scope': 'Stage II-B plain-language development, independent of confirmatory tasks',
        'dataset_sha256': dataset_hash,
        'model_config_sha256': digest(args.model / 'config.json'),
        'weights_sha256': digest(args.model / 'model.safetensors'),
        'cuda': str(torch.version.cuda), 'backend': 'masked' if masked else 'causal',
        'device': str(device), 'batches': batch_count, 'padding_positions': padded,
        'max_per_source': args.max_per_source,
        **outcome,
        'by_source': by_source, 'wall_seconds': time.perf_counter() - start,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('release', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--max-per-source', type=int)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--backend', choices=('causal', 'masked'), default='causal')
    parser.add_argument('--mask-seed', type=int, default=137)
    args = parser.parse_args()
    if args.batch < 1 or args.max_per_source is not None and args.max_per_source < 1:
        parser.error('positive sample and batch counts required')
    if args.output.exists():
        parser.error('an evaluation already exists at that output')
    result = evaluate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as file:
        json.dump(result, file, indent=2)
        file.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
