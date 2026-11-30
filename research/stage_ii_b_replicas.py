"""SmolLM2 and BERT replication adapters using the shared BabyLM token stream."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from transformers import BertConfig, BertForMaskedLM, LlamaConfig, LlamaForCausalLM

from .stage_ii_b_bank import digest
from .stage_ii_b_objective import LatentObjective, collate, ntp_terms

MASK_ID = 4
PAD_ID = 3
REORDERED_POLICIES = {'C', 'T', 'L', 'P'}


class Features(nn.Module):
    def __init__(self, model: nn.Module, causal: bool):
        super().__init__()
        self.model = model
        self.causal = causal

    def forward(self, input_ids, use_cache=False, attention_mask=None):
        if self.causal:
            return self.model(input_ids=input_ids, use_cache=use_cache, attention_mask=attention_mask)
        return self.model(input_ids=input_ids, attention_mask=attention_mask)


def fresh_replica(name: str, path: Path, record_marker: int, *, smoke: bool):
    if name == 'smollm2':
        config = LlamaConfig.from_json_file(path)
        config.bos_token_id, config.eos_token_id, config.pad_token_id = 1, 2, PAD_ID
        if smoke:
            config.hidden_size, config.intermediate_size = 64, 128
            config.num_hidden_layers, config.num_attention_heads, config.num_key_value_heads = 2, 4, 2
            if hasattr(config, 'head_dim'):
                config.head_dim = 16
        config.vocab_size = record_marker + 5
        model = LlamaForCausalLM(config)
        feature = Features(model.model, causal=True)
    elif name == 'bert':
        config = BertConfig.from_json_file(path)
        config.bos_token_id, config.eos_token_id, config.pad_token_id = 1, 2, PAD_ID
        if smoke:
            config.hidden_size, config.intermediate_size = 64, 128
            config.num_hidden_layers, config.num_attention_heads = 2, 4
        config.vocab_size = record_marker + 5
        model = BertForMaskedLM(config)
        feature = Features(model.bert, causal=False)
    else:
        raise ValueError(f'unknown replication architecture {name}')
    proxy = SimpleNamespace(transformer=feature, config=SimpleNamespace(n_embd=config.hidden_size))
    if name == 'smollm2':
        proxy.lm_head = model.lm_head
    return model, proxy


def token_keys(policy: str, tokens: list[int], info: dict):
    source_length = info['source_tokens']
    keys = [('source', i) for i in range(source_length)]
    if policy in REORDERED_POLICIES:
        lengths = {item['id']: item['length'] for item in info['accepted']}
        for sense in info['orders'][policy]:
            keys.extend((sense, i) for i in range(lengths[sense]))
    else:
        keys.extend((policy, i) for i in range(source_length, len(tokens)-1))
    keys.append(('eos', 0))
    if len(keys) != len(tokens):
        raise ValueError('stored block identities do not cover the paired data')
    return keys


def masked_example(policy: str, tokens: list[int], info: dict, *, epoch: int, seed: int,
                   record_marker: int) -> tuple[list[int], list[int]]:
    corrupted = [1, *tokens]
    labels = [-100] * len(corrupted)
    for i, (token, key) in enumerate(zip(tokens, token_keys(policy, tokens, info), strict=True), 1):
        if not 5 <= token < record_marker:
            continue
        material = json.dumps([seed, epoch, info['id'], key], separators=(',', ':')).encode()
        sample = hashlib.blake2b(material, digest_size=16).digest()
        select = int.from_bytes(sample[:8], 'big')
        if 20 * select >= 3 * (1 << 64):
            continue
        labels[i] = token
        replacement = int.from_bytes(sample[8:], 'big')
        if replacement < 8 * (1 << 64) // 10:
            corrupted[i] = MASK_ID
        elif replacement < 9 * (1 << 64) // 10:
            corrupted[i] = 5 + replacement % (record_marker - 5)
    return corrupted, labels


def bert_terms(model, batch, examples, *, policy: str, seed: int, epoch: int,
               record_marker: int):
    width = batch.ids.shape[1]
    inputs, labels, masks = [], [], []
    for tokens, info in examples:
        row, expected = masked_example(policy, tokens, info, epoch=epoch, seed=seed,
                                       record_marker=record_marker)
        diff = width - len(row)
        inputs.append(row + [PAD_ID] * diff)
        labels.append(expected + [-100] * diff)
        masks.append([1] * len(row) + [0] * diff)
    device = batch.ids.device
    logits = model(input_ids=torch.tensor(inputs, device=device),
                   attention_mask=torch.tensor(masks, device=device)).logits
    targets = torch.tensor(labels, device=device)
    count = sum(token != -100 for row in labels for token in row)
    token_loss = F.cross_entropy(logits.float().transpose(1, 2), targets, reduction='none')
    source = F.pad(batch.source_mask, (1, 0), value=False) & (targets != -100)
    auxiliary = ~source & (targets != -100)
    return token_loss.sum() / max(1, count), count, token_loss, source, auxiliary


def bert_prefix(proxy, batch) -> torch.Tensor:
    # One prefix per latent target, padded only to the longest permitted prefix.
    selected = batch.ids[batch.view_rows]
    cut = int(batch.contexts.max()) + 1
    permitted = torch.arange(cut, device=selected.device)[None, :] <= batch.contexts[:, None]
    inputs = selected[:, :cut].masked_fill(~permitted, PAD_ID)
    isolated = proxy.transformer(input_ids=inputs, attention_mask=permitted).last_hidden_state
    return isolated[torch.arange(len(inputs), device=inputs.device), batch.contexts]


def smoke(args) -> dict:
    torch.manual_seed(42)
    device = torch.device(args.device)
    manifest = json.loads(args.bank_manifest.read_text())
    marker = manifest['marker_ids'][0]
    model, feature = fresh_replica(args.architecture, args.configuration, marker, smoke=True)
    model.to(device)
    examples = []
    with args.data.open() as file:
        for line in file:
            row = json.loads(line)
            examples.append((row['token_ids']['T'], row['sidecar']))
            if len(examples) == 3:
                break
    batch = collate(examples, bos=1, eos=2, record_marker=marker, seed=42, epoch=0, length=16,
                    source_only=False, device=device)
    if not batch.view_rows.numel():
        raise ValueError('smoke panel must include a latent target')
    aux = LatentObjective(feature, dimensions=32).to(device)
    if args.architecture == 'bert':
        base_loss, count, *_ = bert_terms(model, batch, examples, policy='T', seed=42,
                                      epoch=0, record_marker=marker)
        prefix = bert_prefix(feature, batch)
        latent, penalty, _ = aux.from_context(batch, prefix)
    else:
        base_loss, hidden, _ = ntp_terms(feature, batch)
        count = batch.target_mask.sum()
        latent, penalty, _ = aux(batch, hidden)
    optimizer = torch.optim.AdamW([*model.parameters(), *(p for p in aux.parameters() if p.requires_grad)], lr=5e-5)
    (base_loss + .1 * latent + .1 * penalty).backward()
    if any(p.grad is not None for p in aux.target_backbone.parameters()):
        raise ValueError('gradient reached the EMA target')
    optimizer.step()
    aux.update_target(feature, .99)
    return {'scope': 'reduced-shape replication smoke, shared BabyLM token stream',
            'architecture': args.architecture, 'upstream_config_sha256': digest(args.configuration),
            'training_data_sha256': digest(args.data), 'seed': 42,
            'base_targets': int(count), 'latent_targets': int(batch.view_rows.numel()),
            'base_loss': float(base_loss.detach()), 'latent_loss': float(latent.detach())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('architecture', choices=('smollm2', 'bert'))
    parser.add_argument('configuration', type=Path)
    parser.add_argument('bank_manifest', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('--device', default='cpu')
    print(json.dumps(smoke(parser.parse_args()), indent=2))


if __name__ == '__main__':
    main()
