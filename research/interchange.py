"""Synthetic factual competence, balanced swap panels, and causal interchange."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random

import torch
from torch import nn
from torch.nn import functional as F

from .corpus import digest, file_hash, write_json
from .diagnosis import _model, load_panel
from .lexicon import SyntheticTokenizer
from .model import Decoder
from .synthetic import ALPHABET, ROLE_NAMES, RULES, Device, Table, primitive_observations


@torch.inference_mode()
def answer(model: Decoder, prompts: torch.Tensor, answer_ids: torch.Tensor, *, batch: int) -> torch.Tensor:
    rows = []
    for chunk in prompts.split(batch):
        with torch.autocast(chunk.device.type, dtype=torch.bfloat16, enabled=chunk.is_cuda):
            logits = model(chunk)[:, -1, :].index_select(-1, answer_ids)
        rows.append(logits.argmax(-1).cpu())
    return torch.cat(rows)


def _prompt(device: Device, role: str = 'root', *, swap_marker: bool = False) -> tuple[str, str]:
    if not swap_marker:
        return device.describe(role), ''
    context = device.describe().rsplit(' The queried value is ', maxsplit=1)[0]
    return f'{context} The {ROLE_NAMES["a"]} stage.', f' The queried value is {ROLE_NAMES[role]}:'


def encode_devices(devices, tokenizer: SyntheticTokenizer, device: torch.device, *,
                   role: str = 'root', swap_marker: bool = False) -> tuple[torch.Tensor, int]:
    pairs = [_prompt(item, role, swap_marker=swap_marker) for item in devices]
    prefixes = [tokenizer.encode(prefix) for prefix, _ in pairs]
    positions = {len(row) - 1 for row in prefixes}
    if len(positions) != 1:
        raise ValueError('the synthetic interchange panel requires a common marker position')
    rows = [prefix + tokenizer.encode(suffix) for prefix, (_, suffix) in zip(prefixes, pairs)]
    return torch.tensor(rows, dtype=torch.long, device=device), positions.pop()


def factual(model: Decoder, tokenizer: SyntheticTokenizer, devices, library: tuple[Table, ...], *,
            batch: int, device: torch.device) -> dict:
    answer_ids = torch.tensor([tokenizer.encode(str(value))[0] for value in ALPHABET], device=device)
    primitives = [text.rsplit(' ', 1) for _, text in primitive_observations(library)]
    isolated = torch.tensor([tokenizer.encode(prompt) for prompt, _ in primitives], device=device)
    isolated_outcomes = torch.tensor([int(outcome.rstrip('.')) for _, outcome in primitives])
    pred = answer(model, isolated, answer_ids, batch=batch)
    results = {'primitives': {'cases': len(pred), 'accuracy': (pred == isolated_outcomes).float().mean().item()}}
    for name, role, marker in (('held_out_composition', 'root', False), ('intermediate', 'a', False),
                               ('swap_prompt_factual', 'root', True)):
        prompts, _ = encode_devices(devices, tokenizer, device, role=role, swap_marker=marker)
        preds = answer(model, prompts, answer_ids, batch=batch)
        wants = torch.tensor([item.state(library)[role] for item in devices])
        results[name] = {'cases': len(wants), 'accuracy': (wants == preds).float().mean().item()}
    return results


@dataclass(frozen=True)
class SwapPanel:
    bases: tuple[Device, ...]
    donors: tuple[Device, ...]
    role: str = 'a'


def balanced_panel(devices: tuple[Device, ...], library: tuple[Table, ...], seed: int, *,
                   donors_per_value: int = 2) -> SwapPanel:
    shuffled = list(dict.fromkeys(devices))
    Random(seed).shuffle(shuffled)
    base_buckets = defaultdict(list)
    for item in shuffled:
        base_buckets[(item.motif[0], item.state(library)['b'])].append(item)
    if set(base_buckets) != set(product(RULES, ALPHABET)):
        raise ValueError('source panel cannot balance the other root input within every root primitive')
    bases = tuple(base_buckets[key][0] for key in sorted(base_buckets))
    excluded = set(bases)
    donor_buckets = defaultdict(list)
    for item in shuffled:
        if item not in excluded:
            donor_buckets[item.state(library)['a']].append(item)
    if min(len(donor_buckets[item]) for item in ALPHABET) < donors_per_value:
        raise ValueError('source panel cannot balance donor values')
    donors = tuple(item for value in ALPHABET for item in donor_buckets[value][:donors_per_value])
    return SwapPanel(bases, donors)


def references(panel: SwapPanel, library: tuple[Table, ...]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    if panel.role != 'a':
        raise ValueError('this panel balances the sibling of the designated left root child')
    bases = [base.state(library) for base in panel.bases]
    donors = [donor.state(library) for donor in panel.donors]
    distribution = Counter(state['a'] for state in donors)
    by_primitive = defaultdict(Counter)
    for original, state in zip(panel.bases, bases):
        by_primitive[original.motif[0]][state['b']] += 1
    if (set(distribution) != set(ALPHABET) or len(set(distribution.values())) != 1
            or set(by_primitive) != set(RULES)
            or any(set(counts) != set(ALPHABET) or len(set(counts.values())) != 1 for counts in by_primitive.values())):
        raise AssertionError('product-panel chance assumptions fail')
    targets = torch.tensor([[base.state(library, intervene=('a', donor['a']))['root'] for donor in donors]
                            for base in panel.bases])
    base_outcomes = torch.tensor([state['root'] for state in bases])
    donor_outcomes = torch.tensor([state['root'] for state in donors])
    stats = {'donor_value_counts': dict(distribution), 'other_root_input_by_rule': dict(by_primitive),
             'bases': len(bases), 'donors': len(donors), 'crossed_pairs': targets.numel()}
    return targets, base_outcomes, donor_outcomes, stats


def chance(targets: torch.Tensor, mask: torch.Tensor) -> dict:
    count = int(mask.sum())
    if count == 0:
        return {'pairs': 0, 'constant': None, 'base_only': None, 'donor_only': None}
    def majority(values):
        return torch.bincount(values, minlength=len(ALPHABET)).max().item()
    return {'pairs': count, 'constant': majority(targets[mask]) / count,
            'base_only': sum(majority(row[keep]) for row, keep in zip(targets, mask)) / count,
            'donor_only': sum(majority(row[keep]) for row, keep in zip(targets.T, mask.T)) / count}


class Interchange:
    def __init__(self, model: Decoder, tokenizer: SyntheticTokenizer, panel: SwapPanel, library: tuple[Table, ...],
                 layer: int, device: torch.device):
        self.model = model
        self.layer = layer
        self.device = device
        self.base, self.marker = encode_devices(panel.bases, tokenizer, device, swap_marker=True)
        self.donor, donor_marker = encode_devices(panel.donors, tokenizer, device, swap_marker=True)
        if self.marker != donor_marker or not 0 <= layer < model.config.layers - 1:
            raise ValueError('patch needs an aligned marker and a downstream layer')
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            self.states = model.residual(self.donor, through=layer)[:, self.marker].float()
        self.targets, self.base_outcomes, self.donor_outcomes, self.balance = references(panel, library)
        self.values_base = torch.tensor([item.state(library)['a'] for item in panel.bases])
        self.values_donor = torch.tensor([item.state(library)['a'] for item in panel.donors])
        self.answer_ids = torch.tensor([tokenizer.encode(str(value))[0] for value in ALPHABET], device=device)

    def logits(self, base: torch.Tensor, donor: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        def patch(residual):
            current = residual[:, self.marker].float()
            with torch.autocast(self.device.type, enabled=False):
                correction = ((self.states[donor] - current) @ basis) @ basis.T
            patched = residual.clone()
            patched[:, self.marker] = (current + correction).to(residual.dtype)
            return patched
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            return self.model(self.base[base], patch=(self.layer, patch))[:, -1].index_select(-1, self.answer_ids).float()

    def align(self, *, rank: int, epochs: int, batch: int, seed: int) -> torch.Tensor:
        if not 1 <= rank <= self.model.config.width:
            raise ValueError('invalid alignment rank')
        rng = torch.Generator().manual_seed(seed)
        weight = nn.Parameter(torch.randn(self.model.config.width, rank, generator=rng).to(self.device))
        optimizer = torch.optim.Adam([weight], lr=0.025)
        bases, donors = self.targets.shape
        for _ in range(epochs):
            for indices in torch.randperm(bases * donors, generator=rng).split(batch):
                base, donor = indices // donors, indices % donors
                optimizer.zero_grad()
                basis = torch.linalg.qr(weight, mode='reduced').Q
                logits = self.logits(base.to(self.device), donor.to(self.device), basis)
                loss = F.cross_entropy(logits, self.targets[base, donor].to(self.device))
                loss.backward()
                optimizer.step()
        return torch.linalg.qr(weight.detach(), mode='reduced').Q

    @torch.no_grad()
    def predictions(self, basis: torch.Tensor, batch: int, donor_order: torch.Tensor | None = None) -> torch.Tensor:
        bases, donors = self.targets.shape
        order = torch.arange(donors) if donor_order is None else donor_order
        parts = []
        for indices in torch.arange(bases * donors).split(batch):
            base, donor = (indices // donors).to(self.device), order[indices % donors].to(self.device)
            parts.append(self.logits(base, donor, basis).argmax(-1).cpu())
        return torch.cat(parts).reshape(self.targets.shape)

    def score(self, basis: torch.Tensor, *, batch: int, seed: int) -> dict:
        generator = torch.Generator().manual_seed(seed)
        _, rank = basis.shape
        random_basis = torch.linalg.qr(torch.randn(basis.shape, generator=generator).to(self.device), mode='reduced').Q
        unpatched = answer(self.model, self.base, self.answer_ids, batch=batch)
        donor_predictions = answer(self.model, self.donor, self.answer_ids, batch=batch)
        predictions = {'aligned': self.predictions(basis, batch), 'random': self.predictions(random_basis, batch),
                       'shuffled': self.predictions(basis, batch, torch.randperm(len(self.donor), generator=generator)),
                       'unpatched': unpatched[:, None].expand_as(self.targets),
                       'donor_copy': donor_predictions[None, :].expand_as(self.targets)}
        challenge = (self.targets != self.base_outcomes[:, None]) & (self.targets != self.donor_outcomes[None, :])
        masks = {'crossed': torch.ones_like(challenge), 'different_from_both_factual': challenge,
                 'same_value': self.values_base[:, None] == self.values_donor[None, :]}
        output = {'alignment_rank': rank, 'balance': self.balance, 'panels': {},
                  'targets': self.targets.tolist(), 'predictions': {name: values.tolist() for name, values in predictions.items()}}
        for name, mask in masks.items():
            selected = chance(self.targets, mask)
            selected['agreement'] = {key: (values[mask] == self.targets[mask]).float().mean().item()
                                     for key, values in predictions.items()} if mask.any() else {}
            if name == 'crossed':
                for oracle_name in ('base_only', 'donor_only'):
                    if selected[oracle_name] != 1 / len(ALPHABET):
                        raise AssertionError(f'unexpected product-panel chance oracle: {oracle_name}')
            output['panels'][name] = selected
        factual_correct = unpatched[:, None] == self.base_outcomes[:, None]
        joint = {name: (factual_correct & (values == self.targets)).float().mean().item()
                 for name, values in predictions.items()}
        output['joint_factual_and_interchange'] = joint['aligned']
        output['joint_factual_and_interchange_controls'] = joint
        return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=int, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch', type=int, default=48)
    parser.add_argument('--factual-threshold', type=float, default=0.4)
    parser.add_argument('--layer', type=int, default=3)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--seed', type=int, default=4120)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    tokenizer = SyntheticTokenizer(tuple(json.loads((args.corpus / 'tokenizer.json').read_text())['vocabulary']))
    raw_library = json.loads((args.corpus / 'training-world.json').read_text())['rule_tables']
    library = tuple(tuple(tuple(row) for row in rule) for rule in raw_library)
    checkpoint = args.run / f'checkpoint-{args.checkpoint:06}.pt'
    model, state = _model(args.run, checkpoint, device)
    alignment = load_panel(args.corpus / 'development-labels.jsonl')
    evaluation = load_panel(args.corpus / 'development-validation.jsonl')
    report = {'checkpoint_sha256': file_hash(checkpoint), 'run_id': state['run_id'],
              'configuration': {key: value for key, value in vars(args).items() if not isinstance(value, Path)},
              'factual': factual(model, tokenizer, [case.device for case in evaluation.cases], library,
                                 batch=args.batch, device=device)}
    competence = ('held_out_composition', 'swap_prompt_factual')
    if min(report['factual'][name]['accuracy'] for name in competence) >= args.factual_threshold:
        train = balanced_panel(tuple(case.device for case in alignment.cases), library, args.seed)
        test = balanced_panel(tuple(case.device for case in evaluation.cases), library, args.seed + 1)
        learner = Interchange(model, tokenizer, train, library, args.layer, device)
        basis = learner.align(rank=args.rank, epochs=args.epochs, batch=args.batch, seed=args.seed)
        torch.save(basis.cpu(), args.output.with_suffix('.projection.pt'))
        report['interchange'] = Interchange(model, tokenizer, test, library, args.layer, device).score(
            basis, batch=args.batch, seed=args.seed + 2)
        report['panel_configuration_sha256'] = digest([
            [(item.motif, item.wiring, item.inputs) for item in part]
            for part in (train.bases, train.donors, test.bases, test.donors)
        ])
    else:
        report['interchange'] = {'eligible': False, 'reason': 'development factual competence below threshold'}
    write_json(args.output, report)
    print(json.dumps({'output': str(args.output), 'factual': report['factual'],
                      'interchange': 'scored' if 'panels' in report['interchange'] else report['interchange']}, indent=2))


if __name__ == '__main__':
    main()
