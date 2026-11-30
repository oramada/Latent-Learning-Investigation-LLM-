"""Information-matched target construction and the Stage II-B EMA objective."""

import copy
import hashlib
import json
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True, slots=True)
class View:
    start: int  # Token index before BOS is added to the training document.
    length: int
    region: str

    @property
    def position_bucket(self) -> int:
        return min(7, self.start // 64)


def select_view(tokens: list[int], sidecar: dict, record_marker: int, *,
                epoch: int, seed: int, length: int = 16, source_only: bool = False) -> View | None:
    if epoch < 0 or length < 1:
        raise ValueError('invalid target schedule')
    source_end = sidecar['source_tokens']
    end = len(tokens) - 1  # Never use document EOS as a target.
    if not 0 <= source_end <= end:
        raise ValueError('invalid source boundary')
    source_starts = tuple(sidecar['source_sentence_starts'])
    if tuple(sorted(set(source_starts))) != source_starts or any(not 0 < p < source_end for p in source_starts):
        raise ValueError('invalid sentence starts')
    views = [View(p, length, 'source') for p in source_starts if p + length <= source_end]
    if not source_only:
        starts = [p for p in range(source_end, end) if tokens[p] == record_marker]
        for p, limit in zip(starts, starts[1:] + [end]):
            if p > 0 and p + length <= limit:
                views.append(View(p, length, 'record'))
    if not views:
        return None
    key = json.dumps([seed, sidecar['id'], epoch, 'target-start'], separators=(',', ':')).encode()
    index = int.from_bytes(hashlib.sha256(key).digest(), 'big') % len(views)
    return views[index]


@dataclass(frozen=True, slots=True)
class Batch:
    ids: torch.Tensor
    target_mask: torch.Tensor
    source_mask: torch.Tensor
    view_rows: torch.Tensor
    contexts: torch.Tensor
    target_ids: torch.Tensor
    descriptors: torch.Tensor
    views: tuple[View | None, ...]


def collate(examples: list[tuple[list[int], dict]], *, bos: int, eos: int,
            record_marker: int, seed: int, epoch: int, length: int,
            source_only: bool, device: torch.device, selected_views: tuple[View | None, ...] | None = None,
            teacher_targets: list[list[int]] | None = None) -> Batch:
    if not examples:
        raise ValueError('cannot collate an empty training batch')
    width = max(len(tokens) for tokens, _ in examples)
    rows, masks, sources, valid, contexts, targets, descriptors, views = [], [], [], [], [], [], [], []
    for index, (tokens, meta) in enumerate(examples):
        if not tokens or tokens[-1] != eos or not 0 <= meta['source_tokens'] < len(tokens):
            raise ValueError('malformed training sequence')
        source_end = meta['source_tokens']
        rows.append([bos, *tokens, *([eos] * (width - len(tokens)))])
        masks.append([True] * len(tokens) + [False] * (width - len(tokens)))
        sources.append([True] * source_end + [False] * (width - source_end))
        view = (select_view(tokens, meta, record_marker, epoch=epoch, seed=seed, length=length,
                            source_only=source_only) if selected_views is None else selected_views[index])
        views.append(view)
        if view is not None:
            valid.append(index)
            # BOS shifts the target to start + 1; start itself sees the previous token.
            contexts.append(view.start)
            if teacher_targets is None:
                targets.append(tokens[view.start:view.start + length])
            descriptors.append(view.position_bucket)
    if teacher_targets is not None:
        if teacher_targets and (len(teacher_targets) != len(valid) or any(len(t) != length for t in teacher_targets)):
            raise ValueError('teacher spans do not match the declared target dimensions')
        targets = teacher_targets
    return Batch(torch.tensor(rows, dtype=torch.long, device=device),
                 torch.tensor(masks, dtype=torch.bool, device=device),
                 torch.tensor(sources, dtype=torch.bool, device=device),
                 torch.tensor(valid, dtype=torch.long, device=device),
                 torch.tensor(contexts, dtype=torch.long, device=device),
                 torch.tensor(targets, dtype=torch.long, device=device).reshape(-1, length),
                 torch.tensor(descriptors, dtype=torch.long, device=device), tuple(views))


def ntp_terms(backbone, batch: Batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hidden = backbone.transformer(input_ids=batch.ids[:, :-1], use_cache=False).last_hidden_state
    logits = backbone.lm_head(hidden)
    loss = -F.log_softmax(logits, dim=-1).gather(-1, batch.ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return (loss * batch.target_mask).sum() / batch.target_mask.sum(), hidden, loss


class LatentObjective(nn.Module):
    def __init__(self, reference, *, dimensions: int = 256, variance_floor: float = .1,
                 epsilon: float = 1e-6) -> None:
        super().__init__()
        width = reference.config.n_embd
        self.online = nn.Linear(width, dimensions)
        self.target_backbone = copy.deepcopy(reference.transformer).requires_grad_(False)
        self.target_projection = copy.deepcopy(self.online).requires_grad_(False)
        self.predictor = nn.Sequential(nn.Linear(dimensions * 2, dimensions * 2),
                                       nn.GELU(), nn.Linear(dimensions * 2, dimensions))
        self.descriptor = nn.Embedding(8, dimensions)
        self.variance_floor = variance_floor
        self.epsilon = epsilon

    def forward(self, batch: Batch, hidden: torch.Tensor, *, shuffled: bool = False):
        return self.from_context(batch, hidden[batch.view_rows, batch.contexts], shuffled=shuffled)

    def from_context(self, batch: Batch, context: torch.Tensor, *, shuffled: bool = False):
        if batch.view_rows.numel() == 0:
            zero = context.new_zeros(())
            return zero, zero, {}
        h = self.online(context).float()
        j = self.descriptor(batch.descriptors)
        prediction = F.normalize(self.predictor(torch.cat((h, j), dim=-1)).float(), dim=-1, eps=self.epsilon)
        with torch.no_grad():
            self.target_backbone.eval()
            z = self.target_backbone(input_ids=batch.target_ids, use_cache=False).last_hidden_state
            z = self.target_projection(z.mean(dim=1)).float()
            z_normalized = F.normalize(z, dim=-1, eps=self.epsilon)
            comparison = z_normalized.roll(1, dims=0)
        if shuffled and len(z) == 1:
            raise ValueError('shuffled target control requires at least two eligible examples')
        target = comparison if shuffled else z_normalized
        predictive = (prediction - target).square().sum(dim=-1).mean()
        online_std = (h.var(dim=0, unbiased=False) + self.epsilon).sqrt()
        variance = (self.variance_floor - online_std).clamp_min(0).mean()
        with torch.no_grad():
            center = z_normalized.mean(dim=0)
            diagnostics = {
                'online_std': online_std.mean(),
                'target_std': z.std(dim=0, unbiased=False).mean(),
                'target_mean_norm': z.norm(dim=-1).mean(),
                'constant_target_loss': (z_normalized - center).square().sum(dim=-1).mean(),
                'shuffled_target_loss': (prediction - comparison).square().sum(dim=-1).mean(),
            }
        return predictive, variance, diagnostics

    @torch.no_grad()
    def update_target(self, reference, decay: float) -> None:
        if not 0 < decay < 1:
            raise ValueError('invalid EMA decay')
        for teacher, student in ((self.target_backbone, reference.transformer),
                                 (self.target_projection, self.online)):
            for average, current in zip(teacher.parameters(), student.parameters(), strict=True):
                average.lerp_(current, 1 - decay)
