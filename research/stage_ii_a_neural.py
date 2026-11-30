"""Matched Stage II-A Transformer predictors and checkpoint-backed calibration."""

import argparse
import copy
import hashlib
import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .masked_exposure import Layout, Scores, Transcript, posterior, recover
from .model import Decoder, ModelConfig
from .stage_ii_a_audit import evaluate
from .stage_ii_a_data import PublicEncoding, Target, read_panel, rng_for, worlds

OBJECTIVES = ('brier', 'brier-ntp', 'brier-ntp-jepa')


@dataclass(frozen=True, slots=True)
class TrainConfig:
    steps: int
    batch_size: int = 64
    width: int = 96
    layers: int = 3
    heads: int = 4
    learning_rate: float = .001
    ntp_weight: float = .25
    jepa_weight: float = .25
    ema_decay: float = .99

    def __post_init__(self) -> None:
        if (min(self.steps, self.batch_size, self.width, self.layers, self.heads) < 1
                or self.learning_rate <= 0 or self.ntp_weight <= 0 or self.jepa_weight <= 0
                or not 0 < self.ema_decay < 1):
            raise ValueError('invalid training schedule')


class PosteriorModel(nn.Module):
    def __init__(self, config: ModelConfig, q: int, d: int) -> None:
        super().__init__()
        self.backbone = Decoder(config)
        self.head = nn.Linear(config.width, d * q)
        self.q = q
        self.d = d

    def scores(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.head(hidden[:, -1]).reshape(-1, self.d, self.q).float().softmax(dim=-1)


def make_model(target: Target, config: TrainConfig) -> tuple[PosteriorModel, PublicEncoding]:
    layout = target.layouts[0]
    coding = PublicEncoding(target.q, layout.start_count, layout.share_counts)
    model_config = ModelConfig(coding.vocabulary, 2 + target.n * (1 + 2 * layout.window),
                               config.width, config.layers, config.heads)
    return PosteriorModel(model_config, target.q, len(layout.share_counts)), coding


def weight_digest(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def update_teacher(teacher: Decoder, student: Decoder, decay: float) -> None:
    for target_weight, source in zip(teacher.parameters(), student.parameters(), strict=True):
        target_weight.lerp_(source, 1 - decay)


def train_arm(target: Target, root: int, block: int, arm: int, objective: str,
              config: TrainConfig, device: torch.device, checkpoint: Path) -> dict:
    if objective not in OBJECTIVES:
        raise ValueError('unknown training objective')
    if objective == 'brier-ntp-jepa' and target.n < 1:
        raise ValueError('a latent target needs a public observation')
    initialization = rng_for(root, target.name, str(block), 'model').getrandbits(63)
    torch.manual_seed(initialization)
    model, coding = make_model(target, config)
    init_hash = weight_digest(model)
    model.to(device)
    teacher = None
    latent = None
    params = list(model.parameters())
    if objective == 'brier-ntp-jepa':
        teacher = copy.deepcopy(model.backbone).requires_grad_(False).eval()
        latent = nn.Sequential(nn.Linear(config.width, config.width), nn.GELU(),
                               nn.Linear(config.width, config.width)).to(device)
        params.extend(latent.parameters())
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=.01)
    layout = target.layouts[arm]
    stream = worlds(target, root, 'train', config.steps * config.batch_size, block=block)
    positions_per_observation = 1 + 2 * layout.window
    n_tokens = 0
    optimizer_steps = 0
    logged = []
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for step in range(1, config.steps + 1):
        transcripts = tuple(row.transcripts[arm] for row in islice(stream, config.batch_size))
        inputs = torch.tensor([coding.encode(layout, t) for t in transcripts], device=device)
        codes = torch.tensor([posterior(recover(layout, target.q, t), target.q) for t in transcripts],
                             dtype=torch.float32, device=device)
        hidden = model.backbone.hidden(inputs)
        scores = model.scores(hidden)
        brier = (scores - codes).square().sum(dim=-1).mean()
        loss = brier
        ntp = None
        jepa = None
        if objective != 'brier':
            token_logits = F.linear(hidden[:, :-1], model.backbone.token.weight)
            ntp = F.cross_entropy(token_logits.flatten(0, 1), inputs[:, 1:].flatten())
            loss = loss + config.ntp_weight * ntp
        if teacher is not None and latent is not None:
            # The causal context position precedes the last observation. The EMA
            # branch sees only that withheld window plus its public delimiters.
            target_start = inputs.size(1) - 1 - positions_per_observation
            target_inputs = torch.cat((inputs[:, :1], inputs[:, target_start:]), dim=1)
            with torch.no_grad():
                target_embedding = teacher.hidden(target_inputs)[:, -1]
                target_embedding = F.normalize(target_embedding.float(), dim=-1)
            hidden_prediction = latent(hidden[:, target_start - 1])
            jepa = (F.normalize(hidden_prediction.float(), dim=-1) - target_embedding).square().sum(-1).mean()
            loss = loss + config.jepa_weight * jepa
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        if teacher is not None:
            update_teacher(teacher, model.backbone, config.ema_decay)
        n_tokens += inputs.numel()
        optimizer_steps += 1
        if step == 1 or step % max(1, config.steps // 4) == 0 or step == config.steps:
            logged.append({'step': step, 'brier_to_codes': brier.item(),
                           'ntp': None if ntp is None else ntp.item(),
                           'latent': None if jepa is None else jepa.item()})
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    record = {
        'target': target.name, 'block': block, 'arm': arm, 'objective': objective, 'config': asdict(config),
        'initialization_seed': initialization, 'initialization_sha256': init_hash,
        'final_model_sha256': weight_digest(model), 'steps': optimizer_steps,
        'paired_training_libraries': optimizer_steps * config.batch_size,
        'supervised_coordinate_codes': optimizer_steps * config.batch_size * len(layout.share_counts),
        'transcript_tokens': n_tokens,
        'next_token_targets': (n_tokens - optimizer_steps * config.batch_size
                               if objective != 'brier' else 0),
        'ema_forward_tokens': (optimizer_steps * config.batch_size * (2 + positions_per_observation)
                               if teacher is not None else 0),
        'train_seconds': seconds, 'logged_losses': logged,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
        'trainable_parameters': sum(p.numel() for p in params),
        'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device),
        'torch': str(torch.__version__),
    }
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint.open('xb') as file:
        torch.save({'model': model.state_dict(), 'record': record}, file)
    return record


class FrozenPredictor:
    def __init__(self, target: Target, checkpoint: Path, device: torch.device) -> None:
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        record = payload['record']
        self.model, self.coding = make_model(target, TrainConfig(**record['config']))
        self.model.load_state_dict(payload['model'])
        if weight_digest(self.model) != record['final_model_sha256']:
            raise ValueError('checkpoint model does not match its digest')
        self.model.requires_grad_(False).eval().to(device)
        self.device = device
        self.record = record

    @torch.inference_mode()
    def score_many(self, layout: Layout, transcripts: Sequence[Transcript]) -> tuple[Scores, ...]:
        ids = torch.tensor([self.coding.encode(layout, t) for t in transcripts], device=self.device)
        result = self.model.scores(self.model.backbone.hidden(ids)).tolist()
        return tuple(tuple(tuple(row) for row in scores) for scores in result)

    def __call__(self, layout: Layout, transcript: Transcript) -> Scores:
        return self.score_many(layout, (transcript,))[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('design', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--target', action='append', required=True)
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--blocks', type=int, default=1)
    parser.add_argument('--count', type=int, default=1024)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    root, panel = read_panel(args.design)
    targets = [target for target in panel if target.name in args.target]
    if (not targets or set(args.target) != {target.name for target in targets}
            or min(args.blocks, args.count) < 1):
        parser.error('require known targets and positive --blocks and --count')
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    config = TrainConfig(args.steps, args.batch)
    claims = args.blocks * len(OBJECTIVES) * sum(6 + len(t.budgets) for t in targets)
    for target in targets:
        for block in range(args.blocks):
            for objective in OBJECTIVES:
                folder = args.output / target.name / f'block-{block}' / objective
                checkpoints = [folder / f'arm-{arm}.pt' for arm in range(2)]
                records = [train_arm(target, root, block, arm, objective, config, device, path)
                           for arm, path in enumerate(checkpoints)]
                predictors = [FrozenPredictor(target, path, device) for path in checkpoints]
                report = evaluate(target, predictors, root, block=block, audit_n=args.count,
                                  test_n=args.count, claims=claims, alpha=.05, margin=.02,
                                  development=True)
                (folder / 'report.json').write_text(json.dumps({
                    'split': 'development', 'confidence_claims': claims,
                    'library_count_per_split': args.count, 'training': records, **report,
                }, indent=2) + '\n')
                print(f'{target.name} block {block} {objective} evaluated', flush=True)


if __name__ == '__main__':
    main()
