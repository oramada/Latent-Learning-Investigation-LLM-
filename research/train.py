"""Profile or train paired synthetic decoder backbones on the actual corpus."""

import argparse
import json
import math
import os
import platform
import subprocess
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from random import Random

from datetime import datetime, timezone

import torch
from torch.nn import functional as F

from .corpus import canonical_json, digest, file_hash, write_json
from .model import Decoder, ModelConfig


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 2730
    batch: int = 32
    steps: int = 400
    checkpoint_every: int = 100
    learning_rate: float = 0.0005
    warmup_steps: int = 20
    pad_multiple: int = 16
    primitive_per_batch: int = 0
    primitive_warmup_steps: int = 0

    def __post_init__(self) -> None:
        if min(self.batch, self.steps, self.checkpoint_every, self.pad_multiple) < 1:
            raise ValueError('batch, steps, checkpoint frequency and padding multiple must be positive')
        if not 0 <= self.warmup_steps < self.steps or self.learning_rate <= 0:
            raise ValueError('invalid warmup or learning rate')
        if not 0 <= self.primitive_per_batch < self.batch:
            raise ValueError('primitive quota must leave space for compositional documents')
        if not 0 <= self.primitive_warmup_steps < self.steps:
            raise ValueError('the isolated phase must leave space for composed observations')

    def rate(self, step: int) -> float:
        if self.primitive_warmup_steps and step >= self.primitive_warmup_steps:
            offset = step - self.primitive_warmup_steps
            fraction = offset / max(1, self.steps - self.primitive_warmup_steps - 1)
            peak = 0.3 * self.learning_rate
            return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * fraction)))
        if step < self.warmup_steps:
            return self.learning_rate * (step + 1) / self.warmup_steps
        limit = self.primitive_warmup_steps or self.steps
        fraction = (step - self.warmup_steps) / max(1, limit - self.warmup_steps - 1)
        return self.learning_rate * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * fraction)))


@dataclass(frozen=True)
class Corpus:
    documents: tuple[dict, ...]
    manifest_id: str
    vocabulary: tuple[str, ...]
    context: int
    primitive_indices: tuple[int, ...]
    challenge: dict | None = None

    @classmethod
    def load(cls, path: Path) -> 'Corpus':
        manifest = json.loads((path / 'manifest.json').read_text())
        for name in ('pretraining.jsonl', 'tokenizer.json', 'configuration.json'):
            if file_hash(path / name) != manifest['files_sha256'][name]:
                raise ValueError(f'corpus artifact hash mismatch: {name}')
        with (path / 'pretraining.jsonl').open(encoding='utf-8') as handle:
            rows = tuple(json.loads(line) for line in handle)
        docs = tuple(row['arms'] for row in rows)
        primitives = tuple(index for index, row in enumerate(rows) if row['id'].startswith('primitive-'))
        vocabulary = tuple(json.loads((path / 'tokenizer.json').read_text())['vocabulary'])
        context = json.loads((path / 'configuration.json').read_text())['context']
        return cls(docs, file_hash(path / 'manifest.json'), vocabulary, context, primitives)

    @classmethod
    def load_registered(cls, path: Path, registration: Path, corpus_id: str) -> 'Corpus':
        info = json.loads(registration.read_text())
        registration_id = digest({name: value for name, value in info.items() if name != 'registration_sha256'})
        if registration_id != info['registration_sha256']:
            raise ValueError('layout registration changed')
        target = info['corpora'][corpus_id]
        layout_path = registration.parent / f'{corpus_id}.jsonl'
        serial_id = file_hash(layout_path)
        vocab_file = path / 'tokenizer.json'
        if serial_id != target['serialized_sha256'] or file_hash(vocab_file) != target['tokenizer_sha256']:
            raise ValueError('challenge inputs differ from the registered layout artifacts')
        vocabulary = tuple(json.loads(vocab_file.read_text())['vocabulary'])
        context = json.loads((path / 'configuration.json').read_text())['context']
        rows = tuple(json.loads(line)['arms'] for line in layout_path.read_text().splitlines())
        if (len(rows) != target['documents'] or not rows
                or any(set(arms) != set(rows[0]) or any(len(ids) > context for ids in arms.values()) for arms in rows)):
            raise ValueError('registered challenge rows or model context are invalid')
        extra = {'registration_sha256': registration_id, 'serialized_sha256': serial_id, 'corpus_id': corpus_id,
                 'registered_at_utc': info['registered_at_utc']}
        return cls(rows, digest(extra), vocabulary, context, (), extra)

    def indices(self, configuration: TrainConfig) -> Iterator[tuple[int, ...]]:
        """Use one predetermined sequence of source IDs for every arm of a block."""
        order = list(range(len(self.documents)))
        rng = Random(configuration.seed)
        if configuration.primitive_warmup_steps:
            if not self.primitive_indices:
                raise ValueError('isolated-observation warmup requires primitive documents')
            isolated = self._stream(list(self.primitive_indices), Random(configuration.seed))
            for _ in range(configuration.primitive_warmup_steps):
                yield tuple(next(isolated) for _ in range(configuration.batch))
        mixed_steps = configuration.steps - configuration.primitive_warmup_steps
        if configuration.primitive_per_batch:
            primitive_set = set(self.primitive_indices)
            if not primitive_set or len(primitive_set) == len(order):
                raise ValueError('stratified batches require both isolated and composed observations')
            mixed_order = [index for index in order if index not in primitive_set]
            primitive_stream = self._stream(list(self.primitive_indices), Random(rng.getrandbits(64)))
            composed_stream = self._stream(mixed_order, Random(rng.getrandbits(64)))
            for _ in range(mixed_steps):
                current = [next(primitive_stream) for _ in range(configuration.primitive_per_batch)]
                current.extend(next(composed_stream) for _ in range(configuration.batch - len(current)))
                rng.shuffle(current)
                yield tuple(current)
            return
        stream = self._stream(order, rng)
        for _ in range(mixed_steps):
            yield tuple(next(stream) for _ in range(configuration.batch))

    @staticmethod
    def _stream(order: list[int], rng: Random) -> Iterator[int]:
        while True:
            rng.shuffle(order)
            yield from order

    def batch(self, indices: tuple[int, ...], arm: str, multiple: int, device: torch.device
              ) -> tuple[torch.Tensor, int, int]:
        docs = [self.documents[index] for index in indices]
        rows = [doc[arm] for doc in docs]
        # All arms in a block use identical padded shapes, even ordinary text.
        length = max(len(doc['tree']) for doc in docs) - 1
        width = min(self.context, ((length + multiple - 1) // multiple) * multiple)
        pad = self.vocabulary.index('<PAD>')
        matrix = torch.tensor([row + [pad] * (width + 1 - len(row)) for row in rows], dtype=torch.long)
        return matrix.to(device), sum(map(len, rows)), sum(len(row) - 1 for row in rows)


def synchronize(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def hardware(device: torch.device) -> dict:
    result = {'python': platform.python_version(), 'os': platform.platform(), 'torch': torch.__version__,
              'cuda_runtime': torch.version.cuda, 'device': str(device)}
    if device.type == 'cuda':
        props = torch.cuda.get_device_properties(device)
        result.update(name=props.name, capability=[props.major, props.minor], memory_bytes=props.total_memory,
                      bf16=torch.cuda.is_bf16_supported(including_emulation=False),
                      torch_architectures=torch.cuda.get_arch_list())
        try:
            result['driver'] = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version',
                                                        '--format=csv,noheader'], text=True).splitlines()[0]
        except (OSError, subprocess.CalledProcessError, IndexError):
            result['driver'] = None
    return result


def initialize(model_config: ModelConfig, training: TrainConfig, device: torch.device):
    torch.manual_seed(training.seed)
    torch.set_float32_matmul_precision('high')
    model = Decoder(model_config).to(device)
    decay = [parameter for parameter in model.parameters() if parameter.ndim >= 2]
    no_decay = [parameter for parameter in model.parameters() if parameter.ndim < 2]
    optimizer = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.1}, {'params': no_decay, 'weight_decay': 0}],
                                  lr=training.learning_rate, betas=(0.9, 0.95), fused=device.type == 'cuda')
    return model, optimizer


def update(model: Decoder, optimizer, matrix: torch.Tensor, pad: int, lr: float) -> tuple[torch.Tensor, torch.Tensor]:
    for group in optimizer.param_groups:
        group['lr'] = lr
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(matrix.device.type, dtype=torch.bfloat16, enabled=matrix.is_cuda):
        logits = model(matrix[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), matrix[:, 1:].reshape(-1), ignore_index=pad)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.detach(), norm.detach()


SCALES = {8: (320, 6, 5), 25: (512, 8, 8), 100: (768, 14, 12), 300: (1024, 24, 16)}


def model_config(corpus: Corpus, scale: int = 25) -> ModelConfig:
    width, layers, heads = SCALES[scale]
    return ModelConfig(vocabulary=len(corpus.vocabulary), context=corpus.context,
                       width=width, layers=layers, heads=heads)


def profile(corpus: Corpus, training: TrainConfig, device: torch.device, warmup: int,
            measurements: int, *, blocks: int, arms: int, scale: int = 25) -> dict:
    if min(warmup, measurements, blocks, arms) < 1 or warmup + measurements > training.steps:
        raise ValueError('invalid profile dimensions')
    if device.type != 'cuda' or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError('DGX throughput profile requires a CUDA device with native BF16 support')
    model, optimizer = initialize(model_config(corpus, scale), training, device)
    parameters = sum(p.numel() for p in model.parameters())
    batches = corpus.indices(training)
    pad = corpus.vocabulary.index('<PAD>')
    for _ in range(warmup):
        matrix, _, _ = corpus.batch(next(batches), 'tree', training.pad_multiple, device)
        update(model, optimizer, matrix, pad, training.learning_rate)
    synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    tokens = targets = padded = 0
    for _ in range(measurements):
        matrix, emitted, scored = corpus.batch(next(batches), 'tree', training.pad_multiple, device)
        loss, norm = update(model, optimizer, matrix, pad, training.learning_rate)
        tokens += emitted
        targets += scored
        padded += matrix.shape[0] * (matrix.shape[1] - 1)
    synchronize(device)
    elapsed = time.perf_counter() - started
    if not math.isfinite(loss.item()) or not math.isfinite(norm.item()):
        raise ArithmeticError('profiling found a non-finite training update')
    phases = {'first': {'seconds_per_step': elapsed / measurements, 'processed_positions_per_step': padded / measurements}}
    seconds = training.steps * elapsed / measurements
    padded_run = padded / measurements * training.steps
    if training.primitive_warmup_steps:
        isolated_steps = training.primitive_warmup_steps
        mixed_count = min(measurements, training.steps - isolated_steps)
        if isolated_steps < warmup + measurements:
            raise ValueError('isolated phase is shorter than the requested profiling window')
        batches = islice(corpus.indices(training), isolated_steps, isolated_steps + mixed_count)
        synchronize(device)
        mixed_started = time.perf_counter()
        mixed_positions = mixed_tokens = 0
        for batch_indices in batches:
            matrix, n_emitted, _ = corpus.batch(batch_indices, 'tree', training.pad_multiple, device)
            update(model, optimizer, matrix, pad, training.learning_rate)
            mixed_positions += matrix.shape[0] * (matrix.shape[1] - 1)
            mixed_tokens += n_emitted
        synchronize(device)
        mixed_elapsed = time.perf_counter() - mixed_started
        mixed_steps = training.steps - isolated_steps
        phases['mixed'] = {'seconds_per_step': mixed_elapsed / mixed_count,
                           'processed_positions_per_step': mixed_positions / mixed_count,
                           'emitted_tokens_per_second': mixed_tokens / mixed_elapsed}
        seconds = isolated_steps * elapsed / measurements + mixed_steps * mixed_elapsed / mixed_count
        padded_run = isolated_steps * padded / measurements + mixed_steps * mixed_positions / mixed_count
    return {'corpus_manifest_sha256': corpus.manifest_id, 'training': asdict(training),
            'model': asdict(model.config), 'parameters': parameters, 'hardware': hardware(device),
            'measurements': {'warmup_steps': warmup, 'timed_steps': measurements, 'seconds': elapsed,
                             'emitted_tokens': tokens, 'loss_target_tokens': targets, 'processed_positions': padded,
                             'emitted_tokens_per_second': tokens / elapsed, 'loss_targets_per_second': targets / elapsed,
                             'processed_positions_per_second': padded / elapsed,
                             'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                             'peak_reserved_bytes': torch.cuda.max_memory_reserved(device), 'last_loss': loss.item()},
            'phases': phases,
            'projection': {'arms': arms, 'independent_blocks': blocks, 'steps_per_arm': training.steps,
                           'seconds_per_arm': seconds, 'training_gpu_hours': blocks * arms * seconds / 3600,
                           'rough_parameter_flops': (6 * parameters * padded_run * blocks * arms),
                           'scope': '6 x parameters x processed positions; excludes explicit attention and evaluation'}}


def _checkpoint(path: Path, model, optimizer, step: int, emitted: int, scored: int, identity: str,
                elapsed: float = 0.0) -> None:
    tmp = path.with_suffix('.tmp')
    payload = {'model': model.state_dict(), 'step': step, 'emitted_tokens': emitted,
               'target_tokens': scored, 'run_id': identity, 'total_training_wall_seconds': elapsed}
    if optimizer is not None:
        payload['optimizer'] = optimizer.state_dict()
    torch.save(payload, tmp)
    os.replace(tmp, path)


def train(corpus: Corpus, settings: TrainConfig, device: torch.device, arm: str, output: Path,
          *, preflight: dict, purpose: str, resume: bool, scale: int = 25, archive_weights_only: bool = False) -> dict:
    architecture = model_config(corpus, scale)
    if preflight['corpus_manifest_sha256'] != corpus.manifest_id or preflight['model'] != asdict(architecture):
        raise ValueError('throughput profile must cover this corpus and model')
    if any(getattr(settings, key) != preflight['training'].get(key, 0)
           for key in ('batch', 'pad_multiple', 'primitive_per_batch', 'primitive_warmup_steps')):
        raise ValueError('training shape differs from the profiled shape')
    model, optimizer = initialize(architecture, settings, device)
    provenance = {'arm': arm, 'purpose': purpose, 'corpus_manifest_sha256': corpus.manifest_id,
                  'training': asdict(settings), 'model': asdict(model.config), 'profile_sha256': digest(preflight),
                  'hardware': hardware(device), 'parameter_count': sum(p.numel() for p in model.parameters())}
    if archive_weights_only:
        provenance['final_checkpoint_policy'] = 'frozen model weights and run metadata'
    manifest = output / 'run.json'
    if corpus.challenge is not None:
        provenance['challenge'] = corpus.challenge
        provenance['training_started_at_utc'] = (json.loads(manifest.read_text())['training_started_at_utc']
                                                 if resume else datetime.now(timezone.utc).isoformat())
        if (datetime.fromisoformat(provenance['training_started_at_utc']) <=
                datetime.fromisoformat(corpus.challenge['registered_at_utc'])):
            raise ValueError('challenge registration must predate any target model training')
    run_id = digest(provenance)
    latest = 0
    emitted = scored = 0
    prior_time = 0.0
    if resume:
        original = json.loads(manifest.read_text())
        # Earlier manifests omitted the two optional scheduling parameters.
        compatible = {**original, 'training': {'primitive_per_batch': 0, 'primitive_warmup_steps': 0,
                                                **original['training']}}
        if compatible != provenance:
            raise ValueError('resume settings changed')
        run_id = digest(original)
        last = max(output.glob('checkpoint-*.pt'))
        checkpoint = torch.load(last, map_location=device, weights_only=True)
        if checkpoint['run_id'] != run_id:
            raise ValueError('checkpoint provenance mismatch')
        model.load_state_dict(checkpoint['model'])
        latest, emitted, scored = (checkpoint[key] for key in ('step', 'emitted_tokens', 'target_tokens'))
        prior_time = checkpoint.get('total_training_wall_seconds', 0.0)
        completed = output / 'result.json'
        if latest == settings.steps and completed.is_file():
            outcome = json.loads(completed.read_text())
            if (outcome['steps'], outcome['run_id']) != (latest, run_id):
                raise ValueError('final training result differs from its checkpoint')
            return outcome
        if 'optimizer' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
        elif not archive_weights_only or latest != settings.steps:
            raise ValueError('an unfinished run requires optimizer state')
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(manifest, provenance)
        _checkpoint(output / 'checkpoint-000000.pt', model, optimizer, 0, 0, 0, run_id)
    pad = corpus.vocabulary.index('<PAD>')
    log = output / 'training.jsonl'
    if resume and log.exists():
        prefix = []
        for line in log.read_text().splitlines(keepends=True):
            if not line.endswith('\n'):
                break
            entry = json.loads(line)
            if entry['step'] > latest:
                break
            prefix.append(line)
        if len(prefix) != latest:
            raise ValueError('training log does not cover the restored checkpoint')
        if prefix and 'total_training_wall_seconds' not in checkpoint:
            prior_time = json.loads(prefix[-1])['seconds_since_resume']
        tmp = log.with_suffix('.tmp')
        tmp.write_text(''.join(prefix))
        os.replace(tmp, log)
    begin = time.perf_counter()
    with log.open('a', encoding='utf-8') as handle:
        for step, indices in enumerate(corpus.indices(settings), start=1):
            if step <= latest:
                continue
            matrix, n_tokens, n_targets = corpus.batch(indices, arm, settings.pad_multiple, device)
            lr = settings.rate(step - 1)
            loss, norm = update(model, optimizer, matrix, pad, lr)
            loss_value, norm_value = loss.item(), norm.item()
            if not math.isfinite(loss_value) or not math.isfinite(norm_value):
                raise ArithmeticError(f'non-finite update at step {step}')
            emitted += n_tokens
            scored += n_targets
            handle.write(canonical_json({'step': step, 'loss': loss_value, 'gradient_norm': norm_value, 'lr': lr,
                                         'source_indices_sha256': digest(indices), 'emitted_tokens': emitted,
                                         'loss_target_tokens': scored, 'processed_positions': matrix[:, :-1].numel(),
                                         'seconds_since_resume': time.perf_counter() - begin}) + '\n')
            handle.flush()
            if step % settings.checkpoint_every == 0 or step == settings.steps:
                optimizer_state = None if archive_weights_only and step == settings.steps else optimizer
                _checkpoint(output / f'checkpoint-{step:06}.pt', model, optimizer_state, step, emitted, scored,
                            run_id, prior_time + time.perf_counter() - begin)
    result = {'steps': settings.steps, 'emitted_tokens': emitted, 'loss_target_tokens': scored,
              'run_id': run_id, 'seconds_since_resume': time.perf_counter() - begin,
              'total_training_wall_seconds': prior_time + time.perf_counter() - begin}
    write_json(output / 'result.json', result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('profile', 'train'))
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arm', default='tree')
    parser.add_argument('--challenge-registration', type=Path)
    parser.add_argument('--challenge-corpus')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--scale', type=int, choices=tuple(SCALES), default=25)
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--seed', type=int, default=2730)
    parser.add_argument('--checkpoint-every', type=int, default=100)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--primitive-per-batch', type=int, default=0)
    parser.add_argument('--primitive-warmup-steps', type=int, default=0)
    parser.add_argument('--profile-steps', type=int, default=20)
    parser.add_argument('--profile-warmup', type=int, default=5)
    parser.add_argument('--profile-arms', type=int, default=4)
    parser.add_argument('--profile-blocks', type=int, default=2)
    parser.add_argument('--preflight', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if bool(args.challenge_registration) != bool(args.challenge_corpus):
        parser.error('supply both the challenge registration and its target corpus ID')
    corpus = (Corpus.load_registered(args.corpus, args.challenge_registration, args.challenge_corpus)
              if args.challenge_registration is not None else Corpus.load(args.corpus))
    if args.arm not in corpus.documents[0]:
        parser.error('arm unavailable in the selected corpus')
    training = TrainConfig(seed=args.seed, batch=args.batch, steps=args.steps,
                           checkpoint_every=args.checkpoint_every, warmup_steps=args.warmup,
                           primitive_per_batch=args.primitive_per_batch, primitive_warmup_steps=args.primitive_warmup_steps)
    device = torch.device(args.device)
    if args.command == 'profile':
        if args.output.exists():
            parser.error('profile already exists; select a fresh artifact path')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result = profile(corpus, training, device, args.profile_warmup, args.profile_steps,
                         blocks=args.profile_blocks, arms=args.profile_arms, scale=args.scale)
        write_json(args.output, result)
    else:
        if not args.preflight:
            parser.error('training needs a measured throughput profile')
        corpus_config = json.loads((args.corpus / 'configuration.json').read_text())
        environment = corpus_config.get('environment', 'synthetic')
        purpose = 'registered winner prediction challenge' if corpus.challenge else f'{environment} development'
        result = train(corpus, training, device, args.arm, args.output, preflight=json.loads(args.preflight.read_text()),
                       purpose=purpose, resume=args.resume, scale=args.scale)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
