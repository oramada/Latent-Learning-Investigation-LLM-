"""Development trainer for the Stage II-B language interventions."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import time
from bisect import bisect_right
from collections import defaultdict
from itertools import groupby, islice
from pathlib import Path

import torch
from torch import nn
from transformers import GPT2Config, GPT2LMHeadModel, get_cosine_schedule_with_warmup

from .stage_ii_b_accumulation import normalized_microbatch, updates
from .stage_ii_b_bank import digest
from .stage_ii_b_corpus import POLICIES
from .stage_ii_b_cost import DenseCost, update_arithmetic
from .stage_ii_b_objective import LatentObjective, collate, ntp_terms
from .stage_ii_b_replicas import bert_prefix, bert_terms, fresh_replica, masked_example
from .stage_ii_b_target_controls import TARGET_CONTROLS, plan_views, update_teacher_digest

OBJECTIVES = ('ntp', 'hybrid', *TARGET_CONTROLS)


def weights_hash(model: nn.Module) -> str:
    digest_state = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest_state.update(name.encode())
        digest_state.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest_state.hexdigest()


def open_examples(data: Path, eligible: set[str]):
    with data.open() as file:
        offsets = []
        while True:
            offset = file.tell()
            line = file.readline()
            if not line:
                break
            row = json.loads(line)
            if eligible <= row['token_ids'].keys():
                offsets.append(offset)
    if not offsets:
        raise ValueError('no eligible training examples in materialization')
    return offsets


def batches(data: Path, offsets: list[int], policy: str, seed: int, batch_size: int):
    order_rng = random.Random(seed ^ 0xE01D)
    with data.open() as stream:
        for epoch in range(10**9):
            ordered = offsets.copy()
            order_rng.shuffle(ordered)
            for i in range(0, len(ordered), batch_size):
                examples = []
                for offset in ordered[i:i + batch_size]:
                    stream.seek(offset)
                    row = json.loads(stream.readline())
                    examples.append((row['token_ids'][policy], row['sidecar']))
                yield epoch, examples


def plan_token_horizon(stream, limit: int) -> tuple[int, int, int]:
    """Take the maximal whole-example prefix of a deterministic batch schedule."""
    total = last_size = 0
    for step, (_, examples) in enumerate(stream, 1):
        size = 0
        for tokens, _ in examples:
            new_total = total + len(tokens) + 1
            if new_total > limit:
                if size:
                    return step, size, total
                if step == 1:
                    raise ValueError('token horizon is smaller than the first training example')
                return step - 1, last_size, total
            total = new_total
            size += 1
        if total == limit:
            return step, size, total
        last_size = size
    raise ValueError('training stream ended before the requested horizon')


def limited_batches(stream, steps: int, last_size: int):
    for step, (epoch, examples) in enumerate(islice(stream, steps), 1):
        yield epoch, examples[:last_size] if step == steps else examples


def accumulation_stream(stream, target: int, batch_size: int, score_count, *, length_bucket: bool = False):
    documents = ((epoch, tokens, meta) for epoch, examples in stream for tokens, meta in examples)
    for update in updates(documents, target, score_count):
        microbatches = []
        for epoch, rows in groupby(update.documents, key=lambda row: row[0]):
            if length_bucket:
                rows = sorted(rows, key=lambda row: len(row[1]))
            examples = ((tokens, meta) for _, tokens, meta in rows)
            while chunk := list(islice(examples, batch_size)):
                microbatches.append((epoch, chunk))
        yield microbatches, update.scored


def cosine_budget_multiplier(consumed: int, budget: int) -> float:
    progress = min(consumed / budget, 1.)
    warmup = .01
    if progress < warmup:
        return progress / warmup
    return .5 * (1. + math.cos(math.pi * (progress - warmup) / (1. - warmup)))


def auxiliary_enabled(args) -> bool:
    return args.objective != 'ntp' and (args.prediction_weight > 0 or args.variance_weight > 0)


def batch_training_operations(microbatches, cost, args, record_marker):
    planned = plan_views(microbatches, args, record_marker, 0, active=auxiliary_enabled(args))
    for (_, examples), targets in zip(microbatches, planned, strict=True):
        length = max(len(ids) for ids, _ in examples) + int(cost.encoder_prefix)
        views = len(targets.teacher_targets)
        prefix = (max(view.start + 1 for view in targets.views if view is not None)
                  if cost.encoder_prefix and views else 0)
        yield cost.microbatch(len(examples), length, views, args.span, prefix)


def plan_accumulated_horizon(stream, args, cost, step_arithmetic, record_marker):
    positions = [0]
    emitted = 0
    for microbatches, scored in stream:
        rows = [row for _, examples in microbatches for row in examples]
        batch_tokens = sum(len(ids) + 1 for ids, _ in rows)
        if args.flops is not None:
            amount = sum(step_arithmetic.values()) + sum(
                sum(counts.values()) for counts in batch_training_operations(microbatches, cost, args, record_marker))
        elif args.source_tokens is not None:
            amount = sum(meta['source_tokens'] for _, meta in rows)
        elif args.scored_tokens is not None:
            amount = scored
        else:
            amount = batch_tokens
        horizon = args.flops or args.source_tokens or args.scored_tokens or args.tokens
        if positions[-1] + amount > horizon:
            break
        emitted += batch_tokens
        positions.append(positions[-1] + amount)
        if positions[-1] == horizon:
            break
    if len(positions) < 2:
        raise ValueError('resource budget is smaller than the first full accumulation group')
    return positions, emitted


def update_stream_digest(digest_state, epoch: int, examples) -> None:
    for _, meta in examples:
        digest_state.update(json.dumps((epoch, meta['id']), separators=(',', ':')).encode() + b'\n')


def update_view_digest(digest_state, epoch: int, examples, views) -> None:
    for (tokens, meta), view in zip(examples, views, strict=True):
        target = None if view is None else (view.start, view.region, view.position_bucket,
                                           tokens[view.start:view.start + view.length])
        digest_state.update(json.dumps((epoch, meta['id'], target), separators=(',', ':')).encode() + b'\n')


def persist_resume(path, *, identity, step, backbone, latent, optimizer, scheduler,
                   units, stream_digest, view_digest, teacher_digest, elapsed, device, milestones, operations) -> None:
    partial = path.with_suffix('.partial')
    torch.save({
        'identity': identity, 'step': step, 'model': backbone.state_dict(),
        'latent': None if latent is None else latent.state_dict(),
        'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
        'units': units.copy(), 'stream_sha256': stream_digest.hexdigest(),
        'view_stream_sha256': view_digest.hexdigest(),
        'teacher_stream_sha256': teacher_digest.hexdigest(),
        'milestones': milestones,
        'operations': operations,
        'cpu_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
        'training_seconds': elapsed,
    }, partial)
    partial.replace(path)


def archive_resume(path: Path, destination: Path) -> None:
    temporary = destination.with_suffix('.link')
    temporary.unlink(missing_ok=True)
    os.link(path, temporary)
    temporary.replace(destination)


def replay_log(path: Path, last: int) -> None:
    if last == 0 and not path.exists():
        return
    lines = path.read_text().splitlines(keepends=True)
    durable = []
    for line in lines:
        try:
            step = json.loads(line)['step']
        except (ValueError, TypeError, KeyError):
            break
        if step > last:
            break
        durable.append(line)
    if len(durable) == len(lines):
        return
    attempt = 1
    while path.with_name(f'training-attempt-{attempt}.jsonl').exists():
        attempt += 1
    path.rename(path.with_name(f'training-attempt-{attempt}.jsonl'))
    path.write_text(''.join(durable))


def train(args) -> dict:
    device = torch.device(args.device)
    if args.deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    tokenizer = json.loads(args.bank_manifest.read_text())
    record_marker = tokenizer['marker_ids'][0]
    bos, eos = 1, tokenizer['marker_ids'][-1]
    if args.architecture == 'gpt2':
        config = GPT2Config.from_json_file(args.model_config)
        if config.vocab_size != record_marker or config.eos_token_id != eos or config.bos_token_id != bos:
            raise ValueError('bank marker layout does not match upstream BabyLM model configuration')
        config.vocab_size += 5
        if args.dry_run_size:
            config.n_layer, config.n_embd, config.n_head = 2, 64, 4
        if args.pilot_size:
            config.n_layer, config.n_embd, config.n_head = 8, 448, 7
    if args.learning_rate <= 0 or args.batch < 1:
        raise ValueError('invalid development learning rate or horizon')
    if any(not math.isfinite(value) or value < 0 for value in (args.prediction_weight, args.variance_weight)):
        raise ValueError('latent loss weights must be finite and nonnegative')
    if auxiliary_enabled(args) and not 0 < args.ema < 1:
        raise ValueError('EMA decay must be strictly between zero and one')
    accumulate = args.accumulate_scored
    if accumulate is not None and (accumulate < 1 or args.steps is not None or
            auxiliary_enabled(args) and args.variance_weight != 0):
        raise ValueError('scored accumulation requires a resource horizon and zero latent variance weight')
    if accumulate is None and any(value is not None for value in (args.source_tokens, args.scored_tokens, args.flops)):
        raise ValueError('source, scored and estimated-FLOP horizons require scored accumulation')
    if args.length_bucket and accumulate is None:
        raise ValueError('length bucketing requires fixed scored-token optimizer groups')
    token_milestones = sorted(set(args.checkpoint_at_tokens))
    budget_milestones = sorted(set(args.checkpoint_at_budget))
    horizon = args.flops or args.source_tokens or args.scored_tokens or args.tokens
    if token_milestones and (accumulate is None or args.tokens is None
                             or min(token_milestones) <= 0 or max(token_milestones) > args.tokens):
        raise ValueError('token checkpoints require scored accumulation and must fall within the token horizon')
    if budget_milestones and (token_milestones or accumulate is None or
                              min(budget_milestones) <= 0 or max(budget_milestones) > horizon):
        raise ValueError('resource checkpoints require an accumulation horizon and budgets within that horizon')
    is_bert = args.architecture == 'bert'
    offsets = open_examples(args.data, {args.policy, *args.eligible})
    planning_started = time.perf_counter()
    source = (args.data, offsets, args.policy, args.seed, args.batch)
    batch_steps, last_size, planned_tokens = args.steps, args.batch, None
    if args.tokens is not None:
        batch_steps, last_size, planned_tokens = plan_token_horizon(batches(*source), args.tokens)

    def score_count(epoch, tokens, meta):
        if not is_bert:
            return len(tokens)
        _, labels = masked_example(args.policy, tokens, meta, epoch=epoch, seed=args.seed,
                                   record_marker=record_marker)
        return sum(label != -100 for label in labels)

    if args.architecture == 'gpt2':
        backbone = GPT2LMHeadModel(config)
        feature = backbone
    else:
        backbone, feature = fresh_replica(args.architecture, args.model_config, record_marker,
                                          smoke=args.dry_run_size)
        config = backbone.config
    initialization = weights_hash(backbone)
    params = list(backbone.parameters())
    latent = None
    if auxiliary_enabled(args):
        with torch.random.fork_rng(devices=[]):
            latent = LatentObjective(feature)
        params.extend(p for p in latent.parameters() if p.requires_grad)
    cost = DenseCost.from_config(args.architecture, config)
    trainable_count = sum(p.numel() for p in params)
    ema_count = 0 if latent is None else sum(p.numel() for p in latent.parameters() if not p.requires_grad)
    step_arithmetic = update_arithmetic(trainable_count, ema_count)
    steps = batch_steps
    if args.flops is not None:
        progress_unit = 'estimated_operations'
    elif args.source_tokens is not None:
        progress_unit = 'source_tokens'
    elif args.scored_tokens is not None:
        progress_unit = 'scored_tokens'
    else:
        progress_unit = 'emitted_tokens'

    def examples_stream():
        stream = batches(*source)
        return stream if batch_steps is None else limited_batches(stream, batch_steps, last_size)

    if accumulate is not None:
        def grouped_stream():
            return accumulation_stream(examples_stream(), accumulate, args.batch, score_count,
                                       length_bucket=args.length_bucket)

        schedule_positions, emitted = plan_accumulated_horizon(grouped_stream(), args, cost,
                                                               step_arithmetic, record_marker)
        if planned_tokens is not None and emitted != planned_tokens:
            raise ValueError('accumulated learning rate schedule disagrees with the emitted-token plan')
        planned_tokens = emitted
        steps = len(schedule_positions) - 1
        stream = grouped_stream()
    else:
        stream = (([(epoch, examples)], None) for epoch, examples in examples_stream())
    milestones_at_step = defaultdict(list)
    for budget in budget_milestones:
        step = bisect_right(schedule_positions, budget) - 1
        if step == 0:
            raise ValueError('requested budget checkpoint precedes the first full update')
        milestones_at_step[step].append(budget)
    schedule_seconds = time.perf_counter() - planning_started
    backbone.to(device).train()
    params = list(backbone.parameters())
    if latent is not None:
        latent.to(device)
        params.extend(p for p in latent.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0, betas=(.9, .999),
                                  eps=1e-8)
    if accumulate is None:
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(steps * .01),
                                                   num_training_steps=steps)
    else:
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: cosine_budget_multiplier(schedule_positions[step], horizon))
    data_hash = digest(args.data)
    identity = {
        'arguments': {key: str(value) if isinstance(value, Path) else value
                      for key, value in vars(args).items()
                      if key not in {'resume', 'resume_from', 'stop_after', 'output'}},
        'data_sha256': data_hash, 'bank_sha256': digest(args.bank_manifest),
        'model_config_sha256': digest(args.model_config), 'initialization_sha256': initialization,
        'model_config': config.to_dict(),
        'planned_steps': steps, 'planned_tokens': planned_tokens, 'last_batch_cap': last_size,
        'schedule_progress_unit': 'optimizer_steps' if accumulate is None else progress_unit,
        'planned_schedule_progress': None if accumulate is None else schedule_positions[-1],
        'torch': str(torch.__version__),
        'implementation_sha256': {name: digest(Path(__file__).with_name(name)) for name in (
            'stage_ii_b_train.py', 'stage_ii_b_objective.py', 'stage_ii_b_replicas.py',
            'stage_ii_b_accumulation.py', 'stage_ii_b_cost.py', 'stage_ii_b_target_controls.py',
        )},
    }
    resume_path = args.output / 'resume.pt'
    loss_log = args.output / 'training.jsonl'
    units = dict.fromkeys(('emitted_tokens', 'source_tokens', 'auxiliary_tokens', 'scored_tokens',
                           'padded_forward_positions', 'examples', 'eligible_views',
                           'source_views', 'record_views', 'examples_without_views',
                           'ema_forward_tokens', 'auxiliary_examples', 'encoder_prefix_positions'), 0)
    operations = dict.fromkeys((*cost.microbatch(1, 1), *step_arithmetic), 0)
    milestone_records = {}
    seen_ids = set()
    stream_digest = hashlib.sha256()
    view_digest = hashlib.sha256()
    teacher_digest = hashlib.sha256()
    first_step = 1
    previous_seconds = 0.0
    if args.resume:
        if (args.output / 'run.json').exists():
            raise ValueError('training run is already complete')
        saved = torch.load(args.resume_from or resume_path, map_location='cpu', weights_only=True)
        if saved['identity'] != identity:
            raise ValueError('resume input or training settings changed')
        first_step = saved['step'] + 1
        for previous, (microbatches, _) in enumerate(islice(stream, first_step - 1), 1):
            views = plan_views(microbatches, args, record_marker, previous, active=latent is not None)
            for (epoch, examples), batch_views in zip(microbatches, views, strict=True):
                update_stream_digest(stream_digest, epoch, examples)
                update_view_digest(view_digest, epoch, examples, batch_views.views)
                update_teacher_digest(teacher_digest, epoch, examples, batch_views)
                seen_ids.update(meta['id'] for _, meta in examples)
        if (saved['stream_sha256'] != stream_digest.hexdigest() or
                saved['view_stream_sha256'] != view_digest.hexdigest() or
                saved['teacher_stream_sha256'] != teacher_digest.hexdigest()):
            raise ValueError('replayed training or target-view stream differs from the checkpoint')
        backbone.load_state_dict(saved['model'], strict=True)
        if latent is not None:
            latent.load_state_dict(saved['latent'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        units = saved['units']
        operations = saved['operations']
        milestone_records = saved['milestones']
        for item in milestone_records.values():
            archived = args.output / item['file']
            if not archived.exists():
                if item['step'] != saved['step']:
                    raise ValueError(f'archived token checkpoint is missing: {archived}')
                archive_resume(args.resume_from or resume_path, archived)
        previous_seconds = saved['training_seconds']
        replay_log(loss_log, saved['step'])
        torch.set_rng_state(saved['cpu_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        if token_milestones or budget_milestones:
            initial_path = args.output / 'initial.pt'
            persist_resume(initial_path, identity=identity, step=0, backbone=backbone,
                           latent=latent, optimizer=optimizer, scheduler=scheduler, units=units,
                           stream_digest=stream_digest, view_digest=view_digest, teacher_digest=teacher_digest,
                           elapsed=0., device=device, milestones={},
                           operations=operations)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    start_time = time.perf_counter()
    with loss_log.open('a' if args.resume else 'x') as logfile:
        for step in range(first_step, steps + 1):
            microbatches, scored_total = next(stream)
            learning_rate_used = optimizer.param_groups[0]['lr']
            planned_views = plan_views(microbatches, args, record_marker, step, active=latent is not None)
            views_total = sum(len(view_batch.teacher_targets) for view_batch in planned_views)
            reached = milestones_at_step.get(step, []) if budget_milestones else [
                token for token in token_milestones if schedule_positions[step - 1] < token <= schedule_positions[step]
                or step == steps and schedule_positions[step] < token]
            report_step = step == 1 or step % 10 == 0 or step == steps or bool(reached)
            metrics = []
            optimizer.zero_grad(set_to_none=True)
            realized_scored = realized_views = 0
            for (epoch, examples), view_batch in zip(microbatches, planned_views, strict=True):
                batch = collate(examples, bos=bos, eos=eos, record_marker=record_marker,
                                seed=args.seed, epoch=epoch, length=args.span,
                                source_only=args.source_only, device=device, selected_views=view_batch.views,
                                teacher_targets=view_batch.teacher_targets)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                    if is_bert:
                        base, scored, token_loss, source_mask, aux_mask = bert_terms(
                            backbone, batch, examples, policy=args.policy, seed=args.seed,
                            epoch=epoch, record_marker=record_marker)
                    else:
                        base, hidden, token_loss = ntp_terms(feature, batch)
                        scored = sum(len(tokens) for tokens, _ in examples)
                        source_mask = batch.source_mask
                        aux_mask = batch.target_mask & ~batch.source_mask
                    loss = base
                    pred = variance = None
                    diagnostics = {}
                    prefix_length = 0
                    view_count = batch.view_rows.numel()
                    use_latent = bool(view_batch.teacher_targets)
                    if use_latent:
                        if is_bert:
                            prefix = bert_prefix(feature, batch)
                            prefix_length = int(batch.contexts.max()) + 1
                            units['encoder_prefix_positions'] += prefix_length * view_count
                            pred, variance, diagnostics = latent.from_context(batch, prefix)
                        else:
                            pred, variance, diagnostics = latent(batch, hidden)
                        if accumulate is None:
                            loss = loss + args.prediction_weight * pred + args.variance_weight * variance
                    active_views = view_count if use_latent else 0
                    if accumulate is not None:
                        loss = normalized_microbatch(base, scored, scored_total, pred, active_views,
                                                     views_total, args.prediction_weight)
                loss.backward()
                length = batch.ids.shape[1] if is_bert else batch.target_mask.shape[1]
                for name, count in cost.microbatch(len(examples), length, active_views,
                                                  args.span, prefix_length).items():
                    operations[name] += count
                realized_scored += scored
                realized_views += active_views
                update_stream_digest(stream_digest, epoch, examples)
                update_view_digest(view_digest, epoch, examples, batch.views)
                update_teacher_digest(teacher_digest, epoch, examples, view_batch)
                for view in batch.views:
                    units['examples_without_views' if view is None else f'{view.region}_views'] += 1
                for tokens, meta in examples:
                    seen_ids.add(meta['id'])
                    units['emitted_tokens'] += len(tokens) + 1
                    units['source_tokens'] += meta['source_tokens']
                    units['auxiliary_tokens'] += len(tokens) - meta['source_tokens'] - 1
                    units['examples'] += 1
                units['scored_tokens'] += scored
                units['padded_forward_positions'] += batch.ids.numel() if is_bert else batch.target_mask.numel()
                units['eligible_views'] += view_count
                if use_latent:
                    units['ema_forward_tokens'] += batch.target_ids.numel()
                    units['auxiliary_examples'] += view_count
                if report_step:
                    with torch.no_grad():
                        metrics.append({
                            'loss': loss.detach(), 'base': base.detach() * scored,
                            'source_sum': (token_loss * source_mask).sum(), 'source_count': source_mask.sum(),
                            'aux_sum': (token_loss * aux_mask).sum(), 'aux_count': aux_mask.sum(),
                            'prediction': 0 if pred is None else pred.detach() * active_views,
                        })
            if accumulate is not None:
                if realized_scored != scored_total or realized_views != views_total:
                    raise ValueError(f'accumulated loss denominators differ from plan at step {step}')
                if progress_unit == 'estimated_operations':
                    realized_progress = sum(operations.values()) + sum(step_arithmetic.values())
                else:
                    realized_progress = units[progress_unit]
                if realized_progress != schedule_positions[step]:
                    raise ValueError(f'realized {progress_unit} schedule differs from plan at step {step}')
            norm = nn.utils.clip_grad_norm_(params, 1)
            optimizer.step()
            scheduler.step()
            if latent is not None:
                latent.update_target(feature, args.ema)
            for name, count in step_arithmetic.items():
                operations[name] += count
            if report_step:
                totals = {key: sum(row[key] for row in metrics) for key in metrics[0]}
                loss_value = float(totals['loss'])
                if not math.isfinite(loss_value):
                    raise ValueError(f'nonfinite training loss at step {step}')
                numbers = {
                    'step': step, 'loss': loss_value, 'learning_rate': learning_rate_used,
                    'mlm' if is_bert else 'ntp': float(totals['base'] / max(realized_scored, 1)),
                    'source_nll': float(totals['source_sum'] / totals['source_count'].clamp_min(1)),
                    'non_source_nll_including_eos': float(totals['aux_sum'] / totals['aux_count'].clamp_min(1)),
                    'gradient_norm': float(norm),
                    'prediction': float(totals['prediction'] / realized_views) if realized_views else None,
                    'variance_penalty': float(variance.detach()) if accumulate is None and variance is not None else None,
                    'diagnostics': {k: float(v) for k, v in diagnostics.items()} if accumulate is None else {},
                    'units': units, 'estimated_operations': operations,
                    'seconds': previous_seconds + time.perf_counter() - start_time,
                }
                print(json.dumps(numbers), file=logfile, flush=True)
            for budget in reached:
                prefix = 'tokens' if token_milestones else progress_unit.replace('_', '-')
                milestone_records[str(budget)] = {'file': f'{prefix}-{budget}.pt', 'step': step,
                                                   'emitted_tokens': units['emitted_tokens'],
                                                   'progress_unit': progress_unit,
                                                   'realized_budget': schedule_positions[step]}
            if (reached or args.checkpoint_every and step % args.checkpoint_every == 0
                    or args.stop_after == step):
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                persist_resume(resume_path, identity=identity, step=step, backbone=backbone,
                               latent=latent, optimizer=optimizer, scheduler=scheduler, units=units,
                               stream_digest=stream_digest, view_digest=view_digest, teacher_digest=teacher_digest,
                               elapsed=previous_seconds + time.perf_counter() - start_time,
                               device=device, milestones=milestone_records, operations=operations)
                for budget in reached:
                    archive_resume(resume_path, args.output / milestone_records[str(budget)]['file'])
            if args.stop_after == step and step < steps:
                return {'scope': 'development run paused at a saved step boundary',
                        'training_seconds': previous_seconds + time.perf_counter() - start_time,
                        'units': units}
    if device.type == 'cuda':
        torch.cuda.synchronize()
    seconds = previous_seconds + time.perf_counter() - start_time
    if planned_tokens is not None and units['emitted_tokens'] != planned_tokens:
        raise ValueError('realized token count differs from the deterministic token schedule')
    for item in milestone_records.values():
        item['sha256'] = digest(args.output / item['file'])
    result = {
        'scope': 'Stage II-B development; no held-out data or checkpoint selection',
        'architecture': args.architecture, 'base_objective': 'MLM' if is_bert else 'NTP',
        'policy': args.policy, 'objective': args.objective, 'seed': args.seed, 'steps': steps,
        'requested_emitted_tokens': args.tokens, 'last_batch_cap': last_size if batch_steps is not None else None,
        'requested_budget': steps if accumulate is None and args.tokens is None else horizon,
        'realized_budget': (steps if args.tokens is None else planned_tokens) if accumulate is None
        else schedule_positions[-1],
        'schedule_planning_seconds': schedule_seconds,
        'batch': args.batch, 'accumulated_scored_token_cap': accumulate,
        'length_bucket_within_update': args.length_bucket,
        'learning_rate_progress_unit': 'optimizer_steps' if accumulate is None else progress_unit,
        'token_milestones': milestone_records if token_milestones else {},
        'budget_milestones': milestone_records if budget_milestones else {},
        'initial_checkpoint_sha256': digest(args.output / 'initial.pt') if milestone_records else None,
        'learning_rate': args.learning_rate, 'eligible_policies': sorted({args.policy, *args.eligible}),
        'span_length': args.span, 'source_only': args.source_only, 'ema': args.ema,
        'prediction_weight': args.prediction_weight, 'variance_weight': args.variance_weight,
        'auxiliary_enabled': latent is not None,
        'match_control_views': args.match_control_views,
        'initialization_sha256': initialization, 'model_config': config.to_dict(),
        'dataset_sha256': data_hash, 'stream_sha256': stream_digest.hexdigest(),
        'view_stream_sha256': view_digest.hexdigest(),
        'teacher_stream_sha256': teacher_digest.hexdigest(),
        'eligible_examples_in_dataset': len(offsets), 'unique_document_ids_seen': len(seen_ids),
        'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device),
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None,
        'trainable_parameters': trainable_count, 'training_seconds': seconds,
        'resident_parameters': sum(p.numel() for p in backbone.parameters())
        + (0 if latent is None else sum(p.numel() for p in latent.parameters())),
        'units': units, 'estimated_operations': operations, 'log_sha256': digest(loss_log),
    }
    checkpoint = args.output / 'last.pt'
    temporary = checkpoint.with_suffix('.partial')
    torch.save(backbone.state_dict(), temporary)
    temporary.replace(checkpoint)
    result['checkpoint_sha256'] = digest(checkpoint)
    manifest = args.output / 'run.json'
    draft = manifest.with_suffix('.partial')
    draft.write_text(json.dumps(result, indent=2) + '\n')
    draft.replace(manifest)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('bank_manifest', type=Path)
    parser.add_argument('model_config', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--policy', choices=POLICIES, required=True)
    parser.add_argument('--objective', choices=OBJECTIVES, required=True)
    parser.add_argument('--architecture', choices=('gpt2', 'smollm2', 'bert'), default='gpt2')
    parser.add_argument('--seed', type=int, default=42)
    horizon = parser.add_mutually_exclusive_group(required=True)
    horizon.add_argument('--steps', type=int)
    horizon.add_argument('--tokens', type=int, help='Maximum emitted tokens, stopping at a whole-example boundary')
    horizon.add_argument('--source-tokens', type=int, help='Source exposure cap over full scored-token groups')
    horizon.add_argument('--scored-tokens', type=int, help='Scored exposure cap over full scored-token groups')
    horizon.add_argument('--flops', type=int, help='Estimated training operation cap over full scored-token groups')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--accumulate-scored', type=int,
                        help='Maximum scored tokens per optimizer update over whole examples')
    parser.add_argument('--length-bucket', action='store_true',
                        help='Reduce padding by sorting documents within each optimizer group and epoch')
    parser.add_argument('--learning-rate', type=float, default=5e-5)
    parser.add_argument('--span', type=int, default=16)
    parser.add_argument('--ema', type=float, default=.99)
    parser.add_argument('--prediction-weight', type=float, default=.1)
    parser.add_argument('--variance-weight', type=float, default=.1)
    parser.add_argument('--source-only', action='store_true')
    parser.add_argument('--match-control-views', action='store_true',
                        help='Use the same singleton-view exclusion in the unshuffled and shuffled hybrid controls')
    parser.add_argument('--checkpoint-every', type=int, default=0)
    parser.add_argument('--checkpoint-at-tokens', type=int, action='append', default=[],
                        help='Archive an exact training state at the first update crossing this exposure')
    parser.add_argument('--checkpoint-at-budget', type=int, action='append', default=[],
                        help='Archive the last optimizer boundary at or below this resource cap')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--resume-from', type=Path, help='Resume from an earlier archived state of the same run')
    parser.add_argument('--stop-after', type=int, help='Stop after saving this step without shortening the full schedule')
    parser.add_argument('--deterministic', action='store_true')
    parser.add_argument('--eligible', action='append', choices=POLICIES, default=[])
    parser.add_argument('--device', default='cuda')
    scale = parser.add_mutually_exclusive_group()
    scale.add_argument('--dry-run-size', action='store_true',
                       help='Use a small configuration for numerical and data-path smoke checks')
    scale.add_argument('--pilot-size', action='store_true', help='Use the approximately 25M-parameter development configuration')
    args = parser.parse_args()
    if args.architecture != 'gpt2' and args.pilot_size:
        parser.error('--pilot-size is specific to the GPT-2 engineering pilot')
    if any(value is not None and value < 1 for value in
           (args.steps, args.tokens, args.source_tokens, args.scored_tokens, args.flops)):
        parser.error('positive training horizon required')
    if args.checkpoint_every < 0 or args.stop_after is not None and args.stop_after < 1:
        parser.error('invalid checkpoint interval or stop step')
    if args.resume_from is not None:
        args.resume = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = train(args)
    print(json.dumps({'scope': result['scope'], 'seconds': result['training_seconds'],
                      'units': result['units']}, indent=2))


if __name__ == '__main__':
    main()
