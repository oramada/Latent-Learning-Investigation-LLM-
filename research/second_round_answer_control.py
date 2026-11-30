"""Develop a synthetic decoder with loss focused on primitive, trace, and final values."""

from io import BytesIO
import json
from pathlib import Path
from random import Random
import sys
import tarfile
import tempfile
import time

import modal

from .second_round_wiring_modal import hashfile, image, volume


app = modal.App('rse-second-round-answer-control')
SEED = 6353
WARMUP_STEPS = 2000
TOTAL_STEPS = 12000


@app.function(image=image, cpu=6, memory=16384, gpu='H100!', timeout=1800,
              volumes={'/rse': volume})
def run(plan_sha256):
    from hashlib import sha256
    import shutil

    import torch
    from torch.nn import functional as F

    sys.path.insert(0, '/opt/second-round')
    from research.corpus import canonical_json, write_json
    from research.model import ModelConfig
    from research.second_round_data import ALPHABET
    from research.second_round_eval import evaluate
    from research.second_round_pair_control import training_pairs
    from research.second_round_train import LARGE, Tokenizer, prepare_documents, tensor_sha
    from research.train import TrainConfig, hardware, initialize, synchronize

    volume.reload()
    stage = Path('/rse/second-round-execution-v1/wiring-revision')
    plan = stage / 'inputs/protocol.json'
    if hashfile(plan) != plan_sha256:
        raise ValueError('development data plan changed')
    bundle = (stage / 'inputs/synthetic.tar.gz').read_bytes()
    if sha256(bundle).hexdigest() != json.loads(plan.read_text())['bundles_sha256']['synthetic']:
        raise ValueError('development data changed')
    destination = stage / f'answer-control/synthetic-{SEED}'
    if (destination / 'manifest.json').exists():
        return json.loads((destination / 'manifest.json').read_text())

    with tempfile.TemporaryDirectory() as directory:
        torch.set_num_threads(2)
        work = Path(directory)
        data = work / 'benchmark'
        data.mkdir()
        with tarfile.open(fileobj=BytesIO(bundle)) as archive:
            if any('confirmation' in member.name or not member.isfile() for member in archive.getmembers()):
                raise ValueError('development data cannot include confirmation')
            archive.extractall(data, filter='data')

        tokenizer = Tokenizer()
        cases = training_pairs(data, 'synthetic', tokenizer, SEED)
        _, primitives = prepare_documents(data, 'synthetic', ('dense',), tokenizer)
        dims = {**LARGE, 'vocabulary': len(tokenizer.vocabulary)}
        cfg = TrainConfig(seed=SEED, batch=96, steps=TOTAL_STEPS, checkpoint_every=TOTAL_STEPS,
                          learning_rate=.0003, warmup_steps=128)
        device = torch.device('cuda')
        model, optimizer = initialize(ModelConfig(**dims), cfg, device)
        initial = tensor_sha(model)
        digits = tokenizer.answer_ids(device)
        digit_indices = {tokenizer.lookup[str(value)]: i for i, value in enumerate(ALPHABET)}
        rng = Random(SEED)
        compute = {'input_tokens': 0, 'supervised_final_values': 0, 'supervised_intermediate_values': 0,
                   'answer_only_devices': 0, 'traced_devices': 0, 'primitive_encounters': 0}
        output_word = tokenizer.lookup['output']
        start = time.monotonic()

        with (work / 'training.jsonl').open('w') as log:
            for step in range(TOTAL_STEPS):
                prim_count = 96 if step < WARMUP_STEPS else 32
                documents = rng.choices(primitives, k=prim_count)
                if step >= WARMUP_STEPS:
                    for pair, _ in rng.choices(cases, k=32):
                        for plain, worked in pair:
                            traced = rng.random() < .5
                            documents.append(worked if traced else plain)
                            compute['traced_devices' if traced else 'answer_only_devices'] += 1
                positions = [(i, len(doc)-3, doc[-2], 1.) for i, doc in enumerate(documents)]
                positions += [(i, pos, doc[pos+1], .75) for i, doc in enumerate(documents)
                              for pos in range(len(doc)-3) if doc[pos] == output_word and doc[pos+1] in digit_indices]
                ix, sites, answers, weights = zip(*positions, strict=True)
                extent = max(map(len, documents))
                if extent > dims['context']:
                    raise ValueError('control would truncate the prompt')
                matrix = torch.tensor([doc + (0,)*(extent-len(doc)) for doc in documents], device=device)
                target = torch.tensor([digit_indices[token] for token in answers], device=device)
                weighting = torch.tensor(weights, device=device)
                for group in optimizer.param_groups:
                    group['lr'] = cfg.rate(step)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    hidden = model.hidden(matrix)[ix, sites]
                logits = F.linear(hidden.float(), model.token.weight.index_select(0, digits).float())
                loss = (F.cross_entropy(logits, target, reduction='none') * weighting).sum() / weighting.sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                compute['input_tokens'] += sum(len(doc) for doc in documents)
                compute['supervised_final_values'] += len(documents)
                compute['supervised_intermediate_values'] += len(positions)-len(documents)
                compute['primitive_encounters'] += prim_count
                if step == 0 or (step+1) % 250 == 0:
                    result = {'step': step+1, 'loss': loss.item(), 'elapsed_seconds': time.monotonic()-start,
                              'primitive_accuracy': (logits[:prim_count].argmax(-1) == target[:prim_count]).float().mean().item(),
                              'device_accuracy': (logits[prim_count:len(documents)].argmax(-1) ==
                                                  target[prim_count:len(documents)]).float().mean().item()
                              if prim_count < len(documents) else None}
                    log.write(canonical_json(result)+'\n')
                    log.flush()
                    if (step+1) % 2000 == 0:
                        print(result, flush=True)
        synchronize(device)
        run = {'training_seconds': time.monotonic()-start, 'hardware': hardware(device), 'model': dims,
               'seed': SEED, 'steps': TOTAL_STEPS, 'primitive_warmup_steps': WARMUP_STEPS,
               'initialization_sha256': initial, 'benchmark_sha256': hashfile(data / 'manifest.json'),
               'plan_sha256': plan_sha256, 'trace_weight': .75, 'training_counts': compute}
        checkpoint = work / 'model.pt'
        torch.save(model.state_dict(), checkpoint)
        run['checkpoint_sha256'] = hashfile(checkpoint)
        write_json(work / 'run.json', run)
        summary = evaluate(model.eval(), tokenizer, data, 'synthetic', work / 'evaluation')
        shutil.copytree(work, destination, ignore=shutil.ignore_patterns('benchmark'), dirs_exist_ok=True)
        receipt = {'gate': summary['development_gate'], 'files':
                   {p.relative_to(destination).as_posix(): hashfile(p) for p in destination.rglob('*') if p.is_file()}}
        write_json(destination / 'manifest.json', receipt)
        volume.commit()
        return receipt
