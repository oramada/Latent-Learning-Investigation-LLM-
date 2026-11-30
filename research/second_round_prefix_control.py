"""Development-only decoder training with node-prefix supervision."""

from dataclasses import replace
from hashlib import sha256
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


app = modal.App('rse-second-round-prefix-control')
SEED = 6361
UPDATES = 10000


def example(graph, style, table, tokenizer, source_targets):
    from research.second_round_data import GATE_NAMES, LEAF_NAMES, describe
    from research.second_round_pair_control import variants

    final, trace = graph.execute(table)
    forms, expected = variants(graph, 'synthetic', table, tokenizer, style)
    if expected != final:
        raise ValueError('training example disagrees with reference execution')
    sites = []
    for node, (left, right, answer) in enumerate(trace):
        prefix = replace(graph, rules=graph.rules[:node+1], inputs=graph.inputs[:node+1])
        description = describe(prefix, 'synthetic', style)
        ids = tokenizer.prompt(description)
        if any(form[:len(ids)] != ids for form in forms):
            raise ValueError('node supervision is not at the end of its wiring sentence')
        sites.append((len(ids)-1,answer,1.))
        if source_targets:
            sentence = tokenizer.prompt(description.rsplit('. ',1)[-1])[1:]
            sources = {tokenizer.lookup[name] for name in (*LEAF_NAMES[:len(graph.leaves)],*GATE_NAMES[:node])}
            references = [len(ids)-len(sentence)+i for i,token in enumerate(sentence) if token in sources]
            if len(references) != 2:
                raise ValueError('expected two source references in a wiring sentence')
            sites.extend((i,v,.5) for i,v in zip(references,(left,right),strict=True))
    return forms, final, sites


def dataset(data, tokenizer, source_targets):
    from research.second_round_data import graph_from_json, table_for
    from research.second_round_train import rows

    table = table_for('synthetic')
    outputs = []
    for row in rows(data / 'train.jsonl'):
        graph = graph_from_json(row['graph'])
        result = example(graph,row['template_family'],table,tokenizer,source_targets)
        if result[1] != row['expected']:
            raise ValueError('training example disagrees with reference execution')
        outputs.append(result)
    return outputs


def single_gate_examples(tokenizer,seed):
    from research.second_round_data import ALPHABET, Graph, table_for

    rng = Random(f'{seed}/one-gate-routing')
    table = table_for('synthetic')
    graphs = set()
    rows = []
    while len(rows) < 24000:
        leads = tuple(rng.choices(ALPHABET,k=4))
        ports = tuple(rng.choices(range(4),k=2))
        graph = Graph(leads,(rng.randrange(8),),(ports,))
        if graph in graphs:
            continue
        graphs.add(graph)
        rows.append(example(graph,rng.choice(('bench','worksheet')),table,tokenizer,True))
    return rows


@app.function(image=image, cpu=6, memory=16384, gpu='H100!', timeout=1800,
              volumes={'/rse': volume})
def run(protocol_sha256, parent_sha256, routing_curriculum=False):
    import shutil

    import torch
    from torch.nn import functional as F

    sys.path.insert(0, '/opt/second-round')
    from research.corpus import canonical_json, write_json
    from research.model import ModelConfig
    from research.second_round_eval import evaluate
    from research.second_round_train import Tokenizer, prepare_documents
    from research.train import TrainConfig, hardware, initialize

    volume.reload()
    stage = Path('/rse/second-round-execution-v1/wiring-revision')
    plan = stage / 'inputs/protocol.json'
    if hashfile(plan) != protocol_sha256:
        raise ValueError('development data plan changed')
    bundle = (stage / 'inputs/synthetic.tar.gz').read_bytes()
    if sha256(bundle).hexdigest() != json.loads(plan.read_text())['bundles_sha256']['synthetic']:
        raise ValueError('development data changed')
    seed = 6371 if routing_curriculum else SEED
    updates = 12000 if routing_curriculum else UPDATES
    prefix = 'routing-control' if routing_curriculum else 'prefix-control'
    parent_path = 'prefix-control/synthetic-6361/model.pt' if routing_curriculum else 'answer-control/synthetic-6353/model.pt'
    parent = stage / parent_path
    if hashfile(parent) != parent_sha256:
        raise ValueError('warm-start checkpoint changed')
    destination = stage / f'{prefix}/synthetic-{seed}'
    if (destination / 'manifest.json').is_file():
        return json.loads((destination / 'manifest.json').read_text())

    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        data = work / 'benchmark'
        data.mkdir()
        with tarfile.open(fileobj=BytesIO(bundle)) as archive:
            if any('confirmation' in member.name or not member.isfile() for member in archive.getmembers()):
                raise ValueError('development archive contains confirmation data')
            archive.extractall(data, filter='data')
        torch.set_num_threads(2)
        tokenizer = Tokenizer()
        examples = dataset(data, tokenizer,routing_curriculum)
        singles = single_gate_examples(tokenizer,seed) if routing_curriculum else []
        _, primitives = prepare_documents(data, 'synthetic', ('dense',), tokenizer)
        dims = json.loads((parent.parent / 'run.json').read_text())['model']
        if len(tokenizer.vocabulary) != dims['vocabulary']:
            raise ValueError('warm-start vocabulary changed')
        cfg = TrainConfig(seed=seed, batch=96, steps=updates, checkpoint_every=updates,
                          warmup_steps=120, learning_rate=.00014)
        device = torch.device('cuda')
        model, optimizer = initialize(ModelConfig(**dims), cfg, device)
        model.load_state_dict(torch.load(parent, map_location='cpu', weights_only=True))
        projected_digits = tokenizer.answer_ids(device)
        digit_labels = {tokenizer.lookup[str(i)]: i for i in range(5)}
        rng = Random(seed)
        started = time.monotonic()
        counts = {'input_tokens': 0, 'primitive_examples': 0, 'answer_only_examples': 0,
                  'traced_examples': 0, 'node_targets': 0, 'named_source_targets': 0, 'four_source_one_gate': 0}
        with (work / 'training.jsonl').open('w') as log:
            for step in range(updates):
                documents = rng.choices(primitives, k=24)
                final = [digit_labels[ids[-2]] for ids in documents]
                locations = []
                single_count = (72 if step < 4000 else 24) if routing_curriculum else 0
                single_batch = rng.choices(singles,k=single_count)
                device_batch = rng.choices(examples,k=72-single_count)
                for index, (forms, value, sites) in enumerate(single_batch+device_batch):
                    trace_format = index >= single_count and rng.random() < .5
                    counts['traced_examples' if trace_format else 'answer_only_examples'] += 1
                    locations.extend((len(documents), site, answer, importance) for site, answer, importance in sites)
                    documents.append(forms[trace_format])
                    final.append(value)
                width = max(map(len, documents))
                if width > dims['context']:
                    raise ValueError('control would truncate a training description')
                matrix = torch.tensor([ids + (0,)*(width-len(ids)) for ids in documents], device=device)
                final_sites = torch.tensor([len(ids)-3 for ids in documents], device=device)
                indices, positions, node_targets = torch.tensor([r[:3] for r in locations],device=device).T
                node_weights = torch.tensor([r[3] for r in locations],device=device)
                final_targets = torch.tensor(final, device=device)
                for group in optimizer.param_groups:
                    group['lr'] = cfg.rate(step)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    hidden = model.hidden(matrix)
                weights = model.token.weight.index_select(0, projected_digits).float()
                selected = hidden[torch.arange(len(documents), device=device), final_sites]
                final_scores = F.linear(selected.float(), weights)
                node_scores = F.linear(hidden[indices, positions].float(), weights)
                loss = F.cross_entropy(final_scores, final_targets) + (
                    F.cross_entropy(node_scores,node_targets,reduction='none')*node_weights).sum()/node_weights.sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                counts['input_tokens'] += sum(map(len, documents))
                counts['primitive_examples'] += 24
                source_count = sum(r[3] == .5 for r in locations)
                counts['node_targets'] += len(locations)-source_count
                counts['named_source_targets'] += source_count
                counts['four_source_one_gate'] += single_count
                if step == 0 or (step+1) % 250 == 0:
                    report = {'step': step+1, 'loss': loss.item(), 'seconds': time.monotonic()-started,
                              'primitive_accuracy': (final_scores[:24].argmax(-1) == final_targets[:24]).float().mean().item(),
                              'training_final_accuracy': (final_scores[24:].argmax(-1) == final_targets[24:]).float().mean().item()}
                    auxiliary_correct = node_scores.argmax(-1) == node_targets
                    report['node_accuracy'] = auxiliary_correct[node_weights==1.].float().mean().item()
                    if routing_curriculum:
                        report['named_source_accuracy'] = auxiliary_correct[node_weights==.5].float().mean().item()
                        report['four_source_one_gate_accuracy'] = (
                            final_scores[24:24+single_count].argmax(-1)==final_targets[24:24+single_count]).float().mean().item()
                    log.write(canonical_json(report)+'\n')
                    log.flush()
                    if (step+1) % 2000 == 0:
                        print(report, flush=True)
        torch.cuda.synchronize()
        elapsed = time.monotonic()-started
        checkpoint = work / 'model.pt'
        torch.save(model.state_dict(), checkpoint)
        write_json(work / 'run.json', {'seed': seed, 'parent_sha256': parent_sha256, 'model': dims,
                    'checkpoint_sha256': hashfile(checkpoint), 'benchmark_sha256': hashfile(data/'manifest.json'),
                    'protocol_sha256': protocol_sha256, 'training_seconds': elapsed, 'steps': updates,
                    'peak_bytes': torch.cuda.max_memory_allocated(), 'counts': counts, 'hardware': hardware(device),
                    'architecture': 'unchanged decoder with value supervision at each node wiring sentence boundary',
                    'routing_curriculum': routing_curriculum, 'implementation_sha256':
                    hashfile(Path('/opt/second-round/research/second_round_prefix_control.py'))})
        summary = evaluate(model.eval(), tokenizer, data, 'synthetic', work/'evaluation')
        shutil.copytree(work, destination, ignore=shutil.ignore_patterns('benchmark'), dirs_exist_ok=True)
        receipt = {'gate': summary['development_gate'], 'files':
                   {p.relative_to(destination).as_posix(): hashfile(p) for p in destination.rglob('*') if p.is_file()}}
        write_json(destination/'manifest.json', receipt)
        volume.commit()
        return receipt
