"""Train a wider synthetic decoder with additional in-split wiring configurations."""

from hashlib import sha256
from io import BytesIO
from itertools import permutations
import json
from pathlib import Path
from random import Random
import sys
import tarfile
import tempfile
import time

import modal

from .second_round_wiring_modal import hashfile, image, volume


app = modal.App('rse-second-round-scale-control')
SEED = 6421
SINGLE_STEPS = 3000
STEPS = 13000
TRAINING_PAIRS = 100000


def expanded_pairs(manifest, tokenizer):
    from research.second_round_data import ALPHABET, table_for, verify
    from research.second_round_prefix_control import example
    from research.second_round_wiring import graph

    rng = Random(f'{SEED}/expanded-training-graphs')
    table = table_for('synthetic')
    choices = list(permutations(range(8),2))
    motifs = [tuple(motif) for motif in manifest['motifs']['train']]
    forbidden = {tuple(motif) for phase in ('development','confirmation') for motif in manifest['motifs'][phase]}
    if forbidden.intersection(motifs):
        raise ValueError('registered motifs overlap')
    emitted = set()
    digest = sha256()
    pairs = []
    while len(pairs)<TRAINING_PAIRS:
        motif = rng.choice(motifs)
        rules = rng.choice(choices)
        values = tuple(rng.choices(ALPHABET,k=4))
        left,right = [graph(motif,rules,values,port) for port in rng.sample(range(4),2)]
        ids = [left.identifier,right.identifier]
        if any(identifier in emitted for identifier in ids):
            continue
        final = [verify(part,'synthetic',table) for part in (left,right)]
        if final[0]==final[1]:
            continue
        style = rng.choice(('bench','worksheet'))
        forms = tuple(example(part,style,table,tokenizer,True) for part in (left,right))
        if [form[1] for form in forms]!=final:
            raise ValueError('independent training labels differ from worked records')
        pairs.append(forms)
        emitted.update(ids)
        for identifier in ids:
            digest.update(identifier.encode())
    return pairs,digest.hexdigest()


@app.function(image=image,cpu=8,memory=32768,gpu='H100!',timeout=3600,volumes={'/rse':volume})
def run(protocol_sha256,scale=100,warmup_seed=None):
    import shutil
    import torch
    from torch.nn import functional as F

    sys.path.insert(0,'/opt/second-round')
    from research.corpus import canonical_json, write_json
    from research.model import ModelConfig
    from research.second_round_eval import evaluate
    from research.second_round_prefix_control import single_gate_examples
    from research.second_round_train import Tokenizer, prepare_documents, tensor_sha
    from research.train import SCALES, TrainConfig, hardware, initialize

    volume.reload()
    stage = Path('/rse/second-round-execution-v1/wiring-revision')
    plan = stage/'inputs/protocol.json'
    if hashfile(plan)!=protocol_sha256:
        raise ValueError('development data plan changed')
    bundle = (stage/'inputs/synthetic.tar.gz').read_bytes()
    if sha256(bundle).hexdigest()!=json.loads(plan.read_text())['bundles_sha256']['synthetic']:
        raise ValueError('development data changed')
    if scale not in (25,100):
        raise ValueError('unregistered development scale')
    if warmup_seed is not None and warmup_seed not in (2731,4817):
        raise ValueError('unregistered supplemental pilot seed')
    seed = SEED if warmup_seed is None else warmup_seed
    label = ('scale-control' if scale==100 else 'scale-control-small') if warmup_seed is None else f'shared-warmup/{scale}m'
    destination = stage/f'{label}/synthetic-{seed}'
    if (destination/'manifest.json').is_file():
        return json.loads((destination/'manifest.json').read_text())
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        data = work/'benchmark'
        data.mkdir()
        with tarfile.open(fileobj=BytesIO(bundle)) as archive:
            if any('confirmation' in member.name or not member.isfile() for member in archive.getmembers()):
                raise ValueError('development archive contains confirmation data')
            archive.extractall(data,filter='data')
        tokenizer = Tokenizer()
        torch.set_num_threads(2)
        width,layers,heads = SCALES[scale]
        dims = {'width':width,'layers':layers,'heads':heads,'context':384,'vocabulary':len(tokenizer.vocabulary)}
        settings = TrainConfig(seed=seed,batch=128,steps=STEPS,checkpoint_every=STEPS,
                               warmup_steps=256,learning_rate=.00023)
        device = torch.device('cuda')
        model,optimizer = initialize(ModelConfig(**dims),settings,device)
        initialization = tensor_sha(model)
        singles = single_gate_examples(tokenizer,seed)
        _,primitives = prepare_documents(data,'synthetic',('dense',),tokenizer)
        manifest = json.loads((data/'manifest.json').read_text())
        pairs, corpus_hash = expanded_pairs(manifest,tokenizer) if warmup_seed is None else ([],None)
        print(f'Prepared {len(pairs)} distinct in-split pairs',flush=True)
        targets5 = tokenizer.answer_ids(device)
        digits = {tokenizer.lookup[str(value)]:value for value in range(5)}
        rng = Random(seed)
        start = time.monotonic()
        counters = dict(input_tokens=0,primitive=0,single_gate=0,paired_devices=0,traced_devices=0,
                        node_value_targets=0,source_value_targets=0)
        with (work/'training.jsonl').open('w') as log:
            for step in range(STEPS if warmup_seed is None else SINGLE_STEPS):
                count = 0 if step<SINGLE_STEPS else 44
                num_singles = 128-24-2*count
                documents, labels, auxiliaries = [], [], []
                sampled = [part for pair in rng.choices(pairs,k=count) for part in pair]
                sampled.extend(rng.choices(singles,k=num_singles))
                for index,(forms,value,sites) in enumerate(sampled):
                    traced = index<2*count and rng.random()<.25
                    documents.append(forms[traced][:-2])
                    labels.append(value)
                    auxiliaries.extend((index,position,out,weight) for position,out,weight in sites)
                    counters['traced_devices'] += traced
                extra = rng.choices(primitives,k=24)
                documents.extend(item[:-2] for item in extra)
                labels.extend(digits[item[-2]] for item in extra)
                max_length = max(map(len,documents))
                if max_length>dims['context']:
                    raise ValueError('would truncate training prompts')
                matrix = torch.tensor([item+(0,)*(max_length-len(item)) for item in documents],device=device)
                final_sites = torch.tensor([len(item)-1 for item in documents],device=device)
                final_labels = torch.tensor(labels,device=device)
                idx,node_sites,node_labels = torch.tensor([row[:3] for row in auxiliaries],device=device).T
                aux_weights = torch.tensor([row[3] for row in auxiliaries],device=device)
                for group in optimizer.param_groups:
                    group['lr'] = settings.rate(step)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    hidden = model.hidden(matrix)
                weights = model.token.weight.index_select(0,targets5).float()
                outputs = F.linear(hidden[torch.arange(len(documents),device=device),final_sites].float(),weights)
                aux_logits = F.linear(hidden[idx,node_sites].float(),weights)
                value_loss = F.cross_entropy(outputs,final_labels)
                aux_loss = (F.cross_entropy(aux_logits,node_labels,reduction='none')*aux_weights).sum()/aux_weights.sum()
                loss = value_loss+.45*aux_loss
                if count:
                    gold = final_labels[:2*count]
                    foil = gold.view(-1,2).flip(-1).reshape(-1)
                    index = torch.arange(len(gold),device=device)
                    loss = loss+.4*F.softplus(outputs[index,foil]-outputs[index,gold]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
                counters['input_tokens'] += sum(map(len,documents))
                counters['primitive'] += 24
                counters['single_gate'] += num_singles
                counters['paired_devices'] += 2*count
                node_count = sum(row[3]==1. for row in auxiliaries)
                counters['node_value_targets'] += node_count
                counters['source_value_targets'] += len(auxiliaries)-node_count
                if step==0 or (step+1)%250==0:
                    correct = outputs.argmax(-1)==final_labels
                    status = {'step':step+1,'seconds':time.monotonic()-start,'loss':loss.item(),
                        'primitive_accuracy':correct[-24:].float().mean().item(),
                        'single_gate_accuracy':correct[2*count:-24].float().mean().item(),
                        'pair_accuracy':correct[:2*count].view(-1,2).all(-1).float().mean().item() if count else None}
                    log.write(canonical_json(status)+'\n')
                    log.flush()
                    if (step+1)%1000==0:
                        print(status,flush=True)
        torch.cuda.synchronize()
        checkpoint = work/'model.pt'
        torch.save(model.state_dict(),checkpoint)
        write_json(work/'run.json',{'seed':seed,'model':dims,'parameters':sum(p.numel() for p in model.parameters()),
                  'steps':STEPS if warmup_seed is None else SINGLE_STEPS,
                  'single_gate_warmup_steps':SINGLE_STEPS,'expanded_pairs':len(pairs),
                  'expanded_training_configurations_sha256':corpus_hash,'initialization_sha256':initialization,
                  'protocol_sha256':protocol_sha256,'benchmark_sha256':hashfile(data/'manifest.json'),
                  'checkpoint_sha256':hashfile(checkpoint),'counts':counters,
                  'training_seconds':time.monotonic()-start,'hardware':hardware(device),
                  'peak_bytes':torch.cuda.max_memory_allocated(),
                  'implementation_sha256':hashfile(Path('/opt/second-round/research/second_round_scale_control.py'))})
        gate = (evaluate(model.eval(),tokenizer,data,'synthetic',work/'evaluation')['development_gate']
                if warmup_seed is None else None)
        shutil.copytree(work,destination,ignore=shutil.ignore_patterns('benchmark'),dirs_exist_ok=True)
        receipt = {'gate':gate,'files':
                   {p.relative_to(destination).as_posix():hashfile(p) for p in destination.rglob('*') if p.is_file()}}
        write_json(destination/'manifest.json',receipt)
        volume.commit()
        return receipt
