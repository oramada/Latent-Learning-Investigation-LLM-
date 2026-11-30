"""Development-only transfer from completed child records to complete prompts."""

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


app = modal.App('rse-second-round-fade-control')
SEED = 6391
PHASE = 4000


def variants(row,table,tokenizer):
    from research.second_round_data import describe, graph_from_json, query
    from research.second_round_train import record

    graph = graph_from_json(row['graph'])
    style = row['template_family']
    body = tokenizer.prompt(query(graph,'synthetic',style))
    child = replace(graph,rules=graph.rules[:1],inputs=graph.inputs[:1])
    prefix = tokenizer.prompt(describe(child,'synthetic',style))
    final, trace = graph.execute(table)
    if body[:len(prefix)]!=prefix or final!=row['expected']:
        raise ValueError('trace does not preserve the source and reference answer')
    long = tokenizer.ids(('annotation',':',*record(graph,'synthetic',table,0,'worked',32),
                          'end','annotation','.'))
    short = tokenizer.ids(('annotation',':','intermediate','output',str(trace[0][-1]),'.','end','annotation','.'))
    return body,prefix+long+body[len(prefix):],prefix+short+body[len(prefix):],final


@app.function(image=image,cpu=6,memory=16384,gpu='H100!',timeout=1800,volumes={'/rse':volume})
def run(protocol_sha256,parent_sha256,distill=False):
    import shutil
    import torch
    from torch.nn import functional as F

    sys.path.insert(0,'/opt/second-round')
    from research.corpus import canonical_json, write_json
    from research.model import ModelConfig
    from research.second_round_data import table_for
    from research.second_round_data import graph_from_json, query
    from research.second_round_eval import evaluate
    from research.second_round_staged_diagnosis import staged_scorer
    from research.second_round_train import Tokenizer, prepare_documents, rows
    from research.train import TrainConfig, hardware, initialize

    volume.reload()
    stage = Path('/rse/second-round-execution-v1/wiring-revision')
    plan = stage/'inputs/protocol.json'
    if hashfile(plan)!=protocol_sha256:
        raise ValueError('development data plan changed')
    bundle = (stage/'inputs/synthetic.tar.gz').read_bytes()
    if sha256(bundle).hexdigest()!=json.loads(plan.read_text())['bundles_sha256']['synthetic']:
        raise ValueError('development data changed')
    parent = stage/'routing-control/synthetic-6371/model.pt'
    if hashfile(parent)!=parent_sha256:
        raise ValueError('warm-start checkpoint changed')
    seed = 6397 if distill else SEED
    variant = 'distilled-control' if distill else 'fade-control'
    destination = stage/f'{variant}/synthetic-{seed}'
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
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision('high')
        tokenizer = Tokenizer()
        table = table_for('synthetic')
        training_rows = rows(data/'train.jsonl')
        facts = [variants(row,table,tokenizer) for row in training_rows]
        _, primitive = prepare_documents(data,'synthetic',('dense',),tokenizer)
        dims = json.loads((parent.parent/'run.json').read_text())['model']
        config = TrainConfig(seed=seed,batch=96,steps=3*PHASE,checkpoint_every=3*PHASE,
                             warmup_steps=128,learning_rate=.00018)
        device = torch.device('cuda')
        model,optimizer = initialize(ModelConfig(**dims),config,device)
        model.load_state_dict(torch.load(parent,map_location='cpu',weights_only=True))
        if distill:
            probability_chunks, feature_chunks = [], []
            model.eval()
            for start in range(0,len(training_rows),256):
                chunk = training_rows[start:start+256]
                prompts = [query(graph_from_json(item['graph']),'synthetic',item['template_family']) for item in chunk]
                probability, feature = staged_scorer(model,tokenizer,prompts)
                probability_chunks.append(probability)
                feature_chunks.append(feature.half())
            teacher_outputs = torch.cat(probability_chunks)
            teacher_features = torch.cat(feature_chunks)
            teacher_hits = (teacher_outputs.argmax(-1)==torch.tensor([item[-1] for item in facts]))
            print(f'Frozen staged teacher training-set accuracy {teacher_hits.float().mean().item():.3f}',flush=True)
            model.train()
        digit_ids = tokenizer.answer_ids(device)
        label = {tokenizer.lookup[str(i)]:i for i in range(5)}
        rng = Random(seed)
        start = time.monotonic()
        exposures = {'plain':0,'full_child_record':0,'child_value_only':0,'primitive':0,'input_tokens':0,
                     'successful_teacher_targets':0}
        with (work/'training.jsonl').open('w') as stream:
            for step in range(config.steps):
                stage_idx = step//PHASE
                hint_count = 0 if distill else (36,24,0)[stage_idx]
                chosen = rng.choices(range(len(facts)),k=72-hint_count)
                batch = [facts[i] for i in chosen]
                hidden = [item[0] for item in batch]
                hint = [item[stage_idx+1] for item in batch[:hint_count]]
                facts_now = rng.choices(primitive,k=24)
                prompts = hidden+hint+[item[:-2] for item in facts_now]
                targets = [item[-1] for item in batch]+[item[-1] for item in batch[:hint_count]]+[
                    label[item[-2]] for item in facts_now]
                assert len(prompts)==len(targets)==96
                width = max(map(len,prompts))
                if width>dims['context']:
                    raise ValueError('faded trace would truncate a prompt')
                matrix = torch.tensor([s+(0,)*(width-len(s)) for s in prompts],device=device)
                positions = torch.tensor([len(s)-1 for s in prompts],device=device)
                target = torch.tensor(targets,device=device)
                for group in optimizer.param_groups:
                    group['lr'] = config.rate(step)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    representation = model.hidden(matrix)[torch.arange(len(prompts),device=device),positions]
                logits = F.linear(representation.float(),model.token.weight.index_select(0,digit_ids).float())
                loss = F.cross_entropy(logits,target)
                if hint_count:
                    teacher = logits[len(hidden):72].detach().softmax(-1)
                    loss = loss+.5*F.kl_div(logits[:hint_count].log_softmax(-1),teacher,reduction='batchmean')
                    exposures[('full_child_record','child_value_only')[stage_idx]] += hint_count
                if distill:
                    good = teacher_hits[chosen].to(device).float()
                    soft_answer = teacher_outputs[chosen].to(device)
                    teacher_state = teacher_features[chosen].to(device).float()
                    denominator = good.sum().clamp_min(1.)
                    kl = F.kl_div(logits[:72].log_softmax(-1),soft_answer,reduction='none').sum(-1)
                    direction = F.cosine_similarity(representation[:72].float(),teacher_state)
                    loss = loss + ((.75*kl+.5*(1.-direction))*good).sum()/denominator
                    exposures['successful_teacher_targets'] += int(good.sum())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
                exposures['plain'] += len(hidden)
                exposures['primitive'] += 24
                exposures['input_tokens'] += sum(map(len,prompts))
                if step==0 or (step+1)%250==0:
                    hits = logits.argmax(-1)==target
                    report = {'step':step+1,'phase':stage_idx+1,'loss':loss.item(),
                              'plain_training_accuracy':hits[:len(hidden)].float().mean().item(),
                              'hinted_training_accuracy':hits[len(hidden):72].float().mean().item() if hint_count else None,
                              'primitive_accuracy':hits[72:].float().mean().item(),'seconds':time.monotonic()-start}
                    stream.write(canonical_json(report)+'\n')
                    stream.flush()
                    if (step+1)%2000==0:
                        print(report,flush=True)
        torch.cuda.synchronize()
        seconds = time.monotonic()-start
        checkpoint = work/'model.pt'
        torch.save(model.state_dict(),checkpoint)
        write_json(work/'run.json',{'seed':seed,'parent_sha256':parent_sha256,'model':dims,'steps':config.steps,
            'protocol_sha256':protocol_sha256,'benchmark_sha256':hashfile(data/'manifest.json'),
            'checkpoint_sha256':hashfile(checkpoint),'exposures':exposures,'training_seconds':seconds,
            'hardware':hardware(device),'peak_bytes':torch.cuda.max_memory_allocated(),
            'training_only_hints':(['frozen staged scores and conditional features on successful training examples']
                                    if distill else ['full first operation','named child value','answer-only']),
            'implementation_sha256':hashfile(Path('/opt/second-round/research/second_round_fade_control.py'))})
        summary = evaluate(model.eval(),tokenizer,data,'synthetic',work/'evaluation')
        shutil.copytree(work,destination,ignore=shutil.ignore_patterns('benchmark'),dirs_exist_ok=True)
        receipt = {'gate':summary['development_gate'],'files':
                   {p.relative_to(destination).as_posix():hashfile(p) for p in destination.rglob('*') if p.is_file()}}
        write_json(destination/'manifest.json',receipt)
        volume.commit()
        return receipt
