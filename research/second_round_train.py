"""Token-matched second-round training schedules and dense positive controls."""

import hashlib
import json
import math
from pathlib import Path
from random import Random
import time

import torch
from torch.nn import functional as F

from .corpus import canonical_json, file_hash, write_json
from .lexicon import lexemes
from .model import ModelConfig
from .second_round_data import (ALPHABET, LEAF_NAMES, GATE_NAMES, TEXT_LAWS, TEXT_RULES,
                                TEMPLATES, Graph, graph_from_json, node_name, query, rule_name,
                                table_for)
from .synthetic import RULE_NAMES
from .train import TrainConfig, hardware, initialize, synchronize, update


ARMS = ('A', 'B', 'C', 'D', 'E')
RECORD_WIDTH = 64
PILOT_SEEDS = (2731, 4817)
SMALL = {'width': 256, 'layers': 6, 'heads': 4, 'context': 384}
LARGE = {'width': 512, 'layers': 8, 'heads': 8, 'context': 384}
BATCH = 96
PILOT_EPOCHS = 4
DENSE_EPOCHS = 8
ANNOTATION_START = ('annotation', ':')
ANNOTATION_END = ('end', 'annotation', '.')
ANSWER_MARKER = ('final', 'output', ':')


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


class Tokenizer:
    def __init__(self):
        # Vocabulary is generated from the declared grammar and all legal literals.
        operations = [*TEXT_RULES, *RULE_NAMES, *TEXT_LAWS]
        grammar = (
            'Device on the bench. Record the device. The technician lists the device. '
            'Inspect the device on the bench. The service record lists the device. '
            'The signal rack uses integer levels zero through four. '
            'Level 0 enters source amber. Source amber has level 0. '
            'Operation dax runs at node alpha. Node alpha runs operation dax. '
            'To alpha, connect amber first and blue second. '
            'The first input of alpha is amber and the second is blue. Final output: '
            'The stage applies rule dax. Its ordered inputs are 0 then 1. The queried value is output: '
            'Annotation: End annotation. Record node alpha applies operation dax. '
            'Left amber right blue observed intermediate value 0. Law table inputs values result. '
            'Input change leaf amber becomes level 0. '
            'Names left right first second labels rule ; = : , .'
        )
        self.vocabulary = ('<pad>', '<bos>', '<eos>') + tuple(sorted(set(lexemes(
            ' '.join([grammar, *operations, *LEAF_NAMES, *GATE_NAMES, *map(str, ALPHABET)])
        ))))
        self.lookup = {token: index for index, token in enumerate(self.vocabulary)}

    def ids(self, tokens):
        return tuple(self.lookup[token] for token in tokens)

    def prompt(self, text):
        return (1, *self.ids(lexemes(text)))

    def answer_ids(self, device):
        return torch.tensor(self.ids(map(str, ALPHABET)), device=device)


def record(graph, environment, table, gate, mode, width=RECORD_WIDTH):
    rule = graph.rules[gate]
    operation = rule_name(environment, rule)
    name = GATE_NAMES[gate]
    left, right = graph.inputs[gate]
    a, b = node_name(graph, left), node_name(graph, right)
    prefix = f'Record node {name} applies operation {operation}.'
    if mode == 'worked':
        first, second, result = graph.execute(table)[1][gate]
        content = f'Left {a} value {first}. Right {b} value {second}. Intermediate output {result}.'
    elif mode == 'rule':
        if environment == 'synthetic':
            values = '; '.join(' '.join(map(str, line)) for line in table[rule])
            law = 'Left input 0 1 2 3 4. Right input 0 1 2 3 4. Table: ' + values + '.'
        else:
            law = TEXT_LAWS[rule] + '.'
        content = law
    else:
        content = f'Left input {a}. Right input {b}. Node {name} runs operation {operation}.'
    tokens = lexemes(prefix + ' ' + content)
    if len(tokens) > width:
        raise ValueError('annotation record exceeded the locked budget')
    # Common neutral filler is scored in every annotated arm.
    return (*tokens, *('record',) * (width-len(tokens)))


def prepare_documents(directory, environment, arms, tokenizer):
    table = table_for(environment)
    train = rows(directory/'train.jsonl')
    primitive = rows(directory/'primitives.jsonl')
    needed_modes = {'worked'} if arms == ('dense',) else {'restatement', 'rule', 'worked', 'reordered'}
    docs = []
    for row in train:
        graph = graph_from_json(row['graph'])
        source = query(graph, environment, row['template_family']).removesuffix(' Final output:')
        prefix = tokenizer.prompt(source)
        answer = tokenizer.ids((*ANSWER_MARKER, str(row['expected']))) + (2,)
        variants = {'plain': prefix+answer}
        sections = {}
        for mode in sorted(needed_modes-{'reordered'}):
            width = 32 if arms == ('dense',) else RECORD_WIDTH
            sections[mode] = [record(graph,environment,table,i,mode,width) for i in range(len(graph.rules))]
        if 'reordered' in needed_modes:
            sections['reordered'] = sections['worked'][::-1]
            if sorted(sections['reordered']) != sorted(sections['worked']):
                raise ValueError('reordered arm changed the trace multiset')
            size = len(graph.leaves)
            dependency = any(port >= size for edge in graph.inputs for port in edge)
            if dependency and sections['reordered'] == sections['worked']:
                raise ValueError('reordering did not reverse a prerequisite relation')
        for mode, blocks in sections.items():
            suffix = (*ANNOTATION_START, *(word for block in blocks for word in block), *ANNOTATION_END)
            variants[mode] = (*prefix, *tokenizer.ids(suffix), *answer)
        if any(value[-len(answer):] != answer or value[:len(prefix)] != prefix for value in variants.values()):
            raise ValueError('matching changed the source or final output')
        if len({len(value) for key,value in variants.items() if key != 'plain'}) != 1:
            raise ValueError('appended lengths differ across annotated arms')
        docs.append((row['configuration_id'],len(prefix)-1,len(prefix)+len(answer)-1,variants))
    fact = []
    for row in primitive:
        graph = graph_from_json(row['graph'])
        for text in (row['lookup_prompt'], *(query(graph, environment, template) for template in TEMPLATES['train'])):
            tokens = (*tokenizer.prompt(text), tokenizer.lookup[str(row['expected'])], 2)
            fact.append(tokens)
    return docs,fact


def exposure(arm, epoch, index, epochs):
    if arm == 'dense':
        return 'worked' if (epoch+index) % 4 else 'plain'
    if arm == 'E':
        return 'worked' if epoch < epochs//2 else 'plain'
    if (epoch+index) % 2:
        return 'plain'
    return {'A':'restatement','B':'rule','C':'worked','D':'reordered'}[arm]


def schedule(count, seed, epochs):
    rng=Random(f'{seed}/base-order')
    for epoch in range(epochs):
        order=list(range(count))
        rng.shuffle(order)
        yield epoch, order


def audit_schedules(docs, primitive, seed, epochs, arms):
    import collections

    checks={}
    for arm in arms:
        stages=[]
        seen=collections.Counter()
        position=hashlib.sha256()
        for epoch, order in schedule(len(docs),seed,epochs):
            totals=collections.Counter()
            for i in order:
                identifier,source,plain,variants=docs[i]
                picked=exposure(arm,epoch,i,epochs)
                ids=variants[picked]
                position.update(identifier.encode())
                totals['source_tokens'] += source
                totals['scored_tokens'] += len(ids)-1
                totals['annotation_tokens'] += len(ids)-1-plain
                totals['annotated_encounters' if picked!='plain' else 'answer_only_encounters'] += 1
                if picked in {'worked','reordered'}:
                    seen[i]+=1
            stages.append(dict(totals))
        checks[arm]={'epochs':stages,'base_order_sha256':position.hexdigest(),
                     'optimizer_updates':epochs*math.ceil(len(docs)/(BATCH-12)),
                     'shared_primitive_examples':len(primitive),
                     'trace_encounters_by_example':dict(collections.Counter(seen.values())),
                     'truncations':0}
    if arms == ARMS:
        for metric in ('source_tokens','scored_tokens','annotation_tokens','annotated_encounters','answer_only_encounters'):
            if len({sum(stage.get(metric,0) for stage in checks[arm]['epochs']) for arm in arms}) != 1:
                raise ValueError(f'paired exposure mismatch at {metric}')
        expected={epochs//2:len(docs)}
        if any(checks[arm]['trace_encounters_by_example'] != expected for arm in ('C','D','E')):
            raise ValueError('fading changed cumulative trace repeats by example')
        for key in ('base_order_sha256','optimizer_updates','shared_primitive_examples'):
            if len({check[key] for check in checks.values()}) != 1:
                raise ValueError(f'paired schedule differs at {key}')
    return checks


def tensor_sha(model):
    state=hashlib.sha256()
    for name,value in model.state_dict().items():
        state.update(name.encode())
        state.update(value.detach().float().cpu().numpy().tobytes())
    return state.hexdigest()


def focus_final_answers(model, optimizer, matrix, tokenizer, rate, weight):
    for group in optimizer.param_groups:
        group['lr'] = rate
    optimizer.zero_grad(set_to_none=True)
    prefix, target = matrix[:, :-1], matrix[:, 1:]
    answer_position = ((prefix == tokenizer.lookup[':'])
                       & (F.pad(prefix[:, :-1], (1, 0)) == tokenizer.lookup['output']))
    emphasized = answer_position & torch.isin(target, tokenizer.answer_ids(matrix.device))
    weights = (target != 0).float() + emphasized.float() * (weight - 1)
    with torch.autocast(matrix.device.type, dtype=torch.bfloat16):
        logits = model(prefix)
        losses = F.cross_entropy(logits.flatten(0, 1), target.reshape(-1), reduction='none').view_as(target)
        loss = (losses * weights).sum() / weights.sum()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.detach(), norm.detach()


def train_one(directory, output, environment, arm, seed, *, scale='small', epochs=None,
              primitive_steps=0, final_answer_weight=1.):
    output.mkdir(parents=True, exist_ok=False)
    bench=json.loads((directory/'manifest.json').read_text())
    train_inputs=('train','primitives')
    if any(file_hash(directory/bench['records'][name]['file']) != bench['records'][name]['sha256']
           for name in train_inputs):
        raise ValueError('training inputs differ from the frozen benchmark')
    tokenizer=Tokenizer()
    arms=('dense',) if arm=='dense' else ARMS
    epochs=epochs or (DENSE_EPOCHS if arm=='dense' else PILOT_EPOCHS)
    if epochs < 2 or epochs%2:
        raise ValueError('matching requires an even number of encounters per example')
    docs, primitive=prepare_documents(directory,environment,arms,tokenizer)
    exposure_audit=audit_schedules(docs,primitive,seed,epochs,arms)
    steps=exposure_audit[arm]['optimizer_updates']+primitive_steps
    dimensions={'small':SMALL, 'calibrated-small':{**SMALL,'width':320,'heads':5}, 'large':LARGE}[scale]
    model_config=ModelConfig(vocabulary=len(tokenizer.vocabulary),**dimensions)
    config=TrainConfig(seed=seed,batch=BATCH,steps=steps,checkpoint_every=steps,
                       learning_rate=.0006,warmup_steps=32)
    device=torch.device('cuda')
    model,optimizer=initialize(model_config,config,device)
    initial=tensor_sha(model)
    torch.set_num_threads(2)
    info={'environment':environment,'arm':arm,'seed':seed,'scale':scale,'epochs':epochs,
          'model':{'vocabulary':len(tokenizer.vocabulary),**dimensions},
          'initialization_sha256':initial,'benchmark_sha256':file_hash(directory/'manifest.json'),
          'hardware':hardware(device),'steps':steps,'primitive_warmup_updates':primitive_steps,
          'final_answer_weight':final_answer_weight}
    write_json(output/'training-audit.json',exposure_audit)
    write_json(output/'identity.json',info)
    rng=Random(f'{seed}/primitive-order')
    primitive_order=list(range(len(primitive)))
    rng.shuffle(primitive_order)
    total=0
    step=0
    primitive_count=0
    clock=time.monotonic()
    def train_batch(batch):
        nonlocal total, step
        maximum=max(map(len,batch))
        if maximum>model_config.context:
            raise ValueError('training would truncate an input')
        matrix=torch.tensor([line+(0,)*(maximum-len(line)) for line in batch],device=device)
        rate=config.rate(step)
        if final_answer_weight>1:
            losses=focus_final_answers(model,optimizer,matrix,tokenizer,rate,final_answer_weight)
        else:
            losses=update(model,optimizer,matrix,0,rate)
        total+=sum(len(row)-1 for row in batch)
        step+=1
        return losses

    def primitive_batch(count):
        nonlocal primitive_count
        current=[primitive[primitive_order[i%len(primitive)]]
                 for i in range(primitive_count,primitive_count+count)]
        primitive_count+=count
        return current

    print(f'{environment} {arm} scale {scale} seed {seed}, {steps} H100 updates',flush=True)
    with (output/'training.jsonl').open('w') as log:
        for _ in range(primitive_steps):
            loss,norm=train_batch(primitive_batch(BATCH))
            if step==1 or step%100==0:
                print(canonical_json({'step':step,'epoch':-1,'loss':loss.item(),
                                      'gradient_norm':norm.item(),'total_loss_tokens':total,
                                      'elapsed_seconds':time.monotonic()-clock}),file=log,flush=True)
        for epoch, order in schedule(len(docs),seed,epochs):
            for start in range(0,len(order),BATCH-12):
                indices=order[start:start+BATCH-12]
                batch=[docs[i][3][exposure(arm,epoch,i,epochs)] for i in indices]
                batch.extend(primitive_batch(12))
                loss,norm=train_batch(batch)
                if step==1 or step%100==0 or step==steps:
                    print(canonical_json({'step':step,'epoch':epoch,'loss':loss.item(),'gradient_norm':norm.item(),
                                          'total_loss_tokens':total,'elapsed_seconds':time.monotonic()-clock}),
                          file=log,flush=True)
            print(f'{environment} {arm} epoch {epoch+1}/{epochs}',flush=True)
    synchronize(device)
    primitive_loss_tokens=sum(len(primitive[primitive_order[i%len(primitive)]])-1
                              for i in range(primitive_count))
    composed_loss_tokens=sum(stage['scored_tokens'] for stage in exposure_audit[arm]['epochs'])
    if step!=steps or total!=primitive_loss_tokens+composed_loss_tokens:
        raise ValueError('measured updates or loss tokens differ from the matched schedule')
    torch.save(model.state_dict(),output/'model.pt')
    info.update(total_loss_tokens=total,primitive_encounters=primitive_count,
                primitive_loss_tokens=primitive_loss_tokens,composed_loss_tokens=composed_loss_tokens,
                training_seconds=time.monotonic()-clock,peak_bytes=torch.cuda.max_memory_allocated(),
                checkpoint_sha256=file_hash(output/'model.pt'),
                training_log_sha256=file_hash(output/'training.jsonl'))
    write_json(output/'run.json',info)
    return model.eval(),tokenizer
