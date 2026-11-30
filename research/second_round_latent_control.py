"""Qualify an internally carried intermediate under the complete synthetic prompt."""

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


app = modal.App('rse-second-round-latent-control')
SEED = 6383
STEPS = 10000


@app.function(image=image,cpu=6,memory=16384,gpu='H100!',timeout=1800,volumes={'/rse':volume})
def run(protocol_sha256, parent_sha256):
    import shutil

    import torch
    from torch.nn import functional as F

    sys.path.insert(0,'/opt/second-round')
    from research.corpus import canonical_json, write_json
    from research.model import ModelConfig
    from research.second_round_eval import evaluate
    from research.second_round_latent_decoder import LatentDecoder
    from research.second_round_pair_control import training_pairs
    from research.second_round_train import Tokenizer, prepare_documents
    from research.train import TrainConfig, hardware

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
    destination = stage/f'latent-control/synthetic-{SEED}'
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
        torch.manual_seed(SEED)
        tokenizer = Tokenizer()
        dims = json.loads((parent.parent/'run.json').read_text())['model']
        weights = torch.load(parent,map_location='cpu',weights_only=True)
        model = LatentDecoder(ModelConfig(**dims),tokenizer,weights).cuda()
        pairs = training_pairs(data,'synthetic',tokenizer,SEED)
        _, primitives = prepare_documents(data,'synthetic',('dense',),tokenizer)
        digit_labels = {tokenizer.lookup[str(i)]:i for i in range(5)}
        device = torch.device('cuda')

        def matrix(documents):
            width = max(map(len,documents))
            if width>dims['context']:
                raise ValueError('latent control would truncate a training item')
            return torch.tensor([ids+(0,)*(width-len(ids)) for ids in documents],device=device)

        saved_child = []
        for start in range(0,len(pairs),96):
            items = [example[0] for forms,_ in pairs[start:start+96] for example in forms]
            with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
                saved_child.extend(model.child_distribution(matrix(items)).view(-1,2,5).cpu().tolist())
        if any(not .99<=sum(probabilities)<=1.01 for pair in saved_child for probabilities in pair):
            raise ValueError('latent anchor was missing from a training item')
        cfg = TrainConfig(seed=SEED,batch=96,steps=STEPS,checkpoint_every=STEPS,
                          warmup_steps=128,learning_rate=.00015)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg.learning_rate,
                                      betas=(.9,.95),fused=True)
        rng = Random(SEED)
        start = time.monotonic()
        counts = {'input_tokens':0,'paired_devices':0,'traced_devices':0,'primitives':0}
        with (work/'training.jsonl').open('w') as stream:
            for step in range(STEPS):
                docs, child = [], []
                for i in rng.choices(range(len(pairs)),k=36):
                    forms, _ = pairs[i]
                    use_trace = rng.random() < .5*(1.-step/STEPS)
                    docs.extend(example[use_trace] for example in forms)
                    child.extend(saved_child[i])
                    counts['traced_devices'] += 2*use_trace
                docs.extend(rng.choices(primitives,k=24))
                child.extend([([0.]*5)]*24)
                probability = torch.tensor(child,device=device)
                ids = matrix(docs)
                targets = torch.tensor([digit_labels[doc[-2]] for doc in docs],device=device)
                positions = torch.tensor([len(doc)-3 for doc in docs],device=device)
                for group in optimizer.param_groups:
                    group['lr'] = cfg.rate(step)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    feature = model.hidden(ids,child_probabilities=probability)[torch.arange(len(docs),device=device),positions]
                output = F.linear(feature.float(),model.token.weight.index_select(0,model.digits).float())
                offered = output[:72]
                gold = targets[:72]
                swapped = gold.view(-1,2).flip(-1).reshape(-1)
                row = torch.arange(len(gold),device=device)
                margin = F.softplus(offered[row,swapped]-offered[row,gold]).mean()
                loss = F.cross_entropy(output,targets)+.35*margin
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
                counts['input_tokens'] += sum(map(len,docs))
                counts['paired_devices'] += 72
                counts['primitives'] += 24
                if step==0 or (step+1)%250==0:
                    hits = output.argmax(-1)==targets
                    record = {'step':step+1,'loss':loss.item(),'train_device_accuracy':hits[:72].float().mean().item(),
                              'train_pair_accuracy':hits[:72].view(-1,2).all(-1).float().mean().item(),
                              'primitive_accuracy':hits[72:].float().mean().item(),'seconds':time.monotonic()-start}
                    stream.write(canonical_json(record)+'\n')
                    stream.flush()
                    if (step+1)%2000==0:
                        print(record,flush=True)
        torch.cuda.synchronize()
        duration = time.monotonic()-start
        checkpoint = work/'model.pt'
        torch.save(model.state_dict(),checkpoint)
        write_json(work/'run.json',{'seed':SEED,'parent_sha256':parent_sha256,'model':dims,'steps':STEPS,
                   'protocol_sha256':protocol_sha256,'benchmark_sha256':hashfile(data/'manifest.json'),
                   'checkpoint_sha256':hashfile(checkpoint),'counts':counts,'training_seconds':duration,
                   'hardware':hardware(device),'peak_bytes':torch.cuda.max_memory_allocated(),
                   'architecture':'decoder with frozen self-predicted child distribution embedded at the child boundary and at references to that node; no external intermediate'} )
        summary = evaluate(model.eval(),tokenizer,data,'synthetic',work/'evaluation')
        shutil.copytree(work,destination,ignore=shutil.ignore_patterns('benchmark'),dirs_exist_ok=True)
        receipt = {'gate':summary['development_gate'],'files':
                   {p.relative_to(destination).as_posix():hashfile(p) for p in destination.rglob('*') if p.is_file()}}
        write_json(destination/'manifest.json',receipt)
        volume.commit()
        return receipt
