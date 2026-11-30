"""Triggered graph-extraction diagnostic after the locked wire probe fails."""

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import sys
from time import monotonic

import modal

from .original_frozen_score import image,load_original,read_run,require,volume
from .second_round_wiring_modal import hashfile

app=modal.App('rse-original-frozen-device-hidden-extraction-v1')


@app.function(image=image,gpu='H100!',cpu=6,memory=16384,timeout=900,max_containers=6,volumes={'/rse':volume})
def extract(protocol_sha,key,source_sha):
    sys.path.insert(0,'/opt/second-round')
    import numpy as np
    import torch

    from research.corpus import write_json
    from research.original_frozen_localize import fit_linear,flatten,forward,harvest
    from research.second_round_data import Graph,graph_from_json,query
    from research.second_round_eval import judgment
    from research.second_round_train import Tokenizer,rows

    torch.set_num_threads(2)
    root,plan=read_run(protocol_sha)
    require(Path('/opt/second-round/research/original_frozen_hidden_graph.py'),source_sha)
    assert '/25m/E/' in key
    model,_=load_original(plan,key)
    tokenizer=Tokenizer()
    layer=plan['scales']['25m']['readout']['layer']
    fit=plan['fit']
    test=plan['panel']
    train=flatten(rows(require(root/fit['file'],fit['sha256']))[:plan['fit_budget_pairs']],False)
    test=flatten(rows(require(root/test['file'],test['sha256'])),False)
    started=monotonic()
    # Use the full-prefix configured readout site so the feature has seen each clause.
    # The role labels come only from the existing development fit panel.
    train_z,_=harvest(model,tokenizer,train,[layer])
    test_z,_=harvest(model,tokenizer,test,[layer])
    x=np.stack(list(train_z[layer,'pre_answer'].values()))
    y=np.stack(list(test_z[layer,'pre_answer'].values()))
    labels=[(*v.row['leaves'],*v.row['rules'],*v.roles) for v in train.values()]
    recovery=[]
    for field in zip(*labels,strict=True):
        head=fit_linear(x,field)
        recovery.append(head.predict(y) if head is not None else np.full(len(y),field[0]))
    recovery=np.stack(recovery,axis=1)
    outputs=[]
    for name in ('model_hidden_graph','verified_graph'):
        prompts,graphs=[],[]
        for v,codes in zip(test.values(),recovery,strict=True):
            values=tuple(map(int,codes))
            graph=(Graph(values[:4],values[4:6],(values[6:8],values[8:10]))
                   if name=='model_hidden_graph' else graph_from_json(v.row))
            prompts.append(query(graph,'synthetic','bench'))
            graphs.append(graph)
        raw,prob=forward(model,tokenizer,prompts)
        for v,g,a,p in zip(test.values(),graphs,raw,prob,strict=True):
            outputs.append(dict(group=v.pair,twin=v.twin,configuration_id=v.row['configuration_id'],
                  family=v.family,method=name,motif=v.motif,recovered_graph_id=g.identifier,
                  graph={'leaves':g.leaves,'rules':g.rules,'inputs':g.inputs},
                  exact_graph=g.identifier==v.row['configuration_id'],answer_logits=a.tolist(),
                  **judgment(p,v.row['expected'])))
    destination=root/'hidden-extraction'/key
    destination.mkdir(parents=True,exist_ok=True)
    archive=destination/'results.json.gz'
    with gzip.GzipFile(filename=archive,mode='wb',mtime=0) as handle:
        handle.write(json.dumps(outputs,separators=(',',':'),allow_nan=False).encode())
    receipt=dict(key=key,protocol_sha256=protocol_sha,source_sha256=source_sha,panel_sha256=plan['panel']['sha256'],
                 checkpoint_sha256=plan['checkpoints'][key],sha256=hashfile(archive),rows=len(outputs),
                 layer=layer,site='pre_answer',fit_pairs=plan['fit_budget_pairs'],
                 gpu=torch.cuda.get_device_name(0),seconds=monotonic()-started)
    write_json(destination/'receipt.json',receipt)
    volume.commit()
    return receipt


@app.local_entrypoint()
def run():
    from .corpus import file_hash,write_json
    from .original_frozen_preflight import ROOT,read
    from .original_frozen_score import REMOTE

    root=ROOT/'confirmation'
    lock=root/'protocol.json'
    digest=file_hash(lock)
    source=file_hash(Path(__file__))
    plan=read(lock)
    keys=[key for key in plan['checkpoints'] if '/25m/E/' in key]
    write_json(root/'hidden-extraction-protocol.json',{'protocol_sha256':digest,'source_sha256':source,
               'qualification':'registered fallback triggered by failed hidden-state probe',
               'status':'supplemental same-panel diagnostic. Uses locked depth, pre-answer site, original fit set and fixed linear readouts.',
               'keys':keys})
    calls={key:extract.spawn(digest,key,source) for key in keys}

    def receive(key):
        ref=calls[key].get()
        assert ref['protocol_sha256']==digest and ref['checkpoint_sha256']==plan['checkpoints'][key]
        dest=root/'hidden-extraction'/key/'results.json.gz'
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('wb') as handle:
            for part in volume.read_file(f'{REMOTE}/{digest[:16]}/hidden-extraction/{key}/{dest.name}'):
                handle.write(part)
        assert file_hash(dest)==ref['sha256']
        write_json(dest.parent/'receipt.json',ref | {'call_id':calls[key].object_id})

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(receive,keys))
