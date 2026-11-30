"""Score the locked crossed panel on authenticated saved checkpoints."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import tempfile

import modal

from .second_round_wiring_modal import hashfile, immutable_image, volume


APP = 'rse-final-crossed-test'
REMOTE = '/second-round-execution-v1/final-crossed-test'
app = modal.App(APP)
image = immutable_image()


@app.function(image=image, gpu='H100!', cpu=6, memory=24576, timeout=900,
              max_containers=10, volumes={'/rse':volume})
def score(protocol_sha, key):
    import torch

    sys.path.insert(0, '/opt/second-round')
    from research.corpus import write_json
    from research.lexicon import lexemes
    from research.model import Decoder, ModelConfig
    from research.second_round_confirmation import arm_directory, locate_protocol
    from research.second_round_data import write_rows
    from research.second_round_eval import judgment
    from research.second_round_precision_probe import score_fp32
    from research.second_round_train import Tokenizer, rows

    volume.reload()
    study = Path('/rse') / REMOTE.lstrip('/') / protocol_sha[:16]
    path = study/'protocol.json'
    if hashfile(path) != protocol_sha:
        raise ValueError('Locked crossed-test protocol changed')
    plan = json.loads(path.read_text())
    for name, expected in plan['analysis_sources'].items():
        if hashfile(Path('/opt/second-round/research')/name) != expected:
            raise ValueError(f'Crossed-test source changed: {name}')
    environment, scale, arm, seed = key.split('/')
    ancestor, _ = locate_protocol(plan['parent_protocol_sha256'], environment, scale, arm, int(seed),
                                   routines=(score_fp32, judgment))
    run = arm_directory(ancestor, environment, scale, arm, int(seed))
    checkpoint = run/'training/model.pt'
    identity = plan['checkpoints'][key]
    if hashfile(checkpoint) != identity:
        raise ValueError('Saved checkpoint changed')
    locked = plan['panels'][environment]
    panel = study/locked['file']
    if hashfile(panel) != locked['sha256']:
        raise ValueError('Locked crossed panel changed')
    destination = study/'runs'/key
    saved = destination/'receipt.json'
    if saved.exists():
        return json.loads(saved.read_text())
    spec = json.loads((run/'training/run.json').read_text())
    tokenizer = Tokenizer()
    torch.set_float32_matmul_precision('highest')
    model = Decoder(ModelConfig(**spec['model'])).cuda().eval()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    prompts, meta = [], []
    for pair in rows(panel):
        for member in pair['members']:
            for wording, prompt in member['prompts'].items():
                tokens = tokenizer.prompt(prompt)
                if tuple(tokenizer.vocabulary[t] for t in tokens[1:]) != tuple(lexemes(prompt)):
                    raise ValueError('Tokenizer changed prompt content')
                if len(tokens) > model.config.context:
                    raise ValueError('Prompt exceeds checkpoint context')
                prompts.append(prompt)
                meta.append({'group':pair['group'], 'motif':pair['motif'], 'wiring':pair['wiring'],
                             'wording':wording, 'configuration_id':member['configuration_id'],
                             'expected':member['expected']})
    probabilities, _ = score_fp32(model, tokenizer, prompts)
    predictions = [row | judgment(p,row['expected']) for row,p in zip(meta,probabilities,strict=True)]
    destination.mkdir(parents=True,exist_ok=True)
    record = write_rows(destination/'predictions.jsonl',predictions)
    receipt = {'state':'scored', 'key':key, 'protocol_sha256':protocol_sha,
               'checkpoint_sha256':identity, 'panel_sha256':locked['sha256'], 'predictions':record,
               'tokenizer_audit': {'roundtripped_prompts':len(prompts), 'max_tokens':max(map(len,map(tokenizer.prompt,prompts))),
                                   'context':model.config.context, 'unknown_tokens':0}}
    write_json(saved, receipt)
    volume.commit()
    return receipt


def submit(directory):
    from .corpus import file_hash, write_json
    from .second_round_confirmation_submit import stage_file, cli, VOLUME

    protocol = directory/'protocol.json'
    digest = file_hash(protocol)
    plan = json.loads(protocol.read_text())
    remote = f'{REMOTE}/{digest[:16]}'
    ledger_file = directory/'run-ledger.json'
    if ledger_file.exists():
        ledger = json.loads(ledger_file.read_text())
    else:
        for panel in plan['panels'].values():
            stage_file(directory/panel['file'],f"{remote}/{panel['file']}",panel['sha256'])
        stage_file(protocol,f'{remote}/protocol.json',digest)
        ledger = {}
    function = modal.Function.from_name(APP,'score')
    for key in plan['checkpoints']:
        if key not in ledger or ledger[key]['state']=='failed':
            prior = ledger.get(key)
            call = function.spawn(digest,key)
            ledger[key] = {'state':'dispatched','call_id':call.object_id}
            if prior:
                ledger[key]['previous_attempts'] = [*prior.get('previous_attempts', []),
                                                   {k:v for k,v in prior.items() if k!='previous_attempts'}]
            write_json(ledger_file,ledger)
            print(key,call.object_id,flush=True)

    def receive(key):
        entry = ledger[key]
        try:
            receipt = modal.FunctionCall.from_id(entry['call_id']).get()
        except Exception as error:
            return {'state':'failed','error':repr(error)}
        if (receipt['key']!=key or receipt['protocol_sha256']!=digest or
                receipt['checkpoint_sha256']!=plan['checkpoints'][key]):
            raise ValueError(f'Unexpected receipt for {key}')
        destination = directory/'runs'/key/'predictions.jsonl'
        destination.parent.mkdir(parents=True,exist_ok=True)
        cli('volume','get','--force',VOLUME,f'{remote}/runs/{key}/predictions.jsonl',destination)
        if file_hash(destination)!=receipt['predictions']['sha256']:
            raise ValueError(f'Prediction download changed for {key}')
        return receipt

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(receive,key):key for key,entry in ledger.items() if entry['state']=='dispatched'}
        for future in as_completed(futures):
            key = futures[future]
            try:
                ledger[key].update(future.result())
            except Exception as error:
                ledger[key]['observation_error'] = repr(error)
            else:
                ledger[key].pop('observation_error',None)
            write_json(ledger_file,ledger)
            print(key,ledger[key]['state'],ledger[key].get('error',ledger[key].get('observation_error','')),flush=True)
    if len(ledger)!=len(plan['checkpoints']) or any(v['state']!='scored' for v in ledger.values()):
        raise RuntimeError('The crossed-test ledger is incomplete')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    submit(parser.parse_args().directory)
