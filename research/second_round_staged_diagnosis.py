"""Development diagnosis scored from the frozen model's externally staged predictions."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile
import tempfile

import modal

from .second_round_wiring_modal import hashfile, image, volume


app = modal.App('rse-second-round-staged-diagnosis')


def staged_scorer(model,tokenizer,prompts):
    import torch
    from torch.nn import functional as F

    from research.second_round_data import ALPHABET, query
    from research.second_round_eval import score
    from research.second_round_structured_control import DescriptionParser

    parse = DescriptionParser('synthetic')
    operators, other = [], []
    children, parents = [], []
    for i,prompt in enumerate(prompts):
        if 'The first input of beta is ' not in prompt and 'To beta, connect ' not in prompt:
            other.append(i)
            continue
        if prompt.startswith('Device on the bench.'):
            style = 'bench'
        elif prompt.startswith('Record the device.'):
            style = 'worksheet'
        else:
            raise ValueError('diagnostic received a prompt outside the registered development families')
        graph, = parse(prompt)
        if len(graph.leaves)!=4 or len(graph.rules)!=2 or graph.inputs[-1].count(4)!=1:
            raise ValueError('unexpected topology in the staged diagnostic')
        operators.append(i)
        first = replace(graph,rules=graph.rules[:1],inputs=graph.inputs[:1])
        children.append(query(first,'synthetic',style))
        root_source = next(slot for slot in graph.inputs[-1] if slot!=4)
        virtual_slot = next(slot for slot in range(4) if slot!=root_source)
        root_ports = tuple(virtual_slot if source==4 else source for source in graph.inputs[-1])
        root = replace(graph,rules=graph.rules[-1:],inputs=(root_ports,))
        parents.extend(query(root.with_leaf(virtual_slot,value),'synthetic',style) for value in ALPHABET)

    if not operators:
        return score(model,tokenizer,prompts)
    child, _ = score(model,tokenizer,children)
    root, hidden = score(model,tokenizer,parents)
    groups = len(operators)
    marginal = torch.bmm(child[:,None,:],root.view(groups,5,5)).squeeze(1)
    embedding = torch.bmm(child[:,None,:],hidden.view(groups,5,-1)).squeeze(1)
    out = torch.empty((len(prompts),5))
    features = torch.empty((len(prompts),embedding.shape[-1]))
    out[operators], features[operators] = marginal, F.normalize(embedding,dim=-1)
    if other:
        out[other], features[other] = score(model,tokenizer,[prompts[i] for i in other])
    return out, features


@app.function(image=image,cpu=6,memory=16384,gpu='H100!',timeout=600,volumes={'/rse':volume})
def run(protocol_sha256, checkpoint_sha256):
    import shutil
    import torch

    sys.path.insert(0,'/opt/second-round')
    from research.corpus import write_json
    from research.model import Decoder, ModelConfig
    from research.second_round_eval import evaluate
    from research.second_round_train import Tokenizer

    volume.reload()
    stage = Path('/rse/second-round-execution-v1/wiring-revision')
    plan = stage/'inputs/protocol.json'
    if hashfile(plan)!=protocol_sha256:
        raise ValueError('development data plan changed')
    bundle = (stage/'inputs/synthetic.tar.gz').read_bytes()
    if sha256(bundle).hexdigest()!=json.loads(plan.read_text())['bundles_sha256']['synthetic']:
        raise ValueError('development data changed')
    checkpoint = stage/'routing-control/synthetic-6371/model.pt'
    if hashfile(checkpoint)!=checkpoint_sha256:
        raise ValueError('checkpoint changed')
    destination = stage/'staged-diagnosis'
    if (destination/'manifest.json').is_file():
        return json.loads((destination/'manifest.json').read_text())
    torch.set_num_threads(2)
    dims = json.loads((checkpoint.parent/'run.json').read_text())['model']
    model = Decoder(ModelConfig(**dims)).cuda().eval()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        data = work/'benchmark'
        data.mkdir()
        with tarfile.open(fileobj=BytesIO(bundle)) as archive:
            if any('confirmation' in member.name or not member.isfile() for member in archive.getmembers()):
                raise ValueError('development archive contains confirmation data')
            archive.extractall(data,filter='data')
        result = work/'evaluation'
        summary = evaluate(model,Tokenizer(),data,'synthetic',result,scorer=staged_scorer)
        summary['diagnostic_scope'] = 'externally staged prompting using only the model’s predicted child distribution'
        summary['readout_settings']['features'] = ('L2-normalized probability-weighted mean of the five conditional root views’ '
            'normalized final-token hidden states, with the staged probability of the observed output appended by the readout.')
        summary['checkpoint_sha256'] = checkpoint_sha256
        write_json(result/'summary.json',summary)
        shutil.copytree(result,destination,dirs_exist_ok=True)
        receipt = {'composition':summary['composition'],
                   'strict_zero_label':summary['diagnosis']['zero_label']['group_accuracy'],
                   'strict_readout':summary['diagnosis']['readout']['group_accuracy'],
                   'shortcut_advantage':summary['development_gate']['shortcut_advantage']['value'],
                   'files':{path.name:hashfile(path) for path in destination.iterdir() if path.is_file()}}
        write_json(destination/'manifest.json',receipt)
        volume.commit()
        return receipt
