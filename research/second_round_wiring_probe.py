"""Compare a frozen synthetic decoder on seen and held-out wiring pairs."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from random import Random
import sys
import tarfile
import tempfile

import modal

from .second_round_wiring_modal import hashfile, image, volume


app = modal.App('rse-second-round-wiring-probe')


@app.function(image=image, cpu=6, memory=16384, gpu='H100!', timeout=600,
              volumes={'/rse': volume})
def probe(plan_sha256):
    import torch
    from torch.nn import functional as F

    sys.path.insert(0, '/opt/second-round')
    from research.model import Decoder, ModelConfig
    from research.second_round_data import graph_from_json, query
    from research.second_round_eval import judgment, metrics
    from research.second_round_pair_control import (PAIRS_PER_STEP, PRIMITIVES_PER_STEP, SEED, STEPS,
                                                    training_pairs)
    from research.second_round_train import Tokenizer, prepare_documents, rows

    stage = Path('/rse/second-round-execution-v1/wiring-revision')
    volume.reload()
    plan_path = stage / 'inputs/protocol.json'
    if hashfile(plan_path) != plan_sha256:
        raise ValueError('benchmark plan changed')
    plan = json.loads(plan_path.read_text())
    source = stage / 'runs/synthetic/dense-6341'
    run = json.loads((source / 'training/run.json').read_text())
    archive = (stage / 'inputs/synthetic.tar.gz').read_bytes()
    if sha256(archive).hexdigest() != plan['bundles_sha256']['synthetic']:
        raise ValueError('benchmark archive changed')
    checkpoint = source / 'training/model.pt'
    if hashfile(checkpoint) != run['checkpoint_sha256']:
        raise ValueError('checkpoint changed')

    tokenizer = Tokenizer()
    model = Decoder(ModelConfig(**run['model'])).cuda().eval()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    with tempfile.TemporaryDirectory() as directory:
        data = Path(directory)
        with tarfile.open(fileobj=BytesIO(archive)) as tar:
            for filename in ('train.jsonl', 'development-rewiring.jsonl', 'manifest.json', 'primitives.jsonl'):
                tar.extract(filename, data, filter='data')
        all_pairs = training_pairs(data, 'synthetic', tokenizer, SEED)
        _, primitives = prepare_documents(data, 'synthetic', ('dense',), tokenizer)
        heldout = rows(data / 'development-rewiring.jsonl')

    rng = Random(f'{SEED}/pairs')
    exposures = Counter()
    for _ in range(STEPS):
        for index in rng.choices(range(len(all_pairs)), k=PAIRS_PER_STEP):
            exposures[index] += 1
            rng.random()
        rng.choices(range(len(primitives)), k=PRIMITIVES_PER_STEP)
    sample = Random(74318).sample(sorted(exposures), len(heldout))
    datasets = {
        'seen': [(str(i), [(variants[0][:-2], expected) for variants, expected in
                           zip(*all_pairs[i], strict=True)]) for i in sample],
        'heldout': [(row['group'], [(tokenizer.prompt(query(graph_from_json(member['graph']), 'synthetic',
                                                           member['template_family'])), member['expected'])
                                    for member in row['members']]) for row in heldout],
    }
    output = {'checkpoint_sha256': run['checkpoint_sha256'], 'plan_sha256': plan_sha256,
              'seen_pair_exposure_minimum': min(exposures[i] for i in sample),
              'sample_seed': 74318, 'predictions': {}, 'metrics': {}}
    for subset, pairs in datasets.items():
        inputs = [(group, ids, expected, devices[1-j][1]) for group, devices in pairs
                  for j, (ids, expected) in enumerate(devices)]
        for precision in ('bf16', 'fp32'):
            settings = f'{subset}/{precision}'
            records = []
            for start in range(0, len(inputs), 96):
                chunk = inputs[start:start+96]
                width = max(len(ids) for _, ids, _, _ in chunk)
                ids = torch.tensor([ids + (0,) * (width-len(ids)) for _, ids, _, _ in chunk], device='cuda')
                last = torch.tensor([len(ids)-1 for _, ids, _, _ in chunk], device='cuda')
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=precision=='bf16'):
                    final = model.hidden(ids)[torch.arange(len(chunk), device='cuda'), last]
                    logits = F.linear(final, model.token.weight).index_select(-1, tokenizer.answer_ids('cuda'))
                for (group, _, expected, foil), scores in zip(chunk, logits.float().cpu(), strict=True):
                    records.append({'group': group, 'foil': foil, 'gold_outranks_foil': bool(scores[expected]>scores[foil]),
                                    **judgment(scores, expected)})
            output['predictions'][settings] = records
            output['metrics'][settings] = {**metrics(records, grouped=True),
                                           'foil_accuracy': sum(r['gold_outranks_foil'] for r in records)/len(records)}
    return output
