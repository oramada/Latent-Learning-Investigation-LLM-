"""Supplemental same-format maze replay on the sealed confirmation cases."""

import json
from pathlib import Path
import sys
import time

import modal

from .frozen_twin_assay_modal import REMOTE
from .frozen_twin_modal import image, immutable, volume

app = modal.App('rse-frozen-twin-maze-replay-v1')


@app.function(image=image, gpu='H100!', timeout=600, cpu=4, volumes={'/rse':volume})
def audit_serialization(lock_hash, key, source_sha):
    import torch

    sys.path.insert(0, '/opt/second-round')
    from research.corpus import file_hash
    from research.frozen_learner import Learner
    from research.frozen_twin_eval import copy_actual, maze_action, maze_map, snapshot
    from research.frozen_twins import ADJ, maze_value, rng_for

    immutable(Path('/opt/second-round/research/frozen_twin_maze_audit.py'), source_sha)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    volume.reload()
    root = Path('/rse') / REMOTE.lstrip('/') / lock_hash[:16]
    plan = json.loads(immutable(root / 'run_protocol.json', lock_hash).read_text())
    for filename, digest in plan['source_hashes'].items():
        immutable(Path('/opt/second-round/research') / filename, digest)
    spec = plan['checkpoints'][key]
    assert spec['domain'] == 'maze'
    model = Learner('maze', **spec['settings']).cuda().eval()
    checkpoint = immutable(Path('/rse') / spec['path'].lstrip('/'), spec['checkpoint_sha256'])
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    torch.manual_seed(spec['seed'])
    untrained = Learner('maze', **spec['settings']).cuda().eval()

    metadata = plan['data']['maze-test']
    path = immutable(root / metadata['file'], metadata['sha256'])
    with path.open() as handle:
        rows = list(map(json.loads, handle))
    started = time.monotonic()
    states = snapshot(rows, model)
    random = snapshot(rows, untrained)
    legal = [(s, a) for s, neighbors in ADJ.items() for a in neighbors]
    predictions = []
    for evidence in ('ambiguous','informative'):
        serialized = {'model_serialized':[], 'oracle_serialized':[]}
        for row in rows:
            trials = list(legal)
            rng_for('maze audit serialization', row['pair']).shuffle(trials)
            for name, panel in serialized.items():
                records = []
                for i in range(2):
                    keep = states[row['pair'],evidence,i]
                    graph = maze_map(keep['probability']) if name == 'model_serialized' else copy_actual(row, i)
                    records.append([(s,a,maze_value(graph,s,a)) for s,a in trials])
                panel.append(row | {'exposure':{'ambiguous':[records[0],records[0]],'informative':records}})
        frozen_replays = {name:snapshot(panel, model) for name,panel in serialized.items()}
        for row in rows:
            question = row['question']
            query = (question['start'], question['goal'], 16)
            for i in range(2):
                ident = row['pair']
                methods = {'untrained_decoder':random[ident,evidence,i],
                           'trained_decoder':states[ident,evidence,i]}
                methods.update({name:compiled[ident,'informative',i] for name,compiled in frozen_replays.items()})
                expect = row['targets']['effect'][i]
                for name, state in methods.items():
                    graph = maze_map(state['probability'])
                    answer = maze_action(graph, query)
                    predictions.append(dict(key=key, seed=spec['seed'], pair=ident, stratum=row['stratum'],
                                      twin=i, evidence=evidence, method=name, expected=expect,
                                      prediction=answer, correct=answer==expect,
                                      exact_map=graph==copy_actual(row, i)))
    return {'checkpoint_sha256':file_hash(checkpoint), 'lock_sha256':lock_hash,
            'source_sha256':source_sha, 'gpu':torch.cuda.get_device_name(0),
            'evaluation_seconds':time.monotonic()-started, 'predictions':predictions}


@app.local_entrypoint()
def run():
    from concurrent.futures import ThreadPoolExecutor

    from research.corpus import file_hash, write_json
    from research.frozen_prior_ordered import ROOT

    lock = ROOT / 'confirmation-assay' / 'run_protocol.json'
    keys = [key for key in json.loads(lock.read_text())['checkpoints'] if key.startswith('maze-')]
    out = ROOT / 'supplemental-maze-replay'
    out.mkdir(exist_ok=True)
    lock_sha = file_hash(lock)
    source = file_hash(Path(__file__))
    write_json(out / 'protocol.json', {'confirmation_lock_sha256':lock_sha, 'source_sha256':source,
               'status':'post-confirmation supplemental', 'method':'48 action records in pair-seeded order',
               'keys':keys})
    calls = {key:audit_serialization.spawn(lock_sha,key,source) for key in keys}

    def receive(key):
        call = calls[key]
        output = call.get()
        write_json(out / f'{key}.json', {'call_id':call.object_id} | output)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(receive, keys))
