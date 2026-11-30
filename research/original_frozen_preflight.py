"""Verify the archived protocol and replay original 25M E and C checkpoints."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
from statistics import mean
import subprocess

from .corpus import file_hash, write_json

ROOT = Path('results/original-frozen-device-v1')
OUT = ROOT / 'integrity'
CROSSED = Path('results/final-crossed-test-v1')
TRAIN = Path('results/second-round-v1/confirmation-120-v2')
CROSS_COMMIT = '4c96e62acaba8a099c7b551cc42e7f5b3ee7f095'
TWIN_COMMIT = '6ede652e7a7f30aeea06ddc1bf1101a2a6a45456'
SEEDS = (338151, 439727, 806951, 891319, 943994, 945334)


def read(path):
    return json.loads(path.read_text())


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ('protocol.json', 'synthetic.jsonl', 'results.json'):
        current = CROSSED / name
        archived = subprocess.check_output(['git','show',f'{CROSS_COMMIT}:{current}'])
        if current.read_bytes() != archived:
            raise ValueError(f'Original source file changed: {current}')
    crossed = read(CROSSED / 'protocol.json')
    assert tuple(sorted(crossed['seeds'])) == SEEDS
    assert file_hash(TRAIN / 'protocol.json') == crossed['parent_protocol_sha256']
    receipts = read(TRAIN / 'run-ledger.json')
    previous_c = read(Path('results/frozen-learner-neurips-v1/stage-0/ordered/run-ledger.json'))
    checkpoints = {}
    for scale, arms in (('25m','ACE'),('100m','C')):
        for arm in arms:
            for seed in SEEDS:
                key = f'synthetic/{scale}/{arm}/{seed}'
                train = receipts['train_cell'][key]
                digest = train['files']['model.pt']
                assert train['state'] == 'trained'
                assert receipts['evaluate_cell'][key]['checkpoint_sha256'] == digest
                previous = previous_c[key]['checkpoint_sha256'] if arm == 'C' else crossed['checkpoints'][key]
                assert previous == digest
                checkpoints[key] = digest
    twin = Path('artifacts/frozen-learner-neurips-v1/frozen-learner-neurips-results.zip')
    assert subprocess.check_output(['git','rev-parse',f'{TWIN_COMMIT}^{{commit}}'],text=True).strip() == TWIN_COMMIT
    source = CROSSED / 'synthetic.jsonl'
    panel = crossed['panels']['synthetic']
    assert panel['sha256'] == file_hash(source)
    shutil.copyfile(source, OUT / source.name)
    write_json(ROOT / 'pinned_sources.json',
               dict(archived_crossed_commit=CROSS_COMMIT, twin_study_code_commit=TWIN_COMMIT,
                    twin_results_zip_sha256=file_hash(twin), crossed_protocol_sha256=file_hash(CROSSED/'protocol.json'),
                    original_training_receipts_sha256=file_hash(TRAIN/'run-ledger.json'), checkpoints=checkpoints,
                    scale_selection='100M C selected with known familiar performance; replication conditional on positive controls.'))
    names = ('original_frozen_score.py','second_round_precision_probe.py','second_round_eval.py',
             'second_round_train.py','model.py','lexicon.py')
    write_json(OUT / 'protocol.json', dict(panel=panel, parent_protocol_sha256=crossed['parent_protocol_sha256'],
               checkpoints={key:dig for key,dig in checkpoints.items()
                            if key.split('/')[1:3] in (['25m','C'],['25m','E'])},
               worker_sources={name:file_hash(Path('research')/name) for name in names}))


def submit(directory):
    import modal

    from .original_frozen_score import APP, REMOTE
    from .second_round_confirmation_submit import VOLUME, stage_file

    protocol = directory / 'protocol.json'
    plan = read(protocol)
    digest = file_hash(protocol)
    remote = f'{REMOTE}/{digest[:16]}'
    path = directory / 'run-ledger.json'
    ledger = read(path) if path.exists() else {}
    if not ledger:
        stage_file(directory / plan['panel']['file'], f"{remote}/{plan['panel']['file']}", plan['panel']['sha256'])
        stage_file(protocol, f'{remote}/protocol.json', digest)
    fn = modal.Function.from_name(APP, 'score')
    for key in plan['checkpoints']:
        if key not in ledger or ledger[key]['state'] == 'failed':
            entry = {'state':'dispatched','call_id':fn.spawn(digest,key).object_id}
            if key in ledger:
                entry['previous_attempt'] = ledger[key]
            ledger[key] = entry
            write_json(path, ledger)
            print(key, entry['call_id'], flush=True)

    def receive(key):
        receipt = modal.FunctionCall.from_id(ledger[key]['call_id']).get()
        assert receipt['key'] == key and receipt['protocol_sha256'] == digest
        assert receipt['checkpoint_sha256'] == plan['checkpoints'][key]
        volume = modal.Volume.from_name(VOLUME)
        relative = f'{remote}/runs/{key}/predictions.jsonl'
        destination = directory / 'runs' / key / 'predictions.jsonl'
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('wb') as handle:
            for part in volume.read_file(relative):
                handle.write(part)
        assert file_hash(destination) == receipt['predictions']['sha256']
        return receipt

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(receive,key):key for key in ledger if ledger[key]['state'] != 'scored'}
        for future in as_completed(futures):
            key = futures[future]
            try:
                ledger[key].update(future.result())
            except Exception as error:
                ledger[key].update(state='failed',error=repr(error))
            write_json(path, ledger)
            print(key, ledger[key]['state'], ledger[key].get('error',''), flush=True)
    if any(row['state'] != 'scored' for row in ledger.values()):
        raise RuntimeError('One or more checkpoint jobs require recovery')


def report():
    results = {}
    for key, receipt in read(OUT / 'run-ledger.json').items():
        raw = OUT / 'runs' / key / 'predictions.jsonl'
        assert file_hash(raw) == receipt['predictions']['sha256']
        groups = defaultdict(list)
        for row in map(json.loads, raw.open()):
            if row['wiring'] != 'unfamiliar':
                continue
            winners = [i for i,p in enumerate(row['scores']) if p == max(row['scores'])]
            assert row['correct'] == (winners == [row['expected']])
            groups[row['wording'],row['group']].append(row['correct'])
        assert len(groups) == 640 and all(len(rows) == 2 for rows in groups.values())
        results[key] = {wording:mean(all(bits) for (cell,_),bits in groups.items() if cell == wording)
                        for wording in ('familiar','unfamiliar')}
    assert len(results) == 12
    summary = {}
    for arm, expected in (('E',13/1920), ('C',8/1920)):
        cohort = [row for key,row in results.items() if f'/{arm}/' in key]
        assert len(cohort) == 6
        stats = {name:mean(row[name] for row in cohort) for name in ('familiar','unfamiliar')}
        assert abs(stats['unfamiliar']-expected) < 1e-10 and stats['familiar'] == 1, stats
        summary[arm] = stats
    write_json(OUT / 'integrity_results.json', dict(aggregate=summary, checkpoints=results))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('freeze','submit','report'))
    args = cli.parse_args()
    {'freeze':freeze,'submit':lambda:submit(OUT),'report':report}[args.action]()
