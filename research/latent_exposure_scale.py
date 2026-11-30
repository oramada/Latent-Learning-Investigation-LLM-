"""Lock and run the 100M replication of matched structural exposure."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path

from .corpus import file_hash, write_json
from .final_crossed_test import previous_devices
from .latent_diagnosis_data import group_panel
from .latent_exposure_confirmation import train
from .latent_exposure_data import target_panel
from .latent_exposure_readout_submit import ASSETS, ROOT, SOURCES, submit
from .latent_exposure_train_v2 import REMOTE
from .latent_exposure_submit_v2 import ARMS, PARENT
from .second_round_data import table_for, write_rows

OUT = ROOT/'replication-100m'
PANELS = OUT/'splits'
READOUT = OUT/'readout'
APP = 'rse-latent-exposure-scale-v1'


def read(path):
    return json.loads(path.read_text())


def lock():
    baseline = ROOT/'confirmation-v2'/'training_protocol.json'
    plan = read(baseline)
    seeds = plan['seeds']
    past = Path('artifacts/second-round-v1')
    previous = PARENT.parent
    manifest, occupied, _ = previous_devices(
        past/'wiring-revision-inputs/synthetic.tar.gz', plan['forward_development_archive_sha256'],
        Path('results'), past/'candidate-confirmation/synthetic', 'synthetic')
    prior_paths = sorted(ASSETS.glob('panels/*.jsonl')) + sorted(ASSETS.glob('exposure-panels-audited/*.jsonl'))
    prior_paths += sorted(ROOT.parent.glob('stage-5/*panel.jsonl'))
    prior_paths.append(Path('results/final-crossed-test-v1/synthetic.jsonl'))
    for path in prior_paths:
        with path.open() as rows:
            for line in rows:
                for item in json.loads(line)['members']:
                    occupied.add(item['configuration_id'])
                    occupied.update(c['configuration_id'] for c in item.get('candidates',[]))
    activation = ROOT.parent/'stage-5'/'activation'/'cases.json'
    for row in read(activation):
        occupied.update(row[k] for k in ('receiver','donor','control_donor'))
    initial = len(occupied)
    PANELS.mkdir(parents=True, exist_ok=False)
    records = {}
    for task in ('diagnosis','intervention'):
        for role, count, motif_split in (('fit',320,'development'),('validation',80,'development'),
                                         ('test',320,'confirmation')):
            label = f'{task}-{role}'
            args = (f'100m-replication-{label}',count,manifest['motifs'][motif_split])
            if task=='diagnosis':
                groups = group_panel(*args,table_for('synthetic'),occupied)
            else:
                groups = target_panel(*args,occupied)
            records[label] = write_rows(PANELS/f'{label}.jsonl',groups) | {
                'groups': count, 'cases':count*3,'motifs':dict(Counter(row['motif'] for row in groups))}
            print(label,count,flush=True)
    if len(occupied)-initial!=12*sum(row['groups'] for row in records.values()):
        raise ValueError('A configuration was reused in the new evaluation')
    split = PANELS/'split_manifest.json'
    write_json(split,{'records':records,'excluded_prior_configuration_count':initial,
                      'earlier_panels':{str(p):file_hash(p) for p in [*prior_paths, activation]}})
    warmups = read(PARENT/'run-ledger.json')['warmup_cell']
    plan.update(scale_millions=100, phase='cross-scale replication', jobs=list(product(ARMS,seeds)),
                warmups={str(seed):warmups[f'100m/{seed}']['files']['model.pt'] for seed in seeds},
                prior_25m_protocol_sha256=file_hash(baseline),panel_manifest_sha256=file_hash(split),
                locked_at=datetime.now(timezone.utc).isoformat())
    plan['sources'] = {name:file_hash(Path('research')/name) for name in
                       (*plan['sources'],'latent_exposure_scale.py','latent_exposure_confirmation.py',
                        'latent_diagnosis_data.py','latent_exposure_data.py')}
    plan['primary'].update(decision='Paired interval excludes zero with at least a five point gain.',
                           note='Four scale-specific initializations share seed labels with 25M by design. Do not pool scales.')
    plan['secondary']={'wording':'Same test devices in unfamiliar wording.',
                       'compound':'New source-value and wiring-change goal on separate held-out devices.',
                       'label_budgets':[8,32,128,256]}
    write_json(OUT/'training_protocol.json',plan)


def readouts():
    path=OUT/'training_protocol.json'
    plan=read(path)
    digest=file_hash(path)
    split=PANELS/'split_manifest.json'
    if file_hash(split)!=plan['panel_manifest_sha256']:
        raise ValueError('Scale replication split has changed')
    trained=read(OUT/'run-ledger.json')
    checkpoints={}
    for arm,seed in plan['jobs']:
        key=f'{arm}-{seed}'
        receipt=trained[key]
        if receipt['state']!='trained':
            raise ValueError(f'Missing trained checkpoint: {key}')
        model=read(OUT/'runs'/key/'run.json')['model']
        checkpoints[key]={'seed':seed,'arm':arm,'model':model,
                          'sha256':receipt['files']['model.pt'],
                          'path':f'{REMOTE.lstrip("/")}/{digest[:16]}/runs/{key}/model.pt'}
        if arm=='coherent':
            checkpoints[f'untrained-{seed}']=checkpoints[key]|{'arm':'untrained','untrained':True}
    READOUT.mkdir(exist_ok=True)
    protocol=READOUT/'run_protocol.json'
    if not protocol.exists():
        write_json(protocol,{'training_protocol_sha256':digest,'locked_at':plan['locked_at'],
                             'phase':plan['phase'],'checkpoints':checkpoints,'panels':read(split)['records'],
                             'tasks':{'diagnosis':{'fit':'diagnosis-fit','validation':'diagnosis-validation',
                                                   'primary':'diagnosis-test'},
                                      'intervention':{'fit':'intervention-fit','validation':'intervention-validation',
                                                      'new_task':'intervention-test'}},
                             'primary':plan['primary'],'budgets':plan['secondary']['label_budgets'],
                             'sources':{name:file_hash(Path('research')/name) for name in SOURCES}})
    submit('readout-confirmation',READOUT,PANELS)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('lock','train','readout'))
    {'lock':lock,'train':lambda:train(OUT,APP,'train_at_scale'),'readout':readouts}[parser.parse_args().mode]()
