"""Post-confirmatory readout audit on exactly matched ordinary-language outcomes."""

import argparse
import json
from dataclasses import replace
from fractions import Fraction as Q
from itertools import combinations, product
from pathlib import Path
from random import Random

import torch

from .corpus import canonical_json, file_hash, write_json
from .diagnosis import _model, frozen_features, label_curve, load_panel, simple_features
from .final_evaluation import load_reserved
from .natural import PhysicsTokenizer, serialize_diagnosis
from .physics import Adjustment, Apparatus, Diagnosis, SETTINGS, distinguishable, kinematic_reference, outcome


def cases(count: int, seed: int):
    """Trade initial spring energy for push work, then exchange correct changes."""
    rng = Random(seed)
    candidates = list(product((1, 2, 3), (1, 2), (2, 4, 6), (Q(0), Q(1, 4)),
                              (Q(9), Q(11), Q(13), Q(15)), combinations((Q(1, 10), Q(2, 10), Q(3, 10), Q(4, 10)), 3)))
    rng.shuffle(candidates)
    seen = set()
    pairs = []
    for mass, speed, brake, drop, push, (low, high, target) in candidates:
        # W_push = 0.5 F and spring work is 40 x².
        first = Apparatus(Q(mass), Q(speed), Q(brake), drop, low, push)
        second = replace(first, compression=high, push_force=push - 80 * (high**2 - low**2))
        if first in seen or second in seen or any(item.push_force in SETTINGS['push_force'] for item in (first, second)):
            continue
        changes = [Adjustment('compression', target),
                   Adjustment('push_force', second.push_force + 80 * (target**2 - low**2)),
                   Adjustment('brake', Q(brake + 3))]
        rng.shuffle(changes)
        reference = []
        for base in (first, second):
            modifications = [replace(base, **{change.field: change.setting}) for change in changes]
            alternatives = [outcome(item) for item in modifications]
            factual = outcome(base)
            if factual != kinematic_reference(base) or alternatives != [kinematic_reference(item) for item in modifications]:
                raise AssertionError('independent reference solutions disagree')
            reference.append((factual, alternatives))
        indices = [next(i for i, a in enumerate(changes) if a.field == field) for field in ('compression','push_force')]
        common = reference[0][1][indices[0]]
        if reference[0][0] != reference[1][0] or reference[1][1][indices[1]] != common:
            raise AssertionError('constructed pair lost its exact profile match')
        if any(not all(distinguishable(a, b) for a, b in combinations((fact, *variants), 2))
               for fact, variants in reference):
            continue
        pair = [Diagnosis(base, 'commissioning', reference[0][0], common, tuple(changes), index)
                for base, index in zip((first, second), indices, strict=True)]
        rng.shuffle(pair)
        pairs.append(pair)
        seen.update((first, second))
        if len(pairs) == count:
            return pairs
    raise ValueError('matched-control pool was exhausted')


def freeze(output: Path, registration: Path, count: int, seed: int) -> None:
    rows = cases(count, seed)
    output.mkdir(parents=True, exist_ok=False)
    with (output/'items.jsonl').open('x') as items, (output/'labels.jsonl').open('x') as labels:
        for index, (first, second) in enumerate(rows):
            key = f'ordinary-matched-{index}'
            a, b = serialize_diagnosis(first), serialize_diagnosis(second)
            answers = a.pop('label'), b.pop('label')
            items.write(canonical_json({'id':key, 'case':a, 'rewired':b})+'\n')
            labels.write(canonical_json({'id':key, 'case':answers[0], 'rewired':answers[1]})+'\n')
    write_json(output/'manifest.json', {'phase':'exploratory audit added after confirmatory analysis',
               'main_study_registration_sha256':file_hash(registration),'pairs':count,'construction_seed':seed,
               'files_sha256':{name:file_hash(output/name) for name in ('items.jsonl','labels.jsonl')},
               'budget':32, 'score':'joint credit and strict correctness on outcome-matched counterfactual twins',
               'retained_nuisance_fields':['mass','entry_speed','brake','drop'],
               'diagnosis_switch':['spring compression','push force']})


def run(data: Path, registration: Path, destination: Path, device: torch.device) -> None:
    specification=json.loads((data/'manifest.json').read_text())
    if specification['main_study_registration_sha256'] != file_hash(registration):
        raise ValueError('wrong registered study')
    plan=json.loads(registration.read_text())['environments']['ordinary-language']
    root=registration.parent
    corpus=root/plan['training_corpus']
    runs=root/plan['training_runs']
    vocab=json.loads((corpus/'tokenizer.json').read_text())
    tokenizer=PhysicsTokenizer(tuple(vocab['vocabulary']))
    panels=(load_panel(corpus/'development-labels.jsonl',physics=True),
            load_panel(corpus/'development-validation.jsonl',physics=True),
            load_reserved(data,specification['files_sha256'],physics=True))
    torch.set_num_threads(1 if device.type == 'cuda' else 6)
    destination.mkdir(parents=True,exist_ok=False)
    options=dict(budgets=(32,), draws=tuple(plan['draws']), penalties=tuple(plan['regularization_grid']), target=None, raw=True)
    for seed in plan['seeds']:
        for arm in plan['training_arm_names']:
            run=runs/f'{seed}-{arm}'
            checkpoint=run/f'checkpoint-{plan["checkpoint_step"]:06d}.pt'
            model,_=_model(run,checkpoint,device)
            features=tuple(frozen_features(model,panel,tokenizer,batch=plan['batch'],device=device) for panel in panels)
            curve=label_curve(panels,features,**options)
            write_json(destination/f'{seed}-{arm}.json',{'checkpoint_sha256':file_hash(checkpoint),'curve':curve})
    simple={}
    for label, settings in (('candidate-only',{'candidate_only':True}),('wiring-ablated',{'hide_wiring':True}),('full',{})):
        simple[label]=label_curve(panels,tuple(simple_features(panel,**settings) for panel in panels),**options)
    write_json(destination/'simple-controls.json',simple)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('freeze','score'))
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--registration',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    if args.command=='freeze':
        freeze(args.data,args.registration,64,31267)
    elif args.output:
        run(args.data,args.registration,args.output,torch.device(args.device))
    else:
        parser.error('scoring requires an output directory')


if __name__=='__main__':
    main()
