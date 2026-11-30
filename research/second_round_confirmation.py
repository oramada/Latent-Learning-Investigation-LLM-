"""Confirmation workers with distinct training and inference inputs."""

from datetime import datetime
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from random import Random

import modal

from .second_round_bundles import EVALUATION_KEYS, TRAIN_KEYS
from .second_round_wiring_modal import hashfile, immutable_image, volume


app = modal.App('rse-second-round-confirmation')
image = immutable_image()
ENVIRONMENTS = ('synthetic','authored-text')
SCALES = ('25m','100m')
ARMS = tuple('ABCDE')
DEVELOPMENT_GATES = {'one_step_accuracy','pair_accuracy','strict_diagnosis_group_accuracy','shortcut_advantage'}


def validate(plan):
    primary = plan.get('primary',{})
    if (plan.get('phase')!='confirmation' or not plan.get('locked_at') or
            primary.get('environment')!='synthetic' or primary.get('arm') not in ('C','E') or
            primary.get('scale') not in SCALES or
            primary.get('endpoints')!=['strict_composition','strict_readout_diagnosis']):
        raise ValueError('confirmation requires a locked synthetic-primary protocol and a selected trace arm')
    if datetime.fromisoformat(plan['locked_at']).tzinfo is None:
        raise ValueError('lock timestamp must specify its time zone')
    if plan['analysis']['score_precision']!='fp32':
        raise ValueError('complete-prompt confirmation uses the requalified FP32 scorer')
    if (plan['analysis']['primitive_endpoint'],plan['analysis']['primitive_sensitivity_endpoint'])!=(
            'one_step_prompt','lookup_prompt'):
        raise ValueError('confirmation requires in-format recall and an independent lookup sensitivity assay')
    if set(plan['environment'])!=set(ENVIRONMENTS) or plan['arms']!=list(ARMS) or plan['scales']!=list(SCALES):
        raise ValueError('registered matrix must cover both environments, both scales, and all five arms')
    seeds = plan['seeds']
    if len(seeds)<2 or len(set(seeds))!=len(seeds) or not plan.get('seed_precision_rationale'):
        raise ValueError('confirmation must justify independently initialized paired blocks')
    thresholds = plan['thresholds']
    for key in ('minimum_composition_gain','minimum_diagnosis_gain','shortcut_advantage',
                'minimum_primitive_recall','recall_equivalence_margin'):
        if not 0<thresholds[key]<1:
            raise ValueError(f'unregistered threshold {key}')
    for environment in ENVIRONMENTS:
        setting = plan['environment'][environment]
        if set(setting['epochs_by_scale'])!=set(SCALES) or not setting.get('development_qualification_sha256'):
            raise ValueError(f'incomplete training schedule or qualification for {environment}')
        if environment=='synthetic' and setting.get('single_gate_warmup_steps')!=3000:
            raise ValueError('synthetic confirmation must use the matched single-operation initialization')
        if environment=='synthetic':
            value_focused = setting.get('value_focused',False)
            if setting.get('primitive_refresh_steps')!=(0 if value_focused else 3000):
                raise ValueError('synthetic training schedule lacks its qualified value or recall protocol')
    mechanism = plan['mechanistic']
    if (mechanism['environment']!='synthetic' or mechanism['scale']!='100m' or
            mechanism['layer_index']!=10 or mechanism['site']!='child_wiring_boundary' or
            mechanism['arms']!=['A',primary['arm']] or not 0<mechanism['minimum_pair_accuracy']<1):
        raise ValueError('missing the locked development-selected synthetic intervention')
    required_sources = {'second_round_confirmation.py','second_round_pair_control.py','second_round_eval.py',
                        'second_round_train.py','second_round_data.py','second_round_shared_warmup.py',
                        'second_round_prefix_control.py','second_round_synthetic_intervention.py',
                        'second_round_precision_probe.py','model.py','train.py'}
    if required_sources-set(plan['implementation_sha256']):
        raise ValueError('protocol omits source identities for training or scoring')


def verify_sources(plan, routines=()):
    changes = {name:{'expected':digest,'observed':hashfile(Path('/opt/second-round/research')/name)}
               for name,digest in plan['implementation_sha256'].items()
               if hashfile(Path('/opt/second-round/research')/name)!=digest}
    if changes:
        raise ValueError(f'worker differs from the registered sources: {changes}')
    for routine in (verify_sources,*routines):
        loaded = Path(routine.__code__.co_filename)
        if hashfile(loaded)!=plan['implementation_sha256'][loaded.name]:
            raise ValueError(f'imported routine differs from the registered source: {loaded}')


@app.function(image=image,cpu=1,memory=1024,timeout=60)
def preflight(protocol_text,protocol_sha256):
    if sha256(protocol_text.encode()).hexdigest()!=protocol_sha256:
        raise ValueError('registered protocol identity changed')
    plan = json.loads(protocol_text)
    validate(plan)
    verify_sources(plan)
    return {'protocol_sha256':protocol_sha256,'registered_cells':plan['compute']['training_cells']}


def locate_protocol(protocol_sha256,environment,scale,arm,seed,*,routines=()):
    volume.reload()
    root = Path('/rse/second-round-execution-v1/confirmation')/protocol_sha256[:16]
    source = root/'protocol.json'
    if not source.is_file() or hashfile(source)!=protocol_sha256:
        raise ValueError('no registered confirmation protocol for this identity')
    plan = json.loads(source.read_text())
    validate(plan)
    if (environment not in ENVIRONMENTS or scale not in SCALES or arm not in ARMS or
            seed not in plan['seeds']):
        raise ValueError('unregistered matrix cell')
    verify_sources(plan,routines)
    for name in ENVIRONMENTS:
        evidence = root/'evidence'/f'{name}.json'
        expected = plan['environment'][name]['development_qualification_sha256']
        if not evidence.is_file() or hashfile(evidence)!=expected:
            raise ValueError(f'missing exact development qualification for {name}')
        summary = json.loads(evidence.read_text())
        gates = summary['development_gate']
        if (summary['phase']!='development' or summary['environment']!=name or set(gates)!=DEVELOPMENT_GATES or
                not all(gate['pass'] and gate['value']>=gate['threshold'] for gate in gates.values()) or
                summary.get('score_precision')!='FP32 model, five-value logit projection, and readout' or
                summary['benchmark_sha256']!=plan['environment'][name]['base_manifest_sha256']):
            raise ValueError(f'{name} failed the registered development gates')
    return root, plan['environment'][environment]


def extract(root,environment,setting,phase,destination):
    spec = setting['archives'][phase]
    source = root/'inputs'/environment/f'{phase}.tar.gz'
    if hashfile(source)!=spec['sha256']:
        raise ValueError(f'{phase} archive changed')
    keys = set(TRAIN_KEYS if phase=='training' else EVALUATION_KEYS)
    destination.mkdir()
    with tarfile.open(source) as archive:
        manifest = json.loads(archive.extractfile('manifest.json').read())
        allowed = {record['file'] for record in manifest['records'].values()}|{'manifest.json'}
        if (manifest['bundle_phase']!=phase or manifest['base_manifest_sha256']!=setting['base_manifest_sha256'] or
                set(manifest['records'])!=keys or set(archive.getnames())!=allowed or
                len(archive.getnames())!=len(allowed) or
                any(not entry.isfile() or Path(entry.name).name!=entry.name for entry in archive.getmembers())):
            raise ValueError(f'{phase} archive violates the phase-specific file whitelist')
        archive.extractall(destination,filter='data')
    if hashfile(destination/'manifest.json')!=spec['manifest_sha256']:
        raise ValueError(f'{phase} phase manifest changed')
    for entry in manifest['records'].values():
        if hashfile(destination/entry['file'])!=entry['sha256']:
            raise ValueError(f'changed {phase} record {entry["file"]}')


def arm_directory(root,environment,scale,arm,seed):
    return root/'runs'/environment/scale/f'{arm}-{seed}'


def warmup_directory(root,scale,seed):
    return root/'warmup'/'synthetic'/scale/str(seed)


def law_exposures(directory,seed,steps):
    from .second_round_data import TEXT_LAWS, TEXT_RULES, TEMPLATES
    from .second_round_pair_control import PRIMITIVES_PER_STEP
    from .second_round_train import rows

    primitive = rows(directory/'primitives.jsonl')
    variants = 1+len(TEMPLATES['train'])
    marks = {}
    for i,record in enumerate(primitive):
        rule = TEXT_RULES[record['rule']]
        text = f'Rule {rule}: {TEXT_LAWS[record["rule"]]}.'
        if record['lookup_prompt'].startswith(text):
            marks[i*variants] = rule
    rng = Random(f'{seed}/shared-primitive-order')
    exposures = Counter()
    for _ in range(steps):
        for i in rng.choices(range(len(primitive)*variants),k=PRIMITIVES_PER_STEP):
            if i in marks:
                exposures[marks[i]] += 1
    if set(exposures)!=set(TEXT_RULES):
        raise ValueError('training did not expose all eight common laws')
    return dict(exposures)


@app.function(image=image,cpu=6,memory=16384,gpu='H100!',timeout=1800,max_containers=6,volumes={'/rse':volume})
def warmup_cell(protocol_sha256,scale,seed):
    sys.path.insert(0,'/opt/second-round')
    from research.corpus import write_json
    from research.second_round_shared_warmup import train_warmup

    root, setting = locate_protocol(protocol_sha256,'synthetic',scale,'A',seed,routines=(train_warmup,))
    destination = warmup_directory(root,scale,seed)
    receipt = destination/'receipt.json'
    if receipt.is_file():
        return json.loads(receipt.read_text())
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        extract(root,'synthetic',setting,'training',work/'input')
        train_warmup(work/'input',work/'warmup',scale,seed,setting['single_gate_warmup_steps'])
        shutil.copytree(work/'warmup',destination,dirs_exist_ok=True)
    result = {'state':'warmed','protocol_sha256':protocol_sha256,'cell':[scale,seed],
              'files':{path.name:hashfile(path) for path in destination.iterdir() if path.is_file()}}
    write_json(receipt,result)
    volume.commit()
    return result


@app.function(image=image,cpu=8,memory=32768,gpu='H100!',timeout=7200,max_containers=20,volumes={'/rse':volume})
def train_cell(protocol_sha256,environment,scale,arm,seed):
    sys.path.insert(0,'/opt/second-round')
    from research.corpus import write_json
    from research.second_round_pair_control import train_paired_arm
    from research.second_round_shared_warmup import train_warmup

    root, setting = locate_protocol(protocol_sha256,environment,scale,arm,seed,
                                    routines=(train_paired_arm,train_warmup))
    destination = arm_directory(root,environment,scale,arm,seed)
    receipt = destination/'training-receipt.json'
    if receipt.is_file():
        return json.loads(receipt.read_text())
    checkpoint = None
    if environment=='synthetic':
        warmup = warmup_directory(root,scale,seed)
        checkpoint = warmup/'model.pt'
        prior = json.loads((warmup/'receipt.json').read_text())
        if (prior['state']!='warmed' or prior['cell']!=[scale,seed] or prior['protocol_sha256']!=protocol_sha256 or
                any(hashfile(warmup/name)!=digest for name,digest in prior['files'].items())):
            raise ValueError('the matched synthetic warmup checkpoint changed')
        info = json.loads((warmup/'run.json').read_text())
        if (info['counts']['paired_devices'] or info['counts']['traced_devices'] or
                info['training_manifest_sha256']!=setting['archives']['training']['manifest_sha256']):
            raise ValueError('shared warmup received an unregistered training input')
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        extract(root,environment,setting,'training',work/'input')
        artifacts = work/'training'
        train_paired_arm(work/'input',artifacts,environment,arm,seed,
                         epochs=setting['epochs_by_scale'][scale],scale=scale,warm_start=checkpoint,
                         value_focused=setting.get('value_focused',False))
        if setting.get('primitive_refresh_steps',0):
            body = artifacts/'model.pt'
            stage_info = train_warmup(work/'input',work/'refreshed',scale,seed,
                                      setting['primitive_refresh_steps'],initial_checkpoint=body)
            identity = json.loads((artifacts/'run.json').read_text())
            if stage_info['parent_checkpoint_sha256']!=identity['checkpoint_sha256']:
                raise ValueError('common recall refresh started from another training checkpoint')
            identity['checkpoint_sha256'] = stage_info['checkpoint_sha256']
            identity['post_training_primitive_refresh'] = stage_info
            write_json(artifacts/'run.json',identity)
            (work/'refreshed/model.pt').replace(body)
        if environment=='authored-text':
            counts = artifacts/'training-audit.json'
            audit = json.loads(counts.read_text())
            info = json.loads((work/'training/run.json').read_text())
            audit['explicit_law_exposures'] = law_exposures(work/'input',seed,info['steps'])
            write_json(counts,audit)
        shutil.copytree(artifacts,destination/'training',dirs_exist_ok=True)
    result = {'state':'trained','protocol_sha256':protocol_sha256,'cell':[environment,scale,arm,seed],
              'files':{path.name:hashfile(path) for path in (destination/'training').iterdir() if path.is_file()}}
    write_json(receipt,result)
    volume.commit()
    return result


def training_signature(info,audit,arm):
    fields = ('model','initialization_sha256','steps','total_loss_tokens','primitive_loss_tokens',
              'primitive_encounters','benchmark_sha256')
    if audit['truncations'] or info['total_loss_tokens']!=audit['loss_tokens']:
        raise ValueError('truncation or loss-token audit failed')
    epochs = audit['epochs']
    if len(epochs)!=info['epochs'] or len(epochs)%4 or audit['annotation_encounters_per_device']!=len(epochs)//4:
        raise ValueError('per-device trace exposure differs from the frozen schedule')
    observed = [row['annotated_documents']>0 for row in epochs]
    expected = [arm!='E' or i<len(epochs)//4 for i in range(len(epochs))]
    if observed!=expected:
        raise ValueError('annotation schedule differs from the registered arm')
    epoch_totals = {key:sum(epoch[key] for epoch in epochs) for key in epochs[0]}
    refresh = info.get('post_training_primitive_refresh')
    if refresh and (refresh['counts']['paired_devices'] or refresh['counts']['traced_devices'] or
                    refresh['training_manifest_sha256']!=info['benchmark_sha256']):
        raise ValueError('recall refresh used a worked device or changed training input')
    return {'metadata':{key:info[key] for key in fields},'warm_start_sha256':info.get('warm_start_sha256'),
            'base_order_sha256':audit['base_order_sha256'],
            'annotation_encounters_per_device':audit['annotation_encounters_per_device'],
            'epoch_totals':epoch_totals,'explicit_law_exposures':audit.get('explicit_law_exposures'),
            'refresh':({key:refresh[key] for key in ('steps','counts')} if refresh else None)}


def verify_block(root, protocol_sha256, environment, scale, seed):
    combined = []
    for arm in ARMS:
        cell = arm_directory(root,environment,scale,arm,seed)
        receipt = json.loads((cell/'training-receipt.json').read_text())
        training = cell/'training'
        if receipt['protocol_sha256']!=protocol_sha256 or receipt['cell']!=[environment,scale,arm,seed]:
            raise ValueError('training receipt identifies another matrix cell')
        if not all(hashfile(training/name)==receipt['files'][name] for name in ('run.json','training-audit.json')):
            raise ValueError('matched audit data changed')
        info = json.loads((training/'run.json').read_text())
        audit = json.loads((training/'training-audit.json').read_text())
        combined.append(training_signature(info,audit,arm))
    if any(report!=combined[0] for report in combined[1:]):
        raise ValueError('the complete five-arm block failed exposure matching')


@app.function(image=image,cpu=6,memory=24576,gpu='H100!',timeout=3600,max_containers=4,volumes={'/rse':volume})
def evaluate_cell(protocol_sha256,environment,scale,arm,seed):
    import torch

    sys.path.insert(0,'/opt/second-round')
    from research.corpus import write_json
    from research.model import Decoder, ModelConfig
    from research.second_round_eval import evaluate
    from research.second_round_precision_probe import score_fp32
    from research.second_round_train import Tokenizer

    root, setting = locate_protocol(protocol_sha256,environment,scale,arm,seed,routines=(evaluate,score_fp32))
    verify_block(root,protocol_sha256,environment,scale,seed)
    destination = arm_directory(root,environment,scale,arm,seed)
    receipt = destination/'evaluation-receipt.json'
    if receipt.is_file():
        return json.loads(receipt.read_text())
    training = json.loads((destination/'training/run.json').read_text())
    checkpoint = destination/'training/model.pt'
    if hashfile(checkpoint)!=training['checkpoint_sha256']:
        raise ValueError('checkpoint changed between training and the sealed evaluation')
    torch.set_float32_matmul_precision('highest')
    model = Decoder(ModelConfig(**training['model'])).cuda()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    model.eval()
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        extract(root,environment,setting,'evaluation',work/'input')
        summary = evaluate(model,Tokenizer(),work/'input',environment,work/'evaluation',phase='confirmation',
                           scorer=score_fp32)
        summary['score_precision'] = 'FP32 model, five-value logit projection, and readout'
        summary['training_manifest_sha256'] = training['benchmark_sha256']
        summary['confirmation_protocol_sha256'] = protocol_sha256
        summary['base_manifest_sha256'] = setting['base_manifest_sha256']
        write_json(work/'evaluation/summary.json',summary)
        shutil.copytree(work/'evaluation',destination/'evaluation',dirs_exist_ok=True)
    result = {'state':'scored','protocol_sha256':protocol_sha256,'cell':[environment,scale,arm,seed],
              'checkpoint_sha256':training['checkpoint_sha256'],
              'files':{path.name:hashfile(path) for path in (destination/'evaluation').iterdir() if path.is_file()}}
    write_json(receipt,result)
    volume.commit()
    return result


@app.function(image=image,cpu=6,memory=24576,gpu='H100!',timeout=1800,max_containers=4,volumes={'/rse':volume})
def intervene_cell(protocol_sha256,environment,scale,arm,seed):
    import torch

    sys.path.insert(0,'/opt/second-round')
    from research.corpus import write_json
    from research.model import Decoder, ModelConfig
    from research.second_round_synthetic_intervention import score_interventions
    from research.second_round_train import Tokenizer, rows

    root, setting = locate_protocol(protocol_sha256,environment,scale,arm,seed,routines=(score_interventions,))
    plan = json.loads((root/'protocol.json').read_text())['mechanistic']
    if (environment!=plan['environment'] or scale!=plan['scale'] or arm not in plan['arms']):
        raise ValueError('cell lies outside the registered mechanistic follow-up')
    destination = arm_directory(root,environment,scale,arm,seed)
    evaluation = json.loads((destination/'evaluation-receipt.json').read_text())
    score = destination/'evaluation/summary.json'
    if (evaluation['state']!='scored' or evaluation['protocol_sha256']!=protocol_sha256 or
            evaluation['cell']!=[environment,scale,arm,seed] or hashfile(score)!=evaluation['files']['summary.json']):
        raise ValueError('registered composition result missing or altered')
    complete = destination/'intervention-receipt.json'
    if complete.is_file():
        return json.loads(complete.read_text())
    summary = json.loads(score.read_text())
    checkpoint = destination/'training/model.pt'
    if hashfile(checkpoint)!=evaluation['checkpoint_sha256']:
        raise ValueError('intervention checkpoint changed')
    pair_accuracy = summary['composition']['group_accuracy']
    if pair_accuracy<plan['minimum_pair_accuracy']:
        outcome = {'scored':False,'reason':'below registered composition floor','pair_accuracy':pair_accuracy}
    else:
        info = json.loads((destination/'training/run.json').read_text())
        decoder = Decoder(ModelConfig(**info['model'])).cuda().eval()
        decoder.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
        with tempfile.TemporaryDirectory() as directory:
            inputs = Path(directory)/'inputs'
            extract(root,environment,setting,'evaluation',inputs)
            panel = rows(inputs/'confirmation-rewiring.jsonl')
            outcome = {'scored':True,'pair_accuracy':pair_accuracy,
                       **score_interventions(decoder,Tokenizer(),panel,(plan['layer_index'],))}
    output = destination/'intervention'
    output.mkdir(exist_ok=True)
    outcome['checkpoint_sha256'] = evaluation['checkpoint_sha256']
    outcome['fixed_site'] = plan['site']
    write_json(output/'intervention.json',outcome)
    receipt = {'state':'mechanism_recorded','protocol_sha256':protocol_sha256,'cell':[environment,scale,arm,seed],
               'files':{'intervention.json':hashfile(output/'intervention.json')}}
    write_json(complete,receipt)
    volume.commit()
    return receipt
