"""Score the already qualified, independently trained controls on the sealed panel."""

import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

import modal

from .second_round_wiring_modal import hashfile, immutable_image, volume


app = modal.App('rse-second-round-confirmation-control')
image = immutable_image()
STAGE = Path('/rse/second-round-execution-v1')
CONTROLS = {
    'synthetic-25m': ('synthetic','25m','wiring-revision/scale-control-small/synthetic-6421'),
    'synthetic-100m': ('synthetic','100m','wiring-revision/scale-control/synthetic-6421'),
    'authored-text-25m': ('authored-text','25m','wiring-control/authored-text/dense-6341/training'),
}


def use_familiar_wording(groups,families):
    for index,group in enumerate(groups):
        family = families[index%len(families)]
        for member in group['members']:
            member['template_family'] = family
        if 'template_family' in group:
            group['template_family'] = family


@app.function(image=image,cpu=6,memory=24576,gpu='H100!',timeout=1800,max_containers=3,volumes={'/rse':volume})
def run(protocol_sha, label, qualification_sha):
    import torch

    sys.path.insert(0,'/opt/second-round')
    from research.corpus import write_json
    from research.model import Decoder, ModelConfig
    from research.second_round_confirmation import extract, locate_protocol
    from research.second_round_eval import evaluate
    from research.second_round_precision_probe import score_fp32
    from research.second_round_train import Tokenizer

    environment,scale,relative = CONTROLS[label]
    volume.reload()
    source = STAGE/'confirmation'/protocol_sha[:16]/'protocol.json'
    if hashfile(source)!=protocol_sha:
        raise ValueError('the locked protocol changed')
    plan = json.loads(source.read_text())
    root, spec = locate_protocol(protocol_sha,environment,scale,'A',plan['seeds'][0],routines=(evaluate,score_fp32))
    if not (root/'inputs'/environment/'evaluation.tar.gz').is_file():
        raise ValueError('the held-out evaluation archive remains sealed')
    qualification = STAGE/'wiring-revision/precision-controls'/label/'summary.json'
    if hashfile(qualification)!=qualification_sha:
        raise ValueError('development qualification changed')
    qualified = json.loads(qualification.read_text())
    if (qualified['environment']!=environment or qualified['phase']!='development' or
            qualified['benchmark_sha256']!=spec['base_manifest_sha256'] or
            not all(gate['pass'] for gate in qualified['development_gate'].values())):
        raise ValueError('control was not qualified on the study development benchmark')
    checkpoint = STAGE/relative/'model.pt'
    info = json.loads((checkpoint.parent/'run.json').read_text())
    if hashfile(checkpoint)!=qualified['checkpoint_sha256'] or info['checkpoint_sha256']!=qualified['checkpoint_sha256']:
        raise ValueError('control checkpoint differs from independent qualification')
    destination = root/'controls'/label
    receipt = destination/'receipt.json'
    if receipt.exists():
        stored = json.loads(receipt.read_text())
        if stored['qualification_sha256']!=qualification_sha:
            raise ValueError('existing control used another qualification')
        return stored
    torch.set_float32_matmul_precision('highest')
    model = Decoder(ModelConfig(**info['model'])).cuda().eval()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        extract(root,environment,spec,'evaluation',work/'inputs')
        summary = evaluate(model,Tokenizer(),work/'inputs',environment,work/'evaluation',phase='confirmation',
                           scorer=score_fp32)
        summary.update(score_precision='FP32 model, five-value logit projection, and readout',
                       checkpoint_sha256=qualified['checkpoint_sha256'],qualification_sha256=qualification_sha,
                       confirmation_protocol_sha256=protocol_sha)
        write_json(work/'evaluation/summary.json',summary)
        shutil.copytree(work/'evaluation',destination,dirs_exist_ok=True)
    record = {'state':'scored_control','label':label,'protocol_sha256':protocol_sha,
              'qualification_sha256':qualification_sha,'checkpoint_sha256':qualified['checkpoint_sha256'],
              'files':{p.name:hashfile(p) for p in destination.iterdir() if p.is_file()}}
    write_json(receipt,record)
    volume.commit()
    return record


@app.function(image=image,cpu=6,memory=24576,gpu='H100!',timeout=900,max_containers=3,volumes={'/rse':volume})
def crossover(protocol_sha,label,qualification_sha,development_sha):
    """Keep each graph fixed while crossing familiar and held-out wording families."""
    import torch

    sys.path.insert(0,'/opt/second-round')
    from research.corpus import canonical_json, write_json
    from research.model import Decoder, ModelConfig
    from research.second_round_confirmation import extract, locate_protocol
    from research.second_round_data import graph_from_json, query, table_for, verify
    from research.second_round_eval import judgment, metrics
    from research.second_round_precision_probe import score_fp32
    from research.second_round_train import Tokenizer, rows

    environment,scale,relative = CONTROLS[label]
    volume.reload()
    source = STAGE/'confirmation'/protocol_sha[:16]/'protocol.json'
    plan = json.loads(source.read_text())
    root,spec = locate_protocol(protocol_sha,environment,scale,'A',plan['seeds'][0],routines=(score_fp32,judgment))
    qualification = STAGE/'wiring-revision/precision-controls'/label/'summary.json'
    control = json.loads((root/'controls'/label/'receipt.json').read_text())
    checkpoint = STAGE/relative/'model.pt'
    if (hashfile(qualification)!=qualification_sha or control['qualification_sha256']!=qualification_sha or
            control['protocol_sha256']!=protocol_sha or hashfile(checkpoint)!=control['checkpoint_sha256']):
        raise ValueError('crossover did not use the verified held-out positive control')
    trained = json.loads((checkpoint.parent/'run.json').read_text())
    development = STAGE/'wiring-revision/inputs'/f'{environment}.tar.gz'
    if hashfile(development)!=development_sha:
        raise ValueError('crossover development archive changed')
    torch.set_float32_matmul_precision('highest')
    model = Decoder(ModelConfig(**trained['model'])).cuda().eval()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    tokenizer = Tokenizer()
    table = table_for(environment)
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        extract(root,environment,spec,'evaluation',work/'heldout')
        manifest = json.loads((work/'heldout/manifest.json').read_text())
        templates = manifest['templates']
        with tarfile.open(development) as archive:
            dev_manifest = json.load(archive.extractfile('manifest.json'))
            pair_record = dev_manifest['records']['development_rewiring']
            dev_data = work/'development-rewiring.jsonl'
            dev_data.write_bytes(archive.extractfile(pair_record['file']).read())
            if hashfile(dev_data)!=pair_record['sha256']:
                raise ValueError('expanded development data differ from their manifest')
        heldout_data = work/'heldout'/manifest['records']['confirmation_rewiring']['file']
        decisions, summaries = [], {}
        for phase,data in (('development',dev_data),('confirmation',heldout_data)):
            groups = rows(data)
            for wording,families in (('familiar',templates['train_and_development']),('heldout',templates['confirmation'])):
                items = []
                prompts = []
                for index,group in enumerate(groups):
                    for item in group['members']:
                        graph = graph_from_json(item['graph'])
                        gold = verify(graph,environment,table)
                        if gold!=item['expected']:
                            raise ValueError('reference answer changed when rerendering')
                        native = item['template_family']
                        template = native if native in families else families[index%len(families)]
                        items.append({'group':group['group'],'configuration_id':item['configuration_id'],
                                      'phase':phase,'wording':wording,'template':template,'expected':gold})
                        prompts.append(query(graph,environment,template))
                scores,_ = score_fp32(model,tokenizer,prompts)
                scored = [item|judgment(score,item['expected'])
                          for item,score in zip(items,scores,strict=True)]
                summaries[f'{phase}/{wording}'] = metrics(scored,grouped=True)
                decisions.extend(scored)
    destination = root/'controls'/label/'wording-crossover'
    destination.mkdir(exist_ok=True)
    predictions = destination/'predictions.jsonl'
    predictions.write_text(''.join(canonical_json(row)+'\n' for row in decisions))
    result = {'interpretation_scope':'exploratory follow-up on the qualified positive control; no new training',
              'protocol_sha256':protocol_sha,'checkpoint_sha256':control['checkpoint_sha256'],
              'development_archive_sha256':development_sha,'predictions_sha256':hashfile(predictions),
              'crossed_results':summaries}
    write_json(destination/'summary.json',result)
    receipt = {'state':'crossover_scored','label':label,'protocol_sha256':protocol_sha,
               'files':{p.name:hashfile(p) for p in destination.iterdir() if p.is_file()}}
    volume.commit()
    return receipt


@app.function(image=image,cpu=6,memory=24576,gpu='H100!',timeout=1800,max_containers=10,volumes={'/rse':volume})
def familiar_rendering(protocol_sha,environment,scale,arm,seed):
    """Explore wording sensitivity on the already scored matched A/E checkpoints."""
    import torch

    sys.path.insert(0,'/opt/second-round')
    from research.corpus import canonical_json, write_json
    from research.model import Decoder, ModelConfig
    from research.second_round_confirmation import arm_directory, extract, locate_protocol
    from research.second_round_eval import evaluate
    from research.second_round_precision_probe import score_fp32
    from research.second_round_train import Tokenizer, rows

    root,spec = locate_protocol(protocol_sha,environment,scale,arm,seed,routines=(evaluate,score_fp32))
    plan = json.loads((root/'protocol.json').read_text())
    if arm not in ('A',plan['primary']['arm']):
        raise ValueError('the exploratory wording comparison uses only the paired primary arms')
    run = arm_directory(root,environment,scale,arm,seed)
    primary = json.loads((run/'evaluation-receipt.json').read_text())
    checkpoint = run/'training/model.pt'
    if (primary['state']!='scored' or primary['protocol_sha256']!=protocol_sha or
            primary['cell']!=[environment,scale,arm,seed] or hashfile(checkpoint)!=primary['checkpoint_sha256']):
        raise ValueError('exploratory run changed the registered checkpoint')
    out = run/'familiar-wording'
    receipt = out/'receipt.json'
    if receipt.is_file():
        return json.loads(receipt.read_text())
    info = json.loads((run/'training/run.json').read_text())
    torch.set_float32_matmul_precision('highest')
    model = Decoder(ModelConfig(**info['model'])).cuda().eval()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        extract(root,environment,spec,'evaluation',work/'inputs')
        manifest_file = work/'inputs/manifest.json'
        manifest = json.loads(manifest_file.read_text())
        source_manifest = hashfile(manifest_file)
        families = manifest['templates']['train_and_development']
        for name in ('confirmation_rewiring','confirmation_diagnosis'):
            record = manifest['records'][name]
            file = work/'inputs'/record['file']
            groups = rows(file)
            use_familiar_wording(groups,families)
            file.write_text(''.join(canonical_json(group)+'\n' for group in groups))
            record['sha256'] = hashfile(file)
        write_json(manifest_file,manifest)
        summary = evaluate(model,Tokenizer(),work/'inputs',environment,work/'evaluation',phase='confirmation',
                           scorer=score_fp32)
        summary.update(analysis_role='exploratory; confirmation test graphs in familiar wording',
                       registered_benchmark_sha256=source_manifest,checkpoint_sha256=primary['checkpoint_sha256'],
                       confirmation_protocol_sha256=protocol_sha)
        write_json(work/'evaluation/summary.json',summary)
        shutil.copytree(work/'evaluation',out,dirs_exist_ok=True)
    record = {'state':'familiar_scored','protocol_sha256':protocol_sha,'cell':[environment,scale,arm,seed],
              'checkpoint_sha256':primary['checkpoint_sha256'],
              'files':{path.name:hashfile(path) for path in out.iterdir() if path.is_file()}}
    write_json(receipt,record)
    volume.commit()
    return record


@app.function(image=image,cpu=6,memory=24576,gpu='H100!',timeout=900,max_containers=4,volumes={'/rse':volume})
def familiar_intervention(protocol_sha,environment,scale,arm,seed):
    """Apply the locked intervention to checkpoints eligible under familiar wording."""
    import torch

    sys.path.insert(0,'/opt/second-round')
    from research.corpus import write_json
    from research.model import Decoder, ModelConfig
    from research.second_round_confirmation import arm_directory, extract, locate_protocol
    from research.second_round_synthetic_intervention import score_interventions
    from research.second_round_train import Tokenizer, rows

    root,spec = locate_protocol(protocol_sha,environment,scale,arm,seed,routines=(score_interventions,))
    mechanism = json.loads((root/'protocol.json').read_text())['mechanistic']
    if environment!=mechanism['environment'] or scale!=mechanism['scale'] or arm not in mechanism['arms']:
        raise ValueError('the registered intervention was defined for another model group')
    cell = [environment,scale,arm,seed]
    run = arm_directory(root,*cell)
    source = run/'familiar-wording'
    original = json.loads((source/'receipt.json').read_text())
    summary = json.loads((source/'summary.json').read_text())
    checkpoint = run/'training/model.pt'
    if (original['state']!='familiar_scored' or original['cell']!=cell or original['protocol_sha256']!=protocol_sha or
            hashfile(source/'summary.json')!=original['files']['summary.json'] or
            hashfile(checkpoint)!=original['checkpoint_sha256'] or
            summary['composition']['group_accuracy']<mechanism['minimum_pair_accuracy']):
        raise ValueError('exploratory checkpoint is unverified or below the composition gate')
    info = json.loads((run/'training/run.json').read_text())
    torch.set_float32_matmul_precision('highest')
    model = Decoder(ModelConfig(**info['model'])).cuda().eval()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)/'inputs'
        extract(root,environment,spec,'evaluation',work)
        manifest = json.loads((work/'manifest.json').read_text())
        panel = rows(work/manifest['records']['confirmation_rewiring']['file'])
        use_familiar_wording(panel,manifest['templates']['train_and_development'])
        outcome = score_interventions(model,Tokenizer(),panel,(mechanism['layer_index'],))
    destination = run/'familiar-intervention'
    destination.mkdir(exist_ok=True)
    outcome.update(cell=cell,phase='exploratory; held-out graphs in familiar wording',fixed_site=mechanism['site'],
                   checkpoint_sha256=original['checkpoint_sha256'],pair_accuracy=summary['composition']['group_accuracy'])
    write_json(destination/'intervention.json',outcome)
    record = {'state':'familiar_intervention_scored','protocol_sha256':protocol_sha,'cell':cell,
              'files':{'intervention.json':hashfile(destination/'intervention.json')}}
    write_json(destination/'receipt.json',record)
    volume.commit()
    return record
