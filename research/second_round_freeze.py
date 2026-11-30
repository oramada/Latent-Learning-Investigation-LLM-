"""Lock the paired confirmation protocol after verified development measurements."""

import argparse
from datetime import datetime, timezone
import json
from math import ceil, sqrt
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
import tarfile

from .corpus import file_hash, write_json
from .second_round_analysis import development_table, pilot_differences, replay, verify_wiring_pilots


SOURCE_FILES = ('second_round_confirmation.py','second_round_confirmation_submit.py','second_round_archive_audit.py',
                'second_round_confirmation_report.py','second_round_bundles.py','second_round_pair_control.py',
                'second_round_paired.py','second_round_analysis.py','second_round_eval.py','second_round_train.py',
                'second_round_data.py','second_round_shared_warmup.py','second_round_prefix_control.py',
                'second_round_synthetic_intervention.py','second_round_expanded_corpus.py',
                'second_round_precision_probe.py','second_round_recall_refresh.py','lexicon.py',
                'synthetic.py','diagnosis.py','model.py','train.py','corpus.py','challenge.py','second_round_freeze.py',
                'second_round_wiring_modal.py','second_round_wiring.py')


def precision(effects,meaningful,coverage,variance_floor,development_seeds):
    from scipy.stats import t

    by_endpoint = {endpoint:{'pilot_sd':row['sample_sd'],
                             'planning_sd':max(row['sample_sd'],variance_floor)}
                   for endpoint,row in effects.items()}
    def width(noise,count):
        return float(t.ppf((1+coverage)/2,count-1))*noise/sqrt(count)

    count = 6
    while any(width(row['planning_sd'],count)>meaningful for row in by_endpoint.values()):
        count += 1
    for row in by_endpoint.values():
        row['nominal_interval_half_width']=width(row['planning_sd'],count)
        row['six_seed_half_width']=width(row['planning_sd'],6)
    return {'paired_seeds':count,'floor_paired_sd':variance_floor,'target_half_width':meaningful,
            'by_endpoint':by_endpoint,'development_seed_count':development_seeds,
            'rule':'smallest n of at least six with nominal 95% paired t interval half-width at most the meaningful gain on both synthetic endpoints',
            'limitation':'estimates from a small development cohort are uncertain; nominal widths are planning assumptions'}


def decision_precision(width_plan, meaningful, coverage, planning_effect, seed_budget=None):
    """Size by power to resolve effects above the practical margin on both endpoints."""
    from scipy.stats import nct, t

    if not meaningful<planning_effect<1:
        raise ValueError('the assumed effect must exceed the practical margin')
    target_marginal_power = .9
    by_endpoint = {key:dict(row) for key,row in width_plan['by_endpoint'].items()}

    def power(sd,seeds):
        critical = t.ppf((1+coverage)/2,seeds-1)
        location = (planning_effect-meaningful)*sqrt(seeds)/sd
        return float(nct.sf(critical,seeds-1,location))

    count = 6
    while any(power(row['planning_sd'],count)<target_marginal_power for row in by_endpoint.values()):
        count += 1
    powered_seed_count = count
    if seed_budget is not None:
        if seed_budget<6:
            raise ValueError('a fixed seed budget must cover at least the original six blocks')
        count = seed_budget
    for row in by_endpoint.values():
        sd = row['planning_sd']
        row['marginal_power_at_planning_effect'] = power(sd,count)
        row['nominal_interval_half_width'] = float(t.ppf((1+coverage)/2,count-1))*sd/sqrt(count)
    marginal = [row['marginal_power_at_planning_effect'] for row in by_endpoint.values()]
    return {'paired_seeds':count,'floor_paired_sd':width_plan['floor_paired_sd'],
            'development_seed_count':width_plan['development_seed_count'],
            'practical_margin':meaningful,'assumed_true_effect':planning_effect,
            'powered_seed_count':powered_seed_count,'target_marginal_power':target_marginal_power,
            'joint_power_lower_bound':max(0.,sum(marginal)-1.),'joint_power_upper_bound':min(marginal),
            'by_endpoint':by_endpoint,'fixed_width_sizing_comparison':width_plan,
            'rule':('fixed compute budget, with expected precision and detectable effects reported'
                    if seed_budget is not None else 'smallest n of at least six with at least 90% marginal power per endpoint for the lower two-sided paired t interval bound to exceed the practical margin'),
            'limitation':'power is conditional on the planning effect, paired variance, and t model; small gains may remain unresolved'}


def verified_value_pilot(directory, selected):
    protocol = directory/'protocol.json'
    settings = json.loads(protocol.read_text())
    if not settings['training'].get('value_focused') or settings.get('score_development')!='fp32':
        raise ValueError('primary development did not use the value-focused objective and FP32 scoring')
    table = development_table(directory)
    exposure = verify_wiring_pilots(directory,table,expanded_pilot=True)
    protocol_sha = file_hash(protocol)
    ledger = json.loads((directory/'run-ledger.json').read_text())
    for cell in table:
        name = f"{cell['arm']}-{cell['seed']}"
        folder = directory/'development/synthetic'/name
        receipt = ledger[name]
        if (receipt['state']!='completed' or receipt['plan_sha256']!=protocol_sha or
                cell['checkpoint_sha256']!=receipt['files']['training/model.pt']):
            raise ValueError(f'unverified development checkpoint for {name}')
        for filename in ('training/run.json','training/training-audit.json','evaluation/summary.json','evaluation/predictions.jsonl'):
            if file_hash(folder/Path(filename).name)!=receipt['files'][filename]:
                raise ValueError(f'{name} pilot output differs from its receipt: {filename}')
        summary = json.loads((folder/'summary.json').read_text())
        if summary.get('score_precision')!='FP32 model, five-value logit projection, and readout':
            raise ValueError('primary pilot replay used another numerical setting')
    for seed in sorted({cell['seed'] for cell in table}):
        pair = [cell for cell in table if cell['seed']==seed and cell['arm'] in ('A',selected)]
        if len(pair)!=2:
            raise ValueError(f'missing the registered primary development pair for seed {seed}')
        values = [cell['one_step_recall'] for cell in pair]
        if min(values)<.90 or max(values)-min(values)>.03:
            raise ValueError(f'value-focused pilot did not qualify comparable in-format recall for seed {seed}: {values}')
    return table,exposure,settings,protocol_sha


def extend_value_pilot(directory, original, known_exposure, selected):
    training_protocol, protocol_sha = original
    cells, exposure, settings, extension_sha = verified_value_pilot(directory,selected)
    for key in ('training','score_development','common_warmup_steps','development_archive_sha256',
                'expanded_archive_sha256','expanded_configuration_stream_sha256','qualifying_control_summary_sha256'):
        if settings[key]!=training_protocol[key]:
            raise ValueError(f'precision extension changed the setting {key}')
    if (settings['parent_development_protocol_sha256']!=protocol_sha or
            any(settings['source_sha256'][name]!=digest for name,digest in training_protocol['source_sha256'].items()) or
            known_exposure.keys()&exposure.keys()):
        raise ValueError('precision extension reused a seed or changed the original pilot')
    ledger = json.loads((directory/'warmup-ledger.json').read_text())
    for seed in settings['additional_development_seeds']:
        stage = ledger[str(seed)]
        if (stage['state']!='warmed' or stage['plan_sha256']!=extension_sha or stage['seed']!=seed or
                stage['files']['model.pt']!=exposure[f'synthetic/{seed}']['warm_start_sha256']):
            raise ValueError(f'precision extension warmup was not verified for {seed}')
    return cells,exposure,extension_sha


def freeze_development(root,bundles,output,*,minimum_gain=.05,variance_floor=.04,precision_extension=None,
                       planning_effect=None,seed_budget=None):
    if output.exists():
        raise ValueError(f'confirmation output already exists: {output}')
    if not 0<minimum_gain<1 or not 0<variance_floor<1:
        raise ValueError('invalid precision assumptions')
    if seed_budget is not None and planning_effect is None:
        raise ValueError('report detectable effects for a fixed compute budget')
    revision = root/'wiring-revision'
    selection = revision/'recipe-selection.json'
    selected = json.loads(selection.read_text())['selected_trace_recipe']
    if selected not in ('C','E'):
        raise ValueError('trace recipe has not been chosen on development')
    initial = development_table(root)
    expected_initial = set(product(('authored-text','synthetic'),tuple('ABCDE'),(2731,4817)))
    actual_initial = {(row['environment'],row['arm'],row['seed']) for row in initial if row['arm'] in 'ABCDE'}
    initial_audit = root/'pilot-match-audit.json'
    old_blocks = json.loads(initial_audit.read_text())
    if (actual_initial!=expected_initial or len(old_blocks)!=4 or
            any(row['matched_arms']!=list('ABCDE') for row in old_blocks.values())):
        raise ValueError('the original 20 matched development trainings are incomplete')
    synth = revision/'synthetic-value-pilot'
    authored = revision/'common-laws'
    synthetic_cells, exact_synthetic, training_protocol, protocol_sha = verified_value_pilot(synth,selected)
    authored_cells = development_table(authored)
    exact_authored = verify_wiring_pilots(authored,authored_cells,common_laws=True)
    primary_scale = training_protocol['training']['scale']
    authored_example = authored/'development/authored-text'/'A-2731'/'training-input-manifest.json'
    authored_training = json.loads(authored_example.read_text())
    pilot_protocols = [protocol_sha]
    recall_diagnostic = None
    if precision_extension is not None:
        extra, exposure, digest = extend_value_pilot(precision_extension,(training_protocol,protocol_sha),
                                                    exact_synthetic,selected)
        synthetic_cells.extend(extra)
        exact_synthetic.update(exposure)
        pilot_protocols.append(digest)
        recall_diagnostic = precision_extension/'lookup-format-diagnostic.json'
        audit = json.loads(recall_diagnostic.read_text())
        failed = next(row for row in synthetic_cells if (row['arm'],row['seed'])==(audit['arm'],audit['seed']))
        failed_predictions = precision_extension/'development/synthetic'/f"{audit['arm']}-{audit['seed']}"/'predictions.jsonl'
        recovered = audit['recovered_rule_executor']
        if (file_hash(failed_predictions)!=audit['predictions_sha256'] or
                training_protocol['development_archive_sha256']!=audit['archive_sha256'] or
                any(recovered[name]['rule_entries_correct']/200!=failed[key] for name,key in
                    (('lookup_prompt','lookup_recall'),('one_step_prompt','one_step_recall'))) or
                any(recovered['one_step_prompt'][f'reference_{prefix}_correct']!=recovered['one_step_prompt'][prefix]
                    for prefix in ('rewiring_pairs','diagnosis_groups'))):
            raise ValueError('the lookup-format diagnostic differs from the development checkpoint and panel')
    identities = pilot_differences(synthetic_cells)[f'synthetic/{selected}']
    precision_plan = precision(identities['effects'],minimum_gain,.95,variance_floor,len(identities['paired_seeds']))
    if planning_effect is not None:
        if planning_effect>min(row['mean'] for row in identities['effects'].values()):
            raise ValueError('the design assumes a larger gain than development showed on a primary endpoint')
        precision_plan = decision_precision(precision_plan,minimum_gain,.95,planning_effect,seed_budget)
    dev_seeds = {row['seed'] for row in synthetic_cells+authored_cells}
    rng = Random(9451327)
    seed_count = precision_plan['paired_seeds']
    seeds = rng.sample(range(200000,999999),seed_count)
    if set(seeds)&dev_seeds:
        raise ValueError('confirmation seed overlaps development')
    fp32_controls = revision/'precision-controls'
    gate_paths = {'synthetic':fp32_controls/'synthetic-100m','authored-text':fp32_controls/'authored-text-25m'}
    scale_paths = (revision/'scale-control',revision/'scale-control-small')
    for path in scale_paths:
        if not all(g['pass'] for g in replay(path/'evaluation')['development_gate'].values()):
            raise ValueError('a synthetic scale has no qualified decoder')
    if not all(g['pass'] for g in replay(fp32_controls/'synthetic-25m')['development_gate'].values()):
        raise ValueError('25M synthetic positive control did not pass FP32 requalification')
    ratio = (json.loads((scale_paths[0]/'run.json').read_text())['training_seconds'] /
             json.loads((scale_paths[1]/'run.json').read_text())['training_seconds'])
    cohort_gpu = {'synthetic':mean(row['gpu_training_seconds'] for row in synthetic_cells),
                  'authored-text':mean(row['gpu_training_seconds'] for row in authored_cells)}
    environments = {}
    archive_audit_path = revision/'confirmation-archive-audit.json'
    archive_audit = json.loads(archive_audit_path.read_text())
    for name,path in gate_paths.items():
        summary = replay(path)
        if not all(g['pass'] for g in summary['development_gate'].values()):
            raise ValueError(f'{name} never qualified')
        prepared = json.loads((bundles/name/'bundle-audit.json').read_text())
        if (archive_audit[name]['archive_spec_sha256']!=file_hash(bundles/name/'bundle-audit.json') or
                archive_audit[name]['archives']!={phase:spec['sha256'] for phase,spec in prepared['archives'].items()} or
                archive_audit[name]['audit_mode']!='reference and disjointness only; no model scored'):
            raise ValueError(f'{name} confirmation archives changed after their split and reference audit')
        if prepared['base_manifest_sha256']!=summary['benchmark_sha256']:
            raise ValueError(f'{name} qualified on a different benchmark')
        for phase,spec in prepared['archives'].items():
            archive = bundles/name/spec['file']
            if file_hash(archive)!=spec['sha256']:
                raise ValueError(f'{name} changed its {phase} archive')
        with tarfile.open(bundles/name/'training.tar.gz') as archive:
            training_input = json.load(archive.extractfile('manifest.json'))
        if name=='synthetic' and training_input.get('expanded_training_configurations_sha256')!=training_protocol['expanded_configuration_stream_sha256']:
            raise ValueError('synthetic confirmation must use the expanded pilot training support')
        if name=='authored-text' and any(training_input['records'][key]!=authored_training['records'][key]
                                         for key in ('train','primitives')):
            raise ValueError('authored confirmation must use the matched explicit-law training corpus')
        estimate_25m = cohort_gpu[name]/ratio if name=='synthetic' and primary_scale=='100m' else cohort_gpu[name]
        estimated = {'25m':estimate_25m,'100m':estimate_25m*ratio}
        timing = synthetic_cells if name=='synthetic' else authored_cells
        pilot_token_counts = [row['loss_tokens'] for row in timing]
        steps = {row['optimizer_updates'] for row in timing}
        epochs = training_protocol['training']['epochs'] if name=='synthetic' else 8
        effective_pool = archive_audit[name]['effective_training_pool']
        expected_steps = epochs*ceil(effective_pool['pairs']/32)
        if steps!={expected_steps}:
            raise ValueError(f'{name} pilot steps differ from the independently reconstructed training schedule')
        environments[name] = {'base_manifest_sha256':prepared['base_manifest_sha256'],
                              'depth_manifest_sha256':prepared['depth_manifest_sha256'],
                              'archives':prepared['archives'],
                              'development_qualification_sha256':file_hash(path/'summary.json'),
                              'epochs_by_scale':dict.fromkeys(('25m','100m'),epochs),
                              'estimated_gpu_seconds_per_cell':estimated,
                              'scheduled_optimizer_updates_per_cell':expected_steps,
                              'effective_training_pool':effective_pool,
                              'observed_pilot_loss_token_range':[min(pilot_token_counts),max(pilot_token_counts)]}
    environments['synthetic']['single_gate_warmup_steps']=3000
    environments['synthetic']['primitive_refresh_steps']=0
    environments['synthetic']['value_focused']=True
    source_dir = Path(__file__).resolve().parent
    intervention = revision/'synthetic-intervention.json'
    layer = next(row for row in json.loads(intervention.read_text())['counts'] if row['layer']==10)
    if layer['conditions']['boundary_changed']<=max(layer['conditions']['boundary_same'],layer['conditions']['other_operand']):
        raise ValueError('development did not qualify the locked intervention')
    budget = sum(sum(env['estimated_gpu_seconds_per_cell'].values()) for env in environments.values())*5*seed_count/3600
    order = root/'COMPUTE-ORDER.md'
    first_round = root.parent/'one-shot-device-rules-v1'
    plan = {'phase':'confirmation','locked_at':datetime.now(timezone.utc).isoformat(),
            'compute_order_sha256':file_hash(order),'recipe_selection_sha256':file_hash(selection),
            'confirmation_archive_audit_sha256':file_hash(archive_audit_path),
            'first_round_summary_sha256':file_hash(first_round/'summary.json'),
            'first_round_predictions_sha256':file_hash(first_round/'predictions.jsonl'),
            'arms':list('ABCDE'),'scales':['25m','100m'],'seeds':seeds,
            'primary':{'environment':'synthetic','scale':primary_scale,'arm':selected,'control':'A',
                       'endpoints':['strict_composition','strict_readout_diagnosis']},
            'thresholds':{'minimum_composition_gain':minimum_gain,'minimum_diagnosis_gain':minimum_gain,
                          'shortcut_advantage':.10,'minimum_primitive_recall':.90,'recall_equivalence_margin':.03},
            'environment':environments,'seed_precision_rationale':precision_plan,
            'training':{'architecture':'decoder Transformer','25m':[512,8,8],'100m':[768,14,12],
                        'batch':88,'learning_rate':{'synthetic':.00023,'authored-text':.00045},
                        'checkpoint_selection':'final optimizer update',
                        'shared_pair_loss':'softplus ranking of the two possible paired outputs',
                        'loss':{'synthetic':'five-value final prediction, visible-source value targets, equal child assignment slots when annotated, and annotation token likelihood',
                                'authored-text':'next-token cross entropy with weighted final-answer targets and shared pair ranking'}},
            'analysis':{'coverage':.95,'bootstrap_draws':10000,'bootstrap_seed':12819,'score_precision':'fp32',
                        'seed_interval':'paired two-sided t interval; both co-primary intervals must exclude zero favorably',
                        'case_interval':'whole-motif bootstrap, conditional on the paired checkpoints',
                        'shortcuts':['candidate_only','wiring_hidden','feature_only'],
                        'fit_budget':32,'fit_draws':[15577,37289,80173],'penalties':[.001,.01,.1],
                        'primitive_endpoint':'one_step_prompt',
                        'primitive_sensitivity_endpoint':'lookup_prompt',
                        'primitive_equivalence_scope':'trained rule pairs in the complete-device answer format',
                        'scoring':'five FP32 legal output values, ties incorrect; zero-label and depth outcomes secondary',
                        'precision_rationale':'BF16 rounded many pilot top scores to equality. The choice preserves ordinary strict ties at FP32 and uses the same requalified scoring interface in both environments.'},
            'mechanistic':{'environment':'synthetic','scale':'100m','arms':['A',selected],
                           'layer_index':10,'site':'child_wiring_boundary','minimum_pair_accuracy':.25,
                           'controls':['same_child_value_at_boundary','changed_donor_at_unchanged_root_operand'],
                           'development_evidence_sha256':file_hash(intervention)},
            'compute':{'training_cells':20*seed_count,'additional_shared_warmups':2*seed_count,
                       'estimated_training_gpu_hours_excluding_warmups_and_evaluation':budget,
                       'estimate_note':'Cross-scale timing uses the measured wider-to-smaller positive-control ratio.'},
            'matched_development_evidence':{'synthetic_value_focused':exact_synthetic,
                                            'authored_text':exact_authored,'original_20_exposure_audit_sha256':file_hash(initial_audit)},
            'primary_fp32_development_effects':identities,
            'primary_development_recall':[{key:row[key] for key in ('arm','seed','lookup_recall','one_step_recall')}
                                          for row in synthetic_cells],
            'recall_format_diagnostic_sha256':file_hash(recall_diagnostic) if recall_diagnostic else None,
            'primary_development_protocol_sha256':protocol_sha,
            'primary_development_protocols_sha256':pilot_protocols,
            'implementation_sha256':{name:file_hash(source_dir/name) for name in SOURCE_FILES}}
    output.mkdir(parents=True)
    evidence = output/'evidence'
    evidence.mkdir()
    for name,path in gate_paths.items():
        (evidence/f'{name}.json').write_bytes((path/'summary.json').read_bytes())
    if recall_diagnostic:
        (evidence/'recall-format-diagnostic.json').write_bytes(recall_diagnostic.read_bytes())
    manifests = output/'manifests'
    manifests.mkdir()
    for name, setting in environments.items():
        for phase, spec in setting['archives'].items():
            with tarfile.open(bundles/name/spec['file']) as archive:
                manifest = archive.extractfile('manifest.json').read()
            target = manifests/f'{name}-{phase}.json'
            target.write_bytes(manifest)
            if file_hash(target)!=spec['manifest_sha256']:
                raise ValueError(f'{name}/{phase} manifest changed before registration')
    (evidence/'archive-audit.json').write_bytes(archive_audit_path.read_bytes())
    pending = output/'protocol.pending.json'
    write_json(pending,plan)
    pending.replace(output/'protocol.json')
    return plan


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('candidate_bundles',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--minimum-gain',type=float,default=.05)
    parser.add_argument('--variance-floor',type=float,default=.04)
    parser.add_argument('--precision-extension',type=Path)
    parser.add_argument('--planning-effect',type=float)
    parser.add_argument('--seed-budget',type=int)
    args = parser.parse_args()
    protocol = freeze_development(args.results,args.candidate_bundles,args.output,
                                  minimum_gain=args.minimum_gain,variance_floor=args.variance_floor,
                                  precision_extension=args.precision_extension,planning_effect=args.planning_effect,
                                  seed_budget=args.seed_budget)
    print(json.dumps(protocol['compute'],indent=2))
