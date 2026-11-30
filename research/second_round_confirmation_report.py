"""Replay the locked confirmation matrix and produce paired, paper-ready results."""

import argparse
from collections import defaultdict
import csv
from itertools import product
import json
from pathlib import Path
from statistics import mean

from .challenge import paired_interval
from .corpus import file_hash, write_json
from .second_round_analysis import replay
from .second_round_paired import compare


def series(values,coverage):
    return {'mean':mean(values.values()),'interval':paired_interval(list(values.values()),coverage),'by_seed':values}


def load_matrix(directory,plan):
    protocol_sha = file_hash(directory/'protocol.json')
    ledger = json.loads((directory/'run-ledger.json').read_text())
    if ledger['protocol_sha256']!=protocol_sha or not ledger.get('evaluation_inputs_staged'):
        raise ValueError('the ledger does not identify the completed sealed evaluation')
    out = {}
    for env,scale,arm,seed in product(plan['environment'],plan['scales'],plan['arms'],plan['seeds']):
        setting = plan['environment'][env]
        identity = [env,scale,arm,seed]
        key = '/'.join(map(str,identity))
        cell = directory/'runs'/env/scale/f'{arm}-{seed}'
        training, evaluation = [ledger[name][key] for name in ('train_cell','evaluate_cell')]
        if (training['state']!='trained' or evaluation['state']!='scored' or
                any(receipt['cell']!=identity or receipt['protocol_sha256']!=protocol_sha
                    for receipt in (training,evaluation))):
            raise ValueError(f'{key} is missing a matched training or scoring receipt')
        for receipt in (training,evaluation):
            for name,digest in receipt['files'].items():
                if name!='model.pt' and file_hash(cell/name)!=digest:
                    raise ValueError(f'published artifact altered for {key}/{name}')
        info = json.loads((cell/'run.json').read_text())
        summary = replay(cell)
        if (summary['phase']!='confirmation' or summary['environment']!=env or
                summary['confirmation_protocol_sha256']!=protocol_sha or
                summary.get('score_precision')!='FP32 model, five-value logit projection, and readout' or
                summary['benchmark_sha256']!=setting['archives']['evaluation']['manifest_sha256'] or
                summary['training_manifest_sha256']!=setting['archives']['training']['manifest_sha256'] or
                summary['deeper'] is None or info['checkpoint_sha256']!=evaluation['checkpoint_sha256'] or
                training['files']['model.pt']!=evaluation['checkpoint_sha256']):
            raise ValueError(f'{key} evaluation changed the matched checkpoint, split, or protocol')
        out[env,scale,arm,seed] = info,summary
    return out


def recall_assay(primary_summaries, endpoint, coverage, floor, tolerance):
    recall = {}
    for seed,(trace,base) in primary_summaries.items():
        left,right = (summary['primitive'][endpoint]['item_accuracy'] for summary in (trace,base))
        recall[str(seed)] = {'trace':left,'control':right,'difference':left-right}
    result = series({seed:value['difference'] for seed,value in recall.items()},coverage)
    result['within_equivalence_margin'] = all(-tolerance<=x<=tolerance for x in result['interval'])
    result['both_arms_meet_floor'] = min(min(row['trace'],row['control']) for row in recall.values())>=floor
    result['primitive_recall_by_seed'] = recall
    result['prompt'] = endpoint
    return result


def primary_decision(plan,matrix,primary_effect):
    primary = plan['primary']
    env,scale,arm = (primary[key] for key in ('environment','scale','arm'))
    thresholds = plan['thresholds']
    coverage = plan['analysis']['coverage']
    summaries, shortcuts = {},{}
    recall_floor = thresholds['minimum_primitive_recall']
    tolerance = thresholds['recall_equivalence_margin']
    for seed in plan['seeds']:
        trace = matrix[env,scale,arm,seed][1]
        base = matrix[env,scale,'A',seed][1]
        summaries[seed] = (trace,base)
        available = {name:trace['diagnosis'][name]['group_accuracy'] for name in plan['analysis']['shortcuts']}
        strongest = max(available,key=available.get)
        shortcuts[str(seed)] = {'strongest':strongest,'advantage':trace['diagnosis']['readout']['group_accuracy']-available[strongest]}
    eq, sensitivity = (recall_assay(summaries,plan['analysis'][endpoint],coverage,recall_floor,tolerance)
                       for endpoint in ('primitive_endpoint','primitive_sensitivity_endpoint'))
    hurdle = series({seed:value['advantage'] for seed,value in shortcuts.items()},coverage)
    hurdle['estimate_meets_margin'] = hurdle['mean']>=thresholds['shortcut_advantage']
    hurdle['strongest_shortcuts_by_seed'] = shortcuts
    endpoints = {}
    for name, threshold in (('composition','minimum_composition_gain'),('diagnosis','minimum_diagnosis_gain')):
        effect = primary_effect['endpoints'][name]
        lower, upper = effect['seed_t_interval']
        margin = thresholds[threshold]
        endpoints[name] = {'interval_excludes_zero_favorably':lower>0,
                           'estimate_meets_margin':effect['point_estimate']>=margin,
                           'interval_supports_at_least_margin':lower>=margin,
                           'interval_excludes_minimum_meaningful_gain':upper<margin}
    joint = (all(row['interval_excludes_zero_favorably'] and row['estimate_meets_margin'] for row in endpoints.values())
             and eq['within_equivalence_margin'] and eq['both_arms_meet_floor'] and hurdle['estimate_meets_margin'])
    return {'joint_claim_supported':joint,'strict_endpoints':endpoints,'primitive_recall':eq,
            'lookup_format_recall_sensitivity':sensitivity,'shortcut_hurdle':hurdle}


def paper_table(out):
    lines = [r'\begin{table}[t]',r'\centering',r'\small',r'\begin{tabular}{@{}llrr@{}}',r'\hline',
             r'Environment & Scale & $\Delta$ composition [95\% CI] & $\Delta$ diagnosis [95\% CI] \\',r'\hline']
    for label,item in out.items():
        env,scale = label.split('/')
        result = []
        for kind in ('composition','diagnosis'):
            effect = item['endpoints'][kind]
            low,high = effect['seed_t_interval']
            result.append(f"{100*effect['point_estimate']:+.2f} [{100*low:+.2f}, {100*high:+.2f}]")
        lines.append(' & '.join((env,scale,*result))+r' \\')
    lines.extend([r'\hline',r'\end{tabular}',r'\caption{The selected trace recipe versus restatements. '
                  r'Effects are paired percentage-point differences with training-seed intervals. '
                  r'Composition requires both outputs in a pair. Diagnosis requires all cases in a matched group.}',
                  r'\label{tab:worked-execution-confirmation}',r'\end{table}'])
    return '\n'.join(lines)+'\n'


def interpretation(plan,result):
    decision = result['decision']
    primary = result['primary_comparison']
    primary_effects = result['trace_vs_restatements'][primary]['endpoints']
    composition, diagnosis = (decision['strict_endpoints'][key] for key in ('composition','diagnosis'))
    recall = decision['primitive_recall']
    comparable_recall = recall['within_equivalence_margin'] and recall['both_arms_meet_floor']
    if decision['joint_claim_supported']:
        claim = ('At comparable single-operation recall in the execution format, worked execution improved unaided composition and '
                 'strict diagnosis in the same frozen checkpoints in the primary synthetic environment.')
    elif not comparable_recall:
        claim = ('The run did not establish comparable primitive recall. Interpret the paired effects as '
                 'differences between training recipes, which may include effects on rule recall.')
    elif composition['interval_excludes_zero_favorably']:
        claim = ('Worked execution improved unaided composition on unfamiliar synthetic configurations. '
                 'The diagnosis results did not meet the registered criteria for the joint claim.')
    elif diagnosis['interval_excludes_zero_favorably']:
        claim = ('The trace recipe improved strict fitted diagnosis in the primary comparison. '
                 'The study did not establish the joint improvement in composition and diagnosis.')
    else:
        claim = ('The primary comparison did not establish a favorable effect on either co-primary endpoint. '
                 'The intervals below show the effects the study can resolve.')

    lines = ['# From Words to Worlds confirmation','',claim,'',
             f"The locked primary comparison was arm {plan['primary']['arm']} versus A on {primary} "
             f"across {len(plan['seeds'])} independently initialized paired seeds.",'',
             '| Endpoint | Gain in percentage points | 95% paired training-seed interval |',
             '| --- | ---: | ---: |']
    for key,label in (('composition','Strict rewiring pairs'),('diagnosis','Strict fitted diagnosis groups')):
        effect = primary_effects[key]
        low,high = effect['seed_t_interval']
        lines.append(f"| {label} | {100*effect['point_estimate']:+.2f} | [{100*low:+.2f}, {100*high:+.2f}] |")
    for key,label in (('composition','Composition'),('diagnosis','Diagnosis')):
        threshold = 100*plan['thresholds'][f'minimum_{key}_gain']
        check = decision['strict_endpoints'][key]
        if check['interval_supports_at_least_margin']:
            message = 'the full interval supports the margin'
        elif check['interval_excludes_minimum_meaningful_gain']:
            message = 'the full interval lies below the margin'
        elif check['estimate_meets_margin']:
            message = 'the estimate reaches the margin and the interval includes smaller gains'
        else:
            message = 'the estimate lies below the margin and the interval includes it'
        lines.extend(('',f'{label} used a {threshold:g}-point practical margin. {message.capitalize()}.'))
    lines.extend(('',f"The trace arm’s mean strict diagnosis advantage over its strongest registered shortcut "
                  f"was {100*decision['shortcut_hurdle']['mean']:+.2f} points. The registered hurdle was "
                  f"{100*plan['thresholds']['shortcut_advantage']:g} points.",''))
    lookup = decision['lookup_format_recall_sensitivity']
    if lookup['within_equivalence_margin'] and lookup['both_arms_meet_floor']:
        lines.append('The separately scored lookup prompt also met the registered equivalence criteria.')
    else:
        lines.append('The separately scored lookup prompt fell outside the registered equivalence criteria.')
    lines.extend(('',
                  '[Paired effects, motif intervals, and intervention replay](paired-confirmation-results.json) · '
                  '[All cells](confirmation-cells.csv) · [Locked protocol](protocol.json) · '
                  '[Historical and confirmation counts](execution-diagnosis-table.tex)'))
    return '\n'.join(lines)+'\n'


def absolute_table(directory,plan,matrix):
    historical = directory.parent.parent/'one-shot-device-rules-v1'
    pairs_file = historical/'predictions.jsonl'
    summary_file = historical/'summary.json'
    if (file_hash(pairs_file)!=plan['first_round_predictions_sha256'] or
            file_hash(summary_file)!=plan['first_round_summary_sha256']):
        raise ValueError('historical first-round material changed')
    counts = json.loads(summary_file.read_text())['conditions']
    legacy = defaultdict(lambda:defaultdict(list))
    with pairs_file.open() as stream:
        for line in stream:
            row = json.loads(line)
            for name, prediction in row['predictions'].items():
                legacy[name][row['pair_id']].append(prediction==row['expected'])
    if set(legacy)!=set(counts):
        raise ValueError('first-round prediction conditions changed')
    for name, groups in legacy.items():
        expected = counts[name]
        if (not all(len(pair)==2 for pair in groups.values()) or len(groups)!=expected['pairs'] or
                sum(all(pair) for pair in groups.values())!=expected['correct_pairs'] or
                sum(sum(pair) for pair in groups.values())!=expected['correct_devices']):
            raise ValueError(f'first-round replay changed for {name}')
    lines = [r'\begin{table}[t]',r'\centering',r'\small',r'\begin{tabular}{@{}lrrr@{}}',r'\hline',
             r'Condition & Correct devices & Correct pairs & Fitted diagnosis \\',r'\hline',
             r'\multicolumn{4}{@{}l}{First round, historical checkpoint} \\']
    for name, label in (('unaided','Unaided decoder'),('recovered_rules','Decoder, recovered rules'),
                        ('inapplicable_rules','Decoder, inapplicable rules'),('simulator','Recovered-rule simulator')):
        result = counts[name]
        lines.append(f"{label} & {result['correct_devices']}/{result['devices']} & "
                     f"{result['correct_pairs']}/{result['pairs']} & --"+r' \\')
    lines.extend([r'\hline',r'\multicolumn{4}{@{}l}{Second round, matched confirmation} \\'])
    for env,scale,arm in product(plan['environment'],plan['scales'],('A',plan['primary']['arm'])):
        summaries = [matrix[env,scale,arm,seed][1] for seed in plan['seeds']]
        composition = [s['composition'] for s in summaries]
        totals = {key:sum(row[key] for row in composition) for key in ('items_correct','items','groups_correct','groups')}
        diagnosis = mean(s['diagnosis']['readout']['group_accuracy'] for s in summaries)
        lines.append(f"{env}, {scale}, {arm} & {totals['items_correct']}/{totals['items']} & "
                     f"{totals['groups_correct']}/{totals['groups']} & {100*diagnosis:.2f}\\%"+r' \\')
    lines.extend([r'\hline',r'\end{tabular}',r'\caption{Historical and confirmatory composition share the strict paired '
                  r'endpoint and use different panels. Confirmatory counts sum over the registered independent runs. '
                  r'Diagnosis is the mean strict group accuracy over checkpoints and fitting draws.}',
                  r'\label{tab:rounds-composition-diagnosis}',r'\end{table}'])
    return '\n'.join(lines)+'\n'


def replay_mechanism(directory,plan,matrix):
    procedure = plan['mechanistic']
    protocol_sha = file_hash(directory/'protocol.json')
    expected = json.loads((directory/'run-ledger.json').read_text())['intervene_cell']
    results = {}
    env,scale = procedure['environment'],procedure['scale']
    for arm,seed in product(procedure['arms'],plan['seeds']):
        key = f'{env}/{scale}/{arm}/{seed}'
        cell = directory/'runs'/env/scale/f'{arm}-{seed}'/'intervention.json'
        receipt = expected[key]
        if (receipt['state']!='mechanism_recorded' or receipt['protocol_sha256']!=protocol_sha or
                receipt['cell']!=[env,scale,arm,seed] or file_hash(cell)!=receipt['files']['intervention.json']):
            raise ValueError(f'{key} has no verified mechanistic result')
        outcome = json.loads(cell.read_text())
        training,summary = matrix[env,scale,arm,seed]
        accuracy = summary['composition']['group_accuracy']
        if (outcome['pair_accuracy']!=accuracy or outcome['checkpoint_sha256']!=training['checkpoint_sha256'] or
                outcome['scored']!=(accuracy>=procedure['minimum_pair_accuracy'])):
            raise ValueError(f'{key} intervention eligibility or checkpoint changed')
        if not outcome['scored']:
            results[key] = outcome
            continue
        eligible = [r for r in outcome['records'] if all(s['correct'] for s in r['natural'])]
        conditions = ('boundary_changed','boundary_same','other_operand')
        counts = dict.fromkeys(conditions,0)
        for record in eligible:
            layer, = record['layers']
            if layer['layer']!=procedure['layer_index']:
                raise ValueError(f'{key} used another layer')
            for name in conditions:
                prediction = layer['conditions'][name]
                scores = prediction['scores']
                winners = [i for i,x in enumerate(scores) if x==max(scores)]
                correct = winners==[record['counterfactual_output']]
                if correct!=prediction['correct'] or len(winners)!=prediction['tie_count']:
                    raise ValueError(f'{key} has inconsistent intervention scores')
                counts[name] += correct
        if len(eligible)!=outcome['eligible_cases'] or any(
                outcome['counts'][0]['conditions'][name]!=n for name,n in counts.items()):
            raise ValueError(f'{key} intervention counts differ from recorded predictions')
        results[key] = {'scored':True,'eligible_cases':len(eligible),'counterfactual_top1_counts':counts,
                        'candidate_cases':outcome['candidate_cases'],'checkpoint_sha256':outcome['checkpoint_sha256']}
    return results


def report(directory):
    plan = json.loads((directory/'protocol.json').read_text())
    matrix = load_matrix(directory,plan)
    effects, secondaries = {},{}
    arm = plan['primary']['arm']
    for env,scale in product(plan['environment'],plan['scales']):
        label = f'{env}/{scale}'
        settings = plan['analysis']
        for active,control in dict.fromkeys(((arm,'A'),('B','A'),('C','A'),('C','D'),('E','C'))):
            contrast = compare(directory/'runs',env,active,plan['seeds'],'confirmation',settings['coverage'],
                               settings['bootstrap_draws'],settings['bootstrap_seed'],control=control,scale=scale)
            if (active,control)==(arm,'A'):
                effects[label] = contrast
            else:
                secondaries[f'{label}/{active}-{control}'] = contrast
    primary_label = f"{plan['primary']['environment']}/{plan['primary']['scale']}"
    result = {'protocol_sha256':file_hash(directory/'protocol.json'),'primary_comparison':primary_label,
              'decision':primary_decision(plan,matrix,effects[primary_label]),'trace_vs_restatements':effects,
              'secondary_contrasts':secondaries,'mechanistic':replay_mechanism(directory,plan,matrix)}
    write_json(directory/'paired-confirmation-results.json',result)
    (directory/'paired-confirmation-table.tex').write_text(paper_table(effects))
    (directory/'execution-diagnosis-table.tex').write_text(absolute_table(directory,plan,matrix))
    (directory/'README.md').write_text(interpretation(plan,result))
    with (directory/'confirmation-cells.csv').open('w',newline='') as physical:
        writer = csv.writer(physical)
        writer.writerow(('environment','scale','arm','seed','checkpoint_sha256','body_loss_tokens',
                         'refresh_input_tokens','refresh_value_targets','gpu_seconds',
                         'primitive_recall','one_step_recall','correct_devices','devices','correct_pairs','pairs',
                         'composition_ties','strict_zero_label','strict_fitted','depth_extrapolation_accuracy'))
        for key,(info,summary) in sorted(matrix.items()):
            c = summary['composition']
            refresh = info.get('post_training_primitive_refresh',{})
            counts = refresh.get('counts',{})
            refresh_targets = sum(counts.get(name,0) for name in
                                  ('primitive','single_gate','node_value_targets','source_value_targets'))
            writer.writerow((*key,info['checkpoint_sha256'],info['total_loss_tokens'],counts.get('input_tokens',0),
                             refresh_targets,info['training_seconds']+refresh.get('training_seconds',0.),
                             summary['primitive']['lookup_prompt']['item_accuracy'],
                             summary['primitive']['one_step_prompt']['item_accuracy'],c['items_correct'],c['items'],
                             c['groups_correct'],c['groups'],c['ties'],summary['diagnosis']['zero_label']['group_accuracy'],
                             summary['diagnosis']['readout']['group_accuracy'],summary['deeper']['item_accuracy']))
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('confirmation_directory',type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.confirmation_directory)['decision'],indent=2))
