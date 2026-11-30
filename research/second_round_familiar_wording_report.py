"""Replay the post-confirmation familiar-wording comparison on the same devices."""

import argparse
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import mean

from .corpus import file_hash, write_json
from .second_round_analysis import replay
from .second_round_confirmation_replay import native
from .second_round_paired import ENDPOINTS, estimate, paired_groups, strict_groups


def matched_cases(familiar, registered):
    if familiar.keys()!=registered.keys():
        raise ValueError('wording variants changed scored endpoints')
    for name,cases in familiar.items():
        original = registered[name]
        if cases.keys()!=original.keys() or any(items.keys()!=original[key].keys() for key,items in cases.items()):
            raise ValueError('wording variants changed devices, targets, or diagnosis draws')


def observe(directory,plan,ledger,registered):
    expected = file_hash(directory/'protocol.json')
    target = plan['primary']['arm']
    analysis = plan['analysis']
    outcomes = {}
    for env,scale in product(plan['environment'],plan['scales']):
        contrasts = {kind:{} for kind in ENDPOINTS}
        by_arm = {'A':{},target:{}}
        for seed in plan['seeds']:
            sides = []
            for arm in ('A',target):
                identity = [env,scale,arm,seed]
                key = '/'.join(map(str,identity))
                cell = directory/'runs'/env/scale/f'{arm}-{seed}'
                location = cell/'familiar-wording'
                receipt = ledger[key]
                main = registered['evaluate_cell'][key]
                if (receipt['state']!='familiar_scored' or receipt['protocol_sha256']!=expected or
                        receipt['cell']!=identity or receipt['checkpoint_sha256']!=main['checkpoint_sha256'] or
                        any(file_hash(location/name)!=digest for name,digest in receipt['files'].items())):
                    raise ValueError(f'exploratory result changed identity at {key}')
                summary = replay(location)
                if summary['registered_benchmark_sha256']!=plan['environment'][env]['archives']['evaluation']['manifest_sha256']:
                    raise ValueError(f'exploratory result did not start from the locked graph panel at {key}')
                scores = strict_groups(location)
                matched_cases(scores,strict_groups(cell))
                sides.append(scores)
                by_arm[arm][str(seed)] = {'composition':summary['composition']['group_accuracy'],
                                          'diagnosis':summary['diagnosis']['readout']['group_accuracy'],
                                          'diagnosis_zero_label':summary['diagnosis']['zero_label']['group_accuracy']}
            for kind in ENDPOINTS:
                contrasts[kind][seed] = paired_groups(sides[1][kind],sides[0][kind],kind)
        effects = {kind:estimate(groups,analysis['coverage'],analysis['bootstrap_draws'],
                                 Random(f"{analysis['bootstrap_seed']}/{kind}")) for kind,groups in contrasts.items()}
        outcomes[f'{env}/{scale}'] = {'arms':by_arm,'effects':effects}
    return outcomes


def intervention(directory, plan, outcomes, protocol_sha):
    source = directory/'familiar-intervention-ledger.json'
    if not source.exists():
        return {}
    ledger = json.loads(source.read_text())
    setting = plan['mechanistic']
    env,scale = setting['environment'],setting['scale']
    assays = outcomes[f'{env}/{scale}']['arms']
    results = {}
    for arm,seed in product(setting['arms'],plan['seeds']):
        key = f'{arm}-{seed}'
        entry = ledger[key]
        accuracy = assays[arm][str(seed)]['composition']
        if entry['pair_accuracy']!=accuracy:
            raise ValueError('familiar-wording intervention eligibility changed')
        if accuracy<setting['minimum_pair_accuracy']:
            if entry['state']!='below_gate':
                raise ValueError('an ineligible checkpoint entered the intervention')
            continue
        run = directory/'runs'/env/scale/key
        artifact = run/'familiar-intervention/intervention.json'
        cell = [env,scale,arm,seed]
        if (entry['state']!='familiar_intervention_scored' or entry['protocol_sha256']!=protocol_sha or
                entry['cell']!=cell or file_hash(artifact)!=entry['files']['intervention.json']):
            raise ValueError('familiar-wording intervention receipt changed')
        result = json.loads(artifact.read_text())
        info = json.loads((run/'run.json').read_text())
        if (result['cell']!=cell or result['checkpoint_sha256']!=info['checkpoint_sha256'] or
                result['pair_accuracy']!=accuracy or result['fixed_site']!=setting['site']):
            raise ValueError('familiar-wording intervention differs from the fixed procedure')
        compared = ('boundary_changed','boundary_same','other_operand')
        counts = dict.fromkeys(compared,0)
        eligible = [row for row in result['records'] if all(item['correct'] for item in row['natural'])]
        for row in eligible:
            layer, = row['layers']
            if layer['layer']!=setting['layer_index']:
                raise ValueError('familiar-wording intervention used another layer')
            for name in compared:
                data = layer['conditions'][name]
                winners = [i for i,score in enumerate(data['scores']) if score==max(data['scores'])]
                correct = winners==[row['counterfactual_output']]
                if correct!=data['correct'] or len(winners)!=data['tie_count']:
                    raise ValueError('intervention decisions disagree with scores')
                counts[name] += correct
        if len(eligible)!=result['eligible_cases'] or any(counts[name]!=result['counts'][0]['conditions'][name]
                                                         for name in compared):
            raise ValueError('intervention counts disagree with the recorded cases')
        results[key] = {'eligible_cases':len(eligible),'candidate_cases':result['candidate_cases'],
                        'counterfactual_counts':counts,'pair_accuracy':accuracy}
    return results


def render(outcomes, target, mechanisms):
    lines = ['# Familiar-wording replay','',
             'This exploratory analysis reused the frozen checkpoints, held-out wiring graphs and diagnosis cases. '
             'Only the scored prompts were rendered in the familiar bench or worksheet wording. '
             'The registered comparison used held-out wording.','',
             '| Environment and scale | Endpoint | Restatements | Faded traces | Paired gain and 95% seed interval |',
             '| --- | --- | ---: | ---: | ---: |']
    for label,row in outcomes.items():
        for kind in ENDPOINTS:
            base,active = (100*mean(seed[kind] for seed in row['arms'][arm].values()) for arm in ('A',target))
            effect = row['effects'][kind]
            low,high = (100*value for value in effect['seed_t_interval'])
            lines.append(f"| {label} | {kind.capitalize()} | {base:.2f}% | {active:.2f}% | "
                         f"{100*effect['point_estimate']:+.2f} [{low:+.2f}, {high:+.2f}] points |")
    lines.extend(('', '[Exploratory results](familiar-wording-results.json) · [Evaluation ledger](familiar-wording-ledger.json)'))
    if mechanisms:
        lines.extend(('', '## Exploratory intervention','',
                     'Eligible 100M synthetic checkpoints used the same layer and site fixed on development. '
                     'Each count is the number of transitions to the simulator’s predicted counterfactual output.', '',
                     '| Checkpoint | Eligible cases | Changed-value donor | Same-value donor | Irrelevant-node control |',
                     '| --- | ---: | ---: | ---: | ---: |'))
        for key,item in mechanisms.items():
            counts = item['counterfactual_counts']
            lines.append('| '+' | '.join(map(str,(key,item['eligible_cases'],counts['boundary_changed'],
                                                   counts['boundary_same'],counts['other_operand'])))+' |')
        lines.extend(('', '[Exploratory intervention ledger](familiar-intervention-ledger.json)'))
    return '\n'.join(lines)+'\n'


def report(directory):
    protocol = directory/'protocol.json'
    plan = json.loads(protocol.read_text())
    exploratory = json.loads((directory/'familiar-wording-ledger.json').read_text())
    registered = json.loads((directory/'run-ledger.json').read_text())
    outcomes = observe(directory,plan,exploratory,registered)
    digest = file_hash(protocol)
    mechanisms = intervention(directory,plan,outcomes,digest)
    write_json(directory/'familiar-wording-results.json',native({'phase':'exploratory after confirmation',
               'protocol_sha256':digest,'conditions':outcomes,'mechanistic':mechanisms}))
    (directory/'familiar-wording-results.md').write_text(render(outcomes,plan['primary']['arm'],mechanisms))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('confirmation_directory',type=Path)
    report(parser.parse_args().confirmation_directory)
