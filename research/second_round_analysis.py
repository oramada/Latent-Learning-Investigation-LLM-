"""Replay second-round result ledgers and summarize paired development effects."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from .corpus import file_hash, write_json


def statistics(rows, group):
    groups=defaultdict(list)
    for row in rows:
        groups[row.get('group')].append(row['correct'])
    count=len(rows)
    output={'items':count,'items_correct':sum(row['correct'] for row in rows),
            'item_accuracy':sum(row['correct'] for row in rows)/count,
            'ties':sum(row['tie_count']>1 for row in rows)}
    if group:
        good=sum(all(values) for values in groups.values())
        output.update(groups=len(groups),groups_correct=good,group_accuracy=good/len(groups))
    return output


def replay(path):
    summary=json.loads((path/'summary.json').read_text())
    source=path/'predictions.jsonl'
    if file_hash(source)!=summary['predictions_sha256']:
        raise ValueError(f'prediction hash mismatch: {path}')
    groups=defaultdict(list)
    for line in source.read_text().splitlines():
        row=json.loads(line)
        if 'scores' in row:
            scores=row['scores']
            highest=max(scores)
            winners=[i for i,value in enumerate(scores) if value==highest]
            if row['correct']!=(winners==[row['expected']]) or row['tie_count']!=len(winners):
                raise ValueError(f'inconsistent saved answer vector in {path}')
        groups[(row['kind'],row['condition'],row.get('draw'))].append(row)

    composition=groups['composition','unaided',None]
    compose=statistics(composition,True)
    if compose!=summary['composition']:
        raise ValueError(f'composition disagrees with case replay: {path}')
    motif_rows=defaultdict(list)
    for row in composition:
        motif_rows[row['motif']].append(row)
    if {motif:statistics(rows,True) for motif,rows in motif_rows.items()}!=summary['composition_by_motif']:
        raise ValueError(f'composition by motif disagrees with case replay: {path}')
    depth_rows=groups['depth_extrapolation','unaided',None]
    if (statistics(depth_rows,False) if depth_rows else None)!=summary.get('deeper'):
        raise ValueError(f'depth extrapolation disagrees with case replay: {path}')
    for name, original in summary['primitive'].items():
        if statistics(groups['trained_pair_recall',name,None],False)!=original:
            raise ValueError(f'primitive recall disagrees with case replay: {path}/{name}')
    for name, original in summary['composition_controls'].items():
        if statistics(groups['composition',name,None],True)!=original:
            raise ValueError(f'composition control disagrees with case replay: {path}/{name}')
    for name,original in summary['diagnosis'].items():
        if 'draws' in original:
            for item in original['draws']:
                computed=statistics(groups['diagnosis',name,item['draw']],True)
                if any(item[k]!=v for k,v in computed.items()):
                    raise ValueError(f'readout draw disagrees with case replay: {path}/{name}')
            for metric in ('item_accuracy','group_accuracy'):
                if abs(mean(d[metric] for d in original['draws'])-original[metric])>1e-12:
                    raise ValueError(f'readout draw mean differs: {path}/{name}')
        else:
            actual=statistics(groups['diagnosis',name,None],True)
            if actual!=original:
                raise ValueError(f'diagnosis disagrees with case replay: {path}/{name}')
    return summary


def development_table(results):
    table=[]
    for file in sorted((results/'development').glob('*/*/summary.json')):
        path=file.parent
        run=json.loads((path/'run.json').read_text())
        summary=replay(path)
        table.append({'environment':run['environment'],'arm':run['arm'],'seed':run['seed'],
            'checkpoint_sha256':run['checkpoint_sha256'],
            'lookup_recall':summary['primitive']['lookup_prompt']['item_accuracy'],
            'one_step_recall':summary['primitive']['one_step_prompt']['item_accuracy'],
            'composition_pair_accuracy':summary['composition']['group_accuracy'],
            'composition_device_accuracy':summary['composition']['item_accuracy'],
            'strict_readout_diagnosis':summary['diagnosis']['readout']['group_accuracy'],
            'strict_zero_label_diagnosis':summary['diagnosis']['zero_label']['group_accuracy'],
            'shortcut_advantage':summary['development_gate']['shortcut_advantage']['value'],
            'all_development_gates_passed':all(x['pass'] for x in summary['development_gate'].values()),
            'optimizer_updates':run['steps'],'loss_tokens':run['total_loss_tokens'],
            'gpu_training_seconds':run['training_seconds'],'peak_gpu_bytes':run['peak_bytes']})
    return table


def pilot_differences(table):
    runs={(r['environment'],r['seed'],r['arm']):r for r in table if r['arm']!='dense'}
    comparisons={}
    endpoints=('composition_pair_accuracy','strict_readout_diagnosis')
    for env,seed,arm in sorted(runs):
        if arm=='A':
            continue
        baseline=runs.get((env,seed,'A'))
        if baseline is None:
            continue
        target=runs[env,seed,arm]
        comparisons.setdefault((env,arm),{})[str(seed)]={m:target[m]-baseline[m] for m in endpoints}
    return {f'{env}/{arm}':{'paired_seeds':values,'effects':{
                key:{'mean':mean(row[key] for row in values.values()),
                     'sample_sd':stdev(row[key] for row in values.values()) if len(values)>1 else None}
                for key in endpoints}}
            for (env,arm),values in comparisons.items()}


def verify_wiring_pilots(results, table, *, common_laws=False, expanded_pilot=False):
    protocol=json.loads((results/'protocol.json').read_text())
    if common_laws or expanded_pilot:
        environment='synthetic' if expanded_pilot else 'authored-text'
        jobs={(environment,a,s) for a,s in protocol['jobs']}
    else:
        jobs={(e,a,s) for e,a,s in protocol['jobs'] if a!='dense'}
    cells={(r['environment'],r['arm'],r['seed']) for r in table if r['arm']!='dense'}
    if jobs!=cells:
        raise ValueError(f'wiring pilot cells differ from the protocol: {jobs-cells} missing; {cells-jobs} extra')
    fields=('model','initialization_sha256','benchmark_sha256','steps','total_loss_tokens',
            'primitive_loss_tokens','primitive_encounters')
    blocks=defaultdict(dict)
    for env,arm,seed in sorted(cells):
        path=results/'development'/env/f'{arm}-{seed}'
        run=json.loads((path/'run.json').read_text())
        audit=json.loads((path/'training-audit.json').read_text())
        schedule=audit['epochs']
        blocks[env,seed][arm]={**{field:run[field] for field in fields},
                'base_order_sha256':audit['base_order_sha256'],'training_pairs':audit['training_pairs'],
                'annotation_encounters_per_device':audit['annotation_encounters_per_device'],
                'truncations':audit['truncations'],'source_tokens_per_epoch':[e['source_tokens'] for e in schedule],
                'annotation_tokens':sum(e['annotation_tokens'] for e in schedule),
                'annotated_documents':sum(e['annotated_documents'] for e in schedule),
                'answer_only_documents':sum(e['answer_only_documents'] for e in schedule)}
        if common_laws:
            law_input=path/'training-input-manifest.json'
            exposure=audit['explicit_law_exposures']
            if (file_hash(law_input)!=run['training_manifest_sha256'] or
                    json.loads(law_input.read_text())['shared_laws']!=protocol['shared_laws'] or
                    set(exposure)!=set(protocol['shared_laws']) or min(exposure.values())<=0):
                raise ValueError(f'{env}/{arm}-{seed} did not see every registered explicit law')
            blocks[env,seed][arm].update(explicit_law_exposures=exposure,
                                        training_manifest_sha256=run['training_manifest_sha256'])
        if expanded_pilot:
            if any(run['warmup_counts'][key] for key in ('paired_devices','traced_devices')):
                raise ValueError('warmup exposed a two-operation device or worked trace')
            blocks[env,seed][arm].update(warm_start_sha256=run['warm_start_sha256'],
                                        warmup_counts=run['warmup_counts'])
            if protocol['training'].get('value_focused'):
                totals = {name:sum(epoch[name] for epoch in schedule)
                          for name in ('value_targets','auxiliary_value_targets')}
                if (not run.get('objective') or min(totals.values())<=0 or
                        sum(totals.values())+blocks[env,seed][arm]['annotation_tokens']!=run['total_loss_tokens']):
                    raise ValueError(f'{env}/{arm}-{seed} did not report all matched value and annotation targets')
                blocks[env,seed][arm].update(objective=run['objective'], **totals)
        annotations=[e['annotated_documents']>0 for e in schedule]
        if annotations!=[arm!='E' or i<len(schedule)//4 for i in range(len(schedule))]:
            raise ValueError(f'{env}/{arm}-{seed} violated its registered annotation schedule')
        if audit['loss_tokens']!=run['total_loss_tokens'] or audit['truncations']:
            raise ValueError(f'{env}/{arm}-{seed} failed the actual-token audit')
    matched={}
    for (env,seed),arms in blocks.items():
        expected={arm for env_name,arm,seed_no in jobs if env_name==env and seed_no==seed}
        if not expanded_pilot:
            expected=set('ABCDE')
        if set(arms)!=expected or any(a!=arms['A'] for a in arms.values()):
            raise ValueError(f'wiring pilot exposure mismatch for {env}/{seed}')
        matched[f'{env}/{seed}']={'verified_arms':sorted(arms), **arms['A']}
    return matched


def wiring_latex_table(cells, *, common_laws=False, expanded_scale=None):
    arm_names={'A':'Restatements','B':'Linked rules','C':'Ordered traces',
               'D':'Reordered traces','E':'Faded traces'}
    lines=[r'\begin{table}[t]', r'\centering', r'\small',
           r'\begin{tabular}{@{}llrrrr@{}}', r'\hline',
           r'Arm & Training annotation & Recall & Both outputs & Zero-label & Fitted \\',
           r' & & (one step) & correct & diagnosis & diagnosis \\', r'\hline']
    metrics=('one_step_recall','composition_pair_accuracy','strict_zero_label_diagnosis',
             'strict_readout_diagnosis')
    for arm,name in arm_names.items():
        paired=[row for row in cells if row['arm']==arm]
        if not paired:
            continue
        values=[f'{100*mean(r[m] for r in paired):.2f}\\%' for m in metrics]
        lines.append(' & '.join((arm,name,*values))+r' \\')
    law_note=' Every arm saw the eight explicit laws.' if common_laws else ''
    location=f'Synthetic {expanded_scale.upper()} development pilots' if expanded_scale else 'Authored-text development pilots'
    lines.extend([r'\hline',r'\end{tabular}',
                  r'\caption{'+location+' on held-out wiring motifs.'+law_note+
                  ' Values are means over two paired seeds. The composition column requires both final outputs to be correct. Diagnosis requires every case in the matched group to be correct. Fitted results average three 32-label draws per checkpoint.}',
                  r'\label{tab:' + (f'synthetic-expanded-pilot-{expanded_scale}' if expanded_scale else
                                    'worked-execution-wiring-development') + '}',
                  r'\end{table}'])
    return '\n'.join(lines)+'\n'


def synthetic_diagnostic_table(results):
    labels=(('routing-control/evaluation','Named-source training'),
            ('latent-control/evaluation','Internal child state'),
            ('fade-control/evaluation','Child-record fading'),
            ('distilled-control/evaluation','Staged-teacher training'),
            ('staged-diagnosis','External staged prompts'))
    lines=[r'\begin{table}[t]',r'\centering',r'\small',r'\begin{tabular}{@{}lrrr@{}}',r'\hline',
           r'Development condition & Correct pairs & Zero-label & Fitted diagnosis \\',r'\hline']
    for directory,label in labels:
        summary=replay(results/directory)
        composition=summary['composition']
        zero=summary['diagnosis']['zero_label']
        fitted=summary['diagnosis']['readout']['group_accuracy']
        lines.append(' & '.join((label,f"{composition['groups_correct']}/{composition['groups']}",
                                 f"{zero['groups_correct']}/{zero['groups']}",f'{100*fitted:.2f}\\%'))+r' \\')
    lines.extend([r'\hline',r'\end{tabular}',
        r'\caption{Synthetic development controls on the same held-out rewiring pairs and diagnosis groups. '
        r'The first four rows use one complete device description. The last row provides external decomposition '
        r'and uses the named-source checkpoint\textquotesingle s own predicted intermediate distributions. '
        r'Fitted diagnosis averages three draws of 32 labels.}',r'\label{tab:synthetic-development-controls}',r'\end{table}'])
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('--wiring-pilots',action='store_true')
    parser.add_argument('--common-laws',action='store_true')
    parser.add_argument('--expanded-pilot',action='store_true')
    parser.add_argument('--synthetic-diagnostics',action='store_true')
    config=parser.parse_args()
    if config.synthetic_diagnostics:
        (config.results/'synthetic-diagnostic-table.tex').write_text(synthetic_diagnostic_table(config.results))
        return
    table=development_table(config.results)
    if config.wiring_pilots or config.common_laws or config.expanded_pilot:
        write_json(config.results/'exposure-audit.json',verify_wiring_pilots(config.results,table,common_laws=config.common_laws,
                                                                            expanded_pilot=config.expanded_pilot))
        with (config.results/'pilot-tables.csv').open('w',newline='') as file:
            writer=csv.DictWriter(file,fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        scale=(json.loads((config.results/'protocol.json').read_text())['training']['scale']
               if config.expanded_pilot else None)
        (config.results/'pilot-table.tex').write_text(wiring_latex_table(table,common_laws=config.common_laws,
                                                                      expanded_scale=scale))
    write_json(config.results/'development-results.json',{'replayed_cell_results':table,
                                                            'pilot_effects':pilot_differences(table)})
    print(json.dumps(table,indent=2))


if __name__=='__main__':
    main()
