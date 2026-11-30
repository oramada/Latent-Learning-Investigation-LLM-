"""Summarize the registered secondary assays after the confirmation replay."""

import argparse
from itertools import product
import json
from pathlib import Path
from statistics import mean

from .corpus import file_hash, write_json
from .second_round_confirmation_report import load_matrix


def summarize(plan, matrix):
    result = {}
    for environment,scale,arm in product(plan['environment'],plan['scales'],plan['arms']):
        runs = [matrix[environment,scale,arm,seed] for seed in plan['seeds']]
        summaries = [summary for _,summary in runs]
        motifs = summaries[0]['composition_by_motif'].keys()
        if any(summary['composition_by_motif'].keys()!=motifs for summary in summaries):
            raise ValueError('all paired checkpoints must score the same motifs')
        diagnosis = summaries[0]['diagnosis'].keys()
        if any(summary['diagnosis'].keys()!=diagnosis for summary in summaries):
            raise ValueError('a confirmation cell omitted a diagnosis control')
        result[environment,scale,arm] = {
            'mean_lookup_recall':mean(s['primitive']['lookup_prompt']['item_accuracy'] for s in summaries),
            'mean_one_step_recall':mean(s['primitive']['one_step_prompt']['item_accuracy'] for s in summaries),
            'mean_composition_item_accuracy':mean(s['composition']['item_accuracy'] for s in summaries),
            'mean_composition_pair_accuracy':mean(s['composition']['group_accuracy'] for s in summaries),
            'mean_deeper_item_accuracy':mean(s['deeper']['item_accuracy'] for s in summaries),
            'composition_pair_accuracy_by_motif':{motif:mean(s['composition_by_motif'][motif]['group_accuracy']
                                                             for s in summaries) for motif in motifs},
            'composition_controls':{name:{metric:mean(s['composition_controls'][name][metric] for s in summaries)
                                          for metric in ('item_accuracy','group_accuracy','ties')}
                                    for name in summaries[0]['composition_controls']},
            'diagnosis':{name:{metric:mean(s['diagnosis'][name][metric] for s in summaries)
                               for metric in ('item_accuracy','group_accuracy')}
                         for name in diagnosis},
            'summed_training_gpu_seconds':sum(info['training_seconds'] for info,_ in runs),
            'summed_loss_tokens':sum(info['total_loss_tokens'] for info,_ in runs),
        }
    return result


def secondary_table(results):
    lines = [r'\begin{table}[t]',r'\centering',r'\small',r'\begin{tabular}{@{}lllrrrr@{}}',r'\hline',
             r'Environment & Scale & Arm & Rewiring & Deeper & Zero-label & Fitted \\',r'\hline']
    for identity,row in results.items():
        values = [row['mean_composition_pair_accuracy'],row['mean_deeper_item_accuracy'],
                  *(row['diagnosis'][mode]['group_accuracy'] for mode in ('zero_label','readout'))]
        lines.append(' & '.join((*identity,*(f'{100*value:.2f}\\%' for value in values)))+r' \\')
    lines.extend([r'\hline',r'\end{tabular}',r'\caption{Confirmatory secondary assays. Rewiring and diagnosis '
                  r'require strict success on all cases in a group. The deeper-device score is per device. '
                  r'Each row averages the registered paired seeds. Fitted diagnosis also averages label draws.}',
                  r'\label{tab:worked-execution-secondary}',r'\end{table}'])
    return '\n'.join(lines)+'\n'


def write_supplement(directory):
    source = directory/'protocol.json'
    plan = json.loads(source.read_text())
    results = summarize(plan,load_matrix(directory,plan))
    write_json(directory/'secondary-assays.json',{'protocol_sha256':file_hash(source),
                   'conditions':{'/'.join(key):row for key,row in results.items()},
                   'uniform_independent_guessing':{'device':.2,'rewiring_pair':.04,'diagnosis_case':1/3,
                                                   'diagnosis_group':1/27}})
    (directory/'secondary-assays-table.tex').write_text(secondary_table(results))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('confirmation_directory',type=Path)
    write_supplement(parser.parse_args().confirmation_directory)
