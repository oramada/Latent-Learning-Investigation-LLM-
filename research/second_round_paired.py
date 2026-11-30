"""Replay paired seed and held-out motif uncertainty on the two strict endpoints."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random
from statistics import mean, stdev

from .corpus import file_hash, write_json
from .second_round_analysis import replay


ENDPOINTS = {'composition': 'unaided', 'diagnosis': 'readout'}


def strict_groups(path):
    results = {kind: defaultdict(dict) for kind in ENDPOINTS}
    with (path/'predictions.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            kind = row['kind']
            if ENDPOINTS.get(kind) != row['condition']:
                continue
            key = row['motif'], row['group'], row.get('draw')
            item = row['configuration_id'], row['expected']
            if item in results[kind][key]:
                raise ValueError(f'duplicate prediction in {path}: {kind}/{key}/{item}')
            results[kind][key][item] = row['correct']
    return results


def paired_groups(active, control, kind):
    if active.keys() != control.keys():
        raise ValueError(f'{kind} conditions do not share the same groups and readout draws')
    differences = defaultdict(list)
    size = 2 if kind == 'composition' else 3
    for (motif, group, draw), treated in sorted(active.items()):
        untreated = control[motif, group, draw]
        if treated.keys() != untreated.keys() or len(treated) != size:
            raise ValueError(f'{kind} group {group} does not match across arms')
        differences[motif, group].append(int(all(treated.values()))-int(all(untreated.values())))
    draws = {draw for _, _, draw in active}
    if any(len(items)!=len(draws) for items in differences.values()):
        raise ValueError(f'{kind} did not report each draw for every group')
    return {group: mean(values) for group, values in differences.items()}


def percentile(ordered, q):
    index = q*(len(ordered)-1)
    left = int(index)
    right = min(left+1, len(ordered)-1)
    return ordered[left]+(index-left)*(ordered[right]-ordered[left])


def estimate(seeds, coverage, draws, rng):
    from .challenge import paired_interval

    if len(seeds) < 2:
        raise ValueError('paired inference requires at least two independent training seeds')
    groups = next(iter(seeds.values())).keys()
    if not groups or any(group.keys()!=groups for group in seeds.values()):
        raise ValueError('every seed must score the same nonempty held-out groups')
    effects = {seed: mean(group.values()) for seed, group in seeds.items()}
    motif_deltas = defaultdict(list)
    for motif, group in sorted(groups):
        motif_deltas[motif].append(mean(deltas[motif, group] for deltas in seeds.values()))
    per_motif = [(sum(values), len(values)) for values in motif_deltas.values()]
    if len(per_motif)<2:
        raise ValueError('motif uncertainty requires at least two distinct held-out motifs')
    samples = []
    for _ in range(draws):
        selected = rng.choices(per_motif, k=len(per_motif))
        samples.append(sum(total for total, _ in selected)/sum(n for _, n in selected))
    samples.sort()
    tail = (1.-coverage)/2.
    differences = list(effects.values())
    return {'point_estimate': mean(differences), 'paired_sd': stdev(differences), 'by_seed': effects,
            'seed_t_interval': paired_interval(differences,coverage),
            'conditional_motif_bootstrap_interval': [percentile(samples,tail),percentile(samples,1.-tail)],
            'groups': len(groups), 'motifs': len(per_motif)}


def compare(root, environment, arm, seeds, phase, coverage, draws, bootstrap_seed, *, control='A', scale=None):
    contrasts = {kind: {} for kind in ENDPOINTS}
    manifest = None
    training_manifest = None
    hashes = {}
    for seed in seeds:
        data = []
        for name in (arm,control):
            cohort = root/environment if scale is None else root/environment/scale
            directory = cohort/f'{name}-{seed}'
            summary = replay(directory)
            if summary['phase'] != phase or summary['environment'] != environment:
                raise ValueError(f'scoring phase or environment changed at {directory}')
            identity = json.loads((directory/'run.json').read_text())
            if (identity['arm'], identity['seed'], identity['environment']) != (name,seed,environment):
                raise ValueError(f'run identity changed at {directory}')
            if manifest is None:
                manifest = summary['benchmark_sha256']
                training_manifest = summary.get('training_manifest_sha256',manifest)
            if (summary['benchmark_sha256']!=manifest or identity['benchmark_sha256']!=training_manifest or
                    summary.get('training_manifest_sha256',manifest)!=training_manifest):
                raise ValueError(f'benchmark changed across arms at {directory}')
            hashes[f'{name}-{seed}'] = {'predictions_sha256': summary['predictions_sha256'],
                                        'run_sha256': file_hash(directory/'run.json')}
            data.append(strict_groups(directory))
        for kind in contrasts:
            contrasts[kind][seed] = paired_groups(data[0][kind],data[1][kind],kind)
    return {'phase': phase, 'environment': environment, 'arms': [arm,control], 'benchmark_sha256': manifest,
            'input_hashes': hashes, 'coverage': coverage, 'bootstrap_draws': draws,
            'bootstrap_seed': bootstrap_seed,
            'uncertainty': 'paired t interval across training seeds and separate paired whole-motif bootstrap with training seeds fixed',
            'endpoints': {kind: estimate(values,coverage,draws,Random(f'{bootstrap_seed}/{kind}'))
                          for kind,values in contrasts.items()}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replayed_cells',type=Path)
    parser.add_argument('--environment',required=True,choices=('synthetic','authored-text'))
    parser.add_argument('--arm',required=True,choices=tuple('BCDE'))
    parser.add_argument('--seed',type=int,action='append',required=True)
    parser.add_argument('--phase',required=True,choices=('development','confirmation'))
    parser.add_argument('--coverage',type=float,default=.95)
    parser.add_argument('--bootstrap-draws',type=int,default=10000)
    parser.add_argument('--bootstrap-seed',type=int,default=12819)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if len(set(args.seed)) != len(args.seed) or not 0<args.coverage<1 or args.bootstrap_draws<100:
        parser.error('use unique paired training seeds, valid coverage, and at least 100 bootstrap draws')
    write_json(args.output,compare(args.replayed_cells,args.environment,args.arm,args.seed,args.phase,
                                  args.coverage,args.bootstrap_draws,args.bootstrap_seed))
