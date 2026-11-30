"""Break down the pinned execution replay without retuning its scored conditions."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from random import Random
from statistics import mean
import subprocess
import sys

from .corpus import file_hash, write_json

PIN = '4c96e62acaba8a099c7b551cc42e7f5b3ee7f095'
ARCHIVE = Path('results/final-crossed-test-v1')


def rows(path):
    return map(json.loads, path.read_text().splitlines())


def breaks(plan):
    for environment in plan['panels']:
        panel = {pair['group']: pair for pair in rows(ARCHIVE/f'{environment}.jsonl')}
        for key in sorted(plan['checkpoints']):
            env, scale, arm, seed = key.split('/')
            if env!=environment:
                continue
            grouped = defaultdict(list)
            for prediction in rows(ARCHIVE/'runs'/key/'predictions.jsonl'):
                group = panel[prediction['group']]
                pairing = tuple(group['templates'][role] for role in ('familiar','unfamiliar'))
                group_key = group['wiring'], *pairing, prediction['wording'], prediction['group']
                grouped[group_key].append(prediction)
            partitions = defaultdict(list)
            for (*cell, group_id), choices in grouped.items():
                order = {member['configuration_id']:i for i,member in enumerate(panel[group_id]['members'])}
                pair = sorted(choices,key=lambda row:order[row['configuration_id']])
                if len(pair)!=2:
                    raise ValueError('Invalid replay pair size')
                partitions[tuple(cell)].append(pair)
            for cell, pairs in sorted(partitions.items()):
                wiring, familiar, unfamiliar, wording = cell
                counts = [sum(row['correct'] for row in pair) for pair in pairs]
                identical = sum(pair[0]['prediction'] is not None and pair[0]['prediction']==pair[1]['prediction']
                                for pair in pairs)
                yield {'environment':env,'scale':scale,'arm':arm,'seed':seed,'wiring':wiring,
                       'familiar_template':familiar,'unfamiliar_template':unfamiliar,'scored_wording':wording,
                       'pairs':len(pairs),'devices':2*len(pairs),'both_correct':counts.count(2),
                       'one_correct':counts.count(1),'neither_correct':counts.count(0),'identical_answers':identical,
                       'identical_answer_rate':identical/len(pairs),'device_accuracy':sum(counts)/(2*len(pairs)),
                       'strict_pair_accuracy':counts.count(2)/len(pairs),
                       'strict_pair_shuffle_reference':shuffled_reference(pairs,False,f'{key}/{cell}'),
                       'strict_pair_motif_matched_shuffle_reference':shuffled_reference(pairs,True,f'{key}/{cell}')}


def shuffled_reference(pairs, match_motif, seed):
    """Hold predictions fixed and shuffle whole reference pairs within the designated strata."""
    strata = defaultdict(list)
    for pair in pairs:
        strata[pair[0]['motif'] if match_motif else 'all'].append(pair)
    rng = Random(f'{seed}/{match_motif}')
    draws = []
    for _ in range(100):
        correct=0
        for group in strata.values():
            gold = [tuple(row['expected'] for row in pair) for pair in group]
            rng.shuffle(gold)
            correct += sum(tuple(row['prediction'] for row in pair)==answer
                           for pair,answer in zip(group,gold,strict=True))
        draws.append(correct/len(pairs))
    return mean(draws)


def replay(out):
    subprocess.run([sys.executable,'-m','research.final_crossed_report',str(ARCHIVE)],check=True)
    names = ('README.md','results.json','protocol.json','run-ledger.json')
    digests = {}
    for name in names:
        path = ARCHIVE/name
        expected = subprocess.check_output(['git','show',f'{PIN}:{path}'])
        if path.read_bytes()!=expected:
            raise ValueError(f'Replay differs from {PIN} at {path}')
        digests[name] = file_hash(path)
    plan = json.loads((ARCHIVE/'protocol.json').read_text())
    aggregate = json.loads((ARCHIVE/'results.json').read_text())
    out.mkdir(parents=True,exist_ok=True)
    output = list(breaks(plan))
    if len(output)!=768 or sum(r['devices'] for r in output)!=122880:
        raise ValueError('Incomplete breakdown')
    with (out/'execution_by_template_seed.csv').open('w',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)
    write_json(out/'execution_replay.json', {'pinned_commit':PIN,'verified':digests,'scorer':'research.final_crossed_report',
        'invocation':f'uv run --no-project --with scipy python -m research.latent_execution_replay {out}',
        'discrepancy':None,'registered_result':aggregate,
        'breakout':'exploratory variation across template pairing and assigned cases; same devices across wordings within each row pair',
        'reference':'Original replay had no shuffle outputs. Two exploratory references use 100 deterministic whole-reference-pair shuffles per row, within the row and also within its motifs.',
        'ordered_arm':'Stored checkpoint and old registered predictions exist. The exact final crossed panel was scored only by A and E.',
        'connection_recovery':'Exact crossed prompts and graph edges exist. A connection-query prediction panel was not archived.'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    replay(parser.parse_args().destination)
