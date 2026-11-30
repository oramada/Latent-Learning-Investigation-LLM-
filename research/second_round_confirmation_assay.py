"""Replay the held-out positive controls and exploratory wording crossover."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from .corpus import file_hash, write_json
from .second_round_analysis import replay, statistics


def read_receipted(directory, receipt, protocol_sha, state):
    if receipt['state']!=state or receipt['protocol_sha256']!=protocol_sha:
        raise ValueError('an assay receipt has the wrong state or protocol')
    if any(file_hash(directory/name)!=digest for name,digest in receipt['files'].items()):
        raise ValueError(f'an assay artifact changed at {directory}')
    return json.loads((directory/'summary.json').read_text())


def replay_crossover(directory, summary):
    conditions = defaultdict(list)
    source = directory/'predictions.jsonl'
    if file_hash(source)!=summary['predictions_sha256']:
        raise ValueError('crossover prediction digest changed')
    for line in source.read_text().splitlines():
        row = json.loads(line)
        scores = row['scores']
        winners = [i for i,value in enumerate(scores) if value==max(scores)]
        if row['correct']!=(winners==[row['expected']]) or row['tie_count']!=len(winners):
            raise ValueError('crossover decisions disagree with saved scores')
        conditions[f"{row['phase']}/{row['wording']}"].append(row)
    for phase in ('development','confirmation'):
        panels = [[(r['group'],r['configuration_id'],r['expected']) for r in conditions[f'{phase}/{condition}']]
                  for condition in ('familiar','heldout')]
        if not panels[0] or panels[0]!=panels[1]:
            raise ValueError(f'{phase} changed devices when changing wording')
    actual = {key:statistics(rows,True) for key,rows in conditions.items()}
    if actual!=summary['crossed_results']:
        raise ValueError('crossover summary differs from saved decisions')
    return actual


def report(directory):
    protocol_sha = file_hash(directory/'protocol.json')
    controls = json.loads((directory/'heldout-control-ledger.json').read_text())
    crossed = json.loads((directory/'wording-crossover-ledger.json').read_text())
    if controls.keys()!=crossed.keys():
        raise ValueError('wording crossover omitted a positive control')
    results = {}
    for label,receipt in controls.items():
        path = directory/'controls'/label
        heldout = read_receipted(path,receipt,protocol_sha,'scored_control')
        replay(path)
        original = directory.parent/'wiring-revision/precision-controls'/label/'summary.json'
        if file_hash(original)!=receipt['qualification_sha256']:
            raise ValueError('the original development qualification changed')
        dev = json.loads(original.read_text())
        paired = path/'wording-crossover'
        crossover = read_receipted(paired,crossed[label],protocol_sha,'crossover_scored')
        if not receipt['checkpoint_sha256']==crossover['checkpoint_sha256']==dev['checkpoint_sha256']:
            raise ValueError('assay comparisons changed checkpoints')
        cases = replay_crossover(paired,crossover)
        if cases['development/familiar']!=dev['composition'] or cases['confirmation/heldout']!=heldout['composition']:
            raise ValueError('the two unchanged wording conditions differ from the original scored outcomes')
        results[label] = {'checkpoint_sha256':receipt['checkpoint_sha256'],'crossover':cases,
                          'development_strict_diagnosis':dev['diagnosis']['readout']['group_accuracy'],
                          'heldout_strict_diagnosis':heldout['diagnosis']['readout']['group_accuracy'],
                          'heldout_one_step_recall':heldout['primitive']['one_step_prompt']['item_accuracy'],
                          'heldout_recovered_rule_controls':{
                              name:{'rewiring':heldout['composition_controls'][name],
                                    'diagnosis':heldout['diagnosis'][name]}
                              for name in ('recovered','recovered_one_step')}}
    write_json(directory/'heldout-assay-audit.json',{'protocol_sha256':protocol_sha,'controls':results})
    ordered = ('development/familiar','development/heldout','confirmation/familiar','confirmation/heldout')
    lines = ['# Held-out positive controls','',
             'The independently qualified positive checkpoints were evaluated with the locked scorer and readout. '
             'The exploratory crossover rerendered each fixed device using the alternate wording families. '
             'Its scores use the same frozen checkpoints and answer rule.','',
             '| Control | Development graphs, familiar wording | Development graphs, held-out wording | '
             'Held-out graphs, familiar wording | Held-out graphs, held-out wording |',
             '| --- | ---: | ---: | ---: | ---: |']
    for label,row in results.items():
        counts = [row['crossover'][key] for key in ordered]
        lines.append('| ' + ' | '.join((label,*(f"{r['groups_correct']}/{r['groups']}" for r in counts)))+' |')
    lines.extend(('', 'Entries count strict rewiring pairs. The audit also includes strict fitted diagnosis, '
                  'one-step recall, and recovered-rule execution on the held-out panel.', '',
                  '[Verified assay results](heldout-assay-audit.json) · [Positive control ledger](heldout-control-ledger.json) · '
                  '[Exploratory crossover ledger](wording-crossover-ledger.json)'))
    (directory/'heldout-assay-audit.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('confirmation_directory',type=Path)
    report(parser.parse_args().confirmation_directory)
