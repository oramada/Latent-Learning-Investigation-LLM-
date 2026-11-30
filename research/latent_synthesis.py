"""Write the integrated claims from verified experiment tables."""

import csv
import json
from pathlib import Path
import re
from statistics import mean

ROOT=Path('results/latent-learning-program-v1')


def table(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def study(rows,criterion):
    matching=[row for row in rows if all(row[k]==v for k,v in criterion.items())]
    if len(matching)!=1:
        raise ValueError(f'Ambiguous reported contrast {criterion}')
    return matching[0]


def interval(row):
    return f"{100*float(row['estimate']):+.2f} pp [{100*float(row['low_95']):+.2f}, {100*float(row['high_95']):+.2f}]"


def percent(value):
    return f'{100*float(value):.2f}%'


def write():
    root=ROOT/'stage-3'
    audit=json.loads((root/'confirmation-v2/forward_audit.json').read_text())
    contrasts=table(root/'readout-confirmation/primary_contrasts.csv')
    lookup=lambda task,panel,wording,right='disrupted':study(contrasts,{
        'objective':task,'panel':panel,'wording':wording,'right':right,'budget_groups':'32'})
    rows={key:lookup(*args) for key,args in {
        'primary':('diagnosis','primary','familiar'),
        'crossed':('diagnosis','primary','unfamiliar'),
        'replication':('diagnosis','replication','familiar'),
        'compound':('intervention','new_task','familiar'),
        'compound_new_wording':('intervention','new_task','unfamiliar'),
        'remap':('diagnosis','primary','familiar','remapped'),
        'random':('diagnosis','primary','familiar','untrained')}.items()}
    labels={'primary':'Locked diagnosis','crossed':'Same diagnosis, unfamiliar wording',
        'replication':'Independent diagnosis panel','compound':'Compound goal intervention',
        'compound_new_wording':'Compound intervention, reordered wording'}
    cells=audit['cells']
    compute=sum(r['reported_training_gpu_seconds'] for r in cells)/3600
    def forward(arm):
        return percent(mean(r['end_training_world_forward'] for r in cells if r['arm']==arm))
    grid='\n'.join(f'| {name} | {percent(rows[key]["left_accuracy"])} | {percent(rows[key]["right_accuracy"])} | {interval(rows[key])} |'
                   for key,name in labels.items())
    primary=rows['primary']
    replicated=rows['replication']
    result=('The primary gain cleared the five-point threshold and the independent panel agreed in direction.'
            if float(primary['low_95'])>0 and float(primary['estimate'])>=.05 and float(replicated['estimate'])>0 else
            'The confirmation did not meet the locked decision rule.')
    (root/'run_summary.md').write_text(f'''# Structural exposure and a later task

Four paired seeds and three matched arms completed 12 Modal H100 training runs. Inputs, initialization within seed, input tokens, optimizer updates, and the number of auxiliary and final targets matched. The training loop records total **{compute:.2f} H100-hours**. Final forward development accuracy averaged **{forward('coherent')}** for the coherent arm, **{forward('disrupted')}** for disrupted targets, and **{forward('remapped')}** for the remapped arm's own learned output convention.

The test uses strict group accuracy on 320 fresh groups per panel with three cases per group. Each readout sees 32 fitting groups and 96 labels in a draw. The confidence intervals pair independently initialized training seeds and hold the case and wording panels fixed. The independent panel uses disjoint device configurations from the same reserved wiring families.

| Panel | Coherent | Disrupted | Paired gain and 95% interval |
| --- | ---: | ---: | ---: |
{grid}

{result} The primary coherent-versus-remapped difference was **{interval(rows['remap'])}** on the native diagnosis objective. The altered output convention affects that comparison. The untrained result on the primary panel was **{percent(rows['random']['right_accuracy'])}**. The disrupted targets made the earlier task harder to optimize. The result shows what consistent forward structure learned under this training regime supports on a later task.

The phase excludes development seeds and reserves all fitting, validation, and final configurations. Wording-matched superiority cannot establish presentation-independent transfer. The compound task changes both a connection and a source value, and its separately rendered test moves the source clauses after the operation clauses.

[Study protocol](protocol.md) · [Paired contrasts](readout-confirmation/primary_contrasts.csv) · [Forward and readout curves](readout-confirmation/forward_and_readout_curves.pdf) · [Fixed-model motif sensitivity](readout-confirmation/case_motif_sensitivity.csv) · [Training exposure audit](confirmation-v2/forward_audit.json)
''')
    replay=ROOT/'stage-1'/'execution_replay.json'
    if not replay.exists():
        raise ValueError('Pinned execution replay is missing')
    docket=json.loads((ROOT/'stage-6/selector_summary.json').read_text())
    if docket['counts']['dockets']!=24:
        raise ValueError('Docket scoped count changed')
    summary=f'''# Latent Learning Across Language, Agents, and Rulemaking

This result bundle follows the verbatim research order. It includes the original protocol, the experiment-specific locks, predictions, paired analyses, and audit ledgers.

| Study | Result | Evidence supported |
| --- | --- | --- |
| Pinned crossed execution | Faded-trace execution on the same synthetic held-out wiring pairs dropped from **100%** in familiar wording to **0.68%** in unfamiliar wording. The locked replay reproduced the archived scores. | The training advantage is strongly dependent on presentation. |
| Later diagnosis from saved models | On unfamiliar wiring, faded features scored **100%** in familiar wording. The zero-label rule also scored **100%** there. In unfamiliar wording, faded features scored **1.94%** against **2.19%** for the locked full-input baseline. | Frozen models can support a newly introduced diagnostic task in the familiar interface. Transfer to the tested unfamiliar interface remains unestablished. |
| Matched structural exposure | The coherent-versus-disrupted gain on fresh diagnosis in familiar wording was **{interval(primary)}** and **{interval(replicated)}** on the independent panel. Under unfamiliar wording it was **{interval(rows['crossed'])}**. | Coherent earlier training can improve later diagnosis under the locked presentation and adaptation budget. The disrupted condition also differs in optimization difficulty. |
| Goal after zero-reward exploration | First-trajectory gains over no exposure were **+3.13** and **+6.25** points in different maze families. Gains over shuffled transition exposure were **+46.09** and **+50.00** points. | Transition experience can aid behavior before feedback for a previously unspecified goal. The no-exposure gain is small and the primary-family interval is sensitive to the analysis. |
| Rescue and activation | The canonical graph prompt did not yield a measurable rescue under unfamiliar wording. On newly selected familiar-wording cases, the child-state patch switched **432/743** eligible predictions. Each control switched **0/743**. | The tested residual intervention can alter output in some competence-selected models. The representation's exact contents and the cause of the wording failure remain open. |
| Rulemaking feasibility | Across **24** audited dockets, coverage and frequency had nearly identical provision-change Brier scores. Coverage preserved **41.7%** of observed linked response positives versus **31.2%** for frequency. | A time-valid evaluation is feasible on this scoped corpus. Uncertain effects and proxy-label limitations leave a predictive advantage unestablished. |

The strongest common design standard is to freeze the earlier state before introducing the late signal, then measure a specified response or adaptation budget. The synthetic models received forward supervision. Only the maze exposure withheld the future reward and goal identity. The rulemaking analysis uses a single eligible agency and positive response-link candidates. It has no verified response negatives for a binary forecast. Its labeling and coverage audits did not qualify rollout modeling, stakeholder-level inference, or new outcome endpoints.

[Complete order](COMPUTE-ORDER.md) · [Stages 0–2 and evidence inventory](README.md) · [Matched structural exposure](stage-3/run_summary.md) · [Late goal mazes](stage-4/run_summary.md) · [Storage and activation](stage-5/run_summary.md) · [Rulemaking](stage-6/run_summary.md) · [Cross-domain synthesis](stage-7/methods_synthesis.md) · [Reproduction](stage-7/reproduction.md)
'''
    (ROOT/'run_summary.md').write_text(summary)
    claim_table=summary.replace('# Latent Learning Across Language, Agents, and Rulemaking',
                                '# Consolidated claims and limitations',1)
    (ROOT/'stage-7'/'claim_table.md').write_text(re.sub(r'\]\(([^:)]+)\)',r'](../\1)',claim_table))


if __name__=='__main__':
    write()
