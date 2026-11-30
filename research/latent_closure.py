"""Integrate the verified scale replication and response forecast into the handoff."""

import json
from pathlib import Path

ROOT=Path('results/latent-learning-program-v1')
SCALE=ROOT/'stage-3/replication-100m'
RESPONSE=ROOT/'stage-6/response-audit-v1'


def read(path):
    return json.loads(path.read_text())


def main():
    scale=read(SCALE/'verification.json')
    primary=scale['primary']
    response=read(RESPONSE/'summary.json')
    brier=response['primary']
    section=f'''## Follow-up on the two open items

The 100M matched structural exposure study used four paired H100 initializations and sealed, disjoint diagnosis and intervention panels. Strict diagnosis accuracy under familiar wording was **{primary['left_accuracy']:.2%}** for coherent training and **{primary['right_accuracy']:.2%}** for disrupted training. The paired difference was **{primary['estimate']*100:+.2f} points** [{primary['low_95']*100:+.2f}, {primary['high_95']*100:+.2f}]. The replication decision was **{'passed' if scale['rule_passed'] else 'not passed'}** under the locked rule.

The published-response audit yielded **{response['labels']['1']} positive**, **{response['labels']['0']} negative**, and **{response['labels']['unknown']} unknown** decisions from the official Federal Register sources. The forecast used the adjudicated binary outcomes and calibrated on separate dockets in all four folds. The fixed-budget coverage-minus-frequency Brier difference was **{brier['estimate']:+.5f}** [{brier['low_95']:+.5f}, {brier['high_95']:+.5f}]. The prevalence baseline had lower loss than the coverage menu, and the rollout gate stayed closed. The source audit was independent of the earlier machine matcher and used one AI reviewer. The scored sample is from one agency.

[100M replication](stage-3/replication-100m/run_summary.md) · [Published-response audit and forecast](stage-6/response-audit-v1/run_summary.md)
'''
    for path in (ROOT/'run_summary.md',ROOT/'stage-7/claim_table.md'):
        prefix='../' if path.parent.name=='stage-7' else ''
        content=path.read_text().split('\n## Follow-up on the two open items',1)[0]
        path.write_text(content+'\n'+section.replace('](stage-',f']({prefix}stage-'))


if __name__=='__main__':
    main()
