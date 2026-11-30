"""Score prior remapped checkpoints with the locked inverse output convention."""

import argparse
import json
from pathlib import Path

from .corpus import file_hash,write_json
from .frozen_prior_ordered import ROOT
from .latent_exposure_readout_submit import ASSETS, SOURCES, submit

PRIOR=ROOT.parent/'latent-learning-program-v1'/'stage-3'


def prepare(scale):
    origin=(PRIOR/'readout-confirmation',ASSETS/'exposure-panels-audited') if scale==25 else (
        PRIOR/'replication-100m'/'readout',PRIOR/'replication-100m'/'splits')
    directory=ROOT/'stage-0'/f'remapped-{scale}m'
    directory.mkdir(parents=True,exist_ok=True)
    old=origin[0]/'run_protocol.json'
    protocol=directory/'run_protocol.json'
    if not protocol.exists():
        plan=json.loads(old.read_text())
        plan['checkpoints']={key:record for key,record in plan['checkpoints'].items() if record['arm']=='remapped'}
        plan['sources']={name:file_hash(Path('research')/name) for name in SOURCES}
        plan['original_protocol_sha256']=file_hash(old)
        plan['original_predictions_ledger_sha256']=file_hash(origin[0]/'run-ledger.json')
        plan['convention_offset']=1
        plan['convention']='For a native observed value y, use learned-class probability p[(y+1) mod 5]. Keep native goal and starting value features.'
        write_json(protocol,plan)
    submit('readout-confirmation',directory,origin[1],'rse-frozen-learner-remap-v1','score_corrected')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scale',type=int,choices=(25,100))
    prepare(p.parse_args().scale)
