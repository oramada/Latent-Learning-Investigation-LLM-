"""Reserve new probe-fitting and rescue devices, disjoint from the diagnosis panels."""

import json
from pathlib import Path

from .corpus import file_hash,write_json
from .final_crossed_test import make_pairs,previous_devices
from .second_round_data import write_rows


def build():
    root=Path('results/latent-learning-program-v1')
    assets=Path('artifacts/latent-learning-program-v1')
    old=Path('results/second-round-v1')
    parent=Path('artifacts/second-round-v1')
    dev=json.loads((old/'wiring-revision/protocol.json').read_text())['bundles_sha256']['synthetic']
    source,seen,_=previous_devices(parent/'wiring-revision-inputs/synthetic.tar.gz',dev,Path('results'),
                                  parent/'candidate-confirmation/synthetic','synthetic')
    locked={}
    for folder in ('panels','exposure-panels-audited'):
        manifest=assets/folder/'split_manifest.json'
        locked[folder]=file_hash(manifest)
        for path in (assets/folder).glob('*.jsonl'):
            for line in path.open():
                for member in json.loads(line)['members']:
                    seen.add(member['configuration_id'])
                    seen.update(row['configuration_id'] for row in member['candidates'])
    panel=make_pairs('synthetic',source,seen)
    root=root/'stage-5'
    root.mkdir(exist_ok=True)
    discovery=[r for r in panel if int(r['group'].split('/')[-1])<80]
    final=[r for r in panel if int(r['group'].split('/')[-1])>=80]
    if len(discovery)!=160 or len(final)!=480:
        raise ValueError('Wrong fresh storage panel counts')
    result={phase:write_rows(root/f'{phase}-panel.jsonl',rows) for phase,rows in
            (('discovery',discovery),('final',final))}
    write_json(root/'split_manifest.json',{'records':result,'earlier_split_hashes':locked,
               'fitting_pairs':160,'final_pairs':480,'both_wordings':True})


if __name__=='__main__':
    build()
