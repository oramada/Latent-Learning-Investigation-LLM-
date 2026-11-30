"""Score frozen twin learners on disjoint pilot, test, or repair-test panels."""

import json
from pathlib import Path
import sys

import modal

from .frozen_twin_modal import image,immutable,volume

APP='rse-frozen-twin-assay-v2'
REMOTE='/frozen-learner-neurips-v1/assays'
app=modal.App(APP)


@app.function(image=image,gpu='H100!',cpu=6,memory=24576,timeout=1800,max_containers=8,
              volumes={'/rse':volume})
def score(lock_hash,key):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    sys.path.insert(0,'/opt/second-round')
    from research.corpus import file_hash,write_json
    from research.frozen_learner import Learner
    from research.frozen_twin_eval import evaluate

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    volume.reload()
    root=Path('/rse')/REMOTE.lstrip('/')/lock_hash[:16]
    plan=json.loads(immutable(root/'run_protocol.json',lock_hash).read_text())
    for name,digest in plan['source_hashes'].items():
        immutable(Path('/opt/second-round/research')/name,digest)
    spec=plan['checkpoints'][key]
    domain,seed=spec['domain'],spec['seed']
    model=Learner(domain,**spec['settings']).cuda().eval()
    checkpoint=immutable(Path('/rse')/spec['path'].lstrip('/'),spec['checkpoint_sha256'])
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    torch.manual_seed(seed)
    random=Learner(domain,**spec['settings']).cuda().eval()
    destination=root/key
    if (destination/'receipt.json').exists():
        return json.loads((destination/'receipt.json').read_text())
    directory={}
    for name in plan['panel_roles']:
        file=f'{domain}-{name}'
        panel=immutable(root/f'{file}.jsonl',plan['data'][file]['sha256'])
        directory[name]=[json.loads(line) for line in panel.open()]
    outcomes=[]
    costs={}
    for phase in plan['panel_roles']:
        if phase=='fit':
            continue
        styles=plan['wordings'][phase]
        values,seconds=evaluate(model,directory['fit'],directory[phase],random,styles,plan['budgets'],seed,
                                repair_panel=phase=='repair-test' or phase=='dev')
        outcomes.extend(row|{'dataset':phase} for row in values)
        costs[phase]=seconds
    keys=sorted({name for row in outcomes for name in row})
    rows=[{column:row.get(column) for column in keys} for row in outcomes]
    destination.mkdir(exist_ok=True)
    target=destination/'predictions.parquet'
    pq.write_table(pa.Table.from_pylist(rows),target,compression='zstd')
    receipt={'state':'scored','key':key,'protocol_sha256':lock_hash,'rows':len(rows),
             'checkpoint_sha256':spec['checkpoint_sha256'],'predictions_sha256':file_hash(target),
             'evaluation_wall_seconds_by_panel':costs,'gpu':torch.cuda.get_device_name(0)}
    write_json(destination/'receipt.json',receipt)
    volume.commit()
    return receipt
