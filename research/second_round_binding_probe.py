"""Locate synthetic execution failures with matched one-gate diagnostic views."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile

import modal

from .second_round_wiring_modal import hashfile, image, volume


app = modal.App('rse-second-round-binding-probe')


@app.function(image=image, cpu=4, memory=12288, gpu='H100!', timeout=600,
              volumes={'/rse': volume})
def probe(protocol_sha256, checkpoint_sha256, variant='answer', staged=False):
    import torch

    sys.path.insert(0, '/opt/second-round')
    from research.model import Decoder, ModelConfig
    from research.second_round_data import ALPHABET, Graph, graph_from_json, query, table_for, verify
    from research.second_round_eval import judgment, metrics, score
    from research.second_round_train import Tokenizer

    volume.reload()
    stage = Path('/rse/second-round-execution-v1/wiring-revision')
    plan = stage/'inputs/protocol.json'
    if hashfile(plan) != protocol_sha256:
        raise ValueError('development data plan changed')
    bundle = (stage/'inputs/synthetic.tar.gz').read_bytes()
    if sha256(bundle).hexdigest() != json.loads(plan.read_text())['bundles_sha256']['synthetic']:
        raise ValueError('development data changed')
    recognized = {'answer': 'answer-control/synthetic-6353/model.pt',
                  'routing': 'routing-control/synthetic-6371/model.pt'}
    checkpoint = stage/recognized[variant]
    if hashfile(checkpoint) != checkpoint_sha256:
        raise ValueError('checkpoint changed')
    dims = json.loads((checkpoint.parent/'run.json').read_text())['model']
    model = Decoder(ModelConfig(**dims)).cuda().eval()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    tokenizer = Tokenizer()
    table = table_for('synthetic')
    with tarfile.open(fileobj=BytesIO(bundle)) as archive:
        with archive.extractfile('development-rewiring.jsonl') as stream:
            pairs = [json.loads(line) for line in stream]

    results = {name: [] for name in ('child_two_sources','child_four_sources','child_four_sources_first_two',
                                     'root_two_sources','root_four_sources_oracle_child',
                                     'root_four_sources_first_two','original')}
    staged_inputs = []
    for pair in pairs:
        for item in pair['members']:
            graph = graph_from_json(item['graph'])
            final, ((child_a,child_b,child), (root_a,root_b,_)) = graph.execute(table)
            child_rule, root_rule = graph.rules
            child_view = replace(graph,rules=(child_rule,),inputs=(graph.inputs[0],))
            reference = {'child_two_sources': (Graph((child_a,child_b),(child_rule,),((0,1),)),child),
                         'child_four_sources': (child_view,child),
                         'child_four_sources_first_two':
                             (Graph((child_a,child_b,*graph.leaves[2:]),(child_rule,),((0,1),)),child),
                         'root_two_sources': (Graph((root_a,root_b),(root_rule,),((0,1),)),final),
                         'root_four_sources_first_two':
                             (Graph((root_a,root_b,*graph.leaves[2:]),(root_rule,),((0,1),)),final),
                         'original': (graph,final)}
            root_source = next(slot for slot in graph.inputs[-1] if slot < len(graph.leaves))
            replacement = next(slot for slot in range(len(graph.leaves)) if slot != root_source)
            terminal_ports = tuple(replacement if slot >= len(graph.leaves) else slot for slot in graph.inputs[-1])
            oracle_view = graph.with_leaf(replacement,child)
            root_view = replace(oracle_view,rules=(root_rule,),inputs=(terminal_ports,))
            reference['root_four_sources_oracle_child'] = (root_view,final)
            if staged:
                staged_inputs.append([query(root_view.with_leaf(replacement,value),'synthetic',item['template_family'])
                                      for value in ALPHABET])
            for name,(view,target) in reference.items():
                if verify(view,'synthetic',table) != target:
                    raise ValueError('diagnostic view changed the relevant operation')
                results[name].append({'group':pair['group'],'motif':item['motif'],
                                      'original_configuration': item['configuration_id'],
                                      'view_configuration': view.identifier, 'expected':target,
                                      'prompt':query(view,'synthetic',item['template_family'])})
    summaries = {}
    for name, items in results.items():
        distributions, _ = score(model,tokenizer,[item['prompt'] for item in items])
        for item, values in zip(items,distributions,strict=True):
            item.update(judgment(values,item['expected']))
        summaries[name] = metrics(items,grouped=True)
    if staged:
        parent, _ = score(model,tokenizer,[prompt for row in staged_inputs for prompt in row])
        parent = parent.view(-1,len(ALPHABET),len(ALPHABET))
        child = torch.tensor([item['scores'] for item in results['child_four_sources']])
        mixed = torch.bmm(child[:,None,:],parent).squeeze(1)
        greedy = parent[torch.arange(len(child)),child.argmax(-1)]
        childhood = [item['prediction'] for item in results['child_four_sources']]
        for name, probabilities in (('staged_marginal',mixed),('staged_greedy',greedy)):
            rows = []
            for original, prediction, values in zip(results['original'],childhood,probabilities,strict=True):
                item = {key:original[key] for key in ('group','motif','original_configuration')}
                decision = judgment(values,original['expected'])
                if name=='staged_greedy' and prediction is None:
                    decision = judgment(torch.ones_like(values),original['expected'])
                rows.append({**item,'child_prediction':prediction,**decision})
            results[name] = rows
            summaries[name] = metrics(rows,grouped=True)
    return {'phase':'synthetic development diagnostics','checkpoint_sha256':checkpoint_sha256,
            'protocol_sha256':protocol_sha256,'metrics':summaries,'predictions':results,
            'staged_child_values': list(ALPHABET) if staged else None,
            'staged_parent_scores':parent.tolist() if staged else None}
