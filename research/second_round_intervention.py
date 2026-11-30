"""Development-only activation intervention for the qualified authored-text control."""

from collections import Counter
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
from random import Random
import sys
import tarfile

import modal

from .second_round_wiring_modal import hashfile, image, volume


app = modal.App('rse-second-round-intervention')


def panel(rows, graphs, table, query, describe, tokenize, expanded=False):
    if expanded:
        return expanded_panel(rows,graphs,table,query,describe,tokenize)
    cases = []
    used = set()
    rng = Random(14397)
    for pair in rows:
        member = pair['members'][0]
        graph = graphs(member['graph'])
        template = member['template_family']
        if graph.identifier in used or set(graph.inputs[-1]) != {4, 5}:
            continue
        label, trace = graph.execute(table)
        options = []
        for node in (0, 1):
            other = 1-node
            for leaf in sorted(set(graph.inputs[node]) - set(graph.inputs[other])):
                unchanged, changed = [], []
                for value in range(5):
                    if value == graph.leaves[leaf]:
                        continue
                    donor = graph.with_leaf(leaf, value)
                    target, donor_trace = donor.execute(table)
                    if donor_trace[other][-1] != trace[other][-1]:
                        raise ValueError('donor changes both child values')
                    if donor_trace[node][-1] == trace[node][-1] and target == label:
                        unchanged.append(donor)
                    elif target != label:
                        changed.append((donor, target, donor_trace[node][-1]))
                if unchanged and changed:
                    options.append((node, leaf, rng.choice(unchanged), rng.choice(changed)))
        if not options:
            continue
        node, leaf, same, (donor, target, donor_value) = rng.choice(options)
        baseline, changed, unchanged = [tokenize(query(g, 'authored-text', template)) for g in (graph, donor, same)]
        sites = []
        for i in (node, 1-node):
            prefix = replace(graph, rules=graph.rules[:i+1], inputs=graph.inputs[:i+1])
            tokens = tokenize(describe(prefix, 'authored-text', template))
            if baseline[:len(tokens)] != tokens:
                raise ValueError('intervention site is not an exact prompt prefix')
            sites.append(len(tokens)-1)
        if len({len(x) for x in (baseline, changed, unchanged)}) != 1:
            raise ValueError('donor and receiver positions differ')
        used.update((graph.identifier, donor.identifier, same.identifier))
        cases.append(({'group': pair['group'], 'receiver': graph.identifier, 'donor': donor.identifier,
                       'same_value_donor': same.identifier, 'leaf': leaf, 'node': node,
                       'original_value': trace[node][-1], 'intervention_value': donor_value,
                       'original_output': label, 'counterfactual_output': target,
                       'template_family': template, 'sites': sites}, baseline, changed, unchanged))
    return cases


def expanded_panel(rows, graphs, table, query, describe, tokenize):
    from research.second_round_data import GATE_NAMES

    cases = []
    for pair in rows:
        for member in pair['members']:
            graph = graphs(member['graph'])
            template = member['template_family']
            label, trace = graph.execute(table)
            baseline = tokenize(query(graph,'authored-text',template))
            description = describe(graph,'authored-text',template)
            root_clause = tokenize(description.rsplit('. ',1)[-1])[1:]
            offset = len(tokenize(description))-len(root_clause)
            edges = [offset+root_clause.index(tokenize(name)[-1]) for name in GATE_NAMES[:2]]
            closes = []
            for k in (1,2):
                child_prefix = replace(graph,rules=graph.rules[:k],inputs=graph.inputs[:k])
                prefix = tokenize(describe(child_prefix,'authored-text',template))
                if baseline[:len(prefix)]!=prefix:
                    raise ValueError('child boundary changed under expansion')
                closes.append(len(prefix)-1)
            for node in (0,1):
                other = 1-node
                for leaf in sorted(set(graph.inputs[node])-set(graph.inputs[other])):
                    unchanged,changed = [],[]
                    for value in range(5):
                        if value==graph.leaves[leaf]:
                            continue
                        donor = graph.with_leaf(leaf,value)
                        target, donor_trace = donor.execute(table)
                        if donor_trace[other][-1]!=trace[other][-1]:
                            raise ValueError('donor changes the control node')
                        if donor_trace[node][-1]==trace[node][-1]:
                            if target!=label:
                                raise ValueError('same-value donor changed final output')
                            unchanged.append(donor)
                        elif target!=label:
                            changed.append((donor,target,donor_trace[node][-1]))
                    if not unchanged:
                        continue
                    same = unchanged[0]
                    control = tokenize(query(same,'authored-text',template))
                    for donor,target,output in changed:
                        alternative = tokenize(query(donor,'authored-text',template))
                        if len({len(baseline),len(control),len(alternative)})!=1:
                            raise ValueError('donor and receiver tokens are misaligned')
                        cases.append(({'group':pair['group'],'receiver':graph.identifier,'donor':donor.identifier,
                            'same_value_donor':same.identifier,'leaf':leaf,'node':node,'original_output':label,
                            'counterfactual_output':target,'original_value':trace[node][-1],
                            'intervention_value':output,'template_family':template,
                            'sites':[closes[node],closes[other],edges[node],edges[other]]},
                            baseline,alternative,control))
    return cases


@app.function(image=image, cpu=6, memory=16384, gpu='H100!', timeout=600,
              volumes={'/rse': volume})
def develop(plan_sha256, seed=None, checkpoint_sha256=None):
    from hashlib import sha256

    import torch
    from torch.nn import functional as F

    sys.path.insert(0, '/opt/second-round')
    from research.model import Decoder, ModelConfig
    from research.second_round_data import describe, graph_from_json, query, table_for
    from research.second_round_eval import judgment
    from research.second_round_train import Tokenizer

    volume.reload()
    root = Path('/rse/second-round-execution-v1')
    stage = root / 'wiring-revision'
    path = stage / 'inputs/protocol.json'
    if hashfile(path) != plan_sha256:
        raise ValueError('development plan changed')
    plan = json.loads(path.read_text())
    if seed is not None and seed not in (2731,4817):
        raise ValueError('unexpected faded-trace development seed')
    control = (root/'wiring-control/authored-text/dense-6341' if seed is None else
               stage/f'runs/authored-text/E-{seed}')
    path = control / 'evaluation/summary.json'
    if seed is None and hashfile(path) != plan['qualifying_decoder_sha256']['authored-text']:
        raise ValueError('checkpoint qualification changed')
    if not all(gate['pass'] for gate in json.loads(path.read_text())['development_gate'].values()):
        raise ValueError('composition control must qualify before intervention')
    run = json.loads((control / 'training/run.json').read_text())
    checkpoint = control / 'training/model.pt'
    if hashfile(checkpoint) != run['checkpoint_sha256']:
        raise ValueError('checkpoint changed')
    if seed is not None and run['checkpoint_sha256'] != checkpoint_sha256:
        raise ValueError('unexpected faded-trace checkpoint identity')
    bundle = (stage / 'inputs/authored-text.tar.gz').read_bytes()
    if sha256(bundle).hexdigest() != plan['bundles_sha256']['authored-text']:
        raise ValueError('development bundle changed')
    with tarfile.open(fileobj=BytesIO(bundle)) as archive:
        with archive.extractfile('development-rewiring.jsonl') as stream:
            rows = [json.loads(line) for line in stream]
    model = Decoder(ModelConfig(**run['model'])).cuda().eval()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    tokenizer = Tokenizer()
    table = table_for('authored-text')
    cases = panel(rows, graph_from_json, table, query, describe, tokenizer.prompt, expanded=seed is not None)
    if not cases:
        raise ValueError('no valid intervention panel')
    digit_ids = tokenizer.answer_ids('cuda')
    records = []
    conditions = ('relevant','same_value','irrelevant_node')
    if seed is not None:
        conditions += ('root_edge_relevant','root_edge_same_value','root_edge_irrelevant_node')
    with torch.inference_mode():
        for start in range(0, len(cases), 48):
            batch = cases[start:start+48]
            width = max(len(r) for _, r, _, _ in batch)
            def matrix(column):
                return torch.tensor([row[column] + (0,)*(width-len(row[column])) for row in batch], device='cuda')
            receiver, donor, same = (matrix(i) for i in (1, 2, 3))
            indices = torch.arange(len(batch), device='cuda')
            last = torch.tensor([len(row[1])-1 for row in batch], device='cuda')
            relevant, irrelevant, *root_edges = torch.tensor([row[0]['sites'] for row in batch], device='cuda').T

            def predict(inputs, patch=None):
                hidden = model.hidden(inputs, patch=patch)[indices, last]
                return F.linear(hidden, model.token.weight).index_select(-1, digit_ids).float().cpu()

            natural = (predict(receiver), predict(donor), predict(same))
            layers = []
            for layer in range(len(model.layers)-1):
                changed_state = model.residual(donor, through=layer)
                same_state = model.residual(same, through=layer)
                def intervene(site, source):
                    def patch(state):
                        patched = state.clone()
                        patched[indices, site] = source[indices, site]
                        return patched
                    return predict(receiver, patch=(layer, patch))
                sweeps = (intervene(relevant,changed_state),intervene(relevant,same_state),
                          intervene(irrelevant,changed_state))
                if root_edges:
                    used,unused = root_edges
                    sweeps += (intervene(used,changed_state),intervene(used,same_state),intervene(unused,changed_state))
                layers.append(sweeps)
            for i, (metadata, *_) in enumerate(batch):
                original, counterfactual = metadata['original_output'], metadata['counterfactual_output']
                baselines = {name: judgment(scores[i], expected) for name, scores, expected in zip(
                    ('receiver', 'donor', 'same_value_donor'), natural, (original, counterfactual, original), strict=True)}
                interventions = [{name: judgment(scores[i],counterfactual) for name,scores in zip(
                    conditions,sweep,strict=True)} for sweep in layers]
                records.append({**metadata, 'natural': baselines, 'interventions': interventions})

    eligible = [r for r in records if all(s['correct'] for s in r['natural'].values())]
    summary = []
    for layer in range(len(model.layers)-1):
        successes = Counter()
        for record in eligible:
            for name, item in record['interventions'][layer].items():
                successes[name] += item['correct']
        summary.append({'layer_index': layer, **successes})
    return {'checkpoint_sha256': run['checkpoint_sha256'], 'plan_sha256': plan_sha256,
            'eligibility': 'receiver and both donors must naturally predict their own outputs correctly',
            'site': ('last token of the child wiring sentence and child identifier in root wiring' if seed is not None
                     else 'last token of the child wiring sentence'), 'precision': 'fp32', 'seed':seed,
            'records': records, 'eligible': len(eligible), 'counterfactual_top1_counts': summary}
