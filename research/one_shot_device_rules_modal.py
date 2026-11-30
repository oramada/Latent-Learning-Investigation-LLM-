"""Evaluate the frozen one-shot device panel on a Modal H100."""

import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import modal


ROOT = Path(__file__).resolve().parent.parent
VOLUME = 'rse-stage-ii-b-bert-t-hybrid-v1'
PREFIX = 'one-shot-device-rules-v1'
volume = modal.Volume.from_name(VOLUME)
image = (
    modal.Image.debian_slim(python_version='3.12')
    .apt_install('zstd')
    .pip_install('torch==2.11.0+cu130', extra_index_url='https://download.pytorch.org/whl/cu130')
    .pip_install('transformers==4.57.3')
    .add_local_dir(ROOT / 'research', remote_path='/opt/one-shot/research', ignore=['**/__pycache__/**'])
)
app = modal.App('rse-one-shot-device-rules')


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


@app.function(image=image, gpu='H100!', cpu=4, memory=12288, timeout=1200,
              volumes={'/rse': volume}, max_containers=1)
def evaluate(protocol_sha256, manifest_sha256):
    import torch

    sys.path.insert(0, '/opt/one-shot')
    from research.corpus import canonical_json, write_json
    from research.diagnosis import _model
    from research.interchange import answer
    from research.lexicon import SyntheticTokenizer
    from research.one_shot_device_rules import (CHECKPOINT, CONDITIONS, direct_output, explain_table,
                                                load_device, summarize)
    from research.synthetic import ALPHABET, primitive_observations

    volume.reload()
    torch.set_num_threads(1)
    device = torch.device('cuda')
    hardware = torch.cuda.get_device_name(0)
    if 'H100' not in hardware or str(torch.__version__) != '2.11.0+cu130':
        raise ValueError('expected the pinned H100 inference stack')
    work = Path('/rse') / PREFIX
    inputs, results = work / 'inputs', work / 'results'
    manifest_path = inputs / 'input-manifest.json'
    if digest(manifest_path) != manifest_sha256 or digest(inputs / 'protocol.json') != protocol_sha256:
        raise ValueError('precommitted evaluation input hash differs')
    manifest = json.loads(manifest_path.read_text())
    if any(digest(inputs / name) != sha for name, sha in manifest['files'].items()):
        raise ValueError('staged evaluation inputs differ from frozen bytes')
    if any(digest(Path('/opt/one-shot/research') / name) != sha
           for name, sha in manifest['implementation'].items()):
        raise ValueError('deployed inference source differs from precommitted bytes')
    protocol = json.loads((inputs / 'protocol.json').read_text())
    checkpoint = protocol['checkpoint']
    if checkpoint['checkpoint_sha256'] != CHECKPOINT:
        raise ValueError('worked-rule checkpoint identity changed')
    tables = json.loads((inputs / 'rule-tables.json').read_text())
    reference, recovered = tables['reference'], tables['previously_recovered']
    pairs = [json.loads(line) for line in (inputs / 'panel.jsonl').read_text().splitlines()]
    if (len(pairs) != protocol['pairs'] or digest(inputs / 'panel.jsonl') != protocol['panel_sha256']
            or digest(inputs / 'rule-tables.json') != protocol['rule_table_sha256']):
        raise ValueError('evaluation pairs or rule table differ from registration')
    tokenizer = SyntheticTokenizer(tuple(json.loads((inputs / 'tokenizer.json').read_text())['vocabulary']))
    answer_ids = torch.tensor([tokenizer.encode(str(v))[0] for v in ALPHABET], device=device)
    rows, prompts = [], {arm: [] for arm in CONDITIONS[:-1]}
    for pair in pairs:
        first, second = pair['members']
        a, b = (load_device(row['device']) for row in pair['members'])
        if (a.motif != b.motif or a.inputs != b.inputs or first['expected'] == second['expected']
                or sum(x != y for x, y in zip(a.wiring, b.wiring, strict=True)) != 1
                or set(pair['inapplicable_rules']) & set(a.motif)
                or set(pair['applicable_rules']) != set(a.motif)):
            raise ValueError('frozen pair fails the wiring or placebo contract')
        prefixes = {'recovered_rules': explain_table(pair['applicable_rules'], recovered),
                    'inapplicable_rules': explain_table(pair['inapplicable_rules'], recovered)}
        for member, item in enumerate(pair['members']):
            apparatus = load_device(item['device'])
            original = apparatus.describe()
            expected_prompts = {'unaided': original, **{arm: prefix + '\n' + original
                                                        for arm, prefix in prefixes.items()}}
            if (item['prompts'] != expected_prompts or item['expected'] != direct_output(apparatus, reference)
                    or item['expected'] != apparatus.state(reference)['root']):
                raise ValueError('frozen prompt or reference label failed independent replay')
            for arm, prompt in expected_prompts.items():
                encoded = tokenizer.encode(prompt)
                if len(encoded) != item['prompt_tokens'][arm]:
                    raise ValueError('frozen prompt length differs')
                prompts[arm].append(encoded)
            rows.append({'pair_id': pair['pair_id'], 'member': member, 'motif': pair['motif'],
                         'topology': item['topology'], 'expected': item['expected'],
                         'predictions': {'simulator': direct_output(apparatus, recovered)}})
    with tempfile.TemporaryDirectory() as scratch:
        export = Path(scratch) / 'inference.pt'
        with export.open('wb') as target:
            for part in sorted((inputs / 'checkpoint-parts').glob('part-*')):
                with part.open('rb') as original:
                    shutil.copyfileobj(original, target)
        if digest(export) != checkpoint['inference_export_sha256']:
            raise ValueError('inference weight export differs from the frozen worked-rule checkpoint')
        model, _ = _model(inputs, export, device)
    print(f'Frozen one-shot inference on {hardware}, {len(pairs)} pairs', flush=True)
    for arm, texts in prompts.items():
        guessed = answer(model, torch.tensor(texts, device=device), answer_ids, batch=96).tolist()
        for row, value in zip(rows, guessed, strict=True):
            row['predictions'][arm] = value

    observations = list(primitive_observations(reference))
    primitive_prompts = [tokenizer.encode(text.rsplit(' ', 1)[0]) for _, text in observations]
    reproduced = answer(model, torch.tensor(primitive_prompts, device=device), answer_ids, batch=96).tolist()
    discrepancies = []
    recovered_reference_differences = []
    for ((rule, a, b), _), current in zip(observations, reproduced, strict=True):
        archived, gold = recovered[rule][a][b], reference[rule][a][b]
        entry = {'rule': rule, 'left': a, 'right': b, 'reference': gold,
                 'archived_recovery': archived, 'h100_reextract': current}
        if archived != gold:
            recovered_reference_differences.append(entry)
        if current != archived or current != gold:
            discrepancies.append(entry)

    summary = summarize(rows, protocol)
    summary.update(protocol_sha256=protocol_sha256, input_manifest_sha256=manifest_sha256,
                   checkpoint=checkpoint, gpu=hardware, torch=str(torch.__version__),
                   rule_recovery={'entries': len(observations),
                                  'archived_vs_reference_differences': recovered_reference_differences,
                                  'h100_reextract_differences': discrepancies})
    results.mkdir(exist_ok=True)
    prediction_file = results / 'predictions.jsonl'
    prediction_file.write_text(''.join(canonical_json(row)+'\n' for row in rows))
    report_file = results / 'summary.json'
    write_json(report_file, summary)
    receipt = {p.name: digest(p) for p in (prediction_file, report_file)}
    write_json(results / 'manifest.json', receipt)
    volume.commit()
    return receipt
