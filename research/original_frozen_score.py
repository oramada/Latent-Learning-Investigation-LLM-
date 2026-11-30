"""Score pinned original device checkpoints in a separate Modal study."""

import json
from pathlib import Path
import sys
from time import monotonic

import modal

from .second_round_wiring_modal import hashfile, immutable_image, volume

APP = 'rse-original-frozen-device-v1'
REMOTE = '/original-frozen-device-v1'
app = modal.App(APP)
image = immutable_image().pip_install('scikit-learn==1.6.1')


def require(path, expected):
    if hashfile(path) != expected:
        raise ValueError(f'Expected SHA-256 does not match {path}')
    return path


def load_original(plan, key):
    import torch

    from research.model import Decoder, ModelConfig
    from research.second_round_confirmation import arm_directory, locate_protocol
    from research.second_round_eval import judgment
    from research.second_round_precision_probe import score_fp32

    environment, scale, arm, seed = key.split('/')
    ancestor, _ = locate_protocol(plan['parent_protocol_sha256'], environment, scale, arm, int(seed),
                                  routines=(score_fp32, judgment))
    trained = arm_directory(ancestor, environment, scale, arm, int(seed)) / 'training'
    checkpoint = require(trained / 'model.pt', plan['checkpoints'][key])
    config = ModelConfig(**json.loads((trained / 'run.json').read_text())['model'])
    torch.set_float32_matmul_precision('highest')
    model = Decoder(config).cuda().eval()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    return model, config


def read_run(protocol_sha):
    volume.reload()
    root = Path('/rse') / REMOTE.lstrip('/') / protocol_sha[:16]
    plan = json.loads(require(root / 'protocol.json', protocol_sha).read_text())
    for source, digest in plan['worker_sources'].items():
        require(Path('/opt/second-round/research') / source, digest)
    return root, plan


@app.function(image=image, gpu='H100!', cpu=4, memory=16384, timeout=1200, max_containers=8,
              volumes={'/rse':volume})
def score(protocol_sha, key):
    import torch

    sys.path.insert(0, '/opt/second-round')
    from research.corpus import write_json
    from research.lexicon import lexemes
    from research.second_round_data import write_rows
    from research.second_round_eval import judgment
    from research.second_round_precision_probe import score_fp32
    from research.second_round_train import Tokenizer, rows

    root, plan = read_run(protocol_sha)
    destination = root / 'runs' / key
    receipt_path = destination / 'receipt.json'
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        require(destination / 'predictions.jsonl', receipt['predictions']['sha256'])
        return receipt

    model, config = load_original(plan, key)
    tokenizer = Tokenizer()
    panel_spec = plan['panel']
    panel = require(root / panel_spec['file'], panel_spec['sha256'])
    prompts, meta = [], []
    for pair in rows(panel):
        for member in pair['members']:
            for family, prompt in member['prompts'].items():
                tokens = tokenizer.prompt(prompt)
                if (tuple(tokenizer.vocabulary[t] for t in tokens[1:]) != tuple(lexemes(prompt))
                        or len(tokens) > config.context):
                    raise ValueError('Tokenizer round trip or context mismatch')
                prompts.append(prompt)
                meta.append(dict(group=pair['group'], motif=pair['motif'], wiring=pair['wiring'],
                                 wording=family, configuration_id=member['configuration_id'],
                                 expected=member['expected']))
    begin = monotonic()
    probabilities, _ = score_fp32(model, tokenizer, prompts)
    scored = monotonic() - begin
    destination.mkdir(parents=True, exist_ok=True)
    result = write_rows(destination / 'predictions.jsonl',
                        [m | judgment(p, m['expected']) for m,p in zip(meta, probabilities, strict=True)])
    receipt = dict(state='scored', key=key, protocol_sha256=protocol_sha,
                   checkpoint_sha256=plan['checkpoints'][key], panel_sha256=panel_spec['sha256'],
                   predictions=result, seconds=scored, gpu=torch.cuda.get_device_name(0),
                   tokenizer_audit=dict(max_tokens=max(map(len, map(tokenizer.prompt, prompts))),
                                        context=config.context, unknown_tokens=0,
                                        roundtripped_prompts=len(prompts)))
    write_json(receipt_path, receipt)
    volume.commit()
    return receipt


@app.function(image=image, timeout=120)
def tokenizer_audit(prompt):
    sys.path.insert(0, '/opt/second-round')
    from research.lexicon import lexemes
    from research.second_round_train import Tokenizer

    tokenizer = Tokenizer()
    content = tokenizer.prompt(prompt)
    assert tuple(tokenizer.vocabulary[i] for i in content[1:]) == tuple(lexemes(prompt))
    sentinel = 'unregisteredwordqz'
    try:
        tokenizer.prompt(f'{sentinel} {prompt}')
    except KeyError as error:
        assert error.args == (sentinel,)
    else:
        raise AssertionError('Tokenizer accepted unknown word')
    return {'vocabulary':list(tokenizer.vocabulary), 'tokens_in_good_prompt':len(content),
            'unknown_sentinel':sentinel, 'unknown_result':'KeyError', 'roundtrip':True}
