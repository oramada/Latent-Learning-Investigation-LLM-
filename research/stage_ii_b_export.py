"""Export a verified Stage II-B development checkpoint for the evaluators."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

from .stage_ii_b_bank import ADDED_MARKERS, digest


def checkpoint_input(run: Path, budget_checkpoint: int | None) -> tuple[dict, dict, dict]:
    final = run / 'run.json'
    if budget_checkpoint is None:
        run_metadata = json.loads(final.read_text())
        state = run / 'last.pt'
        checksum = digest(state)
        if checksum != run_metadata['checkpoint_sha256']:
            raise ValueError('training checkpoint hash mismatch')
        parameters = torch.load(state, weights_only=True, map_location='cpu')
        return run_metadata['model_config'], parameters, {
            'source_checkpoint_sha256': checksum, 'source_run_sha256': digest(final),
        }
    matches = list(run.glob(f'*-{budget_checkpoint}.pt'))
    if len(matches) != 1:
        raise ValueError('expected exactly one durable checkpoint at the requested budget')
    state = matches[0]
    checksum = digest(state)
    snapshot = torch.load(state, weights_only=True, map_location='cpu')
    identity = snapshot['identity']
    milestone = snapshot['milestones'][str(budget_checkpoint)]
    if milestone['file'] != state.name or milestone['step'] != snapshot['step']:
        raise ValueError('resource checkpoint does not contain the requested boundary')
    completion = final.read_bytes() if final.is_file() else None
    if completion is not None:
        run_metadata = json.loads(completion)
        matches = run_metadata['token_milestones'] | run_metadata['budget_milestones']
        if (matches[str(budget_checkpoint)]['sha256'] != checksum
                or run_metadata['initialization_sha256'] != identity['initialization_sha256']):
            raise ValueError('resource checkpoint differs from the completed training ledger')
        shape = run_metadata['model_config']
    else:
        shape = identity['model_config']
    identity_bytes = json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()
    return shape, snapshot['model'], {
        'source_checkpoint_sha256': checksum,
        'source_run_sha256': hashlib.sha256(completion).hexdigest() if completion is not None else None,
        'training_identity_sha256': hashlib.sha256(identity_bytes).hexdigest(), 'step': snapshot['step'],
        'budget_checkpoint': {**milestone, 'requested_budget': budget_checkpoint},
        'training_units': snapshot['units'], 'stream_sha256': snapshot['stream_sha256'],
    }


def initialization_input(run: Path) -> tuple[dict, dict | None, dict]:
    ledger = run / 'run.json'
    metadata = json.loads(ledger.read_text()) if ledger.is_file() else None
    source = {'untrained': True, 'source_run_sha256': digest(ledger) if metadata is not None else None}
    initial = run / 'initial.pt'
    if initial.is_file():
        checksum = digest(initial)
        snapshot = torch.load(initial, weights_only=True, map_location='cpu')
        identity = snapshot['identity']
        seed = identity['arguments']['seed']
        initialization = identity['initialization_sha256']
        if snapshot['step'] != 0 or any(snapshot['units'].values()) or snapshot['milestones']:
            raise ValueError('the initialization checkpoint contains training progress')
        if metadata is not None and (metadata['initial_checkpoint_sha256'] != checksum
                                     or metadata['seed'] != seed
                                     or metadata['initialization_sha256'] != initialization):
            raise ValueError('initialization checkpoint disagrees with the completed training ledger')
        source.update(source_checkpoint_sha256=checksum, initialization_sha256=initialization,
                      initialization_seed=seed, step=0)
        return identity['model_config'], snapshot['model'], source

    if metadata is None:
        raise ValueError('initialization export requires a step-zero checkpoint or a completed training ledger')
    torch.manual_seed(metadata['seed'])
    source.update(initialization_seed=metadata['seed'], initialization_sha256=metadata['initialization_sha256'])
    return metadata['model_config'], None, source


def export(run: Path, tokenizer_dir: Path, output: Path, *, budget_checkpoint: int | None = None,
           initialization: bool = False) -> dict:
    if initialization:
        shape, parameters, source = initialization_input(run)
    else:
        shape, parameters, source = checkpoint_input(run, budget_checkpoint)
    shape = dict(shape)
    model_type = shape.pop('model_type')
    config = AutoConfig.for_model(model_type, **shape)
    model_class = AutoModelForMaskedLM if model_type == 'bert' else AutoModelForCausalLM
    model = model_class.from_config(config)
    if parameters is not None:
        model.load_state_dict(parameters, strict=True)
    if initialization:
        from .stage_ii_b_train import weights_hash

        if weights_hash(model) != source['initialization_sha256']:
            raise ValueError('exported untrained weights differ from the training initialization')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    base = len(tokenizer)
    tokenizer.mask_token = '<mask>'
    tokenizer.add_special_tokens({'additional_special_tokens': list(ADDED_MARKERS)})
    ids = tokenizer.convert_tokens_to_ids(list(ADDED_MARKERS))
    if ids != list(range(base, base + len(ADDED_MARKERS))) or len(tokenizer) != config.vocab_size:
        raise ValueError('evaluation added-token mapping disagrees with the trained vocabulary')
    output.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    result = {**source, 'model_sha256': digest(output / 'model.safetensors'),
              'tokenizer_sha256': digest(output / 'tokenizer.json'),
              'base_vocab_size': base, 'record_marker_ids': ids}
    (output / 'source-checkpoint.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('tokenizer', type=Path)
    parser.add_argument('output', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--budget-checkpoint', type=int, help='Export an archived resource-cap checkpoint')
    mode.add_argument('--initialization', action='store_true', help='Export and verify the untrained paired backbone')
    args = parser.parse_args()
    print(json.dumps(export(args.run, args.tokenizer, args.output, budget_checkpoint=args.budget_checkpoint,
                            initialization=args.initialization), indent=2))


if __name__ == '__main__':
    main()
