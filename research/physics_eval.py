"""Trace-free numeric recall and composition checks on ordinary-language development data."""

import argparse
import json
from decimal import Decimal
from pathlib import Path
from random import Random
import re

import torch

from .corpus import file_hash, write_json
from .diagnosis import _model, load_panel
from .natural import PhysicsTokenizer
from .physics import DISTANCE_TOLERANCE, SPEED_TOLERANCE, observation

OBSERVATION_MARKER = ' The cart reached '
PROFILE = re.compile(r'^([0-9]+(?:\.[0-9]+)?) m / s at the strip and ([0-9]+(?:\.[0-9]+)?) m before rest \.')


def split_observation(text: str) -> tuple[str, str]:
    before, after = text.split(OBSERVATION_MARKER, maxsplit=1)
    return before + OBSERVATION_MARKER, after


def parse_tokens(tokens: tuple[str, ...]) -> tuple[Decimal, Decimal] | None:
    text = ' '.join(tokens)
    text = re.sub(r'(?<=[0-9]) (?=[0-9])', '', text)
    text = re.sub(r'(?<=[0-9]) \. (?=[0-9])', '.', text)
    match = PROFILE.match(text)
    return tuple(map(Decimal, match.groups())) if match else None


def parse_text(text: str, tokenizer: PhysicsTokenizer) -> tuple[Decimal, Decimal]:
    rendered = tuple(tokenizer.vocabulary[token] for token in tokenizer.encode(text))
    result = parse_tokens(rendered)
    if result is None:
        raise ValueError('physics evaluation expected the fixed numeric observation suffix')
    return result


@torch.inference_mode()
def generate(model, prompts: list[str], tokenizer: PhysicsTokenizer, device: torch.device, *, batch: int):
    eos = tokenizer.vocabulary.index('<EOS>')
    end = tokenizer.encode('before rest.')
    pad = tokenizer.vocabulary.index('<PAD>')
    output = []
    for offset in range(0, len(prompts), batch):
        identifiers = [list(tokenizer.encode(prompt)) for prompt in prompts[offset:offset + batch]]
        initial = [len(row) for row in identifiers]
        ended = [False] * len(identifiers)
        for _ in range(36):
            lengths = [len(row) for row in identifiers]
            width = max(lengths)
            inputs = torch.tensor([row + [pad] * (width - length) for row, length in zip(identifiers, lengths)], device=device)
            indices = torch.tensor([length - 1 for length in lengths], device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                logits = model(inputs)
            predictions = logits[torch.arange(len(lengths), device=device), indices].argmax(-1).tolist()
            for index, token in enumerate(predictions):
                if ended[index]:
                    continue
                row = identifiers[index]
                row.append(token)
                ended[index] = token == eos or tuple(row[-len(end):]) == end
            if all(ended) or width + 1 >= model.config.context:
                break
        output.extend(tuple(tokenizer.vocabulary[token] for token in row[start:]) for row, start in zip(identifiers, initial))
    return output


def summarize(expected, generated) -> dict:
    rows = []
    for truth, rendered in zip(expected, generated):
        values = parse_tokens(rendered)
        speed = values is not None and abs(values[0] - truth[0]) <= SPEED_TOLERANCE
        distance = values is not None and abs(values[1] - truth[1]) <= DISTANCE_TOLERANCE
        rows.append({'reference': list(map(str, truth)), 'prediction_tokens': list(rendered), 'parseable': values is not None,
                     'speed_correct': bool(speed), 'distance_correct': bool(distance), 'joint_correct': bool(speed and distance)})
    return {'cases': len(rows), 'rates': {key: sum(row[key] for row in rows) / len(rows)
                                        for key in ('parseable', 'speed_correct', 'distance_correct', 'joint_correct')}, 'raw': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--checkpoint', type=int, default=500)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch', type=int, default=32)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    tokenizer = PhysicsTokenizer(tuple(json.loads((args.corpus / 'tokenizer.json').read_text())['vocabulary']))
    checkpoint = args.run / f'checkpoint-{args.checkpoint:06}.pt'
    device = torch.device(args.device)
    model, state = _model(args.run, checkpoint, device)
    sources = [json.loads(row) for row in (args.corpus / 'pretraining.jsonl').read_text().splitlines()]
    empirical = [row['source'] for row in sources if row['id'].startswith('physics-')]
    recall = Random(12630).sample(empirical, min(144, len(empirical)))
    development = load_panel(args.corpus / 'development-audit.jsonl', physics=True)
    compositions = [observation(case.apparatus, case.style) for case in development.cases]
    output = {'checkpoint_sha256': file_hash(checkpoint), 'run_id': state['run_id'], 'phase': 'ordinary-language development',
              'corpus_manifest_sha256': file_hash(args.corpus / 'manifest.json'), 'results': {}}
    for kind, texts in (('source_recall', recall), ('reserved_composition', compositions)):
        prompts, suffixes = zip(*(split_observation(text) for text in texts))
        targets = [parse_text(suffix, tokenizer) for suffix in suffixes]
        output['results'][kind] = summarize(targets, generate(prompts=prompts, model=model, tokenizer=tokenizer,
                                                            device=device, batch=args.batch))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, output)
    print(json.dumps({kind: value['rates'] for kind, value in output['results'].items()}, indent=2))


if __name__ == '__main__':
    main()
