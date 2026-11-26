"""Build a token-matched stage-local rendering of the synthetic development corpus."""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path
from random import Random

from .composition_probe import stage_local_prompt
from .corpus import canonical_json, file_hash, training_devices, write_json
from .lexicon import SyntheticTokenizer
from .synthetic import rule_library, split_motifs


def build(source: Path, destination: Path) -> dict:
    manifest = json.loads((source / 'manifest.json').read_text())
    for name, sha in manifest['files_sha256'].items():
        if file_hash(source / name) != sha:
            raise ValueError(f'source hash mismatch: {name}')
    config = json.loads((source / 'configuration.json').read_text())
    library = rule_library(config['rule_seed'])
    motifs = split_motifs(config['motif_split_seed'], config['motifs_per_reserved_split'])
    devices = training_devices(motifs['train'], config['training_devices'], config['training_rewires'], config['training_seed'])
    count = config['calibration_examples_per_role']
    rng = Random(config['calibration_seed'])
    shared = {role: rng.sample(devices, count) for role in ('a', 'b', 'root')}
    vocab = json.loads((source / 'tokenizer.json').read_text())
    tokenize = SyntheticTokenizer(tuple(vocab['vocabulary'])).encode
    audit = Counter()
    with (source / 'pretraining.jsonl').open() as rows, (destination / 'pretraining.jsonl').open('x') as out:
        for line in rows:
            row = json.loads(line)
            kind, *parts = row['id'].split('-')
            audit['source_rows'] += 1
            if kind == 'primitive':
                audit['unchanged_primitive_rows'] += 1
                out.write(line)
                continue
            if kind == 'device':
                apparatus, role, marker = devices[int(parts[0])], 'root', False
            elif kind == 'shared' and parts[0] == 'factual':
                _, role, index = parts
                apparatus, marker = shared[role][int(index)], role == 'root'
            else:
                raise ValueError(f'unknown pretraining row type: {kind}')
            old_source = apparatus.describe(role)
            if marker:
                prefix, tail = old_source.rsplit(' The queried value is ', 1)
                old_source = f'{prefix} The left stage. The queried value is {tail}'
            label = apparatus.state(library)[role]
            if row['source'] != f'{old_source} {label}.':
                raise ValueError(f'could not replay training device {row["id"]}')
            new_source = f'{stage_local_prompt(apparatus, role, swap_marker=marker)} {label}.'
            old_tokens, new_tokens = tokenize(row['source']), tokenize(new_source)
            if Counter(old_tokens) != Counter(new_tokens):
                raise ValueError(f'changed source token inventory at {row["id"]}')
            audit['changed_source_rows'] += old_tokens != new_tokens
            audit['changed_source_token_positions'] += sum(a != b for a, b in zip(old_tokens, new_tokens, strict=True))
            for arm, tokens in row['arms'].items():
                if tuple(tokens[:len(old_tokens)]) != old_tokens:
                    raise ValueError(f'source boundary mismatch at {row["id"]} in {arm}')
                row['arms'][arm] = [*new_tokens, *tokens[len(old_tokens):]]
            row['source'] = new_source
            out.write(canonical_json(row) + '\n')
    for name in manifest['files_sha256']:
        if name != 'pretraining.jsonl':
            (destination / name).write_bytes((source / name).read_bytes())
    report = {'phase': 'development rendering calibration', 'rows': dict(audit),
              'match_checks': ['same document IDs and order', 'same source token multiset in every document',
                               'identical suffix IDs across versions within each arm', 'identical development panels'],
              'source_manifest_sha256': file_hash(source / 'manifest.json')}
    write_json(destination / 'rendering-audit.json', report)
    write_json(destination / 'manifest.json', {
        **report, 'schema_version': 1,
        'implementation_sha256': {name: file_hash(Path(__file__).with_name(name))
                                  for name in ('local_rendering.py', 'composition_probe.py')},
        'files_sha256': {file.name: file_hash(file) for file in sorted(destination.iterdir())},
    })
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as name:
        pending = Path(name) / 'payload'
        pending.mkdir()
        report = build(args.source, pending)
        pending.rename(args.output)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
