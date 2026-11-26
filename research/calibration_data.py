"""Add shared train-only intermediate observations and swap-format source coverage."""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path
from random import Random

from .corpus import ARMS, canonical_json, digest, file_hash, training_devices, write_json
from .lexicon import BANK, SyntheticTokenizer, resolve
from .rse import Expander
from .synthetic import ROLE_NAMES, rule_library, split_motifs


def build(base: Path, output: Path, *, examples_per_role: int, seed: int) -> dict:
    source_manifest = json.loads((base / 'manifest.json').read_text())
    for filename, checksum in source_manifest['files_sha256'].items():
        if file_hash(base / filename) != checksum:
            raise ValueError(f'locked training snapshot has changed: {filename}')
    config = json.loads((base / 'configuration.json').read_text())
    if not 1 <= examples_per_role <= config['training_devices']:
        raise ValueError('invalid shared exposure count')
    tokenizer = SyntheticTokenizer(tuple(json.loads((base / 'tokenizer.json').read_text())['vocabulary']))
    encoder = Expander(BANK, tokenizer.encode, resolve, tokenizer.markers)
    library = rule_library(config['rule_seed'])
    motifs = split_motifs(config['motif_split_seed'], config['motifs_per_reserved_split'])
    devices = training_devices(motifs['train'], config['training_devices'], config['training_rewires'], config['training_seed'])
    rng = Random(seed)
    added = Counter()
    lengths = {arm: Counter() for arm in ARMS}
    out_f = output / 'pretraining.jsonl'
    with out_f.open('x') as handle:
        for line in (base / 'pretraining.jsonl').read_text().splitlines():
            source = json.loads(line)
            if 'Changed output' in source['source']:
                raise AssertionError('diagnosis content unexpectedly entered pretraining')
            if source['id'].startswith('device-'):
                index = int(source['id'].split('-')[1])
                if source['source'] != devices[index].observation(library):
                    raise ValueError('device replay does not match the original audited prefix')
            handle.write(line + '\n')
            for arm, tokens in source['arms'].items():
                lengths[arm][len(tokens)] += 1
        for role in ('a', 'b', 'root'):
            for index, apparatus in enumerate(rng.sample(devices, examples_per_role)):
                state = apparatus.state(library)
                if role == 'root':
                    description = apparatus.describe().rsplit(' The queried value is ', maxsplit=1)[0]
                    text = (f'{description} The {ROLE_NAMES["a"]} stage. The queried value is '
                            f'{ROLE_NAMES["root"]}: {state["root"]}.')
                else:
                    text = apparatus.observation(library, query=role)
                if apparatus.motif not in motifs['train']:
                    raise AssertionError('shared source exposure includes a reserved motif')
                selection = encoder.select(text, depth=0, budget=0, context=config['context'])
                tokens = selection.serialize(())
                record = {'id': f'shared-factual-{role}-{index}', 'source': text, 'arms': dict.fromkeys(ARMS, tokens)}
                handle.write(canonical_json(record) + '\n')
                added[role] += 1
                for table in lengths.values():
                    table[len(tokens)] += 1
    for name in source_manifest['files_sha256']:
        if name not in {'configuration.json', 'pretraining.jsonl', 'corpus-statistics.json'}:
            (output / name).write_bytes((base / name).read_bytes())
    config.update(calibration='shared positional observations', calibration_seed=seed, calibration_examples_per_role=examples_per_role)
    write_json(output / 'configuration.json', config)
    report = {'phase': 'synthetic development', 'shared_train_only_documents': dict(added),
              'original_corpus_sha256': file_hash(base / 'manifest.json'),
              'arms': {arm: {'documents': sum(counts.values()), 'tokens': sum(n * count for n, count in counts.items()),
                             'length_counts': dict(counts)} for arm, counts in lengths.items()}}
    write_json(output / 'corpus-statistics.json', report)
    manifest = {'schema_version': 1, 'source_manifest_sha256': report['original_corpus_sha256'],
                'primary_config_sha256': digest(config), 'files_sha256': {p.name: file_hash(p) for p in sorted(output.iterdir())},
                'build_module_sha256': file_hash(Path(__file__))}
    write_json(output / 'manifest.json', manifest)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--examples-per-role', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=781211)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.calibration-', dir=args.output.parent) as temporary:
        output = Path(temporary) / 'payload'
        output.mkdir()
        results = build(args.source, output, examples_per_role=args.examples_per_role, seed=args.seed)
        output.rename(args.output)
    print(json.dumps(results['shared_train_only_documents'], indent=2))


if __name__ == '__main__':
    main()
