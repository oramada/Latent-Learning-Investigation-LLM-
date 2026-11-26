"""Plan exact common pretraining-token checkpoints without opening evaluation panels."""

import argparse
import json
from collections import Counter
from math import gcd, lcm
from pathlib import Path

from .corpus import file_hash, write_json


def aligned_steps(documents: int, batch: int) -> int:
    if documents < 1 or batch < 1:
        raise ValueError('document and batch counts must be positive')
    return documents // gcd(documents, batch)


def plan(corpus: Path, batch: int, primitive_quota: int, isolated_steps: int, limit: int) -> dict:
    manifest_path = corpus / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    source = corpus / 'pretraining.jsonl'
    if file_hash(source) != manifest['files_sha256'][source.name]:
        raise ValueError('pretraining corpus has changed')
    if batch < 1 or not 0 <= primitive_quota < batch or not 0 <= isolated_steps < limit:
        raise ValueError('invalid batch, quota, or checkpoint range')
    documents = Counter()
    sums = {'primitive': Counter(), 'composed': Counter()}
    length_values = {'primitive': {}, 'composed': {}}
    arm_names = None
    with source.open() as rows:
        for line in rows:
            row = json.loads(line)
            part = 'primitive' if row['id'].startswith('primitive-') else 'composed'
            lengths = {arm: len(ids) for arm, ids in row['arms'].items()}
            if arm_names is None:
                arm_names = set(lengths)
            if set(lengths) != arm_names or 'tree' not in lengths:
                raise ValueError('arms differ between documents')
            if len({length for arm, length in lengths.items() if arm != 'ordinary'}) != 1:
                raise ValueError(f'non-ordinary arms are not token matched: {row["id"]}')
            documents[part] += 1
            sums[part].update(lengths)
            for arm, length in lengths.items():
                length_values[part].setdefault(arm, set()).add(length)
    if isolated_steps:
        if not documents['primitive']:
            raise ValueError('isolated phase without primitive observations')
        if ((isolated_steps * batch) % documents['primitive']
                and any(len(values) != 1 for values in length_values['primitive'].values())):
            raise ValueError('isolated phase is neither constant-length nor complete-epoch aligned')
    if primitive_quota:
        quotas = {'primitive': primitive_quota, 'composed': batch - primitive_quota}
        period = lcm(*(aligned_steps(documents[name], quota) for name, quota in quotas.items()))
        mixed_tokens = {arm: sum(period * quotas[part] // documents[part] * totals[arm]
                                 for part, totals in sums.items()) for arm in arm_names}
    else:
        size = documents.total()
        period = aligned_steps(size, batch)
        mixed_tokens = {arm: period * batch // size * sum(totals[arm] for totals in sums.values()) for arm in arm_names}
    warmup_tokens = {arm: 0 for arm in arm_names}
    if isolated_steps:
        draws = isolated_steps * batch
        for arm in arm_names:
            numerator = draws * sums['primitive'][arm]
            warmup_tokens[arm], remainder = divmod(numerator, documents['primitive'])
            if remainder:
                raise ValueError('nonintegral primitive exposure')
    checkpoints = [{'step': isolated_steps + period * rounds,
                    'emitted_tokens_by_arm': {arm: warmup_tokens[arm] + rounds * mixed_tokens[arm] for arm in arm_names}}
                   for rounds in range(1, 1 + (limit - isolated_steps) // period)]
    return {'manifest_sha256': file_hash(manifest_path), 'batch': batch, 'primitive_per_batch': primitive_quota,
            'primitive_warmup_steps': isolated_steps, 'document_counts': dict(documents), 'mixed_step_period': period,
            'checked_up_to_step': limit, 'common_exposure_checkpoints': checkpoints}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--batch', type=int, required=True)
    parser.add_argument('--primitive-per-batch', type=int, default=0)
    parser.add_argument('--primitive-warmup-steps', type=int, default=0)
    parser.add_argument('--through-step', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    report = plan(args.corpus, args.batch, args.primitive_per_batch, args.primitive_warmup_steps, args.through_step)
    write_json(args.output, report)
    print(json.dumps({'period_steps': report['mixed_step_period'],
                      'checkpoints': len(report['common_exposure_checkpoints'])}))


if __name__ == '__main__':
    main()
