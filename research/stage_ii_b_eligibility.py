"""Measure common training-document eligibility for Stage II-B contrast plans."""

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from .stage_ii_b_corpus import POLICIES


CONTRASTS = {
    'primary_OT': ('O', 'T'),
    'subtree_restatement_TR': ('T', 'R'),
    'canonical_recursion_direct_CD': ('C', 'D'),
    'subtree_level_TL': ('T', 'L'),
    'organizer_subtree_PT': ('P', 'T'),
    'all_seven_policies': POLICIES,
}


def audit(release: Path) -> dict:
    started = time.monotonic()
    training = json.loads((release / 'manifest.json').read_text())['splits']['train']
    overall = Counter()
    source_examples = Counter()
    eligible = {name: defaultdict(Counter) for name in CONTRASTS}
    eligible_ids = {name: hashlib.sha256() for name in CONTRASTS}
    digest = hashlib.sha256()
    with (release / 'train.jsonl').open('rb') as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            metadata = row['sidecar']
            source = metadata['source']
            source_tokens = metadata['source_tokens']
            source_examples[source] += 1
            overall.update(examples=1, source_tokens=source_tokens)
            emitted = {policy: len(tokens) + 1 for policy, tokens in row['token_ids'].items()}
            for name, policies in CONTRASTS.items():
                if not all(policy in emitted for policy in policies):
                    continue
                lengths = {emitted[policy] for policy in policies if policy != 'O'}
                if len(lengths) > 1:
                    raise ValueError(f'{name} has unequal expanded lengths for {metadata["id"]}')
                counts = eligible[name][source]
                counts.update(examples=1, source_tokens=source_tokens)
                counts.update({f'{policy}_emitted_tokens': emitted[policy] for policy in policies})
                eligible_ids[name].update((metadata['id'] + '\n').encode())

    if digest.hexdigest() != training['sha256'] or not overall['examples']:
        raise ValueError('training release is empty or differs from its manifest')
    if any(count != training['counts'][key] for key, count in overall.items()):
        raise ValueError('training counts differ from the manifest')

    contrasts = {}
    for name, policies in CONTRASTS.items():
        by_source = eligible[name]
        pooled = sum(by_source.values(), Counter())
        contrasts[name] = {
            'policies': policies,
            'pooled': dict(pooled),
            'eligible_fraction': pooled['examples'] / overall['examples'],
            'eligible_id_sha256': eligible_ids[name].hexdigest(),
            'by_source': {
                source: {**by_source[source], 'eligibility_fraction': by_source[source]['examples'] / examples}
                for source, examples in source_examples.items()
            },
        }
    return {
        'scope': 'Common-document eligibility of prospective Stage II-B contrasts on the verified development release. No confirmation cells or held-out questions are registered here.',
        'training_release_sha256': digest.hexdigest(),
        'overall': dict(overall),
        'contrasts': contrasts,
        'wall_seconds': time.monotonic() - started,
        'counting': 'Emitted counts include one BOS per document, as in the trainer, and the EOS already present in each serialized token sequence.',
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('release', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('the output must be a fresh file')
    result = audit(args.release)
    with args.output.open('x') as file:
        json.dump(result, file, indent=2)
        file.write('\n')


if __name__ == '__main__':
    main()
