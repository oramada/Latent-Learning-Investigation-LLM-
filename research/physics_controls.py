"""Development-only diagnosis panel that controls for outcome-change direction."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace
from decimal import Decimal
from itertools import combinations
from pathlib import Path
from random import Random

from .corpus import canonical_json, file_hash, write_json
from .natural import DEV_LAYOUTS, DEV_STYLES, serialize_diagnosis
from .physics import (DISTANCE_TOLERANCE, SPEED_TOLERANCE, SETTINGS, Adjustment, Apparatus, Diagnosis,
                      _show, configuration_space, distinguishable, kinematic_reference, outcome)


def direction(base: tuple[Decimal, Decimal], alternative: tuple[Decimal, Decimal]) -> tuple[int, int]:
    changes = tuple(Decimal(_show(value)) - Decimal(_show(factual)) for value, factual in zip(alternative, base))
    return tuple(int(delta > tolerance) - int(delta < -tolerance)
                 for delta, tolerance in zip(changes, (SPEED_TOLERANCE, DISTANCE_TOLERANCE)))


def direction_matched(apparatus: Apparatus, style: str, rng: Random) -> Diagnosis | None:
    factual = outcome(apparatus)
    by_direction = defaultdict(list)
    for field in apparatus.fields:
        for setting in SETTINGS[field]:
            if setting == getattr(apparatus, field):
                continue
            adjusted = replace(apparatus, **{field: setting})
            result = outcome(adjusted)
            if result != kinematic_reference(adjusted):
                raise AssertionError('reference methods disagree')
            if distinguishable(factual, result):
                by_direction[direction(factual, result)].append((Adjustment(field, setting), result))
    choices = []
    for candidates in by_direction.values():
        choices.extend(triple for triple in combinations(candidates, 3)
                       if len({change.field for change, _ in triple}) == 3
                       and all(distinguishable(a[1], b[1]) for a, b in combinations(triple, 2)))
    if not choices:
        return None
    triple = list(rng.choice(choices))
    winner, result = rng.choice(triple)
    rng.shuffle(triple)
    adjustments = tuple(item[0] for item in triple)
    return Diagnosis(apparatus, style, factual, result, adjustments, adjustments.index(winner))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    manifest = json.loads((args.corpus / 'manifest.json').read_text())
    if file_hash(args.corpus / 'tokenizer.json') != manifest['files_sha256']['tokenizer.json']:
        raise ValueError('changed development tokenizer')
    devices = list(configuration_space(DEV_LAYOUTS))
    rng = Random(382449)
    rng.shuffle(devices)
    counter = Counter()
    selected = []
    for device in devices:
        case = direction_matched(device, rng.choice(DEV_STYLES), rng)
        counter['examined'] += 1
        if case is None:
            counter['matched_triples_unavailable'] += 1
        else:
            selected.append(case)
    if len(selected) < 240:
        raise ValueError('direction matching yields insufficient data for this development diagnostic')
    args.output.mkdir(parents=True, exist_ok=False)
    files = {}
    parts = ('labels', 'validation', 'audit')
    cuts = (0, len(selected) // 2, 3 * len(selected) // 4, len(selected))
    for index, name in enumerate(parts):
        path = args.output / f'development-{name}.jsonl'
        with path.open('x') as out:
            for j in range(cuts[index], cuts[index + 1]):
                out.write(canonical_json({'id': f'physics-direction-development-{j}', 'case': serialize_diagnosis(selected[j]),
                                          'rewired': None}) + '\n')
        files[path.name] = file_hash(path)
        counter[name] = cuts[index + 1] - cuts[index]
    (args.output / 'tokenizer.json').write_bytes((args.corpus / 'tokenizer.json').read_bytes())
    write_json(args.output / 'manifest.json', {'purpose': 'development-only shortcut diagnostic',
                                              'corpus_sha256': file_hash(args.corpus / 'manifest.json'),
                                              'files_sha256': files, 'counts': dict(counter)})
    print(json.dumps(counter, indent=2))


if __name__ == '__main__':
    main()
