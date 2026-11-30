"""Stage II-A design, split isolation and public transcript encoding."""

import argparse
import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from random import Random

from .masked_exposure import Layout, Transcript, draw_pair, ideal_curve


@dataclass(frozen=True, slots=True)
class Target:
    name: str
    panel: str
    q: int
    n: int
    weights: tuple[Fraction, ...]
    budgets: tuple[int, ...]
    layouts: tuple[Layout, Layout]

    def ideal(self) -> tuple[dict[int, Fraction], dict[int, Fraction]]:
        first, second = self.layouts
        return (ideal_curve(first, self.q, self.n, self.weights, self.budgets),
                ideal_curve(second, self.q, self.n, self.weights, self.budgets))


def rng_for(root: int, *keys: str) -> Random:
    message = json.dumps([root, *keys], separators=(',', ':')).encode()
    return Random(int.from_bytes(hashlib.sha256(message).digest(), byteorder='big'))


def read_panel(path: Path) -> tuple[int, tuple[Target, ...]]:
    design = json.loads(path.read_text())
    targets = []
    for row in design['targets']:
        d = row['d']
        counts = tuple(row.get('share_counts', [2] * d))
        if not counts or len(counts) != d or min(counts) < 1:
            raise ValueError('each mechanism needs a declared share count')
        count = sum(counts)
        width = row['width']
        if 'layout_seeds' in row:
            tags = [(i, j) for i, size in enumerate(counts) for j in range(size)]
            positions = []
            for seed in row['layout_seeds']:
                permutation = tags.copy()
                rng_for(seed, 'layout').shuffle(permutation)
                positions.append(tuple(permutation))
        else:
            raw = design['layouts'][row['layout_pair']]
            positions = [tuple(None if tag is None else tuple(tag) for tag in layout)
                         for layout in raw]
        if len(positions) != 2 or len(positions[0]) != len(positions[1]):
            raise ValueError('paired layouts must have identical document lengths')
        if len(positions[0]) < count:
            raise ValueError('layouts are shorter than their share count')
        budgets = tuple(row['budgets'])
        if not budgets or budgets[0] != 0 or tuple(sorted(set(budgets))) != budgets:
            raise ValueError('label budgets must be unique, increasing and begin at zero')
        weights = tuple(Fraction(w) for w in row.get('weights', [f'1/{d}'] * d))
        first, second = (Layout(layout, counts, width) for layout in positions)
        targets.append(Target(row['name'], row['panel'], row['q'], row['n'], weights,
                              budgets, (first, second)))
    if not targets or len({target.name for target in targets}) != len(targets):
        raise ValueError('panel must contain unique targets')
    return design['root_seed'], tuple(targets)


@dataclass(frozen=True, slots=True)
class WorldPair:
    library: tuple[int, ...]
    transcripts: tuple[Transcript, Transcript]


def worlds(target: Target, root: int, split: str, count: int, *, block: int = 0
           ) -> Iterator[WorldPair]:
    if split not in {'train', 'development', 'audit', 'test'} or count < 0:
        raise ValueError('unknown split or negative library count')
    streams = [rng_for(root, target.name, split, str(block), role)
               for role in ('library', 'mask', 'exposure')]
    for _ in range(count):
        library, first, second = draw_pair(*target.layouts, target.q, target.n,
                                           library_rng=streams[0], mask_rng=streams[1],
                                           exposure_rng=streams[2])
        yield WorldPair(library, (first, second))


@dataclass(frozen=True, slots=True)
class PublicEncoding:
    """Encode every displayed value and its public tag, with a terminal readout token."""

    q: int
    start_count: int
    share_counts: tuple[int, ...]

    @property
    def vocabulary(self) -> int:
        return self.q + 3 + self.start_count + sum(self.share_counts)

    def encode(self, layout: Layout, transcript: Transcript) -> tuple[int, ...]:
        if (layout.start_count != self.start_count or layout.share_counts != self.share_counts):
            raise ValueError('layout does not match the public token vocabulary')
        offsets = []
        start_offset = self.q + 3
        share_offset = start_offset + self.start_count
        for count in self.share_counts:
            offsets.append(share_offset)
            share_offset += count
        # 0 = readout, 1 = BOS, 2 = padding inside a public window.
        tokens = [1]
        for obs in transcript:
            tokens.append(start_offset + obs.start)
            for tag, value in zip(layout.visible(obs.start), obs.values, strict=True):
                if tag is None and value is None:
                    tokens.extend((2, 2))
                    continue
                if tag is None or value is None or not 0 <= value < self.q:
                    raise ValueError('invalid observed token')
                i, j = tag
                tokens.extend((offsets[i] + j, 3 + value))
        tokens.append(0)
        return tuple(tokens)


def reference_report(targets: tuple[Target, ...]) -> dict:
    entries = {}
    for target in targets:
        first, second = target.ideal()
        entries[target.name] = {
            'panel': target.panel,
            'first': {k: str(value) for k, value in first.items()},
            'second': {k: str(value) for k, value in second.items()},
            'gap': {k: str(first[k] - second[k]) for k in first},
        }
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('design', type=Path)
    args = parser.parse_args()
    _, targets = read_panel(args.design)
    print(json.dumps(reference_report(targets), indent=2))


if __name__ == '__main__':
    main()
