"""Exact window accessibility and a deterministic complete-block organizer."""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import permutations
from random import Random
from types import MappingProxyType

from .rse import Selection

Layout = tuple[str, ...]
DEFAULT_WINDOWS = ((32, Fraction(1, 4)), (64, Fraction(1, 4)),
                   (128, Fraction(1, 4)), (256, Fraction(1, 4)))


@dataclass(frozen=True, slots=True)
class Dependency:
    """Whole required blocks plus any independently declared fixed source positions."""

    senses: tuple[str, ...]
    weight: Fraction
    source_positions: tuple[int, ...] = ()


def window_visibility(left: int, right: int, length: int, window: int) -> Fraction:
    if not 0 <= left <= right < length or not 1 <= window <= length:
        raise ValueError('invalid span, document length or window')
    count = max(0, min(left, length - window) - max(0, right - window + 1) + 1)
    return Fraction(count, length - window + 1)


def lexical_dependencies(selection: Selection) -> tuple[Dependency, ...]:
    emitted = {item.record.sense for item in selection.accepted}
    edges = sorted({(item.record.sense, link) for item in selection.accepted
                    for link in item.record.links if link in emitted})
    return tuple(Dependency(edge, Fraction(1, len(edges))) for edge in edges)


class Accessibility:
    def __init__(self, selection: Selection, *, dependencies: Sequence[Dependency] | None = None,
                 windows: Sequence[tuple[int, Fraction]] = DEFAULT_WINDOWS):
        self.selection = selection
        self.lengths = MappingProxyType({item.record.sense: len(item.tokens) for item in selection.accepted})
        self.length = len(selection.source) + selection.auxiliary_tokens + 1
        self.dependencies = tuple(lexical_dependencies(selection) if dependencies is None else dependencies)
        self.windows = tuple((window, Fraction(weight)) for window, weight in windows)
        if (sum(weight for _, weight in self.windows) != 1 or
                any(window < 1 or weight < 0 for window, weight in self.windows)):
            raise ValueError('window sizes must be positive and weights must form a distribution')
        if self.dependencies and sum(Fraction(edge.weight) for edge in self.dependencies) != 1:
            raise ValueError('dependency weights must sum to one')
        for edge in self.dependencies:
            if edge.weight < 0 or not (edge.senses or edge.source_positions):
                raise ValueError('dependencies need positions and nonnegative weights')
            if any(sense not in self.lengths for sense in edge.senses):
                raise ValueError('dependency references a record outside the selection')
            if any(not 0 <= p < len(selection.source) for p in edge.source_positions):
                raise ValueError('fixed dependency position outside the source prefix')

    def spans(self, layout: Sequence[str]) -> dict[str, tuple[int, int]]:
        if len(layout) != len(self.lengths) or set(layout) != self.lengths.keys():
            raise ValueError('layout must be a permutation of all accepted records')
        start = len(self.selection.source)
        positions = {}
        for sense in layout:
            end = start + self.lengths[sense]
            positions[sense] = (start, end - 1)
            start = end
        return positions

    def score(self, layout: Sequence[str]) -> Fraction:
        positions = self.spans(layout)
        total = Fraction()
        for edge in self.dependencies:
            endpoints = [*edge.source_positions, *(p for sense in edge.senses for p in positions[sense])]
            left, right = min(endpoints), max(endpoints)
            total += Fraction(edge.weight) * sum(
                weight * window_visibility(left, right, self.length, min(width, self.length))
                for width, weight in self.windows
            )
        return total

    def degree_bfs(self) -> Layout:
        neighbors = {sense: set() for sense in self.lengths}
        for edge in lexical_dependencies(self.selection):
            source, target = edge.senses
            if source != target:
                neighbors[source].add(target)
                neighbors[target].add(source)
        unvisited = set(neighbors)
        degree_order = sorted(neighbors, key=lambda sense: (len(neighbors[sense]), sense))
        rank = {sense: i for i, sense in enumerate(degree_order)}
        result = []
        for start in degree_order:
            if start not in unvisited:
                continue
            queue = deque([start])
            unvisited.remove(start)
            while queue:
                sense = queue.popleft()
                result.append(sense)
                for neighbor in sorted(neighbors[sense] & unvisited, key=rank.__getitem__):
                    unvisited.remove(neighbor)
                    queue.append(neighbor)
        return tuple(result)

    def baselines(self, seeds: Sequence[int]) -> dict[str, Layout]:
        result = {policy: self.selection.order(policy) for policy in ('tree', 'level', 'canonical')}
        result['degree_bfs'] = self.degree_bfs()
        result['reverse_degree_bfs'] = result['degree_bfs'][::-1]
        for seed in seeds:
            shuffled = list(result['canonical'])
            Random(seed).shuffle(shuffled)
            result[f'random_{seed}'] = tuple(shuffled)
        return result

    def optimize(self, *, seeds: Sequence[int], swap_cap: int) -> 'LayoutResult':
        if swap_cap < 0:
            raise ValueError('swap cap must be nonnegative')
        baselines = self.baselines(seeds)
        initial_scores = {name: self.score(layout) for name, layout in baselines.items()}
        seed_layouts = {baselines[name]: score for name, score in initial_scores.items()}
        # Search starts from the best reference seed. Reverse BFS is a reporting baseline.
        score, layout = min((-initial_scores[name], order) for name, order in baselines.items()
                            if name != 'reverse_degree_bfs')
        score = -score
        steps = 0
        for _ in range(swap_cap):
            best = (-score, layout)
            for index in range(len(layout) - 1):
                neighbor = layout[:index] + (layout[index + 1], layout[index]) + layout[index + 2:]
                candidate = seed_layouts.get(neighbor)
                if candidate is None:
                    candidate = self.score(neighbor)
                if candidate > score:
                    best = min(best, (-candidate, neighbor))
            if -best[0] <= score:
                break
            score, layout = -best[0], best[1]
            steps += 1
        return LayoutResult(layout, score, steps, tuple(initial_scores.items()))

    def exact(self, *, max_records: int = 8) -> tuple[Fraction, Layout]:
        if len(self.lengths) > max_records:
            raise ValueError('selection exceeds exhaustive search limit')
        minus_score, layout = min((-self.score(order), order) for order in permutations(self.lengths))
        return -minus_score, layout


@dataclass(frozen=True, slots=True)
class LayoutResult:
    layout: Layout
    score: Fraction
    swaps: int
    baseline_scores: tuple[tuple[str, Fraction], ...]
