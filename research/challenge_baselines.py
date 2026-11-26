"""Deterministic token-distance bandwidth control for a frozen record graph."""

from collections import deque

from .organization import Accessibility, Layout, lexical_dependencies


def bandwidth_layout(scorer: Accessibility) -> Layout:
    """Choose a degree-ordered BFS layout by maximum linked-block span.

    Try each start and its reversed traversal. Use total linked span and then
    lexical order to resolve ties. Only frozen links and block lengths enter.
    """
    neighbors = {sense: set() for sense in scorer.lengths}
    edges = {tuple(sorted(edge.senses)) for edge in lexical_dependencies(scorer.selection)}
    for left, right in edges:
        if left != right:
            neighbors[left].add(right)
            neighbors[right].add(left)
    baseline_order = sorted(neighbors, key=lambda sense: (len(neighbors[sense]), sense))
    rank = {sense: i for i, sense in enumerate(baseline_order)}

    def traverse(first: str) -> Layout:
        remaining = set(neighbors)
        output = []
        for source in (first, *baseline_order):
            if source not in remaining:
                continue
            remaining.remove(source)
            queue = deque([source])
            while queue:
                current = queue.popleft()
                output.append(current)
                for neighbor in sorted(neighbors[current] & remaining, key=rank.__getitem__):
                    remaining.remove(neighbor)
                    queue.append(neighbor)
        return tuple(output)

    def objective(layout: Layout) -> tuple[int, int, Layout]:
        positions = scorer.spans(layout)
        spans = [max(positions[left][1], positions[right][1])
                 - min(positions[left][0], positions[right][0]) + 1 for left, right in edges]
        return max(spans, default=0), sum(spans), layout

    layouts = [traverse(first) for first in baseline_order]
    return min((*layouts, *(row[::-1] for row in layouts)), default=(), key=objective)
