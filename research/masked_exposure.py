"""Stage II-A reference for the finite public additive-share experiment."""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import isclose, isfinite
from random import Random

Share = tuple[int, int]
Summary = tuple[int | None, ...]
Scores = tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class Layout:
    """A tagged share at each occupied position, and None at public padding."""

    positions: tuple[Share | None, ...]
    share_counts: tuple[int, ...]
    width: int

    def __post_init__(self) -> None:
        expected = {(i, j) for i, count in enumerate(self.share_counts) for j in range(count)}
        actual = [share for share in self.positions if share is not None]
        if (not self.share_counts or min(self.share_counts) < 1 or self.width < 1
                or len(actual) != len(expected) or set(actual) != expected):
            raise ValueError('layout requires exactly one position per share and a positive window')

    @property
    def window(self) -> int:
        return min(self.width, len(self.positions))

    @property
    def start_count(self) -> int:
        return len(self.positions) - self.window + 1

    def visible(self, start: int) -> tuple[Share | None, ...]:
        if not 0 <= start < self.start_count:
            raise ValueError('window start outside the public law')
        return self.positions[start:start + self.window]

    def recovered_masks(self) -> tuple[int, ...]:
        masks = []
        for start in range(self.start_count):
            counts = Counter(share[0] for share in self.visible(start) if share is not None)
            masks.append(sum(1 << i for i, count in counts.items() if count == self.share_counts[i]))
        return tuple(masks)


@dataclass(frozen=True, slots=True)
class Observation:
    start: int
    values: tuple[int | None, ...]


Transcript = tuple[Observation, ...]


def observe(layout: Layout, q: int, library: Sequence[int], starts: Sequence[int],
            masks: Sequence[Sequence[Sequence[int]]]) -> Transcript:
    """Expose tagged positions using a different mask vector on each draw."""
    if (q < 2 or len(library) != len(layout.share_counts)
            or any(not 0 <= value < q for value in library) or len(starts) != len(masks)):
        raise ValueError('invalid alphabet, library or observation count')
    transcript = []
    for start, draw_masks in zip(starts, masks, strict=True):
        if len(draw_masks) != len(library):
            raise ValueError('mask vector has the wrong dimension')
        shares = []
        for secret, count, ordinary in zip(library, layout.share_counts, draw_masks, strict=True):
            if len(ordinary) != count - 1 or any(not 0 <= value < q for value in ordinary):
                raise ValueError('incorrect masks for a mechanism')
            shares.append((*ordinary, (secret - sum(ordinary)) % q))
        transcript.append(Observation(start, tuple(
            None if tag is None else shares[tag[0]][tag[1]] for tag in layout.visible(start)
        )))
    return tuple(transcript)


def draw_pair(first: Layout, second: Layout, q: int, n: int, *,
              library_rng: Random, mask_rng: Random, exposure_rng: Random
              ) -> tuple[tuple[int, ...], Transcript, Transcript]:
    """Share the library and masks across layouts, preserving both marginal laws."""
    if (first.share_counts != second.share_counts or first.start_count != second.start_count
            or q < 2 or n < 0):
        raise ValueError('paired layouts require common shares and public start law')
    library = tuple(library_rng.randrange(q) for _ in first.share_counts)
    starts = tuple(exposure_rng.randrange(first.start_count) for _ in range(n))
    masks = tuple(tuple(tuple(mask_rng.randrange(q) for _ in range(count - 1))
                        for count in first.share_counts) for _ in starts)
    return library, observe(first, q, library, starts, masks), observe(second, q, library, starts, masks)


def recover(layout: Layout, q: int, transcript: Transcript) -> Summary:
    """Recover a coordinate only when one draw shows all of its shares."""
    if q < 2:
        raise ValueError('alphabet must contain at least two values')
    summary: list[int | None] = [None] * len(layout.share_counts)
    for obs in transcript:
        shares: dict[int, list[int]] = {}
        for tag, value in zip(layout.visible(obs.start), obs.values, strict=True):
            if tag is None and value is None:
                continue
            if tag is None or value is None or not 0 <= value < q:
                raise ValueError('transcript does not match its public window')
            shares.setdefault(tag[0], []).append(value)
        for i, values in shares.items():
            if len(values) == layout.share_counts[i]:
                recovered = sum(values) % q
                if summary[i] is not None and summary[i] != recovered:
                    raise ValueError('inconsistent full exposures')
                summary[i] = recovered
    return tuple(summary)


def recovered_counts(layout: Layout, n: int) -> dict[int, int]:
    """Count recovered sets over all IID start sequences using an exact union DP."""
    if n < 0:
        raise ValueError('observation count must be nonnegative')
    outcomes = Counter(layout.recovered_masks())
    counts = {0: 1}
    for _ in range(n):
        step: Counter[int] = Counter()
        for previous, sequences in counts.items():
            for mask, starts in outcomes.items():
                step[previous | mask] += sequences * starts
        counts = dict(step)
    return counts


def ideal_curve(layout: Layout, q: int, n: int, weights: Sequence[Fraction],
                budgets: Sequence[int]) -> dict[int, Fraction]:
    """Average weighted optimal accuracy over the joint recovered-set law."""
    weights = tuple(map(Fraction, weights))
    if (q < 2 or len(weights) != len(layout.share_counts) or min(weights) < 0
            or sum(weights) != 1 or any(k < 0 for k in budgets)):
        raise ValueError('invalid alphabet, task weights or label budgets')
    descending = sorted(range(len(weights)), key=lambda i: (-weights[i], i))
    weighted_coverage = dict.fromkeys(budgets, Fraction())
    for mask, count in recovered_counts(layout, n).items():
        covered = sum(weights[i] for i in descending if mask & (1 << i))
        uncovered = [weights[i] for i in descending if not mask & (1 << i)]
        cumulative = [covered]
        for weight in uncovered:
            cumulative.append(cumulative[-1] + weight)
        for k in weighted_coverage:
            weighted_coverage[k] += count * cumulative[min(k, len(uncovered))]
    return {k: Fraction(1, q) + Fraction(q - 1, q) * total / layout.start_count**n
            for k, total in weighted_coverage.items()}


def posterior(summary: Summary, q: int) -> Scores:
    return tuple(tuple(1 / q if secret is None else float(y == secret) for y in range(q))
                 for secret in summary)


def argmax(scores: Sequence[float]) -> int:
    # max returns the first item at a tie. The alphabet is ordered 0, ..., q-1.
    return max(range(len(scores)), key=scores.__getitem__)


def decode(scores: Scores) -> Summary:
    """Nearest uniform or one-hot code, breaking ties in favor of uniform."""
    if not scores:
        raise ValueError('decoder requires scores for at least one coordinate')
    q = len(scores[0])
    decoded = []
    for row in scores:
        if (q < 2 or len(row) != q or any(not isfinite(p) or not 0 <= p <= 1 for p in row)
                or not isclose(sum(row), 1, rel_tol=1e-6, abs_tol=1e-6)):
            raise ValueError('scores must be simplex-valued on a common alphabet')
        y = argmax(row)
        # Compare squared distances after canceling the common squared norm.
        decoded.append(y if 2 * row[y] > 1 + 1 / q else None)
    return tuple(decoded)


@dataclass(frozen=True, slots=True)
class QueryRun:
    history: tuple[tuple[int, int], ...]
    predictions: tuple[int, ...]


def topk_run(summary: Summary, weights: Sequence[Fraction], k: int,
             ask: Callable[[int], int], *, fallback: int = 0) -> QueryRun:
    """Execute Lean's query-plan semantics before a fresh query is drawn."""
    if len(summary) != len(weights) or k < 0 or not 0 <= fallback < len(summary):
        raise ValueError('invalid task, budget or fallback')
    unknown = sorted((i for i, value in enumerate(summary) if value is None),
                     key=lambda i: (-weights[i], i))
    indices = unknown[:k] + [fallback] * max(0, k - len(unknown))
    history = tuple((i, ask(i)) for i in indices)
    remembered = dict(history)
    predictions = tuple(remembered.get(i, 0) if value is None else value
                        for i, value in enumerate(summary))
    return QueryRun(history, predictions)
