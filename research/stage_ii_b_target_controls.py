"""Plan matched latent targets without adding encoder passes."""

import json
from collections import Counter
from dataclasses import dataclass
from random import Random

from .stage_ii_b_objective import View, select_view


SHUFFLED = 'hybrid-shuffled'
PERMUTED = 'hybrid-token-permuted'
TARGET_CONTROLS = (SHUFFLED, PERMUTED)


@dataclass(slots=True)
class ViewBatch:
    views: tuple[View | None, ...]
    teacher_targets: list[list[int]]


def shuffled_targets(document_ids: list[str], spans: list[list[int]], rng: Random) -> list[list[int]]:
    count = len(document_ids)
    largest = max(Counter(document_ids).values(), default=0)
    if len(spans) != count or not 1 <= largest <= count // 2:
        raise ValueError('whole-span shuffling requires a cross-document permutation')
    groups = sorted(set(document_ids))
    rng.shuffle(groups)
    ranks = {doc: i for i, doc in enumerate(groups)}
    order = list(range(count))
    rng.shuffle(order)
    order.sort(key=lambda i: ranks[document_ids[i]])
    output = [None] * count
    for recipient, donor in zip(order, order[largest:] + order[:largest], strict=True):
        output[recipient] = spans[donor]
    return output


def permuted_tokens(spans: list[list[int]], rng: Random) -> list[list[int]]:
    if not spans:
        return []
    width = len(spans[0])
    if not width or any(len(span) != width for span in spans):
        raise ValueError('token permutation requires nonempty spans of equal length')
    tokens = [token for span in spans for token in span]
    rng.shuffle(tokens)
    return [tokens[i:i + width] for i in range(0, len(tokens), width)]


def plan_views(microbatches, args, record_marker: int, step: int, *, active: bool) -> list[ViewBatch]:
    slices = []
    spans = []
    document_ids = []
    for epoch, examples in microbatches:
        views = tuple(select_view(ids, meta, record_marker, epoch=epoch, seed=args.seed, length=args.span,
                                  source_only=args.source_only) for ids, meta in examples)
        first = len(spans)
        if active:
            for (ids, meta), view in zip(examples, views, strict=True):
                if view is not None:
                    spans.append(ids[view.start:view.start + view.length])
                    document_ids.append(meta['id'])
        slices.append((views, first, len(spans)))
    if not spans or (args.match_control_views or args.objective == SHUFFLED) and len(spans) < 2:
        return [ViewBatch(views, []) for views, _, _ in slices]
    rng = Random(f'latent-target-control/{args.seed}/{step}')
    if args.objective == SHUFFLED:
        spans = shuffled_targets(document_ids, spans, rng)
    elif args.objective == PERMUTED:
        spans = permuted_tokens(spans, rng)
    return [ViewBatch(views, spans[first:end]) for views, first, end in slices]


def update_teacher_digest(digest, epoch: int, examples, batch: ViewBatch) -> None:
    if not batch.teacher_targets:
        return
    identifiers = [meta['id'] for (_, meta), view in zip(examples, batch.views, strict=True)
                   if view is not None]
    for doc, targets in zip(identifiers, batch.teacher_targets, strict=True):
        digest.update(json.dumps((epoch, doc, targets), separators=(',', ':')).encode() + b'\n')
