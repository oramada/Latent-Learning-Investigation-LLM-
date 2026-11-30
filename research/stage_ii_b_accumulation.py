"""Plan optimizer updates with a common scored-token target."""

import argparse
import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class Update:
    documents: list[tuple[int, list[int], dict]]
    scored: int


def updates(documents: Iterable[tuple[int, list[int], dict]], target: int,
            score_count: Callable[[int, list[int], dict], int]) -> Iterator[Update]:
    """Make maximal consecutive whole-document batches within a common target."""
    if target < 1:
        raise ValueError('an update must have a positive scored-token target')
    group = []
    scored = 0
    for epoch, tokens, metadata in documents:
        count = score_count(epoch, tokens, metadata)
        if not 0 <= count <= target:
            raise ValueError('an example exceeds the whole-document accumulation target')
        if group and scored + count > target:
            yield Update(group, scored)
            group, scored = [], 0
        group.append((epoch, tokens, metadata))
        scored += count
    if group:
        yield Update(group, scored)


def normalized_microbatch(base_loss, base_scored: int, base_total: int,
                          latent_loss, views: int, views_total: int, weight: float):
    """Preserve the full update means when forwarding documents in microbatches."""
    if not 0 <= base_scored <= base_total or not 0 <= views <= views_total:
        raise ValueError('microbatch denominators do not match the accumulated batch')
    total = base_loss * (base_scored / max(base_total, 1))
    if views:
        total = total + latent_loss * (weight * views / views_total)
    return total


def pilot_budget(data: Path, seed: int, cap: int, target: int) -> dict:
    from .stage_ii_b_bank import digest
    from .stage_ii_b_train import batches, open_examples, plan_token_horizon

    offsets = open_examples(data, {'O', 'T'})
    results = {}
    for policy in ('O', 'T'):
        args = (data, offsets, policy, seed, 16)
        steps, tail, planned = plan_token_horizon(batches(*args), cap)

        def records():
            for step, (epoch, rows) in enumerate(batches(*args), 1):
                for tokens, info in rows if step < steps else rows[:tail]:
                    yield epoch, tokens, info
                if step == steps:
                    break

        sizes = [update.scored for update in updates(records(), target, lambda _, ids, __: len(ids))]
        if min(sizes) < 1:
            raise ValueError('a pilot update has no scored tokens')
        results[policy] = {'emitted_tokens': planned, 'scored_tokens': sum(sizes),
                           'fixed_document_batch_updates': steps, 'planned_accumulated_updates': len(sizes),
                           'full_update_scored_range': [min(sizes[:-1]), max(sizes[:-1])] if len(sizes) > 1 else None,
                           'final_update_scored_tokens': sizes[-1]}
    return {'scope': 'counterfactual accumulation schedule on the fixed GPT-2 pilot streams',
            'seed': seed, 'data_sha256': digest(data), 'scored_token_target': target,
            'cells': results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--tokens', type=int, default=10_000_000)
    parser.add_argument('--target', type=int, default=32768)
    args = parser.parse_args()
    if min(args.tokens, args.target) < 1:
        parser.error('both resource budgets must be positive')
    result = pilot_budget(args.data, args.seed, args.tokens, args.target)
    with args.output.open('x') as file:
        json.dump(result, file, indent=2)
        file.write('\n')
    print(json.dumps(result['cells'], indent=2))


if __name__ == '__main__':
    main()
