"""Compare padding on the same Stage II-B optimizer groups."""

import argparse
import json
import time
from pathlib import Path

from transformers import BertConfig, GPT2Config, LlamaConfig

from .stage_ii_b_bank import digest
from .stage_ii_b_cost import DenseCost
from .stage_ii_b_objective import select_view
from .stage_ii_b_replicas import masked_example
from .stage_ii_b_train import accumulation_stream, batch_training_operations, batches, limited_batches, open_examples, plan_token_horizon


CONFIG = {'gpt2': GPT2Config, 'bert': BertConfig, 'smollm2': LlamaConfig}


def audit(args) -> dict:
    started = time.perf_counter()
    marker = json.loads(args.bank.read_text())['marker_ids'][0]
    offsets = open_examples(args.data, {'O', 'T'})
    config = CONFIG[args.architecture].from_json_file(args.config)
    config.vocab_size = marker + 5
    cost = DenseCost.from_config(args.architecture, config)
    bert = args.architecture == 'bert'
    result = {}
    for policy in ('O', 'T'):
        def targets(epoch, ids, meta):
            if not bert:
                return len(ids)
            _, labels = masked_example(policy, ids, meta, epoch=epoch, seed=args.seed, record_marker=marker)
            return sum(value != -100 for value in labels)

        batch_args = (args.data, offsets, policy, args.seed, args.batch)
        steps, tail, emitted = plan_token_horizon(batches(*batch_args), args.tokens)

        def stream(bucket):
            data = limited_batches(batches(*batch_args), steps, tail)
            return accumulation_stream(data, args.scored_group, args.batch, targets, length_bucket=bucket)

        counts = {
            name: {key: 0 for key in ('groups', 'examples', 'scored_targets', 'padded_query_positions',
                                      'base_forward', 'hybrid_extra_forward', 'hybrid_backward', 'teacher_targets')}
            for name in ('source_order', 'length_bucket')
        }
        for (ordinary, before_count), (repacked, after_count) in zip(stream(False), stream(True), strict=True):
            def matches(group):
                return sorted((epoch, meta['id']) for epoch, docs in group for _, meta in docs)

            if before_count != after_count or matches(ordinary) != matches(repacked):
                raise ValueError('repacking changed the documents in an optimizer update')
            for key, block in zip(counts, (ordinary, repacked), strict=True):
                totals = counts[key]
                totals['groups'] += 1
                totals['examples'] += sum(len(docs) for _, docs in block)
                totals['scored_targets'] += before_count
                totals['padded_query_positions'] += sum(
                    (max(len(ids) for ids, _ in docs) + int(bert)) * len(docs) for _, docs in block)
                for estimates in batch_training_operations(block, cost, args, marker):
                    totals['base_forward'] += estimates['base_forward']
                    totals['hybrid_backward'] += estimates['backward']
                    totals['hybrid_extra_forward'] += sum(estimates[key] for key in (
                        'prefix_forward', 'target_forward', 'predictor_forward'))
                # Each target encoder row processes the same span length on either schedule.
                totals['teacher_targets'] += sum(
                    select_view(ids, info, marker, epoch=epoch, seed=args.seed, length=args.span,
                                source_only=args.source_only) is not None
                    for epoch, docs in block for ids, info in docs)
        if counts['source_order']['teacher_targets'] != counts['length_bucket']['teacher_targets']:
            raise ValueError('repacking changed available teacher targets')
        result[policy] = {'realized_emitted_tokens': emitted, **counts}
    return {'scope': 'Natural-text packing replay with fixed optimizer groups and matched document membership',
            'seed': args.seed, 'model_architecture': args.architecture, 'microbatch_documents': args.batch,
            'scored_target_group_cap': args.scored_group, 'input_data_sha256': digest(args.data),
            'model_config_sha256': digest(args.config), 'policies': result,
            'seconds': time.perf_counter() - started}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('architecture', choices=CONFIG)
    parser.add_argument('config', type=Path)
    parser.add_argument('bank', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--tokens', type=int, default=1_000_000)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--scored-group', type=int, default=32_768)
    parser.add_argument('--seed', type=int, default=42)
    parser.set_defaults(span=16, objective='hybrid', prediction_weight=.1,
                        variance_weight=0., source_only=False, match_control_views=False)
    args = parser.parse_args()
    if min(args.tokens, args.batch, args.scored_group) < 1 or args.output.exists():
        parser.error('positive packing sizes and a fresh output path required')
    result = audit(args)
    with args.output.open('x') as file:
        json.dump(result, file, indent=2)
        file.write('\n')


if __name__ == '__main__':
    main()
