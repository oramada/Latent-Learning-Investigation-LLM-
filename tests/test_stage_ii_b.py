import unittest
from fractions import Fraction
from importlib.util import find_spec
from itertools import combinations
from random import Random
from collections import Counter

from research.rse import Expander, Markers, Record
from research.stage_ii_b_accumulation import normalized_microbatch, updates
from research.stage_ii_b_bank import Resolver, Synset
from research.stage_ii_b_corpus import Excerpt, exact_direct, first_exact_match, materialize, segment
from research.stage_ii_b_release import DuplicateIndex
from research.stage_ii_b_routing_tasks import FAMILIES as ROUTING_FAMILIES
from research.stage_ii_b_routing_tasks import group_rows, simulate_signal
from research.stage_ii_b_tasks import FAMILIES, group_items, qualitative_items, verify_item


class StageTwoCorpusTests(unittest.TestCase):
    def test_accumulation_keeps_whole_documents_and_exact_means(self):
        rows = [(0, list(range(n)), {'id': str(i)}) for i, n in enumerate((3, 2, 4, 1, 5, 1))]
        plan = list(updates(rows, 5, lambda _, ids, __: len(ids)))
        self.assertEqual([update.scored for update in plan], [5, 5, 5, 1])
        self.assertEqual([row for update in plan for row in update.documents], rows)
        a = normalized_microbatch(2.0, 3, 5, 1.0, 1, 4, .5)
        b = normalized_microbatch(4.0, 2, 5, 3.0, 3, 4, .5)
        self.assertAlmostEqual(a + b, (2 * 3 + 4 * 2) / 5 + .5 * (1 + 3 * 3) / 4)

    def test_resolver_disambiguates_and_abstains(self):
        lexicon = {
            'forest': Synset('forest', 'n', ('bank',), 'river stream shore', (), 'test'),
            'money': Synset('money', 'n', ('bank',), 'money finance deposits', (), 'test'),
            'tree': Synset('tree', 'n', ('oak_tree',), 'hardwood', (), 'test'),
        }
        resolver = Resolver(lexicon)
        self.assertEqual(resolver('A river bank beside an oak tree.'), ('forest', 'tree'))
        self.assertEqual(resolver('A bank.'), ())

    def test_segmentation_and_matching(self):
        encode = lambda text: tuple(map(ord, text))
        self.assertEqual(tuple(segment('One. Two. Three.', encode, 10)), ('One. Two.', 'Three.'))
        self.assertEqual(tuple(segment('abcdefg', encode, 3)), ('abc', 'def', 'g'))
        markers = Markers(*range(1000, 1006))
        bank = {
            'left': Record('left', 'the first item', ('child',)),
            'child': Record('child', 'another item here'),
            'right': Record('right', 'the other side'),
        }
        expander = Expander(bank, encode, lambda _: ('left', 'right'), markers)
        rank = lambda _: ('right', 'left', 'child')
        word = 'One animal runs. Its legs move. It travels.'
        source = Excerpt('example', 0, 7, 0, word)
        arms, sidecar = materialize(source, expander, rank, depth=2, budget=100, context=200)
        self.assertEqual(arms['T'][:len(word)], list(encode(word)))
        self.assertEqual(sidecar['orders']['T'], ('left', 'child', 'right'))
        self.assertEqual(sidecar['orders']['L'], ('left', 'right', 'child'))
        self.assertEqual(sorted(arms['T']), sorted(arms['P']))
        self.assertEqual(len(arms['C']), len(arms['D']))
        self.assertIsNone(exact_direct(expander, rank, word, 1, 200))
        for entry in sidecar['restatement_evidence']:
            self.assertTrue(all(s in word for s in entry['verbatim_source_sentences']))

    def test_duplicate_check_preserves_numeric_content(self):
        index = DuplicateIndex()
        self.assertEqual(index.admit('The pressure was 20 kPa.'), (True, ''))
        self.assertEqual(index.admit('The pressure was 20 KPA.'), (False, 'exact_or_empty'))
        self.assertEqual(index.admit('The pressure was 21 kPa.'), (True, ''))

    def test_direct_matching_keeps_the_earliest_exact_ranked_selection(self):
        rng = Random(1039)
        for _ in range(30):
            sizes = [rng.randint(1, 16) for _ in range(7)]
            matches = {}
            for n in range(len(sizes) + 1):
                for indices in combinations(range(len(sizes)), n):
                    total = sum(sizes[i] for i in indices)
                    matches[total] = min(matches.get(total, indices), indices)
            for cost in range(sum(sizes) + 3):
                self.assertEqual(first_exact_match(sizes, cost), matches.get(cost))

    def test_development_intervention_groups_balance_the_candidate_only_control(self):
        for family in FAMILIES:
            a, b = family.gains[:2]
            items = group_items(family, 0, Random(112), Fraction(72), a, b)
            for item in items:
                verify_item(item)
            diagnosis = [item for item in items if item['kind'] == 'transfer']
            expected = {item['options'][item['label']] for item in diagnosis}
            self.assertEqual(len(expected), 3)
            self.assertTrue(all(set(item['options']) == expected for item in diagnosis))

    def test_ordinal_diagnostic_balances_answer_classes(self):
        items = qualitative_items(Random(1))
        for family in FAMILIES:
            for kind, per_answer in (('primitive', 1), ('composition', 3)):
                subset = [row for row in items if row['family'] == family.name and row['kind'] == kind]
                counts = Counter(row['options'][row['label']] for row in subset)
                self.assertEqual(sorted(counts.values()), [per_answer] * 3)
                for row in subset:
                    verify_item(row)

    def test_routing_counterfactuals_fix_outcome_and_candidates(self):
        for family in ROUTING_FAMILIES:
            rows = [row for row in group_rows(family, 0, Random(112)) if row['kind'] == 'transfer']
            self.assertEqual(len({row['question'] for row in rows}), 1)
            self.assertEqual(len({tuple(row['options']) for row in rows}), 1)
            self.assertEqual({row['label'] for row in rows}, {0, 1, 2})
            for row in rows:
                verify_item(row)
                proof = row['reference']
                correct = proof['routing_options'][row['label']]
                self.assertTrue(simulate_signal(proof['routing_edges'], correct, proof['routing_query']))
                self.assertFalse(simulate_signal(proof['routing_edges'][:3], correct, proof['routing_query']))


@unittest.skipUnless(find_spec('scipy') is not None, 'SciPy is needed')
class StageTwoStatisticsTests(unittest.TestCase):
    def test_power_search_returns_first_adequate_block_count(self):
        from research.stage_ii_b_statistics import paired_power, required_blocks

        result = required_blocks(.03, .07, .05, 4, .8, 6, 250)
        self.assertTrue(result['target_attainable'])
        blocks = result['blocks']
        self.assertGreaterEqual(paired_power(blocks, .03, .07, .05, 4), .8)
        self.assertLess(paired_power(blocks - 1, .03, .07, .05, 4), .8)

        self.assertGreater(paired_power(16, .03, .01, .05, 4), .99)
        result = required_blocks(.03, .01, .05, 4, .8, 6, 128)
        self.assertEqual(result['blocks'], 6)

    def test_contrasts_use_one_family_macro_score_per_seed(self):
        from research.stage_ii_b_statistics import simultaneous_intervals

        seeds = ('1', '2', '3')
        plan = {'block_ids': list(seeds), 'cells': ['O', 'T'], 'families': ['x', 'y'],
                'readout_draw_ids': ['a', 'b'], 'alpha': .05, 'equivalence_margin': .02,
                'meaningful_gain': .03,
                'contrasts': {'RSE': {'weights': {'O': -1, 'T': 1}, 'confirmatory': True}}}
        results = {}
        for seed, effect in zip(seeds, (.015, .02, .025), strict=True):
            results[seed] = {'O': {'x': {'a': .2, 'b': .4}, 'y': {'a': .5, 'b': .9}},
                             'T': {'x': {'a': .2, 'b': .4},
                                   'y': {'a': .5 + 2 * effect, 'b': .9 + 2 * effect}}}
        audited = simultaneous_intervals(plan, results)
        self.assertEqual(audited['blocks'], 3)
        self.assertAlmostEqual(audited['contrasts']['RSE']['estimate'], .02)
        del results['3']
        with self.assertRaises(ValueError):
            simultaneous_intervals(plan, results)


@unittest.skipUnless(find_spec('torch') is not None and find_spec('transformers') is not None,
                     'PyTorch and Transformers are needed')
class StageTwoObjectiveTests(unittest.TestCase):
    def test_cost_replay_preserves_the_terminal_partial_update(self):
        from types import SimpleNamespace

        from research.stage_ii_b_cost import DenseCost, update_arithmetic
        from research.stage_ii_b_cost_replay import replay_policy

        plan = {'batch': 2, 'accumulate_scored': 8, 'length_bucket': True}
        cost = DenseCost(8, 1, 32, 768, 0, False)
        arithmetic = {'ntp': update_arithmetic(128, 0)}
        settings = {'ntp': SimpleNamespace(objective='ntp', seed=42, span=16, source_only=False)}
        documents = [
            ([2, 3, 4, 0], {'id': str(i), 'source_tokens': 3, 'source_sentence_starts': []})
            for i in range(4)
        ]
        prefix = [(0, documents[:2]), (0, documents[2:3])]
        capped = replay_policy(
            prefix, 'O', plan, cost, 31, arithmetic, settings, {'equal_emitted': 15}, final_emitted=15,
        )['O-ntp']['equal_emitted']
        self.assertEqual((capped['steps'], capped['units']['emitted_tokens']), (2, 15))

        untruncated = [(0, documents[:2]), (0, documents[2:])]
        matched = replay_policy(
            untruncated, 'O', plan, cost, 31, arithmetic, settings,
            {'equal_estimated_operations': capped['estimated_operation_total']},
        )['O-ntp']['equal_estimated_operations']
        self.assertEqual((matched['steps'], matched['units']['emitted_tokens']), (1, 10))

    def test_grid_cuda_retry_reuses_the_initial_checkpoint(self):
        import sys
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from research.stage_ii_b_grid import run_cell

        script = """
import sys
from pathlib import Path
run = Path(sys.argv[1])
initial = run / 'initial.pt'
if not initial.exists():
    run.mkdir()
    initial.write_text('durable initial state')
    print('CUDA error: out of memory')
    sys.exit(1)
assert sys.argv[2:] == ['--resume-from', str(initial)]
print('completed from the original state')
"""
        with TemporaryDirectory() as tmp, patch('research.stage_ii_b_grid.time.sleep') as delay:
            path = Path(tmp) / 'cell'
            run_cell([sys.executable, '-c', script, str(path)], path, 'cuda', 1)
            delay.assert_called_once_with(60)
            text = path.with_suffix('.log').read_text()
            self.assertIn('CUDA error: out of memory', text)
            self.assertIn('completed from the original state', text)

    def test_label_draws_use_only_the_fixed_fitting_groups(self):
        from research.stage_ii_b_label_curves import draws_for, partitions

        groups = {f'g{i}': [{'id': f'{i}:{j}', 'group': f'g{i}'} for j in range(3)] for i in range(64)}
        fitting, validation, audit = partitions(groups, 8221)
        held = {row['group'] for row in validation + audit}
        self.assertTrue(set(fitting).isdisjoint(held))
        drawn = draws_for(groups, fitting, 32, (11, 17))
        self.assertEqual(len(drawn[11]), 32)
        self.assertEqual(len({row['group'] for row in drawn[11]}), 32)
        self.assertNotEqual(drawn[11], drawn[17])
        self.assertEqual(drawn, draws_for(groups, fitting, 32, (11, 17)))
        self.assertTrue(set(row['group'] for row in drawn[11][:4]).issubset({r['group'] for r in drawn[11][:8]}))

    def test_lexical_screen_separates_exact_and_distributed_overlap(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from research.stage_ii_b_text_overlap import Prompts

        words = [f'word{i}' for i in range(50)]
        row = {'id': 'item', 'context': ' '.join(words), 'question': 'Question?', 'options': ['A', 'B', 'C']}
        with TemporaryDirectory() as folder:
            source = Path(folder) / 'panel.jsonl'
            source.write_text(json.dumps(row) + '\n')
            panel = Prompts(source)
        exact, lexical = panel.hits(row['context'])
        self.assertEqual(len(exact), 1)
        self.assertEqual(exact, lexical)
        every_tenth = ['replaced' if i % 10 == 9 else value for i, value in enumerate(words)]
        exact, lexical = panel.hits(' '.join(every_tenth))
        self.assertFalse(exact)
        self.assertEqual(len(lexical), 1)
        self.assertEqual(panel.hits('an unrelated short phrase'), (set(), set()))

    def test_lexical_control_is_equivariant_to_candidate_order(self):
        from research.stage_ii_b_shortcuts import input_features

        context = 'The Copper relay touches Elm. The Elm connector drives West.'
        question = 'Which relay drives West?'
        options = ['Copper.', 'Iron.', 'Tin.']
        ordinary = input_features(context, question, options)
        reversed_options = input_features(context, question, list(reversed(options)))
        self.assertEqual(ordinary, list(reversed(reversed_options)))
        self.assertNotEqual(ordinary[0], ordinary[2])

    def test_routed_oracle_reproduces_the_original_composition(self):
        from research.stage_ii_b_routed_eval import compose, extraction_plan, oracle

        for family in ROUTING_FAMILIES:
            rows = group_rows(family, 0, Random(7312))
            row = next(item for item in rows if item['kind'] == 'composition')
            probes, relays, outputs = extraction_plan(row)
            self.assertEqual(len(probes), 4)
            self.assertTrue(all('label' not in item and 'reference' not in item for item in probes))
            direct, mixture, weights = compose(*oracle(row, relays, outputs))
            self.assertEqual(direct, row['label'])
            self.assertEqual(mixture, row['label'])
            self.assertAlmostEqual(sum(weights), 1.)

    def test_paired_crossings_distinguish_nonattainment_from_last_grid_crossings(self):
        from research.stage_ii_b_statistics import paired_crossings

        plan = {'resource_unit': 'fitting labels per family', 'resource_grid': [8, 16, 32],
                'cells': ['left', 'right'], 'block_ids': ['a', 'b'], 'readout_draw_ids': ['i', 'j'],
                'accuracy_target': .6, 'alpha': .05}
        observations = {
            'a': {'left': {'i': [.7, .4, .5], 'j': [.4, .4, .7]},
                  'right': {'i': [.4, .5, .5], 'j': [.4, .7, .5]}},
            'b': {'left': {'i': [.4, .4, .7], 'j': [.4, .4, .5]},
                  'right': {'i': [.7, .4, .5], 'j': [.4, .4, .7]}},
        }
        result = paired_crossings(plan, observations)
        self.assertEqual(result['block_capped_differences'], {'a': -4, 'b': 12})
        self.assertEqual(result['mean_capped_difference'], 4)
        self.assertEqual(result['observed_attainment_frequency'], {'left': .75, 'right': .75})
        self.assertIsNotNone(result['interval'])
        at_cap = result['first_crossings']['a']['left']['j']
        censored = result['first_crossings']['a']['right']['i']
        self.assertEqual(at_cap, {'first_crossing': 32, 'right_censored': False, 'capped_crossing': 32})
        self.assertEqual(censored, {'first_crossing': None, 'right_censored': True, 'capped_crossing': 32})
        result = paired_crossings({**plan, 'block_ids': ['a']}, {'a': observations['a']})
        self.assertIsNone(result['interval'])

    def test_routed_diagnostics_separate_reference_and_realized_parents(self):
        from research.stage_ii_b_routed_eval import choose, extraction_plan, oracle, summarize

        family = next(iter(ROUTING_FAMILIES))
        rows = [next(row for row in group_rows(family, group, Random(7312))
                     if row['kind'] == 'composition') for group in range(3)]
        plans, scores = {}, {}
        for case, row in enumerate(rows):
            plans[row['id']] = extraction_plan(row)
            probes, relays, outputs = plans[row['id']]
            first, second = oracle(row, relays, outputs)
            reference_parent = choose(first)
            fallback = (reference_parent + 1) % 3
            if case == 0:
                first = [int(i == fallback) for i in range(3)]
                second[fallback] = [int(i == row['label']) for i in range(3)]
            elif case == 1:
                second[reference_parent] = [int(i == (row['label'] + 1) % 3) for i in range(3)]
            for item, values in zip(probes, [first, *second], strict=True):
                scores[item['id'], 'full'] = list(enumerate(values))
            scores[row['id'], 'full'] = list(enumerate([int(i == row['label']) for i in range(3)]))

        counts, records = summarize(rows, plans, scores)
        observed = counts[family]
        self.assertEqual([row['first_failing_hop'] for row in records], [1, 2, None])
        self.assertEqual(observed['routed_argmax_correct'], 2)
        self.assertEqual(observed['second_hop_correct_at_reference_parent'], 2)
        self.assertEqual(observed['second_hop_correct_at_realized_parent'], 1)
        self.assertEqual(observed['second_hop_survival_given_first_correct'], .5)
        self.assertAlmostEqual(observed['empirical_reference_parent_error_bound'], 2 / 3)

    def test_length_buckets_only_repack_each_existing_update(self):
        from research.stage_ii_b_train import accumulation_stream

        docs = [([0] * n, {'id': i}) for i, n in enumerate((5, 1, 4, 2, 6, 1, 3))]
        data = [(0, docs[:4]), (0, docs[4:5]), (1, docs[5:])]
        count = lambda _, ids, __: len(ids)
        baseline = list(accumulation_stream(iter(data), 12, 2, count))
        sorted_plan = list(accumulation_stream(iter(data), 12, 2, count, length_bucket=True))
        pack = lambda groups: sorted((epoch, meta['id']) for epoch, entries in groups for _, meta in entries)
        padded = lambda groups: sum(max(len(ids) for ids, _ in entries) * len(entries) for _, entries in groups)
        self.assertEqual([scored for _, scored in baseline], [scored for _, scored in sorted_plan])
        self.assertEqual([pack(rows) for rows, _ in baseline], [pack(rows) for rows, _ in sorted_plan])
        self.assertLess(padded(sorted_plan[0][0]), padded(baseline[0][0]))

    def test_control_targets_preserve_inventory_and_break_document_alignment(self):
        from research.stage_ii_b_target_controls import permuted_tokens, shuffled_targets

        docs = ['a', 'b', 'a', 'c', 'd', 'c']
        spans = [[3 * i, 3 * i + 1, 3 * i + 2] for i in range(len(docs))]
        shuffled = shuffled_targets(docs, spans, Random(312))
        self.assertEqual(sorted(shuffled), sorted(spans))
        for i, alternative in enumerate(shuffled):
            self.assertNotEqual(docs[i], docs[spans.index(alternative)])
        mixed = permuted_tokens(spans, Random(312))
        self.assertEqual([len(span) for span in mixed], [len(span) for span in spans])
        self.assertEqual(Counter(token for span in mixed for token in span),
                         Counter(token for span in spans for token in span))
        self.assertNotEqual(mixed, spans)

    def test_paired_mlm_mask_identity_and_prefix_isolation(self):
        from dataclasses import replace

        import torch
        from transformers import BertConfig, BertForMaskedLM

        from research.stage_ii_b_objective import collate
        from research.stage_ii_b_replicas import Features, bert_prefix, masked_example, token_keys
        from types import SimpleNamespace

        context = {'id': 'paired-row', 'source_tokens': 4, 'source_sentence_starts': [2],
                   'accepted': [{'id': 'a', 'length': 2}, {'id': 'b', 'length': 2}],
                   'orders': {'T': ['a', 'b'], 'L': ['b', 'a']}}
        rows = {'T': [6, 7, 8, 9, 30, 11, 30, 12, 2], 'L': [6, 7, 8, 9, 30, 12, 30, 11, 2]}
        for seed in range(20):
            by_key = []
            for policy, tokens in rows.items():
                source, target = masked_example(policy, tokens, context, epoch=0, seed=seed, record_marker=30)
                by_key.append(dict(zip(token_keys(policy, tokens, context),
                                       zip(source[1:], target[1:]), strict=True)))
            self.assertEqual(*by_key)
            self.assertTrue(all(by_key[0][key][1] == -100 for key in (('a', 0), ('b', 0), ('eos', 0))))

        model = BertForMaskedLM(BertConfig(vocab_size=36, hidden_size=16, num_hidden_layers=1,
                                          num_attention_heads=2, intermediate_size=32)).eval()
        feature = SimpleNamespace(transformer=Features(model.bert, causal=False))
        batch = collate([(rows['T'], context)], bos=1, eos=2, record_marker=30, seed=42,
                        epoch=0, length=2, source_only=True, device=torch.device('cpu'))
        alternative = batch.ids.clone()
        alternative[0, int(batch.contexts[0]) + 1:] = 13
        torch.testing.assert_close(bert_prefix(feature, batch),
                                   bert_prefix(feature, replace(batch, ids=alternative)))

    def test_whole_example_token_horizon(self):
        from research.stage_ii_b_train import plan_token_horizon

        one = ([1, 2], {})
        two = ([1, 7, 2], {})
        stream = [(0, [one, two]), (0, [two, one])]
        self.assertEqual(plan_token_horizon(iter(stream), 10), (1, 2, 7))
        self.assertEqual(plan_token_horizon(iter(stream), 12), (2, 1, 11))
        self.assertEqual(plan_token_horizon(iter(stream), 11), (2, 1, 11))

    def test_accumulation_preserves_epoch_identity_at_token_boundary(self):
        from research.stage_ii_b_train import accumulation_stream, limited_batches

        a = ([5, 2], {'id': 'a'})
        b = ([6, 7, 2], {'id': 'b'})
        source = [(0, [a]), (1, [b, a]), (2, [a, b])]
        stream = limited_batches(iter(source), 3, 1)
        result = list(accumulation_stream(stream, 6, 2, lambda _, ids, __: len(ids)))
        self.assertEqual(result, [([(0, [a]), (1, [b])], 5), ([(1, [a]), (2, [a])], 4)])

    def test_accumulation_cosine_uses_fraction_of_budget(self):
        from research.stage_ii_b_train import cosine_budget_multiplier

        self.assertEqual(cosine_budget_multiplier(0, 10000), 0.)
        self.assertAlmostEqual(cosine_budget_multiplier(50, 10000), .5)
        self.assertEqual(cosine_budget_multiplier(100, 10000), 1.)
        self.assertAlmostEqual(cosine_budget_multiplier(5050, 10000), .5)
        self.assertEqual(cosine_budget_multiplier(10000, 10000), 0.)

    def test_feature_only_readout_preserves_decoder_and_encoder_features(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        import torch
        from transformers import BertConfig, BertForMaskedLM, GPT2Config, GPT2LMHeadModel
        from transformers import LlamaConfig, LlamaForCausalLM

        from research.stage_ii_b_task_eval import score

        models = (
            ('causal', GPT2LMHeadModel(GPT2Config(vocab_size=32, n_embd=16, n_layer=1, n_head=2))),
            ('causal', LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                                                  num_hidden_layers=1, num_attention_heads=2))),
            ('masked', BertForMaskedLM(BertConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                                                num_hidden_layers=1, num_attention_heads=2))),
        )
        tokenizer = SimpleNamespace(mask_token_id=4, pad_token_id=3, eos_token_id=2)
        rows = [{'id': 'case', 'kind': 'transfer', 'options': ['a', 'b', 'c']}]
        tokens = {'a': [1, 7, 8], 'b': [1, 7, 9, 10], 'c': [1, 7, 11, 12, 13]}
        with patch('research.stage_ii_b_task_eval.encode_candidate',
                   side_effect=lambda _, row, option, variant: (tokens[option], 2)):
            for backend, model in models:
                with self.subTest(model=type(model).__name__):
                    model.eval()
                    args = dict(device=torch.device('cpu'), batch_size=3, readout=True, backend=backend)
                    _, full = score(model, tokenizer, rows, ('full',), **args)
                    likeli, feature_only = score(model, tokenizer, rows, ('full',), **args, score_likelihood=False)
                    self.assertEqual(likeli, {})
                    self.assertEqual(feature_only.keys(), full.keys())
                    for (a, x), (b, y) in zip(feature_only['case', 'full'], full['case', 'full'], strict=True):
                        self.assertEqual(a, b)
                        torch.testing.assert_close(x, y, atol=0, rtol=0)

    def test_upstream_ntp_gradient_and_target_isolation(self):
        import torch
        from torch.nn import functional as F
        from transformers import GPT2Config, GPT2LMHeadModel

        from research.stage_ii_b_objective import LatentObjective, collate, ntp_terms

        model = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_positions=32, n_embd=16,
                                          n_layer=1, n_head=2, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0))
        examples = [
            ([4, 5, 6, 7, 8, 2], {'id': 'a', 'source_tokens': 5, 'source_sentence_starts': [2]}),
            ([11, 12, 13, 14, 2], {'id': 'b', 'source_tokens': 4, 'source_sentence_starts': [2]}),
        ]
        batch = collate(examples, bos=1, eos=2, record_marker=30, seed=9, epoch=0,
                        length=2, source_only=True, device=torch.device('cpu'))
        self.assertEqual(batch.target_ids.tolist(), [[6, 7], [13, 14]])
        self.assertEqual(batch.contexts.tolist(), [2, 2])
        masked = model(batch.ids[:, :-1]).logits
        lp = F.log_softmax(masked, dim=-1)
        official_loss = -(lp.gather(-1, batch.ids[:, 1:, None]).squeeze(-1) * batch.target_mask).sum()
        official_loss = official_loss / batch.target_mask.sum()
        reproduced_loss, hidden, _ = ntp_terms(model, batch)
        torch.testing.assert_close(reproduced_loss, official_loss)
        params = tuple(model.parameters())
        for a, b in zip(torch.autograd.grad(reproduced_loss, params, retain_graph=True),
                        torch.autograd.grad(official_loss, params), strict=True):
            torch.testing.assert_close(a, b)
        prefix = model.transformer(batch.ids[:, :3], use_cache=False).last_hidden_state[:, -1]
        torch.testing.assert_close(prefix, hidden[batch.view_rows, batch.contexts])
        embedded = model.transformer.wte(batch.ids[:, :-1]).detach().requires_grad_()
        prefix_hidden = model.transformer(inputs_embeds=embedded, use_cache=False).last_hidden_state[:, 2, 0]
        gradients = torch.autograd.grad(prefix_hidden.sum(), embedded)[0]
        self.assertEqual(gradients[:, 3:].count_nonzero(), 0)
        latent = LatentObjective(model, dimensions=8)
        pred, variance, metrics = latent(batch, hidden)
        (pred + variance).backward()
        self.assertTrue(all(p.grad is None for p in latent.target_backbone.parameters()))
        self.assertGreater(metrics['target_mean_norm'], 0)


if __name__ == '__main__':
    unittest.main()
