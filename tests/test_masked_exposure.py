"""Numerical conformance for the Stage II-A finite reference."""

from collections import Counter, defaultdict
from fractions import Fraction as F
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from random import Random
from unittest import TestCase, skipUnless

from research.masked_exposure import (
    Layout, Observation, argmax, decode, draw_pair, ideal_curve, observe, posterior,
    recover, recovered_counts, topk_run,
)
from research.organization import window_visibility
from research.stage_ii_a_audit import FINITE_CLASS, evaluate, verdict
from research.stage_ii_a_data import PublicEncoding, Target, read_panel, worlds


class MaskedExposureTests(TestCase):
    def test_lean_window_fixtures(self):
        def layout(length, width, occupied):
            positions = [None] * length
            for j, position in enumerate(occupied):
                positions[position] = (0, j)
            return Layout(tuple(positions), (len(occupied),), width)

        for length, width, positions, expected in (
            (4, 2, (0, 1), F(1, 3)), (4, 2, (0, 2), F(0)),
            (30, 14, range(1, 15), F(1, 17)),
            (30, 14, (*range(1, 8), *range(15, 22)), F(0)),
            (30, 32, range(1, 15), F(1)),
        ):
            with self.subTest(length=length, width=width, positions=positions):
                law = layout(length, width, positions)
                self.assertEqual(F(sum(law.recovered_masks()), law.start_count), expected)
                self.assertEqual(window_visibility(min(positions), max(positions),
                                                   length, law.window), expected)
                self.assertEqual(ideal_curve(law, 2, 1, (F(1),), (0, 1)),
                                 {0: (1 + expected) / 2, 1: F(1)})

    def test_exhaustive_posterior_with_fresh_masks(self):
        law = Layout(((0, 0), (1, 0), (0, 1), (1, 1)), (2, 2), 2)
        self.check_posterior(law, 2, 2)
        hyperedge = Layout(((0, 0), (0, 1), (0, 2), (1, 0)), (3, 1), 3)
        self.check_posterior(hyperedge, 5, 1)

    def check_posterior(self, law, q, n):
        joints = defaultdict(Counter)
        for library in product(range(q), repeat=len(law.share_counts)):
            for starts in product(range(law.start_count), repeat=n):
                mask_vectors = tuple(product(*(product(range(q), repeat=count - 1)
                                               for count in law.share_counts)))
                for masks in product(mask_vectors, repeat=n):
                    joints[observe(law, q, library, starts, masks)][library] += 1
        for transcript, counts in joints.items():
            summary = recover(law, q, transcript)
            compatible = {library for library in product(range(q), repeat=len(summary))
                          if all(y is None or y == library[i] for i, y in enumerate(summary))}
            self.assertEqual(set(counts), compatible)
            self.assertEqual(len(set(counts.values())), 1)
            expected = tuple(tuple(F(sum(count for world, count in counts.items() if world[i] == y),
                                     counts.total()) for y in range(q)) for i in range(len(summary)))
            self.assertEqual(posterior(summary, q), tuple(tuple(map(float, row)) for row in expected))

    def test_joint_curve_matches_exhaustive_runs(self):
        law = Layout(((0, 0), (0, 1), (1, 0), (1, 1), (2, 0)), (2, 2, 1), 2)
        for n in (0, 1, 3):
            for weights in ((F(1, 3),) * 3, (F(2, 3), F(1, 3), F(0))):
                budgets = (0, 1, 2, 3, 5)
                totals = dict.fromkeys(budgets, F(0))
                masks = Counter()
                size = 0
                for starts in product(range(law.start_count), repeat=n):
                    exposed = {i for i, count in enumerate(law.share_counts)
                               if any(sum(tag is not None and tag[0] == i for tag in
                                          law.visible(start)) == count for start in starts)}
                    masks[sum(1 << i for i in exposed)] += 1
                    for world in product(range(2), repeat=3):
                        summary = tuple(value if i in exposed else None for i, value in enumerate(world))
                        for k in budgets:
                            run = topk_run(summary, weights, k, world.__getitem__)
                            totals[k] += sum(w for i, w in enumerate(weights)
                                             if world[i] == run.predictions[i])
                        size += 1
                self.assertEqual(recovered_counts(law, n), masks)
                self.assertEqual(ideal_curve(law, 2, n, weights, budgets),
                                 {k: total / size for k, total in totals.items()})

    def test_decoder_and_policy_lean_fixtures(self):
        self.assertEqual(posterior((None, 1), 2), ((0.5, 0.5), (0.0, 1.0)))
        self.assertEqual(decode(((0.2, 0.8), (0.25, 0.75))), (1, None))
        self.assertEqual(argmax((0.2, 0.8)), 1)
        excess = (F(4, 5) - 1)**2 + F(1, 5)**2
        self.assertEqual(excess, F(2, 25))
        self.assertEqual(F(1, 2) - 2 * excess, F(17, 50))
        ask = (1, 0).__getitem__
        self.assertEqual(topk_run((None, 1), (F(1), F(0)), 3, ask).history,
                         ((0, 1), (0, 1), (0, 1)))
        self.assertEqual(topk_run((None, 1), (F(1), F(0)), 1, ask).predictions, (1, 1))
        self.assertEqual(topk_run((None, None), (F(0), F(1)), 1, ask).history, ((1, 0),))

    def test_public_transcripts_and_pairing(self):
        local = Layout(((0, 0), (0, 1), None, (1, 0), (1, 1)), (2, 2), 2)
        dispersed = Layout(((0, 0), (1, 0), None, (0, 1), (1, 1)), (2, 2), 2)
        world, first, second = draw_pair(local, dispersed, 5, 12, library_rng=Random(1),
                                         mask_rng=Random(2), exposure_rng=Random(3))
        self.assertEqual(tuple(obs.start for obs in first), tuple(obs.start for obs in second))
        self.assertEqual(recover(local, 5, first), world)
        self.assertEqual(recover(dispersed, 5, second), (None, None))
        with self.assertRaises(ValueError):
            recover(local, 5, (Observation(0, (1, 0)), Observation(0, (1, 1))))
        with self.assertRaises(ValueError):
            recover(local, 5, (Observation(1, (1, 0)),))

    def test_reference_gaps_and_fixed_audit(self):
        root, targets = read_panel(Path(__file__).resolve().parents[1] /
                                   'configs/stage-ii-a-development-v1.json')
        cases = {target.name: target for target in targets}
        for name, sign in (('competing-01', 1), ('competing-10', -1), ('competing-tie', 0)):
            first, second = cases[name].ideal()
            self.assertEqual((first[0] > second[0]) - (first[0] < second[0]), sign)
        target = cases['local-one-draw']

        def exact(layout, transcript):
            return posterior(recover(layout, target.q, transcript), target.q)

        report = evaluate(target, (exact, exact), root, block=1, audit_n=32, test_n=32,
                          claims=10, alpha=.05, margin=.02, development=True)
        self.assertTrue(all(arm['weighted_excess'] == 0 and arm['whole_summary_error'] == 0
                            for arm in report['audit']))
        self.assertEqual(report['test'][4]['reference'], [1, 1])
        self.assertEqual(report['test'][4]['gap'], 0)
        self.assertTrue(verdict(0, (.03, .03), .02)['abstains'])
        self.assertTrue(verdict(.01, (.002, .002), .02)['equivalent'])
        self.assertEqual(verdict(.01, (.002, .002), .02)['direction'], 'first')

    def test_predictor_input_and_finite_risk(self):
        law = Layout(((0, 0), (0, 1), (1, 0), (1, 1)), (2, 2), 2)
        weights = (F(1), F(0))
        target = Target('example', 'conformance', 2, 2, weights, (0, 1, 2), (law, law))
        enc = PublicEncoding(2, law.start_count, law.share_counts)
        for split in ('train', 'development', 'audit', 'test'):
            rows = tuple(worlds(target, 44, split, 16))
            self.assertEqual(rows, tuple(worlds(target, 44, split, 16)))
            self.assertNotEqual(rows, tuple(worlds(target, 44, split, 16, block=1)))
            displayed = enc.encode(law, rows[0].transcripts[0])
            self.assertEqual(len(displayed), 12)
            self.assertTrue(all(0 <= token < enc.vocabulary for token in displayed))
        for model in FINITE_CLASS:
            excess = []
            mismatch = 0
            for starts in product(range(law.start_count), repeat=target.n):
                transcript = observe(law, target.q, (1, 1), starts, (((0,), (0,)),) * 2)
                summary = recover(law, target.q, transcript)
                exact = posterior(summary, target.q)
                predicted = model(law, transcript, target.q)
                excess.append(sum((x - y)**2 for x, y in zip(exact[0], predicted[0])))
                mismatch += decode(predicted) != summary
            self.assertAlmostEqual(float(model.population_excess(target, law)), sum(excess) / len(excess))
            self.assertEqual(model.population_mismatch(target, law), F(mismatch, len(excess)))

    def test_nuisance_embedding_can_have_zero_loss_and_chance_accuracy(self):
        vectors = tuple(product((-1, 1), repeat=4))
        for i in range(4):
            self.assertEqual(sum(v[i] for v in vectors), 0)
            for j in range(4):
                self.assertEqual(F(sum(v[i] * v[j] for v in vectors), len(vectors)), i == j)
        def nuisance_predictor(context):
            return context
        for q in (2, 5):
            worlds = [(signs, y) for signs in vectors for y in range(q)]
            loss = sum(sum((a - b)**2 for a, b in zip(signs, nuisance_predictor(signs)))
                       for signs, _ in worlds)
            # The readout only sees the nuisance prediction.
            successes = sum(sum(nuisance_predictor(signs)) % q == y for signs, y in worlds)
            self.assertEqual(loss, 0)
            self.assertEqual(F(successes, len(worlds)), F(1, q))

    @skipUnless(find_spec('torch') is not None, 'PyTorch is needed for the causal-prefix check')
    def test_neural_prefix_cannot_see_latent_target(self):
        import torch

        from research.stage_ii_a_neural import TrainConfig, make_model

        _, targets = read_panel(Path(__file__).resolve().parents[1] /
                                'configs/stage-ii-a-development-v1.json')
        target = next(t for t in targets if t.name == 'three-share-stress')
        layout = target.layouts[0]
        model, coding = make_model(target, TrainConfig(steps=1, width=16, layers=1, heads=2))
        transcript = next(worlds(target, 188, 'development', 1)).transcripts[0]
        ids = torch.tensor([coding.encode(layout, transcript)])
        cut = ids.size(1) - 2 - 2 * layout.window
        changed = ids.clone()
        changed[:, cut:] = (changed[:, cut:] + 1) % coding.vocabulary
        whole = model.backbone.hidden(ids)[:, :cut]
        torch.testing.assert_close(whole, model.backbone.hidden(changed)[:, :cut])
        torch.testing.assert_close(whole, model.backbone.hidden(ids[:, :cut]))
