import json
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path

from research.organization import Accessibility, window_visibility
from research.rse import Expander, Markers, Record
from research.synthetic import (diagnose, draw_devices, matched_diagnoses, oracle, rule_library,
                                split_motifs, validate_devices, validate_library)
from random import Random

FIXTURES = Path(__file__).resolve().parents[1] / 'fixtures' / 'rse_fixture_v1'


def fixture_expander():
    config = json.loads((FIXTURES / 'config.json').read_text())
    vocab = {token: index for index, token in enumerate(config['vocab'])}
    markers = Markers(*(vocab[token] for token in ('<R>', '<D>', '<L>', '<I>', '</R>', '<EOS>')))
    bank = {key: Record(key, item['definition'], tuple(item['links'])) for key, item in config['bank'].items()}
    return config, Expander(bank, lambda text: [vocab[token] for token in text.split()],
                            lambda text: (config['resolver'][t] for t in text.split() if t in config['resolver']),
                            markers)


class RSETests(unittest.TestCase):
    def test_frozen_fixtures(self):
        config, expander = fixture_expander()
        for fixture in json.loads((FIXTURES / 'fixtures.json').read_text()):
            selected = expander.select(fixture['text'], depth=fixture['depth'], budget=fixture['budget'],
                                       context=config['context'])
            for policy in ('tree', 'level', 'canonical'):
                with self.subTest(fixture=fixture['name'], policy=policy):
                    expected = fixture['expected'][policy]
                    order = selected.order(policy)
                    self.assertEqual(list(order), expected['order'])
                    self.assertEqual(list(selected.serialize(order)), expected['token_ids'])
                    self.assertEqual([item.record.sense for item in selected.accepted], expected['accepted'])
                    self.assertEqual(selected.auxiliary_tokens, expected['auxiliary_tokens'])
                    self.assertEqual([[event.sense, event.action, event.cost, event.remaining]
                                      for event in selected.events if event.cost is not None], expected['events'])

    def test_window_probability_matches_explicit_starts(self):
        for length in range(1, 10):
            for left in range(length):
                for right in range(left, length):
                    for window in range(1, length + 1):
                        starts = range(length - window + 1)
                        observed = sum(start <= left <= right < start + window for start in starts)
                        self.assertEqual(window_visibility(left, right, length, window), Fraction(observed, len(starts)))

    def test_optimizer_preserves_blocks_and_resolves_ties(self):
        config, expander = fixture_expander()
        selected = expander.select('The dog walks.', depth=2, budget=46, context=config['context'])
        scorer = Accessibility(selected, windows=((14, Fraction(1)),))
        result = scorer.optimize(seeds=(1, 5), swap_cap=25)
        exact, _ = scorer.exact()
        self.assertLessEqual(result.score, exact)
        for name, score in result.baseline_scores:
            if name != 'reverse_degree_bfs':
                self.assertGreaterEqual(result.score, score)
        actual = selected.serialize(result.layout)
        self.assertEqual(Counter(actual), Counter(selected.serialize(selected.order('tree'))))
        for sense, (left, right) in scorer.spans(result.layout).items():
            self.assertEqual(actual[left:right + 1], expander.blocks[sense])
        full = Accessibility(selected, windows=((1000, Fraction(1)),))
        tied = full.optimize(seeds=(1, 5), swap_cap=25)
        self.assertEqual(tied.layout, selected.order('canonical'))
        self.assertEqual(tied.swaps, 0)

    def test_invalid_layout_and_context(self):
        _, expander = fixture_expander()
        with self.assertRaises(ValueError):
            expander.select('The dog walks.', depth=2, budget=46, context=3)
        selected = expander.select('The dog walks.', depth=2, budget=46, context=11)
        self.assertEqual(selected.order('tree'), ('the',))
        with self.assertRaises(ValueError):
            selected.serialize(('dog',))


class SyntheticTests(unittest.TestCase):
    def test_ground_truth_and_reserved_motifs(self):
        library = rule_library(45)
        self.assertEqual(validate_library(library)['primitive_input_pairs'], 200)
        motifs = split_motifs(46, 24)
        self.assertFalse(set(motifs['train']) & set(motifs['development'] + motifs['test']))
        self.assertFalse(set(motifs['development']) & set(motifs['test']))
        devices = tuple(draw_devices(motifs['development'], 100, 47))
        self.assertEqual(validate_devices(devices, library)['devices'], 100)
        rng = Random(48)
        pairs = 0
        for device in devices:
            diagnosis = diagnose(device, library, rng)
            self.assertEqual(oracle(diagnosis, library), diagnosis.label)
            matched = matched_diagnoses(diagnosis, library)
            if matched is not None:
                pairs += 1
                self.assertNotEqual(matched.label, diagnosis.label)
                self.assertEqual(oracle(matched, library), matched.label)
                for change in diagnosis.alternatives:
                    self.assertEqual(diagnosis.prompt(change, hide_wiring=True), matched.prompt(change, hide_wiring=True))
        self.assertGreater(pairs, 0)
