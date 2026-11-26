import json
import tempfile
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path
from random import Random

from research.challenge import ChallengeConfig, register
from research.challenge_baselines import bandwidth_layout
from research.corpus import file_hash
from research.natural import BANK, PhysicsTokenizer, resolve
from research.organization import Accessibility, Dependency
from research.physics import (configuration_space, diagnosis, distinguishable, kinematic_reference, observation, outcome)
from research.rse import Accepted, Expander, Record, Selection


class LeanOrganizationExamples(unittest.TestCase):
    def test_unequal_blocks(self):
        # Lean/RSE/Predictive/Examples.lean fixture_unequal_blocks
        accepted = tuple(Accepted(Record(sense, ''), (2,) * length, None, 1)
                         for sense, length in (('a', 5), ('b', 7), ('c', 5)))
        selected = Selection((1,), accepted, (), 17, 0)
        scorer = Accessibility(selected, windows=((10, Fraction(1)),),
                               dependencies=(Dependency(('a', 'c'), Fraction(1)),))
        self.assertEqual(scorer.length, 19)
        self.assertEqual(scorer.score(('a', 'b', 'c')), 0)
        self.assertEqual(scorer.score(('a', 'c', 'b')), Fraction(1, 10))

    def test_reference_pair_visibility(self):
        # Lean/RSE/Predictive/Examples.lean fixture_token_windows_tree_level_tie
        accepted = tuple(Accepted(Record(sense, ''), (2,) * 7, parent, 1 if parent is None else 2)
                         for sense, parent in (('r0', None), ('r1', None), ('c0', 'r0'), ('c1', 'r1')))
        selected = Selection((1,), accepted, (), 28, 0)
        for edge, winner in ((('r0', 'c0'), 'tree'), (('r0', 'r1'), 'level')):
            scorer = Accessibility(selected, windows=((14, Fraction(1)),),
                                   dependencies=(Dependency(edge, Fraction(1)),))
            actual = {order: scorer.score(selected.order(order)) for order in ('tree', 'level')}
            self.assertEqual(actual[winner], Fraction(1, 17))
            self.assertEqual(sum(actual.values()), Fraction(1, 17))


class OrdinaryReferenceTests(unittest.TestCase):
    def test_independently_checkable_outcomes_and_candidate_eligibility(self):
        cases = tuple(configuration_space((('ramp', 'spring', 'push'),)))
        rng = Random(43)
        for device in rng.sample(cases, 50):
            self.assertEqual(outcome(device), kinematic_reference(device))
            example = diagnosis(device, 'field', rng)
            self.assertIsNotNone(example)
            self.assertTrue(distinguishable(example.observed, example.factual))
            self.assertEqual(len({change.field for change in example.alternatives}), 3)

    def test_reserved_literals_and_frozen_tokenizer(self):
        case = next(configuration_space((('ramp',),)))
        source = observation(case, 'log')
        tokenizer = PhysicsTokenizer.build([source])
        self.assertFalse(set(tokenizer.encode('<R> unexpected </R> <EOS>')) & set(tokenizer.markers.ids))
        expander = Expander(BANK, tokenizer.encode, resolve, tokenizer.markers)
        result = expander.select(source, depth=2, budget=114, context=320)
        self.assertEqual(result.auxiliary_tokens, 114)
        self.assertNotEqual(result.order('tree'), result.order('level'))


class ChallengeProtocolTests(unittest.TestCase):
    def test_token_bandwidth_control_matches_blocks_and_improves_span(self):
        accepted = tuple(Accepted(Record(key, '', links), (index,) * size, None, 1)
                         for index, (key, size, links) in enumerate((
                             ('a', 20, ('d',)), ('b', 7, ('c',)), ('c', 7, ()), ('d', 20, ()),
                         )))
        selected = Selection((10,), accepted, (), 54, 11)
        scorer = Accessibility(selected)
        actual = bandwidth_layout(scorer)
        self.assertEqual(actual, ('a', 'd', 'b', 'c'))
        self.assertEqual(Counter(selected.serialize(actual)), Counter(selected.serialize(selected.order('tree'))))

    def test_registration_preserves_tokens_and_detects_source_overlap(self):
        configuration = ChallengeConfig('b' * 64, '0', 0.01, (11,), 6, 42, 100)
        records = [{'id': name, 'tokens': [index] * 7, 'links': [link] if link else [], 'parent': parent, 'depth': depth}
                   for index, (name, link, parent, depth) in enumerate((('r0', 'c0', None, 1), ('r1', 'c1', None, 1),
                                                                        ('c0', None, 'r0', 2), ('c1', None, 'r1', 2)), 4)]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / 'raw.jsonl'
            data.write_text(json.dumps({'id': 'case', 'source_group': 'new prose', 'configuration_family': 'layout 1',
                                        'source_tokens': [27] * 5, 'eos_id': 0, 'auxiliary_budget': 28, 'records': records}) + '\n')
            bundle = {'development_manifest_sha256': 'b' * 64,
                      'splits': {'development': [{'source_groups': ['old prose'], 'configuration_families': ['layout 0']}],
                                 'held_out': [{'corpus_id': 'corpus', 'source_groups': ['new prose'],
                                               'configuration_families': ['layout 1'], 'records_sha256': file_hash(data),
                                               'records_file': data.name}]},
                      'targets': [{'target_id': 'first', 'corpus_id': 'corpus', 'scale': 25, 'label_budget': 32}]}
            report = register(configuration, bundle, root, root / 'registered')
            self.assertEqual(report['corpora']['corpus']['documents'], 1)
            row = json.loads((root / 'registered' / 'corpus.jsonl').read_text())
            self.assertTrue(all(Counter(tokens) == Counter(row['arms']['tree']) for tokens in row['arms'].values()))
            bundle['splits']['development'][0]['source_groups'] = ['new prose']
            with self.assertRaises(ValueError):
                register(configuration, bundle, root, root / 'invalid')


if __name__ == '__main__':
    unittest.main()
