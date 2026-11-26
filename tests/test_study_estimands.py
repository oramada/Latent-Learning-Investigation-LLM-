import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research.corpus import file_hash
from research.exposure_plan import plan
from research.label_savings import COMPARATORS, summarize


class ExposurePlanTests(unittest.TestCase):
    def test_stratified_streams_align_and_count_actual_tokens(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / 'pretraining.jsonl'
            specs = [('primitive-0', 4), ('primitive-1', 4), ('primitive-2', 4),
                     ('device-0', 6), ('device-1', 7)]
            rows = [{'id': name, 'arms': {'tree': [0] * size, 'level': [1] * size,
                                          'ordinary': [0] * (4 if name.startswith('primitive') else 3)}}
                    for name, size in specs]
            data.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            (root / 'manifest.json').write_text(json.dumps({'files_sha256': {data.name: file_hash(data)}}))
            report = plan(root, 3, 1, 1, 7)
            self.assertEqual(report['mixed_step_period'], 3)
            first = report['common_exposure_checkpoints'][0]
            self.assertEqual(first, {'step': 4, 'emitted_tokens_by_arm': {'tree': 63, 'level': 63, 'ordinary': 42}})


class LabelSavingsTests(unittest.TestCase):
    def test_first_crossing_and_censoring_are_distinct_at_cap(self):
        def curve(scores):
            return {'draws': [{'draw_seed': 3, 'curve': [
                {'labels': k, 'accuracy': value, 'sample_sha256': str(k)}
                for k, value in zip((8, 32, 64), scores, strict=True)]}]}
        arm_names = {arm for comparison in COMPARATORS.values() for arm in comparison}
        block = {arm: curve((0.2, 0.4, 0.55)) for arm in arm_names}
        block['tree'] = curve((0.71, 0.4, 0.49))
        block['level'] = curve((0.2, 0.4, 0.75))
        with patch('research.label_savings.paired_interval', return_value=(56, 56)):
            value = summarize({'first': block, 'second': block}, grid=(8, 32, 64), target=0.7, draws=(3,))
        self.assertEqual(value['contrasts']['order']['mean_capped_label_savings'], 56)
        self.assertEqual(value['arms']['level']['fraction_censored'], 0)
        self.assertEqual(value['arms']['restatement']['fraction_censored'], 1)


if __name__ == '__main__':
    unittest.main()
