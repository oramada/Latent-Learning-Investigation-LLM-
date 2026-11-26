import unittest
from fractions import Fraction
from random import Random

from research.challenge_data import _case, shifted
from research.challenge_worlds import WORLDS, measured


class ExactChallengeWorldTests(unittest.TestCase):
    def test_known_exact_outcomes(self):
        self.assertEqual(measured('circuits', 2, (12, 6, 3, 6)), (Fraction(3, 2), Fraction(9)))
        self.assertEqual(measured('levers', 2, (2, 4, 6, 1, 2, 3)), (Fraction(12), Fraction(12)))
        self.assertEqual(measured('calorimetry', 2, (4, 4, 4, 90, 30, 30)),
                         (Fraction(450, 11), Fraction(2160, 11)))

    def test_fresh_candidates_are_individually_distinguishable(self):
        rng = Random(412)
        for domain, world in WORLDS.items():
            values = tuple(rng.choice(grid) for grid in world.options)
            for task in range(2):
                row, label = _case(domain, 2, values, task, rng)
                outcomes = []
                for alternative in row['alternatives']:
                    name, value = alternative.removeprefix('The ').removesuffix('.').split(' was changed to ')
                    field = world.fields.index(name)
                    outcomes.append(shifted(domain, 2, values, field, int(value), task))
                self.assertEqual(len(set(outcomes)), 3)
                self.assertTrue(row['prompt'].endswith(f'{outcomes[label]} {world.units[task]}.'))


if __name__ == '__main__':
    unittest.main()
