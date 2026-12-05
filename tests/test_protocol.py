import itertools
import math
import unittest

from weather_imputation.masking import hidden_mask
from weather_imputation.metrics import complete_record, hidden_errors


class ProtocolTests(unittest.TestCase):
    def test_random_masks(self):
        for fraction, count in [(0.1, 17), (0.3, 50), (0.5, 84)]:
            mask = hidden_mask(168, fraction, 5310)
            self.assertEqual(sum(mask), count)
            self.assertEqual(mask, hidden_mask(168, fraction, 5310))

    def test_block_lengths_and_counts(self):
        for block, count in [(6, 8), (12, 4), (24, 2)]:
            for seed in range(100):
                mask = hidden_mask(168, 0.3, seed, block)
                runs = [len(list(group)) for value, group in itertools.groupby(mask) if value]
                self.assertEqual(runs, [block] * count)
                self.assertEqual(len(mask), 168)

    def test_hidden_only_and_preservation(self):
        truth = [1, 2, 3]
        prediction = [999, 4, 2]
        hidden = [False, True, True]
        scores = hidden_errors(truth, prediction, hidden)
        self.assertEqual(scores["mae"], 1.5)
        self.assertAlmostEqual(scores["rmse"], math.sqrt(2.5))
        self.assertEqual(complete_record(truth, prediction, hidden), [1, 4, 2])

    def test_invalid_inputs(self):
        for args in [(1, 0.3, 0), (168, 0, 0), (10, 0.9, 0, 6)]:
            with self.assertRaises(ValueError):
                hidden_mask(*args)
        for args in [([1], [], [True]), ([1], [2], [False]), ([1], [float("nan")], [True])]:
            with self.assertRaises(ValueError):
                hidden_errors(*args)


if __name__ == "__main__":
    unittest.main()
