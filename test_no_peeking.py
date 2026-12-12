"""The first recommendation is invariant to all unrevealed target values."""
import unittest
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from batch import select_batchwise
from config import BATCH_POLICIES, START, load_pool
from sequential import select_with_gp


class NoPeekingTest(unittest.TestCase):
    def test_hidden_targets_cannot_change_first_choices(self):
        features, labels = load_pool()
        start = np.random.default_rng(0).permutation(len(labels))[:START]
        altered = -labels.copy()
        altered[start] = labels[start]
        with warnings.catch_warnings(), threadpool_limits(limits=1):
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            a = select_with_gp(features, labels.__getitem__, start, budget=11)
            b = select_with_gp(features, altered.__getitem__, start, budget=11)
            self.assertEqual(a, b)
            for policy in BATCH_POLICIES.values():
                a = select_batchwise(features, labels.__getitem__, start, policy, 0, budget=20)
                b = select_batchwise(features, altered.__getitem__, start, policy, 0, budget=20)
                self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
