import unittest

import numpy as np
import pandas as pd

from train_ucsd import per_user_ndcg


class TiedRankingTests(unittest.TestCase):
    def test_tie_across_cutoff_is_independent_of_input_order(self):
        rows = pd.DataFrame({"user_id": ["a"] * 3, "label": [1, 0, 0]})
        scores = np.array([0.8, 0.8, 0.1])
        for order in ([0, 1, 2], [1, 0, 2]):
            result = per_user_ndcg(rows.iloc[order], scores[order], k=1)
            self.assertAlmostEqual(result["a"], 0.5)
