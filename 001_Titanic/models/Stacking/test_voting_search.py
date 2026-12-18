"""投票・網羅性・最適化を、保存済みOOFと独立した計算で確かめる。"""
import itertools
import unittest

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score
from voting_search import Evaluation, configurations, integer_weights, optimize


class VotingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evaluation = Evaluation()

    def test_scope(self):
        rows = configurations()
        self.assertEqual(len(rows), 1583)
        self.assertEqual(len(set(rows)), len(rows))
        for row in rows:
            self.assertEqual(len({name.split("_")[0] for name in row}), len(row))

    def test_proportional_weights(self):
        for n in range(2, 7):
            actual = {tuple(w) for w in integer_weights(n)}
            original = itertools.product(range(1, 6), repeat=n)
            expected = {tuple(x/min(w) for x in w) for w in original}
            self.assertEqual({tuple(x/min(w) for x in w) for w in actual}, expected)
            self.assertEqual(len(expected), len(actual))

    def test_averages_and_metrics(self):
        evaluation = self.evaluation
        names = ("RF", "GB_A", "LGB_A")
        parts = evaluation.components(names)
        raw = np.array([[1, 2, 4]])
        weights = raw/7
        result = evaluation.blend(names, weights, raw)[0]
        np.testing.assert_allclose(result, np.average(parts, axis=0, weights=raw[0]), atol=1e-14)
        np.testing.assert_array_equal(evaluation.blend(names, np.full((1, 3), 1/3))[0], parts.mean(axis=0))
        scored = evaluation.metrics(result[None, :])
        self.assertAlmostEqual(scored["log_loss"][0], log_loss(evaluation.truth, result))
        self.assertAlmostEqual(scored["roc_auc"][0], roc_auc_score(evaluation.truth, result))
        tied = evaluation.metrics(np.full((1, len(evaluation.truth)), .5))
        self.assertEqual(tied["recall"][0], 0)

    def test_optimization(self):
        result = optimize(self.evaluation, ("RF", "CB_D"), np.array([.5, .5]), "equal").iloc[0]
        self.assertTrue(result.converged)
        self.assertLessEqual(result.final_objective, result.initial_log_loss)


if __name__ == "__main__":
    unittest.main()
