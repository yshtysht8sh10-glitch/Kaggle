"""外側Foldの隔離、OOF被覆、内側指標の計算を確認する。"""
import unittest
import numpy as np
from experiment_nested_cv import InnerEvaluation, FIXED, split
from voting_inputs import er


class NestedTest(unittest.TestCase):
    def test_outer_and_inner_coverage(self):
        train, labels, _ = er.data()
        indices = np.arange(len(train))
        outer = []
        for a, b in split(indices, labels):
            outer.extend(b)
            inner = []
            for c, d in split(a, labels):
                self.assertFalse(set(b) & set(np.r_[c, d]))
                self.assertEqual(set(np.r_[c, d]), set(a))
                inner.extend(d)
            np.testing.assert_array_equal(sorted(inner), sorted(a))
        np.testing.assert_array_equal(sorted(outer), indices)

    def test_inner_uses_fold_mean_and_tie_rule(self):
        fold = np.repeat(np.arange(1, 6), [2, 2, 2, 2, 4])
        truth = np.ones(len(fold))
        scorer = InnerEvaluation(np.zeros((16,len(fold))), truth, fold)
        p = np.array([[1]*8+[.5]*4])
        result = scorer.metrics(p)
        self.assertEqual(result["mean_accuracy"][0], .8)
        self.assertAlmostEqual(result["seed_sd"][0], .4)

    def test_fixed_weights(self):
        for names, weights in FIXED.values():
            self.assertEqual(len(names), len(weights))
            self.assertAlmostEqual(sum(weights), 1)
            self.assertTrue(np.all(np.array(weights)>0))


if __name__ == "__main__":
    unittest.main()
