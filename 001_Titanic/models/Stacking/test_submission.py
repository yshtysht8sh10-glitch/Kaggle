"""提出判断の境界とclasses_の並びを、小さな人工データで検証する。"""
import unittest
import numpy as np
import main


class SubmissionTests(unittest.TestCase):
    def test_probability_average_not_hard_vote(self):
        # 3票が生存でも確率平均が0.5未満なら死亡。多数決への取り違えを防ぐ。
        mean, prediction = main.soft_vote([[.51, .51, .51, 0, 0], [.5] * 5])
        np.testing.assert_array_equal(prediction, [0, 0])
        np.testing.assert_allclose(mean, [.306, .5])

    def test_reversed_class_order(self):
        class FakeModel:
            classes_ = np.array([1, 0])
            def predict_proba(self, features):
                return np.array([[.8, .2]])
        np.testing.assert_array_equal(main.survival_probability(FakeModel(), [1], "Fake"), [.8])

    def test_invalid_probability_rejected(self):
        for bad in [float("nan"), -.1, 1.1]:
            with self.assertRaises(AssertionError):
                main.soft_vote([[bad] * 5])


if __name__ == "__main__":
    unittest.main()
