"""学習を追加せず、同点順位と計算効率候補の選択境界を検査する。"""
import unittest
import pandas as pd
from experiment_learning_rate_n_estimators import rank_conditions


class SelectionTests(unittest.TestCase):
    def test_full_tie_break_order(self):
        data = pd.DataFrame([
            ["nodes", .85, 11, .001, 50, .01],
            ["sd", .85, 10, .03, 50, .01],
            ["trees", .85, 10, .02, 100, .01],
            ["rate", .85, 10, .02, 50, .1],
            ["winner", .85, 10, .02, 50, .01],
        ], columns=["condition","mean_validation_accuracy","total_nodes","std_validation_accuracy","n_estimators","learning_rate"])
        ranked, _ = rank_conditions(data)
        self.assertEqual(ranked.condition.tolist(), ["winner","rate","trees","sd","nodes"])

    def test_accuracy_not_rounded_for_ranking(self):
        data = pd.DataFrame([["smaller", .85, 1, .01, 50, .01], ["higher", .85000001, 10, .01, 100, .1]],
                            columns=["condition","mean_validation_accuracy","total_nodes","std_validation_accuracy","n_estimators","learning_rate"])
        ranked, _ = rank_conditions(data)
        self.assertEqual(ranked.iloc[0].condition, "higher")

    def test_balanced_cutoff_is_point_two_percentage_points(self):
        data = pd.DataFrame([["best", .85, 100, .01, 100, .1], ["eligible", .849, 50, .01, 50, .1],
                             ["outside", .8479, 1, .01, 50, .01]],
                            columns=["condition","mean_validation_accuracy","total_nodes","std_validation_accuracy","n_estimators","learning_rate"])
        _, balanced = rank_conditions(data)
        self.assertEqual(balanced.condition, "eligible")


if __name__ == "__main__":
    unittest.main()
