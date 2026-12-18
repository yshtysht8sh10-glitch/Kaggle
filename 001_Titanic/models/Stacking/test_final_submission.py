"""提出時の確率計算と固定構成を検証する。"""
import unittest

import numpy as np

from final_submission import fixed_configurations, model_parameters, weighted_probability


class FinalSubmissionTests(unittest.TestCase):
    def test_resolves_saved_fixed_models(self):
        config = fixed_configurations()
        self.assertEqual(sum(config["exp049"].values()), 15)
        self.assertEqual(set(config["exp050"]), {"GB_B", "LGB_A", "CB_A"})
        definitions = model_parameters(dict.fromkeys(n for weights in config.values() for n in weights))
        self.assertEqual(len(definitions), 7)

    def test_weighted_decision_uses_strict_threshold(self):
        probability = weighted_probability({"a": [.75, .9], "b": [0., 0.]}, {"a": 2, "b": 1})
        np.testing.assert_array_equal(probability, [.5, .6])
        np.testing.assert_array_equal(probability > .5, [False, True])


if __name__ == "__main__":
    unittest.main()
