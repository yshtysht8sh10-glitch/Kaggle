"""Exp032の候補生成と追加CV分割の境界を、追加fitなしで確認する。"""
import unittest
import json
import numpy as np
from sklearn.model_selection import StratifiedKFold
import optimization_runner as r


class GridTests(unittest.TestCase):
    def test_grid_contains_previous_best_and_exact_rules(self):
        base=json.loads((r.er.OUTPUT/"exp031_xgboost_selection.json").read_text(encoding="utf-8"))["best_parameters"]
        configs,rules=r.grid_candidates(32,base)
        self.assertEqual(len(configs),48)
        self.assertEqual(len({r.key(p) for p in configs}),48)
        self.assertIn(r.key(base),[r.key(p) for p in configs])
        self.assertEqual([len(x) for x in rules["ranked_choices"]],[3,2,2,2,2])

    def test_non_target_parameters_unchanged(self):
        base=json.loads((r.er.OUTPUT/"exp031_xgboost_selection.json").read_text(encoding="utf-8"))["best_parameters"]
        configs,_=r.grid_candidates(32,base)
        for params in configs:
            for name,value in base.items():
                if name not in r.TARGETS:self.assertEqual(params[name],value)

    def test_cv_seed_changes_split_not_model_seed(self):
        train,y,reference=r.er.data()
        splits=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(train,y))
        for (a,b),(c,d) in zip(reference,splits):
            np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,d)
        other=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=43).split(train,y))
        self.assertFalse(np.array_equal(splits[0][1],other[0][1]))
        self.assertEqual(r.original()["params"]["random_state"],42)


if __name__=="__main__":unittest.main()
