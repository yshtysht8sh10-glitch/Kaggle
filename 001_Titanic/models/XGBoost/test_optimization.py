"""追加fitなしの単体・既存runner回帰確認。保存済みモデルを使用する。"""
import unittest
import hashlib
import json
import numpy as np
import pandas as pd
import optimization_runner as runner


class OptimizationTests(unittest.TestCase):
    def test_preprocessing_is_training_only(self):
        train,y,splits = runner.er.data()
        ti,vi = splits[0]
        a,b,info = runner.er.prepare(train.iloc[ti],train.iloc[vi])
        changed = train.iloc[vi].copy()
        changed["Age"] = 99999
        _,_,other = runner.er.prepare(train.iloc[ti],changed)
        self.assertEqual(info["medians"],other["medians"])
        self.assertEqual(a.columns.tolist(),runner.er.BASE)
        self.assertFalse(a.isna().any().any())
        self.assertTrue(set(info["training_ids"]).isdisjoint(info["validation_ids"]))

    def test_saved_exp017_regression(self):
        train,y,splits = runner.er.data()
        old_pre = json.loads((runner.er.OUTPUT/"exp017_xgboost_preprocessing.json").read_text(encoding="utf-8"))
        old_oof = runner.read("exp017_xgboost_oof.csv")
        for cid in ["tuned_A","tuned_B","tuned_C"]:
            for fold,(ti,vi) in enumerate(splits,1):
                a,b,info = runner.er.prepare(train.iloc[ti],train.iloc[vi])
                payload = runner.load(runner.er.OUTPUT/f"exp017_xgboost/models/{cid}_outer_fold{fold}.pkl")
                self.assertEqual(info,old_pre[f"{cid}_{fold}"])
                np.testing.assert_array_equal(payload["model"].predict_proba(b)[:,1],payload["valid_proba"])
                rows = old_oof[(old_oof.condition==cid)&(old_oof.fold==fold)]
                self.assertEqual(rows.PassengerId.tolist(),train.iloc[vi].PassengerId.tolist())
                np.testing.assert_allclose(rows.probability,payload["valid_proba"],atol=1e-14,rtol=1e-14)

    def test_candidate_counts_and_saved_defaults(self):
        base = runner.original()["params"]
        expected = {27:30,28:35,29:20,30:36,31:10}
        for n,count in expected.items():
            configs,_ = runner.grid_candidates(n,base)
            self.assertEqual(len(configs),count)
            self.assertIn(runner.key(base),[runner.key(p) for p in configs])
        self.assertEqual(runner.effective(base)["max_depth"],6)
        self.assertEqual(runner.effective(base)["min_child_weight"],1)

    def test_local_rounding_and_no_model_setting_change(self):
        base = runner.original()["params"]
        configs = runner.local_candidates(dict(base,n_estimators=3))
        self.assertEqual(sorted(set(p["n_estimators"] for p in configs)),[2,3,4,5])
        self.assertEqual(len(configs),12)
        for p in configs:
            self.assertEqual(p["random_state"],42)
            self.assertIsNone(p["early_stopping_rounds"])

    def test_raw_tree_records(self):
        model = runner.original()["model"]
        trees,nodes = runner.tree_records(model)
        self.assertEqual(len(trees),100)
        self.assertEqual(sum(t["nodes"] for t in trees),len(nodes))
        self.assertEqual(sum(t["leaves"] for t in trees),sum(n["is_leaf"] for n in nodes))
        self.assertTrue(all(n["cover"]>=0 for n in nodes))

    def test_ranking_uses_unrounded_accuracy_and_nodes(self):
        rows = pd.DataFrame([
            dict(condition="a",mean_validation_accuracy=.85,total_nodes=20,std_validation_accuracy=.01,n_estimators=100,order=0),
            dict(condition="b",mean_validation_accuracy=.85,total_nodes=10,std_validation_accuracy=.02,n_estimators=200,order=1),
            dict(condition="c",mean_validation_accuracy=.85000001,total_nodes=30,std_validation_accuracy=.03,n_estimators=300,order=2)])
        _,best,simple = runner.select(rows)
        self.assertEqual(best.condition,"c")
        self.assertEqual(simple.condition,"b")


if __name__ == "__main__":
    unittest.main()
