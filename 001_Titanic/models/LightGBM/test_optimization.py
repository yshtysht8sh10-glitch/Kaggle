"""候補生成・前処理・集計を、保存済みモデルで確認する（追加fitなし）。"""
import unittest
import json
import numpy as np
import pandas as pd
import optimization_runner as r


class OptimizationTests(unittest.TestCase):
    def test_structure_grid_and_baseline(self):
        base=r.original()["params"];configs,_=r.grid_candidates(34,base)
        self.assertEqual(len(configs),31)
        self.assertIn(r.key(base),[r.key(p) for p in configs])
        self.assertTrue(all(p["max_depth"]==-1 or p["num_leaves"]<=2**p["max_depth"] for p in configs))

    def test_sampling_frequency(self):
        for value in [.5,.7,.8,.9,1]:
            self.assertEqual(r.sampling(dict(subsample=value))["subsample_freq"],int(value<1))

    def test_alias_rejected(self):
        r.check_aliases(r.original()["params"])
        for name,alias in r.ALIASES.items():
            with self.assertRaises(ValueError):r.check_aliases({name:1,alias:1})

    def test_actual_tree_count_and_structure(self):
        old=r.original();trees,nodes=r.tree_records(old["model"])
        self.assertEqual(len(trees),old["tree_count"])
        self.assertEqual(sum(t["nodes"] for t in trees),len(nodes))
        r.assert_effective(old["params"],r.native_parameters(old["model"]))

    def test_baseline_regression_no_fit(self):
        train,y,splits=r.er.data()
        for cid in ["standard","tuned_B","tuned_C"]:
            saved=r.read("exp018_lightgbm_oof.csv")
            for fold,(ti,vi) in enumerate(splits,1):
                a,b,info=r.er.prepare(train.iloc[ti],train.iloc[vi]);old=r.load(r.er.OUTPUT/f"exp018_lightgbm/models/{cid}_outer_fold{fold}.pkl")
                self.assertEqual(info,old["signature"]["preprocessing"])
                np.testing.assert_array_equal(old["model"].predict_proba(b)[:,1],old["valid_proba"])
                rows=saved[(saved.condition==cid)&(saved.fold==fold)]
                np.testing.assert_allclose(rows.probability,old["valid_proba"],atol=1e-14,rtol=1e-14)

    def test_medians_training_only(self):
        train,y,splits=r.er.data();ti,vi=splits[0]
        _,_,a=r.er.prepare(train.iloc[ti],train.iloc[vi]);changed=train.iloc[vi].copy();changed.Age=99999
        _,_,b=r.er.prepare(train.iloc[ti],changed)
        self.assertEqual(a["medians"],b["medians"])
        self.assertTrue(set(a["training_ids"]).isdisjoint(a["validation_ids"]))

    def test_selection_and_local_rounding(self):
        frame=pd.DataFrame([dict(condition="a",mean_validation_accuracy=.85,total_nodes=20,std_validation_accuracy=.01,total_actual_trees=10,n_estimators=10,order=0),
                            dict(condition="b",mean_validation_accuracy=.85,total_nodes=10,std_validation_accuracy=.02,total_actual_trees=9,n_estimators=10,order=1)])
        self.assertEqual(r.select(frame)[1].condition,"b")
        self.assertEqual(sorted(set(p["n_estimators"] for p in r.local_candidates(dict(n_estimators=3,learning_rate=.1)))),[2,3,4,5])

    def test_duplicate_signature(self):
        base=r.original()["params"]
        self.assertEqual(r.key(base),r.key(dict(reversed(list(base.items())))))


if __name__=="__main__":unittest.main()
