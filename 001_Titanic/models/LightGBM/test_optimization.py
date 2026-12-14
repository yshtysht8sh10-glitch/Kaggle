"""候補生成・前処理・集計を、保存済みモデルで確認する（追加fitなし）。"""
import unittest
import json
import numpy as np
import pandas as pd
from unittest.mock import patch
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

    def test_numeric_default_representation_keeps_baseline(self):
        base=r.original()["params"]
        for n in range(33,39):
            configs,_=r.grid_candidates(n,base)
            self.assertIn(r.key(base),[r.key(p) for p in configs])

    def test_requested_and_actual_tree_aggregation_are_separate(self):
        d=r.read("exp033_lightgbm_details.csv")
        d=d[(d.condition=="c008")&d.fold.isin([1,2])].copy();d["tree_count"]=[3,4]
        p=r.read("exp033_lightgbm_oof.csv");p=p[(p.condition=="c008")&p.fold.isin([1,2])]
        _,_,summary=r.frames(d.to_dict("records"),p.to_dict("records"))
        self.assertEqual(summary.iloc[0].n_estimators,100)
        self.assertEqual(summary.iloc[0].total_actual_trees,7)
        self.assertEqual(summary.iloc[0].mean_tree_count,3.5)

    def test_alias_rejected(self):
        r.check_aliases(r.original()["params"])
        for name,alias in r.ALIASES.items():
            with self.assertRaises(ValueError):r.check_aliases({name:1,alias:1})

    def test_actual_tree_count_and_structure(self):
        old=r.original();trees,nodes=r.tree_records(old["model"])
        self.assertEqual(len(trees),old["tree_count"])
        self.assertEqual(sum(t["nodes"] for t in trees),len(nodes))
        r.assert_effective(old["params"],r.native_parameters(old["model"]))

    def test_native_decimal_display_without_expanding_tolerance(self):
        params=r.original()["params"].copy();params["learning_rate"]=.1*1.5
        native=r.native_parameters(r.original()["model"]);native["learning_rate"]="0.15"
        r.assert_effective(params,native)
        native["learning_rate"]="0.150001"
        with self.assertRaises(AssertionError):r.assert_effective(params,native)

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

    def test_grid_generator_uses_ranked_pairs(self):
        base=r.original()["params"]
        changes={33:[{},dict(n_estimators=50,learning_rate=.01),dict(n_estimators=200,learning_rate=.03)],
                 34:[{},dict(num_leaves=3,max_depth=2)],35:[{},dict(min_child_samples=1,min_child_weight=.01)],
                 36:[{},dict(subsample=.5,colsample_bytree=.5,subsample_freq=1)],37:[{},dict(reg_alpha=.01,reg_lambda=.1)],38:[{},dict(min_split_gain=.01)]}
        tables={}
        for n,items in changes.items():
            tables[n]=pd.DataFrame([dict(parameter_key=r.key(dict(base,**p)),mean_validation_accuracy=.9-i*.001,total_nodes=100+i,
                std_validation_accuracy=.01,total_actual_trees=500,n_estimators=dict(base,**p)["n_estimators"],order=i) for i,p in enumerate(items)])
        with patch.object(r,"read",side_effect=lambda name:tables[int(name[3:6])]):configs,rules=r.grid_candidates(39,base)
        self.assertEqual(len(configs),96);self.assertEqual(len({r.key(p) for p in configs}),96)
        self.assertIn(r.key(base),[r.key(p) for p in configs])

    def test_cumulative_diagnostics_match_saved_stages(self):
        from staged_diagnostics import staged_curves
        train,y,splits=r.er.data();ti,vi=splits[0];a,b,_=r.er.prepare(train.iloc[ti],train.iloc[vi])
        saved=r.read("exp018_lightgbm_learning_curves.csv")
        for cid in ["standard","tuned_B","tuned_C"]:
            model=r.load(r.er.OUTPUT/f"exp018_lightgbm/models/{cid}_outer_fold1.pkl")["model"]
            result=pd.DataFrame(staged_curves(model,a,b,y.iloc[ti],y.iloc[vi],r.tree_records(model)[1]))
            old=saved[(saved.condition==cid)&(saved.fold==1)]
            np.testing.assert_array_equal(result.iteration,old.iteration)
            for col in ["train_accuracy","validation_accuracy"]:np.testing.assert_array_equal(result[col],old[col])
            for col in ["train_log_loss","validation_log_loss"]:np.testing.assert_allclose(result[col],old[col],atol=1e-14,rtol=1e-14)

    def test_resume_models_not_modified(self):
        import hashlib
        from pathlib import Path
        manifest=json.loads((r.er.OUTPUT/"exp033_resume_archive/manifest.json").read_text(encoding="utf-8"))
        for name,digest in manifest.items():
            if "exp033_lightgbm/models/" in name.replace("\\","/"):
                self.assertEqual(hashlib.sha256(Path(name).read_bytes()).hexdigest(),digest)


if __name__=="__main__":unittest.main()
