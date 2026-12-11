"""比較基盤の境界検査。モデルfitはせず、リーク・設定・評価を確認する。"""
import unittest
import numpy as np
import pandas as pd
import ensemble_runner as runner


class EvaluationTests(unittest.TestCase):
    def test_fold_median_not_validation_median(self):
        train,_,_=runner.data();a=train.iloc[:20].copy();b=train.iloc[20:25].copy()
        a["Age"]=np.arange(20,dtype=float);b["Age"]=np.nan
        x,z,info=runner.prepare(a,b)
        self.assertTrue(z.Age.eq(9.5).all());self.assertEqual(info["medians"]["Age"],9.5)
        self.assertNotIn("Survived",x);self.assertEqual(x.columns.tolist(),z.columns.tolist())

    def test_native_categories_and_training_only_rare(self):
        train,_,_=runner.data();a=train.iloc[:25].copy();b=train.iloc[25:30].copy()
        b["Name"]="Example, UnseenTitle. Person";b["Ticket"]="UNKNOWNPREFIX 123"
        b["Cabin"]=None;b["Embarked"]=None
        x,z,info=runner.prepare(a,b,"C")
        self.assertEqual(z.TicketPrefix.tolist(),["Rare"]*5)
        self.assertTrue(z.Embarked.eq("Unknown").all());self.assertTrue(z.CabinDeck.eq("Unknown").all())
        self.assertNotIn("UNKNOWNPREFIX",info["exp015_fit_metadata"]["prefix_counts"])
        self.assertEqual(info["cat_features"],["Sex","Pclass","Embarked","Title","CabinDeck","TicketPrefix"])
        for col in info["cat_features"]:self.assertTrue(z[col].map(lambda v:isinstance(v,str)).all())

    def test_nested_split_rejects_outer_validation_leak(self):
        runner.assert_nested_split([1,2,3,4],[5],[1,2],[3,4])
        with self.assertRaises(AssertionError):runner.assert_nested_split([1,2,3,4],[5],[1,2,5],[3,4])
        with self.assertRaises(AssertionError):runner.assert_nested_split([1,2,3,4],[5],[1,2,3],[3,4])

    def test_metrics_and_tie(self):
        r=runner.metrics([0,0,1,1],[.1,.5,.4,.9])
        self.assertEqual((r["tn"],r["fp"],r["fn"],r["tp"]),(2,0,1,1))
        self.assertEqual(r["accuracy"],.75)

    def test_float32_probabilities_score_like_saved_float64(self):
        values=np.array([.01,.37,.81,.999],dtype=np.float32)
        before=runner.metrics([0,1,0,1],values)
        after=runner.metrics([0,1,0,1],np.array([float(v) for v in values]))
        self.assertEqual(before,after)

    def test_only_specified_comparisons_and_aliases(self):
        self.assertEqual([len(runner.configurations(e)[0]) for e in ["016","017","018","019"]],[3,4,3,6])
        self.assertEqual(runner.configurations("016")[1],{"tuned_A":"standard"})
        self.assertEqual(runner.configurations("018")[1],{"tuned_A":"standard"})
        self.assertEqual(len(runner.factory("RandomForest").get_params()),19)
        gb=runner.factory("GradientBoosting");self.assertIsNone(gb.n_iter_no_change)
        self.assertEqual(gb.random_state,42)


if __name__=="__main__":unittest.main(verbosity=2)
