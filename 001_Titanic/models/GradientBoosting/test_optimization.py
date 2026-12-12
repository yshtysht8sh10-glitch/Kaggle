"""候補の重複除外・局所探索境界・同点順位を追加fitなしで検査する。"""
import unittest
import pandas as pd
from optimization_runner import select, local_candidates, key


class CandidateTests(unittest.TestCase):
    def test_local_rounding_positive_dedup(self):
        rows=local_candidates({"n_estimators":1,"learning_rate":.1})
        self.assertEqual({r["n_estimators"] for r in rows},{1,2})
        self.assertEqual(len(rows),6)
        self.assertEqual(len({key(r) for r in rows}),6)

    def test_local_scope_fixed(self):
        rows=local_candidates({"n_estimators":500,"learning_rate":.03,"max_depth":3})
        self.assertEqual(len(rows),15)
        self.assertEqual({r["n_estimators"] for r in rows},{250,375,500,625,750})
        self.assertEqual({r["max_depth"] for r in rows},{3})

    def test_node_tie_and_balanced(self):
        f=pd.DataFrame([["best",.85,100,.01,500,0],["simple",.849,10,.02,100,1],["outside",.8479,1,.01,50,2]],
            columns=["condition","mean_validation_accuracy","total_nodes","std_validation_accuracy","n_estimators","order"])
        _,best,balanced=select(f);self.assertEqual(best.condition,"best");self.assertEqual(balanced.condition,"simple")
        f.loc[1,"mean_validation_accuracy"]=.85
        self.assertEqual(select(f)[1].condition,"simple")


if __name__=="__main__":unittest.main()
