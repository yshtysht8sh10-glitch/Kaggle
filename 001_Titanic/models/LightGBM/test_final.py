"""最終候補・キャッシュ再利用・追加CVの境界を追加fitなしで確認する。"""
import unittest
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
import optimization_runner as r
import finalize_optimization as f

class FinalTests(unittest.TestCase):
    def test_candidate_purposes(self):
        frame=pd.DataFrame([dict(condition=name,mean_validation_accuracy=acc,total_nodes=nodes,std_validation_accuracy=sd,total_actual_trees=trees,n_estimators=100,order=i,oof_log_loss=loss)
            for i,(name,acc,nodes,sd,trees,loss) in enumerate([('a',.9,100,.03,100,.4),('b',.899,50,.02,90,.4),('c',.8985,60,.01,90,.41),('d',.88,30,.04,80,.3)])])
        result=f.choose(frame)
        self.assertEqual({k:v.condition for k,v in result.items()},dict(A='a',B='b',C='c',D='d'))

    def test_verified_baseline_reuses_same_paths(self):
        previous=json.loads((r.er.OUTPUT/'exp033_lightgbm/checkpoints.json').read_text(encoding='utf-8'))
        current=json.loads((r.er.OUTPUT/'exp034_lightgbm/checkpoints.json').read_text(encoding='utf-8'))
        selection=json.loads((r.er.OUTPUT/'exp033_lightgbm_selection.json').read_text(encoding='utf-8'))
        signature=r.key(selection['best_parameters'])
        a=next(x for x in previous if x['parameter_key']==signature);b=next(x for x in current if x['parameter_key']==signature)
        self.assertEqual(a['paths'],b['paths'])
        audit=json.loads((r.er.OUTPUT/'exp033_lightgbm/fit_audit.json').read_text(encoding='utf-8'))
        for cid in ['c008','c017']:
            self.assertEqual(len([x for x in audit if x['condition']==cid]),5)

    def test_extra_splits_preserve_row_target_and_training_only_stats(self):
        train,y,_=r.er.data()
        for seed in [42,43,44,45,46]:
            splits=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=seed).split(train,y))
            ids=[]
            for ti,vi in splits:
                a,b,info=r.er.prepare(train.iloc[ti],train.iloc[vi]);ids.extend(train.iloc[vi].PassengerId.tolist())
                self.assertTrue(set(info['training_ids']).isdisjoint(info['validation_ids']))
                self.assertNotIn('Survived',a)
                raw=train.iloc[ti][r.er.BASE].copy();raw.Sex=raw.Sex.map({'male':0,'female':1})
                self.assertEqual(info['medians'],raw.median().to_dict())
            self.assertEqual(sorted(ids),train.PassengerId.tolist())

if __name__=='__main__':unittest.main()
