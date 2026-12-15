"""欠損・未知カテゴリ・条件生成を、小さな入力で確認する。モデルの追加fitは不要。"""
import unittest
import optimization_runner as r

class CatBoostPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.train,_,_=r.er.data()
    def test_unknown_and_missing(self):
        a=self.train.iloc[:30].copy();b=self.train.iloc[30:34].copy()
        b['Cabin']=[None,' Z99','C23 C25',''];b['Ticket']=[None,'NEW/999 123','12345',''];b['Name']=[None,'X, Novel. Y','Bad','X, Mr. Z']
        for v in r.ADDITIONS:
            aa,bb,info=r.prepare(a,b,v)
            self.assertEqual(aa.columns.tolist(),bb.columns.tolist());self.assertFalse(bb.isna().any().any())
            self.assertTrue(set(info['training_ids']).isdisjoint(info['validation_ids']))
    def test_same_information_h_i(self):
        a,b=self.train.iloc[:50],self.train.iloc[50:60]
        _,_,h=r.prepare(a,b,'H');_,_,i=r.prepare(a,b,'I')
        self.assertEqual(h['category_counts'],i['category_counts']);self.assertEqual(h['source_categories'],i['source_categories'])
        self.assertEqual(i['cat_features'],[])
    def test_grids(self):
        c=r.baseline()
        for n,count in [(40,30),(41,8),(42,9),(43,7),(44,16),(45,9)]:
            candidates=r.configs(n,c);self.assertEqual(len(candidates),count)
            for item in candidates:r.parameters(item,[])
    def test_invalid(self):
        for p in [dict(bootstrap_type='Bayesian',subsample=.8),dict(bootstrap_type='No',bagging_temperature=1),dict(bootstrap_type='No',subsample=.8)]:
            c=r.baseline();c['params'].update(p)
            with self.assertRaises(AssertionError):r.parameters(c,[])
    def test_median_and_target_are_training_only(self):
        a=self.train.iloc[:20].copy();b=self.train.iloc[20:23].copy()
        a['Age']=range(20);b['Age']=float('nan')
        aa,bb,info=r.prepare(a,b,'H')
        self.assertTrue(bb.Age.eq(9.5).all());self.assertNotIn('Survived',aa.columns)
        changed=b.copy();changed['Survived']=1-changed.Survived
        _,other,otherinfo=r.prepare(a,changed,'H')
        self.assertTrue(bb.equals(other));self.assertEqual(info,otherinfo)
    def test_ranking_uses_unrounded_values_and_complexity(self):
        f=r.pd.DataFrame([dict(condition='a',mean_validation_accuracy=.85,total_nodes=20,std_validation_accuracy=.01,total_actual_trees=5,order=0),dict(condition='b',mean_validation_accuracy=.85,total_nodes=10,std_validation_accuracy=.02,total_actual_trees=5,order=1),dict(condition='c',mean_validation_accuracy=.85000000000001,total_nodes=30,std_validation_accuracy=.03,total_actual_trees=5,order=2)])
        self.assertEqual(r.rank(f).condition.tolist(),['c','b','a'])
    def test_combination_scope_and_local_rounding(self):
        from experiment_grid_search import numeric_conditions,categorical_conditions,local_conditions
        base=r.json.loads((r.OUT/'exp044_catboost_selection.json').read_text(encoding='utf-8'))['best_config']
        self.assertEqual(len(numeric_conditions(base)),48);self.assertIn(base,numeric_conditions(base))
        self.assertEqual(len(categorical_conditions(base)),16)
        c=r.baseline();c['params']['iterations']=50
        local=local_conditions(c);self.assertEqual(len(local),15)
        self.assertIn(38,[x['params']['iterations'] for x in local])
        self.assertTrue(all(x['params']['iterations']>=1 for x in local))

if __name__=='__main__':unittest.main()
