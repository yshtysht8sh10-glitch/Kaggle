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

if __name__=='__main__':unittest.main()
