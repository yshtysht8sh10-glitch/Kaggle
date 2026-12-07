"""欠損・未知カテゴリ・Fold内集計の回帰テスト。モデル学習は行わない。"""

import unittest
import pandas as pd
import feature_engineering as fe


def rows(tickets):
    return pd.DataFrame({"Pclass":3,"Sex":"male","Age":20.,"SibSp":0,"Parch":0,"Fare":10.,
                         "Name":"Example, Mr. Person","Cabin":None,"Embarked":"S","Ticket":tickets})


class FeatureTests(unittest.TestCase):
    def test_cabin_missing_multiple_and_unparseable(self):
        a=rows(["1"]*5);a["Cabin"]=[None,"  ","b57 B59 B63","?? C22","C85"]
        f=fe.create_row_features(a)
        self.assertEqual(f.HasCabin.tolist(),[0,0,1,1,1])
        self.assertEqual(f.CabinCount.tolist(),[0,0,3,2,1])
        self.assertEqual(f.CabinDeck.tolist(),["Unknown","Unknown","B","Unknown","C"])

    def test_normalization_and_prefix(self):
        self.assertEqual(fe.normalize_ticket(" a/5 001 "),fe.normalize_ticket("A.5.001"))
        self.assertNotEqual(fe.normalize_ticket("001"),fe.normalize_ticket("1"))
        self.assertEqual(fe.ticket_prefix(" a/5 21171 "),"A5")
        self.assertEqual(fe.ticket_prefix("STON/O2. 3101282"),"STONO2")
        self.assertEqual(fe.ticket_prefix(" 12345 "),"Numeric")
        self.assertEqual(fe.ticket_prefix(None),"Unknown")

    def test_ticket_self_count_and_validation_not_transductive(self):
        train=rows(["A/5 001","A.5.001",None,""])
        valid=rows(["A/5 001","A/5 001","NEW99",None,""])
        prep=fe.FoldPreprocessor(["TicketGroupSize"])
        a=prep.fit_transform(train);before=prep.metadata()
        b=prep.transform(valid)
        self.assertEqual(a.TicketGroupSize.tolist(),[2,2,1,1])
        self.assertEqual(b.TicketGroupSize.tolist(),[3,3,1,1,1])
        self.assertEqual(prep.metadata(),before)

    def test_prefix_rare_threshold_and_unknown(self):
        train=rows([f"PC {n}" for n in range(10)]+[f"CA {n}" for n in range(9)]+[None])
        valid=rows(["PC 123","CA 99","ZZ 12",None,"12345"])
        prep=fe.FoldPreprocessor(["TicketPrefix"]);a=prep.fit_transform(train);b=prep.transform(valid)
        self.assertEqual(int(a.TicketPrefix_PC.sum()),10)
        self.assertEqual(int(a.TicketPrefix_Rare.sum()),9)
        self.assertEqual(b.TicketPrefix_Rare.tolist(),[0.,1.,1.,0.,1.])
        self.assertEqual(b.TicketPrefix_Unknown.tolist(),[0.,0.,0.,1.,0.])
        self.assertNotIn("TicketPrefix_ZZ",b)

    def test_fold_median_unknown_categories_and_column_order(self):
        train=rows(["1","2","3"]);train["Age"]=[10.,20.,None]
        valid=rows(["4","5"]);valid["Age"]=[None,9999.];valid["Cabin"]=["Z99",None]
        valid["Embarked"]=["Q",None];valid["Name"]=["New, Sir. Person",None]
        prep=fe.FoldPreprocessor(["CabinDeck","Embarked","Title"])
        a=prep.fit_transform(train);before=prep.metadata();b=prep.transform(valid)
        self.assertEqual(b.Age.tolist(),[15.,9999.]);self.assertEqual(a.columns.tolist(),b.columns.tolist())
        self.assertEqual(b.Embarked_Q.tolist(),[1.,0.]);self.assertEqual(b.Embarked_Unknown.tolist(),[0.,1.])
        self.assertNotIn("CabinDeck_Z",b);self.assertNotIn("Title_Sir",b)
        self.assertEqual(b.Title_Unknown.tolist(),[0.,1.]);self.assertEqual(prep.metadata(),before)

    def test_target_independence_and_unchanged_title_definition(self):
        raw=rows(["1","2","3"]);raw["Name"]=["A, Mlle. B","A, Miss. B","bad format"]
        raw["Survived"]=[0,1,0]
        f=fe.create_row_features(raw)
        self.assertEqual(f.Title.tolist(),["Mlle","Miss","Unknown"])
        changed=raw.copy();changed.Survived=1-raw.Survived
        pd.testing.assert_frame_equal(f,fe.create_row_features(changed))
        prep=fe.FoldPreprocessor(fe.ADDITIONS);encoded=prep.fit_transform(raw)
        self.assertFalse(any(name.startswith(("FamilySize","IsAlone","FarePerPerson","Survived")) for name in encoded))


if __name__ == "__main__":unittest.main(verbosity=2)
