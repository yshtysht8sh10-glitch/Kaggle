"""実データの保存済み結果から、候補生成規則と実効候補数の重複除外を検査。"""
import unittest
import json
from optimization_runner import previous,grid_candidates,read,PREFIX,key,local_candidates


class GridTests(unittest.TestCase):
    def test_grid_preserves_baseline_and_deduplicates_effective_features(self):
        _,_,base=previous(26)
        tables={i:read(f"{PREFIX(i)}_summary.csv") for i in range(21,26)}
        tables[21]["order"]=range(len(tables[21]))
        configs,rules=grid_candidates(base,tables)
        self.assertEqual(len(configs),48)
        self.assertEqual(len({key(p) for p in configs}),48)
        self.assertIn(key(base),[key(p) for p in configs])
        effective=[6 if p is None else p for p in rules["choices"]["max_features"]]
        self.assertEqual(len(set(effective)),2)
        self.assertTrue(all(p["loss"]==base["loss"] and p["criterion"]==base["criterion"] for p in configs))

    def test_local_overlap_is_reused_not_refit(self):
        _,_,base=previous(26)
        rows=local_candidates(base)
        self.assertEqual(sum(key(p)==key(base) for p in rows),1)
        self.assertLessEqual(len(rows),15)


if __name__=="__main__":unittest.main()
