"""提出の境界テストと、保存モデルによる独立再予測。モデルのfitは行わない。"""
import unittest
import sys
import json
import pickle
import hashlib
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import main as submission


class SubmissionTests(unittest.TestCase):
    def test_all_parameters_match_five_saved_folds(self):
        er = submission.er
        data = json.loads((er.OUTPUT / "exp026_gradientboosting_parameters.json").read_text(encoding="utf-8"))
        self.assertEqual(len(submission.PARAMETERS), 20)
        for fold in range(1, 6):
            self.assertEqual(submission.PARAMETERS, data["parameters_by_fold"][f"c034_{fold}"])

    def test_training_median_only(self):
        train, _, _ = submission.er.data()
        a, b = train.iloc[:10].copy(), train.iloc[10:15].copy()
        a["Age"] = np.arange(10, dtype=float); b["Age"] = np.nan
        x, z, info = submission.er.prepare(a, b)
        self.assertTrue(z.Age.eq(4.5).all())
        self.assertEqual(info["medians"]["Age"], 4.5)
        self.assertEqual(x.columns.tolist(), submission.er.BASE)
        self.assertNotIn("Survived", x)

    def test_format_order_integer_and_tie(self):
        test = pd.DataFrame({"PassengerId": np.arange(892, 1310)})
        valid = test.assign(Survived=0)
        submission.validate(valid, test, np.full(418, .5))
        for bad in [valid.iloc[::-1], valid.assign(Survived=0.0), valid.assign(index=0)]:
            with self.assertRaises(AssertionError):
                submission.validate(bad, test, np.full(418, .5))

    def test_class_order_and_invalid_probability(self):
        class Fake:
            classes_ = np.array([1, 0])
            def predict_proba(self, _):return np.array([[.8, .2]])
        np.testing.assert_array_equal(submission.survival_probability(Fake(), [1]), [.8])
        test = pd.DataFrame({"PassengerId": np.arange(418)})
        for value in [float("nan"), -.1, 1.1]:
            with self.assertRaises(AssertionError):
                submission.validate(test.assign(Survived=0), test, np.full(418, value))


def independent_verification():
    er = submission.er
    train = pd.read_csv(er.ROOT / "data/train.csv"); test = pd.read_csv(er.ROOT / "data/test.csv")
    params = json.loads((er.OUTPUT / "exp026_submission_parameters.json").read_text(encoding="utf-8"))
    with (er.OUTPUT / "exp026_submission_model.pkl").open("rb") as file:model = pickle.load(file)
    assert model.get_params() == params["parameters"] == submission.PARAMETERS
    # 保存された補完値を使って独立に変換し、trainから計算した値とも一致させる。
    a, b = train[er.BASE].copy(), test[er.BASE].copy()
    for f in [a, b]:f["Sex"] = f.Sex.map({"male": 0, "female": 1})
    assert a.median().to_dict() == params["preprocessing"]["medians"]
    b = b.fillna(params["preprocessing"]["medians"])
    with threadpool_limits(limits=1):
        proba = submission.survival_probability(model, b)
        label = model.predict(b).astype(int)
    csv = pd.read_csv(er.ROOT / "submissions/exp026.csv")
    details = pd.read_csv(er.OUTPUT / "exp026_submission_predictions.csv", float_precision="round_trip")
    submission.validate(csv, test, proba)
    np.testing.assert_array_equal(csv.Survived, label)
    np.testing.assert_array_equal(details.survival_probability, proba)
    assert len(model.estimators_) == 200
    assert er.structure(model, "GradientBoosting") == params["tree_structure"]
    assert (er.OUTPUT / "exp026_submission_model.pkl").stat().st_size == params["model_bytes"]
    snapshot = json.loads((Path(tempfile.gettempdir()) / "exp026_submission_snapshot.json").read_text())
    for path, expected in snapshot["files"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, path
    assert (er.ROOT / "experiments.csv").read_text(encoding="utf-8-sig") == snapshot["ledger"]
    # 再実行がfit前に停止することも検査する。検証による追加fitは0。
    try:submission.main()
    except FileExistsError:pass
    else:raise AssertionError("上書き防止が働いていません")
    result = dict(status="PASS", additional_fits=0, full_parameters_match=True,
        independent_prediction_exact=True, preprocessing_training_only=True, CSV_checks_passed=True,
        model_structure_and_size_match=True, protected_files_unchanged=len(snapshot["files"]), overwrite_guard=True)
    er.write_json(er.OUTPUT / "exp026_submission_independent_verification.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if "--verify" in sys.argv:independent_verification()
    else:unittest.main()
