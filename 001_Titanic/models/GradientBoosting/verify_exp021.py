"""追加fitなしでExp021の保存モデル・全段階確率・成果物を独立検査する。"""
from pathlib import Path
import json
import pickle
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import experiment_learning_rate_n_estimators as experiment


def main():
    er = experiment.er
    prefix = experiment.PREFIX
    cache = er.OUTPUT / prefix / "models"
    train, y, splits = er.data()
    # 0/1に近い確率のLog Lossでは微小な読込誤差も増幅される。
    # 許容差を広げず、書出しfloat64を往復保証するパーサで読み戻す。
    summary = pd.read_csv(er.OUTPUT / f"{prefix}_summary.csv", float_precision="round_trip")
    details = pd.read_csv(er.OUTPUT / f"{prefix}_details.csv", float_precision="round_trip")
    oof = pd.read_csv(er.OUTPUT / f"{prefix}_oof.csv", float_precision="round_trip")
    curves = pd.read_csv(er.OUTPUT / f"{prefix}_learning_curves.csv", float_precision="round_trip")
    assert len(summary) == 30 and len(details) == 150 and len(oof) == 26730
    assert len(curves) == 53750
    probability_stage_checks = 0
    with threadpool_limits(limits=1):
        for lr in experiment.RATE_VALUES:
            for fold, (ti, vi) in enumerate(splits, 1):
                a, b, info = er.prepare(train.iloc[ti], train.iloc[vi])
                def load(n):
                    path = cache / f"{experiment.condition(n, lr)}_outer_fold{fold}.pkl"
                    with path.open("rb") as f:
                        payload = pickle.load(f)
                    assert payload["signature"]["preprocessing"] == info
                    expected = er.factory("GradientBoosting", {"trees": n, "learning_rate": lr}).get_params()
                    assert payload["model"].get_params() == expected
                    return payload["model"]
                big = load(1000)
                # 学習・検証の両方で全共通段階の確率を照合。構造だけの確認で代用しない。
                large_a = list(big.staged_predict_proba(a))
                large_b = list(big.staged_predict_proba(b))
                for n in experiment.TREE_VALUES:
                    model = load(n)
                    cid = experiment.condition(n, lr)
                    f = oof[(oof.condition == cid) & (oof.fold == fold)]
                    assert f.PassengerId.tolist() == train.iloc[vi].PassengerId.tolist()
                    np.testing.assert_array_equal(f.actual, y.iloc[vi])
                    pa, pb = model.predict_proba(a)[:, 1], model.predict_proba(b)[:, 1]
                    np.testing.assert_allclose(f.probability, pb, rtol=1e-14, atol=1e-14)
                    np.testing.assert_array_equal(f.prediction, pb > .5)
                    row = details[(details.condition == cid) & (details.fold == fold)].iloc[0]
                    np.testing.assert_allclose(row.train_accuracy, er.metrics(y.iloc[ti], pa)["accuracy"], atol=1e-14)
                    for key, value in er.metrics(y.iloc[vi], pb).items():
                        np.testing.assert_allclose(row[f"validation_{key}"], value, rtol=1e-14, atol=1e-14)
                    for index, (sa, sb) in enumerate(zip(model.staged_predict_proba(a), model.staged_predict_proba(b))):
                        np.testing.assert_array_equal(sa, large_a[index])
                        np.testing.assert_array_equal(sb, large_b[index])
                        probability_stage_checks += 1
        recalculated = er.summary(details, oof).set_index("condition")
        for row in summary.itertuples():
            for key in ["mean_train_accuracy", "mean_validation_accuracy", "std_validation_accuracy", "accuracy_gap", "oof_accuracy", "oof_log_loss"]:
                np.testing.assert_allclose(getattr(row,key), recalculated.loc[row.condition,key], rtol=1e-13, atol=1e-14)
    er.write_json(er.OUTPUT / f"{prefix}_independent_verification.json", {
        "status":"PASS", "additional_classifier_fits":0, "saved_models_checked":150,
        "OOF_rows_checked":26730, "common_probability_stages_train_and_validation":probability_stage_checks,
        "fold_preprocessing_and_parameters_exact":True, "metrics_recomputed":True})
    print("PASS: 150 models, 26730 OOF rows, 53750 common stages (train + validation), 0 fits")


if __name__ == "__main__":
    main()
