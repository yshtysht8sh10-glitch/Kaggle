"""Exp020提出準備：標準5モデルの生存確率を各20%で平均する。"""

from pathlib import Path
from time import perf_counter
import sys
import json
import pickle
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ensemble_runner as er
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

MODELS = ["RandomForest", "GradientBoosting", "XGBoost", "LightGBM", "CatBoost"]
PREFIX = "exp020_submission"


def survival_probability(model, features, name):
    """列番号を決めつけずclasses_から生存クラス1の列を選ぶ。"""
    classes = np.asarray(model.classes_)
    assert sorted(classes.tolist()) == [0, 1]
    kwargs = {"thread_count": 1} if name == "CatBoost" else {}
    probability = np.asarray(model.predict_proba(features, **kwargs), dtype=np.float64)
    assert probability.shape == (len(features), 2)
    assert np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all()
    np.testing.assert_allclose(probability.sum(axis=1), 1, atol=1e-6)
    return probability[:, np.flatnonzero(classes == 1)[0]]


def soft_vote(probabilities):
    """Exp020と同じ確率平均・厳密な>0.5。ちょうど0.5は死亡0とする。"""
    values = np.asarray(probabilities, dtype=np.float64)
    assert values.ndim == 2 and values.shape[1] == 5
    assert np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all()
    mean = values.mean(axis=1)
    return mean, (mean > 0.5).astype(int)


def validate_submission(submission, test, probabilities):
    """提出形式と確率からの最終判定を両方検証し、行ずれ等を検出する。"""
    assert submission.columns.tolist() == ["PassengerId", "Survived"]
    assert len(submission) == len(test) == 418
    assert submission.PassengerId.is_unique
    assert submission.PassengerId.tolist() == test.PassengerId.tolist()
    assert not submission.isna().any().any()
    assert submission.Survived.isin([0, 1]).all()
    _, prediction = soft_vote(probabilities)
    np.testing.assert_array_equal(submission.Survived, prediction)


def main():
    started = perf_counter()
    output = er.ROOT / "submissions" / "exp020.csv"
    paths = [output] + [er.OUTPUT / f"{PREFIX}_{suffix}" for suffix in
                       ["parameters.json", "predictions.csv", "comparison.csv", "validation.json", "models.pkl"]]
    # 提出済みファイルや今回の作業結果を暗黙に更新しない。存在時はfit前に停止する。
    for path in paths:
        if path.exists():
            raise FileExistsError(f"既存ファイルを保持するため停止: {path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    er.OUTPUT.mkdir(parents=True, exist_ok=True)
    saved = json.loads((er.OUTPUT / "exp020_stacking_parameters.json").read_text(encoding="utf-8"))
    assert saved["base_models"] == MODELS and saved["no_best_tuned_base_parameters"]
    verification = json.loads((er.OUTPUT / "exp016_020_verification.json").read_text(encoding="utf-8"))
    assert verification["status"] == "PASS"
    env = er.environment()
    for package, version in saved["environment"]["versions"].items():
        assert env["versions"][package] == version, f"実験時とバージョン不一致: {package}"

    train = pd.read_csv(er.ROOT / "data" / "train.csv")
    test = pd.read_csv(er.ROOT / "data" / "test.csv")
    assert len(train) == 891 and train.PassengerId.is_unique and test.PassengerId.is_unique
    # 特徴量は予測の入力、Survivedは正解。目的変数を入力へ混ぜない。
    # 既存の前処理を再利用し、性別の数値化とtrainだけの中央値補完を行う。
    x_train, x_test, preprocessing = er.prepare(train, test, variant="A")
    assert x_train.columns.tolist() == er.BASE
    y = train.Survived
    models, parameters, probabilities, counts, warning_rows = {}, {}, [], [], []
    for name in MODELS:
        model = er.factory(name)
        specified = er.clean(model.get_params())
        # 外側5Foldすべての保存設定と全パラメータを照合する。
        # fit後に変わる自動learning_rate等を固定せず、同じ自動設定方針を保つ。
        for fold in range(1, 6):
            assert specified == saved["parameters_by_fold"][f"outer{fold}_refit_{name}"]["specified"], name
        if name == "LightGBM":
            import lightgbm
            lightgbm.register_logger(er.LIGHT_LOGGER)
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
            # fitは全891件の特徴と正解から規則を学ぶ。評価や追加探索はしない。
            begin = perf_counter()
            model.fit(x_train, y)
            fit_seconds = perf_counter() - begin
            # predict_probaは学習済み規則を用いて、未知418件の生存確率を求める。
            prob = survival_probability(model, x_test, name)
        assert er.clean(model.get_params()) == specified
        resolved = {}
        if name == "CatBoost":
            resolved = model.get_all_params()
        elif name == "XGBoost":
            resolved = json.loads(model.get_booster().save_config())
        elif name == "LightGBM":
            resolved = model.booster_.params
        parameters[name] = {"specified": specified, "resolved_full_training": er.clean(resolved),
                            "classes": model.classes_.tolist(), "fit_seconds": fit_seconds,
                            "saved_outer_folds_matched": 5}
        warning_rows += [{"model": name, "category": w.category.__name__, "message": str(w.message)} for w in caught]
        probabilities.append(prob)
        counts.append({"model": name, "survived": int((prob > 0.5).sum()), "died": int((prob <= 0.5).sum())})
        models[name] = model
    matrix = np.column_stack(probabilities)
    mean, prediction = soft_vote(matrix)
    submission = pd.DataFrame({"PassengerId": test.PassengerId, "Survived": prediction})
    validate_submission(submission, test, matrix)
    counts.append({"model": "SoftVoting", "survived": int(prediction.sum()), "died": int((prediction == 0).sum())})
    details = test[["PassengerId"] + er.BASE].copy()
    for i, name in enumerate(MODELS):
        details[f"{name}_survival_probability"] = matrix[:, i]
    details["mean_survival_probability"] = mean
    details["Survived"] = prediction
    comparison = {"reference": "exp012.csv", "available": False}
    old_path = output.parent / "exp012.csv"
    if old_path.exists():
        old = pd.read_csv(old_path)
        assert old.columns.tolist() == ["PassengerId", "Survived"] and old.PassengerId.is_unique
        assert set(old.PassengerId) == set(test.PassengerId) and old.Survived.isin([0, 1]).all()
        joined = submission.merge(old, on="PassengerId", suffixes=("", "_exp012"), validate="one_to_one", sort=False)
        same = joined.Survived == joined.Survived_exp012
        comparison.update(available=True, matched=int(same.sum()), changed=int((~same).sum()),
                          died_to_survived=int(((joined.Survived_exp012 == 0) & (joined.Survived == 1)).sum()),
                          survived_to_died=int(((joined.Survived_exp012 == 1) & (joined.Survived == 0)).sum()),
                          change_rate=float((~same).mean()))
        details["exp012_prediction"] = joined.Survived_exp012.to_numpy()
        details["changed_vs_exp012"] = (~same).to_numpy()
    # CSVはindex=Falseで余分な列を付けない。排他作成により既存提出を保護する。
    submission.to_csv(output, index=False, mode="x")
    reloaded = pd.read_csv(output)
    validate_submission(reloaded, test, matrix)
    details.to_csv(paths[2], index=False, mode="x")
    pd.DataFrame([comparison]).to_csv(paths[3], index=False, mode="x")
    er.write_json(paths[1], {"environment": env, "models": parameters, "preprocessing": preprocessing,
                            "weights": {name: 0.2 for name in MODELS}, "threshold": ">0.5; tie=0",
                            "train_count": len(train), "test_count": len(test)})
    result = {"status": "PASS", "counts": counts, "comparison": comparison, "submission": str(output),
              "wall_seconds": perf_counter() - started, "fit_count": 5, "warnings": warning_rows,
              "lightgbm_logs": er.LIGHT_LOGGER.rows, "all_saved_parameters_matched": True}
    er.write_json(paths[4], result)
    with paths[5].open("xb") as f:
        pickle.dump({"models": models, "preprocessing": preprocessing}, f, protocol=5)
    print(json.dumps(er.clean({k: v for k, v in result.items() if k not in ["warnings", "lightgbm_logs"]}), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
