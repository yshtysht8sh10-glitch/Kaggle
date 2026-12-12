"""Exp026候補Aを全学習データで1回fitし、Kaggle手動提出用CSVを作る。"""
from pathlib import Path
from time import perf_counter
import sys
import json
import pickle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ensemble_runner as er
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from threadpoolctl import threadpool_limits

PARAMETERS = dict(ccp_alpha=0.0, criterion="friedman_mse", init=None, learning_rate=0.05,
    loss="log_loss", max_depth=3, max_features=6, max_leaf_nodes=None, min_impurity_decrease=0.0,
    min_samples_leaf=5, min_samples_split=2, min_weight_fraction_leaf=0.0, n_estimators=200,
    n_iter_no_change=None, random_state=42, subsample=0.7, tol=0.0001,
    validation_fraction=0.1, verbose=0, warm_start=False)
PREFIX = "exp026_submission"


def survival_probability(model, features):
    """classes_を確認し、生存1に対応する確率列を選ぶ。列位置を決めつけない。"""
    classes = np.asarray(model.classes_)
    assert sorted(classes.tolist()) == [0, 1]
    probabilities = np.asarray(model.predict_proba(features), dtype=np.float64)
    assert probabilities.shape == (len(features), 2)
    assert np.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-14)
    return probabilities[:, np.flatnonzero(classes == 1)[0]]


def validate(submission, test, probability):
    """形式だけでなくIDの対応・順序と、学習時と同じ判定境界も確認する。"""
    assert submission.columns.tolist() == ["PassengerId", "Survived"]
    assert len(submission) == len(test) == 418
    assert submission.PassengerId.is_unique
    assert submission.PassengerId.tolist() == test.PassengerId.tolist()
    assert not submission.isna().any().any()
    assert pd.api.types.is_integer_dtype(submission.Survived)
    assert submission.Survived.isin([0, 1]).all()
    assert np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all()
    # Exp026と同じく0.5を超えたら生存。同点はclasses_[0]の死亡とする。
    np.testing.assert_array_equal(submission.Survived, (probability > .5).astype(int))


def main():
    started = perf_counter()
    output = er.ROOT / "submissions" / "exp026.csv"
    suffixes = ["parameters.json", "predictions.csv", "comparison.csv", "validation.json", "independent_verification.json", "model.pkl"]
    paths = {s: er.OUTPUT / f"{PREFIX}_{s}" for s in suffixes}
    # 既存CSVや今回の成果物があれば、学習より前に停止して提出物を保護する。
    for path in [output] + list(paths.values()):
        if path.exists():
            raise FileExistsError(f"既存ファイルを上書きせず停止: {path}")
    saved = json.loads((er.OUTPUT / "exp026_gradientboosting_parameters.json").read_text(encoding="utf-8"))
    candidate = json.loads((er.OUTPUT / "exp026_final_candidates.json").read_text(encoding="utf-8"))["A"]
    assert candidate["metrics"]["condition"] == "c034" and candidate["parameters"] == PARAMETERS
    assert len(PARAMETERS) == 20
    for fold in range(1, 6):
        assert PARAMETERS == saved["parameters_by_fold"][f"c034_{fold}"]
    env = er.environment()
    assert all(env["versions"][name] == version for name, version in saved["environment"]["versions"].items())
    train = pd.read_csv(er.ROOT / "data" / "train.csv")
    test = pd.read_csv(er.ROOT / "data" / "test.csv")
    assert len(train) == 891 and train.PassengerId.is_unique and test.PassengerId.is_unique
    # 特徴量は予測の入力、Survivedは正解。目的変数を入力に混ぜない。
    # 同じ既存関数で性別を数値化し、trainだけの中央値をtestにも適用する。
    a, b, preprocessing = er.prepare(train, test)
    assert a.columns.tolist() == b.columns.tolist() == er.BASE
    model = GradientBoostingClassifier(**PARAMETERS)
    assert model.get_params() == PARAMETERS
    with threadpool_limits(limits=1):
        # fitは全891件から規則を学ぶ。独立検証ではこのモデルを再利用し、再fitしない。
        begin = perf_counter(); model.fit(a, train.Survived); fit_seconds = perf_counter() - begin
        # predict_probaは未知418件の生存確率を返す。Exp021と同じくこの処理だけを推論計測。
        begin = perf_counter(); probability = survival_probability(model, b); predict_seconds = perf_counter() - begin
        prediction = model.predict(b).astype(int)
        full_train_accuracy = er.metrics(train.Survived, survival_probability(model, a))["accuracy"]
    assert model.get_params() == PARAMETERS and len(model.estimators_) == 200
    submission = pd.DataFrame({"PassengerId": test.PassengerId, "Survived": prediction})
    validate(submission, test, probability)
    comparisons = []
    for number in [1, 3, 4, 6, 12, 20]:
        old_path = output.parent / f"exp{number:03d}.csv"
        if not old_path.exists():
            comparisons.append({"reference": old_path.name, "available": False}); continue
        old = pd.read_csv(old_path)
        assert old.columns.tolist() == ["PassengerId", "Survived"] and old.PassengerId.is_unique
        assert set(old.PassengerId) == set(test.PassengerId) and old.Survived.isin([0, 1]).all()
        joined = submission.merge(old, on="PassengerId", suffixes=("", "_old"), sort=False, validate="one_to_one")
        same = joined.Survived == joined.Survived_old
        comparisons.append(dict(reference=old_path.name, available=True, matched=int(same.sum()),
            changed=int((~same).sum()), match_rate=float(same.mean()),
            died_to_survived=int(((joined.Survived_old == 0) & (joined.Survived == 1)).sum()),
            survived_to_died=int(((joined.Survived_old == 1) & (joined.Survived == 0)).sum())))
    structures = er.structure(model, "GradientBoosting")
    serialized = pickle.dumps(model, protocol=5)
    metadata = dict(parameters=PARAMETERS, saved_condition="Exp026/c034 candidate A", matched_folds=5,
        environment=env, preprocessing=preprocessing, classes=model.classes_.tolist(),
        fit_seconds=fit_seconds, predict_proba_seconds=predict_seconds, model_bytes=len(serialized),
        size_definition="pickle protocol5 uncompressed model only", tree_count=len(structures),
        tree_structure=structures, feature_importance=dict(zip(er.BASE, map(float, model.feature_importances_))),
        full_training_accuracy=full_train_accuracy, full_training_accuracy_is_not_cv=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    # index=Falseで余分な列を付けず、排他作成で既存提出CSVを上書きしない。
    submission.to_csv(output, index=False, mode="x")
    validate(pd.read_csv(output), test, probability)
    details = test[["PassengerId"] + er.BASE].copy()
    details["Survived"] = prediction; details["survival_probability"] = probability
    details.to_csv(paths["predictions.csv"], index=False, mode="x")
    pd.DataFrame(comparisons).to_csv(paths["comparison.csv"], index=False, mode="x")
    er.write_json(paths["parameters.json"], metadata)
    with paths["model.pkl"].open("xb") as file:
        file.write(serialized)
    result = dict(status="PASS", train_count=891, prediction_count=418, survived=int(prediction.sum()),
        died=int((prediction == 0).sum()), classifier_fits=1, submission=str(output), comparison=comparisons,
        fit_seconds=fit_seconds, predict_proba_seconds=predict_seconds, model_bytes=len(serialized),
        wall_seconds=perf_counter()-started)
    er.write_json(paths["validation.json"], result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
