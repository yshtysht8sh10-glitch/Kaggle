"""Exp052: 確定済みのExp049・050を全件で学習し、提出候補を作る。"""
import hashlib
import json
import pickle
from itertools import combinations
from time import perf_counter

import lightgbm
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from main import survival_probability
from voting_inputs import OUT, er, load_json, read

DIR = OUT / "exp052_final_submission"
SUBMISSIONS = er.ROOT / "submissions"
FAMILIES = dict(DT="DecisionTree", RF="RandomForest", GB="GradientBoosting",
                XGB="XGBoost", LGB="LightGBM", CB="CatBoost")


def fixed_configurations():
    """探索台帳からExp049の先頭とExp050のLogLoss最小行を照合する。"""
    integer = read("exp049_voting_results.csv").iloc[0]
    learned = read("exp050_voting_results.csv").sort_values("log_loss").iloc[0]
    names = integer.configuration.split("+")
    raw = json.loads(integer.integer_weights)
    assert names == ["DT", "RF", "GB_A", "XGB_A", "LGB_A", "CB_A"]
    assert raw == [2, 3, 4, 1, 3, 2]
    np.testing.assert_array_equal(np.array(raw) / sum(raw), json.loads(integer.weights))
    assert learned.configuration == "DT+GB_B+XGB_C+LGB_A+CB_A"
    weights = json.loads(learned.weights)
    assert weights == [0., 0.6069805635543702, 0., 0.14178629051209335, 0.2512331459335364]
    return {"exp049": dict(zip(names, raw)),
            "exp050": {name: weight for name, weight in zip(learned.configuration.split("+"), weights) if weight > 0}}


def model_parameters(names):
    """統合探索の定義を各系列の候補原本と突き合わせる。"""
    saved = load_json("exp047_voting_sources.json")["definitions"]
    originals = {}
    for number, prefix in [(26, "GB"), (32, "XGB"), (39, "LGB"), (46, "CB")]:
        raw = load_json(f"exp{number:03d}_final_candidates.json")
        originals.update({f"{prefix}_{key}": value for key, value in raw.get("candidates", raw).items()})
    originals["DT"] = {"parameters": er.factory("DecisionTree").get_params()}
    originals["RF"] = {"parameters": load_json("exp012_submission_parameters.json")["model_parameters"]}
    results = {}
    for name in names:
        definition = saved[name]
        original = originals[name]
        if name == "CB_A":
            assert definition["config"] == original["config"] and original["config"]["variant"] == "A"
            by_fold = original["specified_by_fold"]
            assert definition["specified_by_fold"] == by_fold and set(by_fold) == set("12345")
            params = by_fold["1"]
            assert all(value == params for value in by_fold.values())
            assert not params["cat_features"]
        else:
            params = original["parameters"]
            assert definition["parameters"] == params
        results[name] = params
    return results


def weighted_probability(probabilities, weights):
    matrix = np.column_stack([probabilities[name] for name in weights])
    raw = np.array(list(weights.values()), dtype=float)
    assert np.isfinite(matrix).all() and ((0 <= matrix) & (matrix <= 1)).all()
    assert (raw > 0).all()
    # 整数重みの積和を合計で割る。厳密な0.5は生存にしない。
    average = np.average(matrix, axis=1, weights=raw)
    independent = np.array([sum(value * w for value, w in zip(row, raw)) / sum(raw) for row in matrix])
    np.testing.assert_allclose(average, independent, rtol=0, atol=2e-15)
    np.testing.assert_array_equal(average > .5, independent > .5)
    return average


def validate(frame, ids, probability):
    assert frame.columns.tolist() == ["PassengerId", "Survived"]
    assert len(frame) == 418 and frame.PassengerId.is_unique and not frame.isna().any().any()
    np.testing.assert_array_equal(frame.PassengerId, ids)
    assert pd.api.types.is_integer_dtype(frame.Survived) and frame.Survived.isin([0, 1]).all()
    np.testing.assert_array_equal(frame.Survived, probability > .5)


def tree_count(model, family):
    return (model.get_booster().num_boosted_rounds() if family == "XGBoost"
            else len(er.structure(model, family)))


def measure(model, x, family):
    start = perf_counter()
    p = survival_probability(model, x, family)
    return p, perf_counter() - start


def historical(test, x):
    """提出済みラベルと確率をIDで照合。旧モデルは保存済みExp020から再推論する。"""
    output, cost = {}, {}
    sources = {"exp012": ("SurvivalProbability", read("exp012_submission_predictions.csv")),
               "exp020": ("mean_survival_probability", read("exp020_submission_predictions.csv"))}
    for key, (column, frame) in sources.items():
        labels = pd.read_csv(SUBMISSIONS / f"{key}.csv").set_index("PassengerId", verify_integrity=True)
        reference = frame.set_index("PassengerId", verify_integrity=True)
        assert set(reference.index) == set(labels.index) == set(test.PassengerId)
        probabilities = reference.loc[test.PassengerId, column].to_numpy()
        np.testing.assert_array_equal(labels.loc[test.PassengerId].Survived, reference.loc[test.PassengerId].Survived)
        validate(labels.loc[test.PassengerId].reset_index(), test.PassengerId, probabilities)
        output[key] = probabilities
    with (OUT / "exp020_submission_models.pkl").open("rb") as file:
        models = pickle.load(file)["models"]
    meta = load_json("exp020_submission_parameters.json")["models"]
    assert er.clean(models["RandomForest"].get_params()) == load_json("exp012_submission_parameters.json")["model_parameters"]
    probabilities, timing = {}, {}
    for name, model in models.items():
        probabilities[name], timing[name] = measure(model, x, name)
    np.testing.assert_array_equal(probabilities["RandomForest"], output["exp012"])
    begin = perf_counter()
    mean = np.column_stack(list(probabilities.values())).mean(axis=1)
    blend_time = perf_counter() - begin
    np.testing.assert_array_equal(mean, output["exp020"])
    for key, terms in [("exp012", ["RandomForest"]), ("exp020", list(models))]:
        cost[key] = dict(model_count=len(terms), trees=sum(tree_count(models[n], n) for n in terms),
                         bytes=sum(len(pickle.dumps(models[n], protocol=5)) for n in terms),
                         fit_seconds=sum(meta[n]["fit_seconds"] for n in terms),
                         fit_source="Exp020記録（Exp012は一致したRFの参考値）" if key=="exp012" else "Exp020提出時",
                         predict_seconds=sum(timing[n] for n in terms) + (blend_time if key=="exp020" else 0.))
    return output, cost


def compare(probabilities):
    rows = []
    for old, new in combinations(probabilities, 2):
        p, q = probabilities[old], probabilities[new]
        a, b = p > .5, q > .5
        rows.append(dict(reference=old, candidate=new, matched=int((a == b).sum()), changed=int((a != b).sum()),
                         death_to_survival=int((~a & b).sum()), survival_to_death=int((a & ~b).sum()),
                         probability_correlation=float(np.corrcoef(p, q)[0, 1])))
    return pd.DataFrame(rows)


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def protection_manifest():
    """前回の記録があれば再利用し、開始時のハッシュを保持する。"""
    path = DIR / "protection.json"
    if not path.exists():
        DIR.mkdir(parents=True, exist_ok=True)
        files = [p for root in (OUT, er.ROOT / "data", SUBMISSIONS)
                 for p in root.rglob("*") if p.is_file() and DIR not in p.parents]
        with path.open("x", encoding="utf-8") as stream:
            json.dump({str(p): sha256(p) for p in files}, stream, indent=2)
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    start = perf_counter()
    configurations = fixed_configurations()
    paths = {key: SUBMISSIONS / f"{key}.csv" for key in configurations}
    artifact_names = ("parameters.json", "predictions.csv", "comparison.csv", "counts_cost.csv", "models.pkl", "validation.json")
    for path in [*paths.values(), *(DIR / name for name in artifact_names)]:
        if path.exists():
            raise FileExistsError(f"既存ファイルを保持します: {path}")
    protection = protection_manifest()
    assert protection
    train, test = [pd.read_csv(er.ROOT / "data" / f"{name}.csv") for name in ("train", "test")]
    assert len(train) == 891 and len(test) == 418 and train.PassengerId.is_unique and test.PassengerId.is_unique
    x_train, x_test, prep = er.prepare(train, test)
    assert list(x_train) == list(x_test) == er.BASE
    independent = test[er.BASE].assign(Sex=test.Sex.map({"male": 0, "female": 1}))
    medians = train[er.BASE].assign(Sex=train.Sex.map({"male": 0, "female": 1})).median()
    pd.testing.assert_frame_equal(independent.fillna(medians), x_test)
    cat = er.load_module("exp052_catboost_preprocessing", er.ROOT / "models/CatBoost/optimization_runner.py")
    ca, cb, cat_info = cat.prepare(train.drop(columns="Survived"), test, "A")
    pd.testing.assert_frame_equal(ca, x_train)
    pd.testing.assert_frame_equal(cb, x_test)
    assert cat_info["cat_features"] == []
    names = list(dict.fromkeys(name for weights in configurations.values() for name in weights))
    expected = model_parameters(names)
    models, audit, member = {}, {}, {}
    lightgbm.register_logger(er.LIGHT_LOGGER)
    with threadpool_limits(limits=1):
        probabilities, costs = historical(test, x_test)
        for name in names:
            family = FAMILIES[name.split("_")[0]]
            params = dict(expected[name])
            if params.get("missing") == "nan":
                params["missing"] = np.nan
            model = type(er.factory(family))(**params)
            assert er.clean(model.get_params()) == expected[name], name
            begin = perf_counter()
            model.fit(x_train, train.Survived)
            fit_seconds = perf_counter() - begin
            assert er.clean(model.get_params()) == expected[name]
            learned_features = model.feature_names_ if family == "CatBoost" else list(model.feature_names_in_)
            assert learned_features == er.BASE
            member[name], predict_seconds = measure(model, x_test, family)
            effective = (model.get_all_params() if family == "CatBoost" else
                         json.loads(model.get_booster().save_config()) if family == "XGBoost" else
                         model.booster_.params if family == "LightGBM" else expected[name])
            models[name] = model
            audit[name] = dict(family=family, specified=expected[name], effective=effective, classes=model.classes_.tolist(),
                               trees=tree_count(model, family), bytes=len(pickle.dumps(model, protocol=5)),
                               fit_seconds=fit_seconds, predict_seconds=predict_seconds)
        for key, weights in configurations.items():
            begin = perf_counter()
            matrix = np.column_stack([member[name] for name in weights])
            p = np.average(matrix, axis=1, weights=list(weights.values()))
            blend_seconds = perf_counter() - begin
            np.testing.assert_array_equal(p, weighted_probability(member, weights))
            probabilities[key] = p
            costs[key] = dict(model_count=len(weights), **{metric: sum(audit[n][metric] for n in weights)
                              for metric in ("trees", "bytes", "fit_seconds", "predict_seconds")}, fit_source="Exp052全件学習")
            costs[key]["predict_seconds"] += blend_seconds
        with (DIR / "models.pkl").open("xb") as file:
            pickle.dump({"models": models, "medians": prep["medians"], "weights": configurations}, file, protocol=5)
        # 保存モデルを再読込し、保存中央値からテスト特徴量を独立に再構成する。
        with (DIR / "models.pkl").open("rb") as file:
            saved = pickle.load(file)
        restored_x = independent.fillna(pd.Series(saved["medians"]))
        restored = {n: survival_probability(model, restored_x, audit[n]["family"]) for n, model in saved["models"].items()}
        for key, weights in saved["weights"].items():
            np.testing.assert_array_equal(probabilities[key], weighted_probability(restored, weights))
    for file, checksum in protection.items():
        assert sha256(file) == checksum, file
    details = pd.DataFrame({"PassengerId": test.PassengerId, **member})
    for key, p in probabilities.items():
        details[f"{key}_probability"], details[f"{key}_prediction"] = p, (p > .5).astype(int)
        costs[key].update(survived=int((p > .5).sum()), died=int((p <= .5).sum()),
                          near_threshold=int(((p >= .49) & (p <= .51)).sum()), ties=int((p == .5).sum()))
    details.to_csv(DIR / "predictions.csv", index=False, mode="x")
    counts = pd.DataFrame.from_dict(costs, orient="index")
    counts.to_csv(DIR / "counts_cost.csv", index_label="model", mode="x")
    comparisons = compare(probabilities)
    comparisons.to_csv(DIR / "comparison.csv", index=False, mode="x")
    normalized = {key: {n: w / sum(weights.values()) for n, w in weights.items()} for key, weights in configurations.items()}
    for weight in normalized.values():
        np.testing.assert_allclose(sum(weight.values()), 1, atol=1e-15, rtol=0)
    er.write_json(DIR / "parameters.json", dict(models=audit, raw_weights=configurations, normalized_weights=normalized,
                  threshold=">0.5", features=er.BASE, preprocessing=prep, environment=er.environment()))
    for key, path in paths.items():
        submission = pd.DataFrame({"PassengerId": test.PassengerId, "Survived": (probabilities[key] > .5).astype(int)})
        validate(submission, test.PassengerId, probabilities[key])
        submission.to_csv(path, mode="x", index=False)
        validate(pd.read_csv(path), test.PassengerId, probabilities[key])
    er.write_json(DIR / "validation.json", dict(status="PASS", train=891, test=418, fits=len(models),
                  protected_files=len(protection), outputs={k: str(v) for k,v in paths.items()},
                  checks=["parameters", "class_order", "independent_weighting", "saved_model_reload", "historical_predictions",
                          "preprocessing", "submission_readback", "artifact_hashes"], wall_seconds=perf_counter()-start))
    print(counts.to_string(), comparisons.to_string(index=False), sep="\n\n")


if __name__ == "__main__":
    main()
