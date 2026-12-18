"""Exp051。固定候補の再評価と、外側評価から隔離した統合方式の評価。"""
import hashlib
import json
import math
import pickle
import sys
from collections import Counter
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from voting_inputs import OUT, NAMES, er, aligned, load_json, read
from voting_search import Evaluation, configurations, equal, integer_weights, optimize, ranked

PREFIX = "exp051_nested_cv"
DIR = OUT / PREFIX
OLD = ("RF", "old_GB", "old_XGB", "old_LGB", "old_CB")
FIXED = {
    "Exp012": (("RF",), [1]),
    "Exp020": (OLD, [.2]*5),
    "Exp048": (("DT", "GB_B", "XGB_B", "LGB_A"), [.25]*4),
    "Exp049": (("DT", "RF", "GB_A", "XGB_A", "LGB_A", "CB_A"), np.array([2, 3, 4, 1, 3, 2])/15),
    "Exp050": (("GB_B", "LGB_A", "CB_A"), [.6069805635543702, .14178629051209335, .2512331459335364]),
}


def digest(data):
    return hashlib.sha256(json.dumps(er.clean(data), sort_keys=True).encode()).hexdigest()


def split(indices, labels, seed=42):
    for a, b in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(indices, labels.iloc[indices]):
        training, valid = indices[a], indices[b]
        assert not np.intersect1d(training, valid).size
        yield training, valid


class InnerEvaluation(Evaluation):
    """既存の投票とSLSQPを使用し、内側Foldだけを採点する。"""
    def __init__(self, matrix, truth, folds):
        self.matrix = matrix
        self.truth = truth.astype(bool)
        self.masks = (folds[:, None] == np.arange(1, 6)).astype(float)
        self.sizes = self.masks.sum(axis=0).astype(int)
        self.scale = int(np.lcm.reduce(self.sizes))

    def metrics(self, probabilities):
        counts = (((probabilities > .5) == self.truth) @ self.masks).astype(np.int64)
        scaled = counts * (self.scale // self.sizes)
        totals = scaled.sum(axis=1)
        eps = np.finfo(float).eps
        loss = -np.log(np.clip(np.where(self.truth, probabilities, 1-probabilities), eps, 1-eps)).mean(axis=1)
        return dict(mean_accuracy=totals/(5*self.scale), seed_sd=np.sqrt(5*(scaled**2).sum(axis=1)-totals**2)/(5*self.scale),
                    log_loss=loss, fold_accuracy=list(map(json.dumps, (counts/self.sizes).tolist())))


def select(matrix, truth, folds):
    evaluator = InnerEvaluation(matrix, truth, folds)
    timings = {}
    tick = perf_counter()
    configs = configurations()
    assert len(configs) == 1583
    uniform = ranked(equal(evaluator, configs))
    timings["equal_seconds"] = perf_counter()-tick
    tick = perf_counter()
    best = {}
    searched = 0
    for config in uniform.head(30).configuration:
        names = tuple(config.split("+"))
        raw = integer_weights(len(names))
        searched += len(raw)
        frames = []
        for batch in np.array_split(raw, math.ceil(len(raw)/256)):
            frames.append(evaluator.evaluate(names, batch/batch.sum(axis=1, keepdims=True), batch))
        best[config] = ranked(pd.concat(frames)).iloc[0]
    integer = ranked(pd.DataFrame(best.values()))
    timings.update(integer_seconds=perf_counter()-tick, integer_conditions=searched)
    tick = perf_counter()
    optimized = []
    for config, row in best.items():
        names = tuple(config.split("+"))
        for mode, weights in (("equal", np.full(len(names), 1/len(names))), ("integer", np.array(json.loads(row.weights)))):
            optimized.append(optimize(evaluator, names, weights, mode))
    learned = pd.concat(optimized, ignore_index=True)
    assert learned.converged.all()
    learned = learned.sort_values(["log_loss", "mean_accuracy", "seed_sd", "model_count", "configuration", "weights"],
                                 ascending=[True, False, True, True, True, True])
    timings["optimizer_seconds"] = perf_counter()-tick
    return {"Exp048": uniform.iloc[0].to_dict(), "Exp049": integer.iloc[0].to_dict(),
            "Exp050": learned.iloc[0].to_dict()}, timings, learned


class Experiment:
    def __init__(self):
        self.train, self.labels, _ = er.data()
        self.indices = np.arange(len(self.train))
        self.definitions = load_json("exp047_voting_sources.json")["definitions"]
        self.old = load_json("exp020_stacking_parameters.json")
        for nickname, name in zip(OLD[1:], self.old["base_models"][1:]):
            params = [self.old["parameters_by_fold"][f"outer{i}_refit_{name}"]["specified"] for i in range(1, 6)]
            assert all(p == params[0] for p in params)
            self.definitions[nickname] = dict(parameters=params[0], family=name, source="Exp020")
        self.cat = er.load_module("exp051_catboost_features", er.ROOT/"models/CatBoost/optimization_runner.py")
        self.fit_audit = []
        er.write_json(DIR/"candidate_definitions.json", self.definitions)

    def model(self, name, a, b):
        definition = self.definitions[name]
        family = {"DT":"DecisionTree", "RF":"RandomForest", "GB":"GradientBoosting",
                  "XGB":"XGBoost", "LGB":"LightGBM", "CB":"CatBoost"}.get(name.split("_")[0], definition.get("family"))
        params = dict(definition["parameters"]) if "parameters" in definition else dict(definition["specified_by_fold"]["1"])
        if "config" in definition:
            x, z, info = self.cat.prepare(a, b, definition["config"]["variant"])
            assert info["cat_features"] == params["cat_features"]
        else:
            x, z, info = er.prepare(a, b)
        if params.get("missing") == "nan":
            params["missing"] = np.nan
        classes = {"DecisionTree": DecisionTreeClassifier, "RandomForest": RandomForestClassifier, "GradientBoosting": GradientBoostingClassifier}
        if family in classes:
            model = classes[family](**params)
        else:
            model = type(er.factory(family))(**params)
        return model, x, z, info, family

    def fit(self, name, training, valid, context):
        assert not np.intersect1d(training, valid).size
        a = self.train.iloc[training]
        # 検証側のラベルは変換関数にも渡さない。
        b = self.train.iloc[valid].drop(columns="Survived")
        model, x, z, info, family = self.model(name, a.drop(columns="Survived"), b)
        assert info["training_ids"] == a.PassengerId.tolist() and info["validation_ids"] == b.PassengerId.tolist()
        signature = digest(dict(parameters=model.get_params(), preprocessing=info,
                                X=x.to_dict("list"), validation=z.to_dict("list"),
                                y=self.labels.iloc[training].tolist()))
        path = DIR/"models"/f"{context}_{name}.pkl"
        opt = {"thread_count":1} if family == "CatBoost" else {}
        if path.exists():
            with path.open("rb") as file:
                saved = pickle.load(file)
            assert saved["signature"] == signature
            np.testing.assert_array_equal(saved["probability"], saved["model"].predict_proba(z, **opt)[:, 1])
            self.fit_audit.append(dict(saved["audit"], reused=True))
            return saved["probability"], saved["audit"]
        tick = perf_counter()
        model.fit(x, self.labels.iloc[training])
        elapsed = perf_counter()-tick
        assert model.classes_.tolist() == [0, 1]
        tick = perf_counter()
        p = model.predict_proba(z, **opt)[:, 1]
        predict = perf_counter()-tick
        assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        if family == "XGBoost":
            trees = model.get_booster().num_boosted_rounds()
        elif family == "LightGBM":
            trees = model.booster_.num_trees()
        elif family == "CatBoost":
            trees = model.tree_count_
        elif family == "DecisionTree":
            trees = 1
        else:
            trees = np.asarray(model.estimators_).size
        audit = dict(context=context, candidate=name, family=family, fit_seconds=elapsed, predict_seconds=predict,
                     trees=trees, bytes=len(pickle.dumps(model, protocol=5)), signature=signature, reused=False)
        with path.open("xb") as file:
            pickle.dump(dict(model=model, probability=p, signature=signature, audit=audit, preprocessing=info),file,protocol=5)
        self.fit_audit.append(audit)
        return p, audit

    def blend(self, names, weights, training, valid, context, memo):
        for name, weight in zip(names, weights):
            if weight > 0 and name not in memo:
                memo[name] = self.fit(name, training, valid, context)
        used = [memo[name] for name, weight in zip(names, weights) if weight > 0]
        active = np.asarray(weights)[np.asarray(weights) > 0]
        start = perf_counter()
        p = np.average([item[0] for item in used], axis=0, weights=active)
        blend_seconds = perf_counter()-start
        audit = [item[1] for item in used]
        return p, dict(model_count=len(used), trees=sum(x["trees"] for x in audit), bytes=sum(x["bytes"] for x in audit),
                       fit_seconds=sum(x["fit_seconds"] for x in audit), predict_seconds=sum(x["predict_seconds"] for x in audit)+blend_seconds)

    def rows(self, label, method, seed, fold, valid, p):
        return pd.DataFrame(dict(evaluation=label, method=method, seed=seed, fold=fold,
                                 PassengerId=self.train.iloc[valid].PassengerId, actual=self.labels.iloc[valid], probability=p))

    def fixed(self):
        rows, costs = [], []
        with np.load(OUT/"exp047_voting_inputs.npz") as data:
            matrix = data["matrix"]
            old = np.load(OUT/"exp050_voting_exp020_reference.npy")
            np.testing.assert_array_equal(data["ids"], self.train.PassengerId)
            np.testing.assert_array_equal(data["labels"], self.labels)
            for i, seed in enumerate(range(42, 47)):
                for fold, (_, valid) in enumerate(split(self.indices, self.labels, seed), 1):
                    assert (data["folds"][i, valid] == fold).all()
                    for method, (names, weights) in FIXED.items():
                        p = old[i, valid] if method == "Exp020" else np.average(
                            matrix[[NAMES.index(name) for name in names]].reshape(len(names), 5, -1)[:, i, valid], axis=0, weights=weights)
                        rows.append(self.rows("A", method, seed, fold, valid, p))
        for seed in range(47, 52):
            for fold, (training, valid) in enumerate(split(self.indices, self.labels, seed), 1):
                memo = {}
                for method, (names, weights) in FIXED.items():
                    p, cost = self.blend(names, weights, training, valid, f"A_{seed}_{fold}", memo)
                    rows.append(self.rows("A", method, seed, fold, valid, p))
                    costs.append(dict(evaluation="A", method=method, seed=seed, fold=fold, **cost))
            print(f"評価A seed {seed} 完了", flush=True)
        return rows, costs

    def nested(self):
        rows, costs, selection = [], [], []
        for outer, (training, valid) in enumerate(split(self.indices, self.labels), 1):
            positions = {index: i for i, index in enumerate(training)}
            matrix = np.full((16, len(training)), np.nan)
            folds = np.zeros(len(training), dtype=int)
            inner_splits = []
            for fold, (a, b) in enumerate(split(training, self.labels), 1):
                assert not np.intersect1d(np.r_[a, b], valid).size and set(np.r_[a, b]) == set(training)
                loc = [positions[index] for index in b]
                assert (folds[loc] == 0).all()
                folds[loc] = fold
                inner_splits.append(dict(fold=fold, train=self.train.iloc[a].PassengerId.tolist(), valid=self.train.iloc[b].PassengerId.tolist()))
                for i, name in enumerate(NAMES):
                    matrix[i, loc], _ = self.fit(name, a, b, f"B_{outer}_inner_{fold}")
                print(f"評価B outer {outer} inner {fold} 完了", flush=True)
            assert np.isfinite(matrix).all() and (folds > 0).all()
            np.savez(DIR/f"inner_{outer}.npz", probability=matrix, fold=folds,
                     ids=self.train.iloc[training].PassengerId, actual=self.labels.iloc[training])
            choices, timing, learned = select(matrix, self.labels.iloc[training].to_numpy(), folds)
            learned.to_csv(DIR/f"inner_{outer}_optimization.csv", index=False)
            decision = dict(outer=outer, train=self.train.iloc[training].PassengerId.tolist(),
                            valid=self.train.iloc[valid].PassengerId.tolist(), inner=inner_splits,
                            selections=choices, elapsed=timing)
            decision["sha256"] = digest(decision)
            path = DIR/f"outer_{outer}_selection.json"
            if path.exists():
                # 再開時は保存済み選択を使用し、時間の再計測によって決定記録を書き換えない。
                previous = json.loads(path.read_text(encoding="utf-8"))
                for method in choices:
                    assert previous["selections"][method]["configuration"] == choices[method]["configuration"]
                    np.testing.assert_allclose(json.loads(previous["selections"][method]["weights"]), json.loads(choices[method]["weights"]), atol=1e-12)
                decision = previous
            else:
                er.write_json(path, decision)
            # 選択をディスクに確定した後にのみ、外側評価用のモデルをfitする。
            chosen = {"Exp012": FIXED["Exp012"], "Exp020": FIXED["Exp020"]}
            chosen.update({m: (row["configuration"].split("+"), json.loads(row["weights"])) for m, row in decision["selections"].items()})
            memo = {}
            for method, (names, weights) in chosen.items():
                p, cost = self.blend(names, weights, training, valid, f"B_{outer}_outer", memo)
                rows.append(self.rows("B", method, 42, outer, valid, p))
                costs.append(dict(evaluation="B", method=method, seed=42, fold=outer, **cost))
            selection.append(decision)
            print(f"評価B outer {outer} 評価完了", flush=True)
        return rows, costs, selection


def run():
    assert (DIR/"preflight.json").exists()
    start = perf_counter()
    experiment = Experiment()
    with threadpool_limits(limits=1):
        a, a_cost = experiment.fixed()
        a_seconds = perf_counter()-start
        b, b_cost, selected = experiment.nested()
    pd.concat(a+b, ignore_index=True).to_csv(DIR/"oof.csv", index=False)
    pd.DataFrame(a_cost+b_cost).to_csv(DIR/"cost.csv", index=False)
    pd.DataFrame(experiment.fit_audit).to_csv(DIR/"fits.csv", index=False)
    er.write_json(DIR/"decisions.json", selected)
    er.write_json(DIR/"timing.json", dict(A_seconds=a_seconds, B_seconds=perf_counter()-start-a_seconds,
                  fit_counts=Counter(x["context"].split("_")[0] for x in experiment.fit_audit),
                  new_fits=sum(not x["reused"] for x in experiment.fit_audit)))


if __name__ == "__main__":
    run()
