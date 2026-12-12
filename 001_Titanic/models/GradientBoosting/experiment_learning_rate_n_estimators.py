"""Exp021：学習率と木数の30条件を独立fitし、逐次補正の過程も調べる。"""
from pathlib import Path
from time import perf_counter
import sys
import json
import pickle
import hashlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ensemble_runner as er
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits

PREFIX = "exp021_gradientboosting"
TREE_VALUES = [50, 100, 200, 300, 500, 1000]
RATE_VALUES = [.01, .03, .05, .1, .2]
REPRODUCE = [(100, .1, "standard"), (300, .05, "tuned_B"), (500, .03, "tuned_C")]
ATOL = 1e-14  # CSVの10進数往復の誤差だけを許す。整数・予測ラベル・構造は完全一致。


def condition(n, rate):
    return f"n{n}_lr{rate:g}"


def tree_hash(tree):
    """分岐条件、葉の出力、サンプル数等を含む内部配列を完全照合する。"""
    h = hashlib.sha256()
    state = tree.tree_.__getstate__()
    for key in ["nodes", "values"]:
        h.update(state[key].tobytes())
    return h.hexdigest()


def rank_conditions(summary):
    """丸め前の平均精度を優先し、完全同点だけ指定の複雑さ順で解く。"""
    ranked = summary.sort_values(
        ["mean_validation_accuracy", "total_nodes", "std_validation_accuracy", "n_estimators", "learning_rate"],
        ascending=[False, True, True, True, True]).reset_index(drop=True)
    balanced = ranked[ranked.mean_validation_accuracy >= ranked.iloc[0].mean_validation_accuracy - .002].sort_values(
        ["total_nodes", "std_validation_accuracy", "n_estimators", "learning_rate"]).iloc[0]
    return ranked, balanced


def main():
    begin = perf_counter()
    folder = er.OUTPUT / PREFIX
    # 今回の成果物が既にあれば停止。過去実験も今回の結果も暗黙に上書きしない。
    if folder.exists() or list(er.OUTPUT.glob(PREFIX + "_*")):
        raise FileExistsError("Exp021成果物が存在するため停止します。")
    cache = folder / "models"
    cache.mkdir(parents=True)
    train, y, splits = er.data()
    old_params = json.loads((er.OUTPUT / "exp016_gradientboosting_parameters.json").read_text(encoding="utf-8"))
    old_pre = json.loads((er.OUTPUT / "exp016_gradientboosting_preprocessing.json").read_text(encoding="utf-8"))
    old_details = pd.read_csv(er.OUTPUT / "exp016_gradientboosting_details.csv")
    old_oof = pd.read_csv(er.OUTPUT / "exp016_gradientboosting_oof.csv")
    env = er.environment()
    for package, version in old_params["environment"]["versions"].items():
        assert env["versions"][package] == version, package
    # 再現対象を先に独立学習し、各Fold照合後だけ次の条件へ進む。
    pairs = [(n, lr) for n, lr, _ in REPRODUCE]
    pairs += [(n, lr) for lr in RATE_VALUES for n in TREE_VALUES if (n, lr) not in pairs]
    details, oof, curves, importance, structures, audit = [], [], [], [], [], []
    parameters, preprocessing, reproduction = {}, {}, []
    for n, rate in pairs:
        cid = condition(n, rate)
        config = {"id": cid, "model": "GradientBoosting", "trees": n, "learning_rate": rate, "variant": "A"}
        expected = dict(old_params["parameters_by_fold"]["standard_1"]["specified"])
        expected.update(n_estimators=n, learning_rate=rate)
        assert er.clean(er.factory("GradientBoosting", config).get_params()) == expected
        for fold, (ti, vi) in enumerate(splits, 1):
            # 補完値は学習側のみ。既存関数でSex変換・列順・行対応も保つ。
            a, b, info = er.prepare(train.iloc[ti], train.iloc[vi])
            payload = er.fit_cached("GradientBoosting", config, a, b, y.iloc[ti], fold, cache, audit, info)
            model = payload["model"]
            assert payload["params"] == expected and payload["tree_count"] == n
            ma, mb = er.metrics(y.iloc[ti], payload["train_proba"]), er.metrics(y.iloc[vi], payload["valid_proba"])
            ts = er.structure(model, "GradientBoosting")
            row = {"experiment": "021", "model": "GradientBoosting", "condition": cid, "role": "grid",
                   "n_estimators": n, "learning_rate": rate, "fold": fold,
                   "train_accuracy": ma["accuracy"], "fit_seconds": payload["fit_seconds"],
                   "predict_seconds": payload["predict_seconds"], "model_bytes": payload["model_bytes"],
                   "tree_count": n, "total_nodes": sum(t["nodes"] for t in ts),
                   **{f"mean_tree_{k}": np.mean([t[k] for t in ts]) for k in ["depth", "nodes", "leaves"]},
                   **{f"validation_{k}": v for k, v in mb.items()}}
            details.append(row)
            for pid, truth, prob in zip(train.iloc[vi].PassengerId, y.iloc[vi], payload["valid_proba"]):
                oof.append(dict(condition=cid, fold=fold, PassengerId=int(pid), actual=int(truth), probability=float(prob), prediction=int(prob > .5)))
            parameters[f"{cid}_{fold}"] = payload["params"]
            preprocessing[f"{cid}_{fold}"] = info
            for feature, value in zip(er.BASE, model.feature_importances_):
                importance.append(dict(condition=cid, fold=fold, feature=feature, importance=float(value)))
            for t in ts:
                structures.append(dict(condition=cid, fold=fold, **t))
            # fit済みモデルの段階別確率から採点。最良段階で切り詰めない。
            with threadpool_limits(limits=1):
                for stage in er.stage_curves(model, "GradientBoosting", a, b, y.iloc[ti], y.iloc[vi]):
                    curves.append(dict(condition=cid, n_estimators=n, learning_rate=rate, fold=fold,
                                       accuracy_gap=stage["train_accuracy"]-stage["validation_accuracy"], **stage))
            for rn, rr, old_id in REPRODUCE:
                if (n, rate) != (rn, rr):
                    continue
                old = old_details[(old_details.condition == old_id) & (old_details.fold == fold)].iloc[0]
                for col in ["train_accuracy", "validation_accuracy"]:
                    np.testing.assert_allclose(row[col], old[col], rtol=ATOL, atol=ATOL)
                old_p = old_oof[(old_oof.condition == old_id) & (old_oof.fold == fold)]
                assert old_p.PassengerId.tolist() == train.iloc[vi].PassengerId.tolist()
                np.testing.assert_array_equal(old_p.actual, y.iloc[vi])
                np.testing.assert_array_equal(old_p.prediction, payload["valid_proba"] > .5)
                np.testing.assert_allclose(old_p.probability, payload["valid_proba"], rtol=ATOL, atol=ATOL)
                assert expected == old_params["parameters_by_fold"][f"{old_id}_{fold}"]["specified"]
                assert info == old_pre[f"{old_id}_{fold}"]
                assert row["tree_count"] == int(old.tree_count)
                reproduction.append(dict(condition=cid, fold=fold, all_checks="PASS"))
            print(f"{cid} Fold{fold}: {mb['accuracy']:.6f}", flush=True)
        if len(reproduction) == 15:
            er.write_json(er.OUTPUT / f"{PREFIX}_reproduction.json", {"status": "PASS", "checks": reproduction,
                "float_atol": ATOL, "float_rtol": ATOL, "reason": "float64 CSV decimal roundtrip only; IDs/classes/parameters/preprocessing/tree count exact"})
    d, p, c, imp, st = map(pd.DataFrame, [details, oof, curves, importance, structures])
    s = er.summary(d, p)
    extra = d.groupby("condition", sort=False).agg(n_estimators=("n_estimators", "first"), learning_rate=("learning_rate", "first"),
        total_nodes=("total_nodes", "sum"), mean_tree_depth=("mean_tree_depth", "mean"),
        mean_tree_nodes=("mean_tree_nodes", "mean"), mean_tree_leaves=("mean_tree_leaves", "mean"))
    s = s.merge(extra, on="condition", validate="one_to_one")
    s, balanced = rank_conditions(s)
    best = s.iloc[0]
    # 同じ学習率の1000本モデルの先頭部分を照合する。全条件は独立fit済み。
    prefix_checks = []
    for rate in RATE_VALUES:
        for fold, (ti, vi) in enumerate(splits, 1):
            with (cache / f"{condition(1000, rate)}_outer_fold{fold}.pkl").open("rb") as f:
                big = pickle.load(f)["model"]
            a, b, _ = er.prepare(train.iloc[ti], train.iloc[vi])
            wanted = set(TREE_VALUES)
            stage_prob = {k: prob for k, prob in enumerate(big.staged_predict_proba(b), 1) if k in wanted}
            for n in TREE_VALUES:
                with (cache / f"{condition(n, rate)}_outer_fold{fold}.pkl").open("rb") as f:
                    small = pickle.load(f)
                assert [tree_hash(t) for t in big.estimators_[:n, 0]] == [tree_hash(t) for t in small["model"].estimators_[:, 0]]
                np.testing.assert_allclose(stage_prob[n][:, 1], small["valid_proba"], rtol=0, atol=0)
                # 全共通段階の学習/検証指標も完全一致を確認する。
                for col in ["train_accuracy", "validation_accuracy", "train_log_loss", "validation_log_loss"]:
                    large = c[(c.condition == condition(1000, rate)) & (c.fold == fold)][col].to_numpy()[:n]
                    short = c[(c.condition == condition(n, rate)) & (c.fold == fold)][col].to_numpy()
                    np.testing.assert_array_equal(large, short)
                prefix_checks.append(dict(learning_rate=rate, n_estimators=n, fold=fold, structure_and_probability="PASS"))
    # 段階別の最良値は診断専用。正式順位は指定30条件の最終精度から作る。
    diagnostics = []
    for (cid, fold), f in c.groupby(["condition", "fold"]):
        diagnostics.append(dict(condition=cid, fold=fold,
            max_accuracy_stage=int(f.loc[f.validation_accuracy.idxmax(), "iteration"]),
            min_log_loss_stage=int(f.loc[f.validation_log_loss.idxmin(), "iteration"])))
    assert len(audit) == 150 and sum(t["tree_count"] for t in audit) == 53750
    assert len(p) == 30 * 891 and len(reproduction) == 15
    for frame, suffix in [(d, "details"), (s, "summary"), (s.head(10), "top10"), (p, "oof"), (c, "learning_curves"),
                          (st, "structure"), (imp, "importance"), (pd.DataFrame(prefix_checks), "prefix_checks"),
                          (pd.DataFrame(diagnostics), "stage_diagnostics")]:
        frame.to_csv(er.OUTPUT / f"{PREFIX}_{suffix}.csv", index=False)
    er.write_json(er.OUTPUT / f"{PREFIX}_parameters.json", {"environment": env, "parameters_by_fold": parameters,
        "preprocessing": preprocessing, "cv": {"n_splits":5,"shuffle":True,"random_state":42}, "ddof":0})
    plot_results(s, d, c, imp)
    er.write_json(er.OUTPUT / f"{PREFIX}_verification.json", {"status":"PASS", "fits":150, "trees":53750,
        "reproduction_folds":15,"prefix_checks":len(prefix_checks),"best":best.to_dict(),"balanced":balanced.to_dict(),
        "no_test_data":True,"no_early_stopping":True,"formal_selection":"30 final models only"})
    er.write_json(er.OUTPUT / f"{PREFIX}_timing.json", {"wall_seconds":perf_counter()-begin,
        "total_fit_seconds":sum(a["fit_seconds"] for a in audit), "classifier_fits":150,"internal_trees":53750})
    print(s.to_string(index=False));print("PASS: 150 independent fits, 53750 trees, 15 reproduction folds, 150 prefix checks")


def plot_results(s, d, c, imp):
    """比較軸・実測値・基準を明示。多数条件の曲線は1000本モデルへ絞る。"""
    for metric in ["mean_validation_accuracy","mean_train_accuracy","accuracy_gap","std_validation_accuracy","oof_log_loss","mean_fit_seconds"]:
        table=s.pivot(index="learning_rate",columns="n_estimators",values=metric).reindex(index=RATE_VALUES,columns=TREE_VALUES)
        fig,ax=plt.subplots(figsize=(10,5));v=table.to_numpy();im=ax.imshow(v,aspect="auto",cmap="viridis")
        for i in range(5):
            for j in range(6):ax.text(j,i,f"{v[i,j]:.4f}",ha="center",va="center",color="white",fontsize=9)
        ax.set_xticks(range(6),TREE_VALUES);ax.set_yticks(range(5),RATE_VALUES)
        ax.set(xlabel="n_estimators",ylabel="learning_rate",title=metric);fig.colorbar(im,ax=ax)
        er.save(fig,f"{PREFIX}_heatmap_{metric}")
    fig,ax=plt.subplots(figsize=(10,6))
    for lr,f in s.groupby("learning_rate"):f=f.sort_values("n_estimators");ax.plot(f.n_estimators,f.mean_validation_accuracy,"o-",label=f"lr={lr}")
    ax.axhline(.8484652564183038,ls=":",color="black",label="Exp012 RF");ax.set(xlabel="n_estimators",ylabel="CV Accuracy",title="Specified final models");ax.legend();er.save(fig,f"{PREFIX}_accuracy_by_rate")
    full=c[c.n_estimators==1000]
    for metric in ["accuracy","log_loss"]:
        fig,axes=plt.subplots(1,5,figsize=(22,5),sharey=True)
        for ax,(lr,f) in zip(axes,full.groupby("learning_rate")):
            f=f.groupby("iteration").mean(numeric_only=True)
            ax.plot(f.index,f[f"train_{metric}"],label="Train");ax.plot(f.index,f[f"validation_{metric}"],label="Validation")
            ax.set(title=f"lr={lr}",xlabel="Added trees",ylabel=metric);ax.legend();ax.grid(alpha=.3)
        er.save(fig,f"{PREFIX}_staged_{metric}")
    fig,ax=plt.subplots(figsize=(10,6))
    for lr,f in full.groupby("learning_rate"):
        f=f.groupby("iteration").accuracy_gap.mean();ax.plot(f.index,f,label=f"lr={lr}")
    ax.set(xlabel="Added trees",ylabel="Train - validation Accuracy",title="Stage-wise overfitting gap");ax.legend();er.save(fig,f"{PREFIX}_staged_gap")
    for metric in ["mean_fit_seconds","mean_model_bytes"]:
        fig,ax=plt.subplots(figsize=(10,6))
        for lr,f in s.groupby("learning_rate"):ax.scatter(f[metric],f.mean_validation_accuracy,label=f"lr={lr}")
        ax.set(xlabel=metric,ylabel="CV Accuracy",title="Accuracy and computational cost");ax.legend();er.save(fig,f"{PREFIX}_cost_{metric}")
    fig,ax=plt.subplots(figsize=(12,6))
    for cid in s.head(10).condition:
        f=d[d.condition==cid];ax.plot(f.fold,f.validation_accuracy,"o-",label=cid)
    ax.set(xlabel="Fold",ylabel="Validation Accuracy",title="Top 10 paired Fold results");ax.legend(fontsize=8);er.save(fig,f"{PREFIX}_top10_folds")
    f=imp[imp.condition==s.iloc[0].condition].groupby("feature").importance.agg(["mean","std"]);f["std"]=imp[imp.condition==s.iloc[0].condition].groupby("feature").importance.std(ddof=0)
    fig,ax=plt.subplots(figsize=(8,5));ax.bar(f.index,f["mean"],yerr=f["std"]);ax.set(title="Best condition: impurity importance +/- Fold SD",ylabel="Importance");er.save(fig,f"{PREFIX}_best_importance")
    fig,ax=plt.subplots(figsize=(11,5));labels=["Exp016 standard","Exp016 best","Exp012 RF","Exp020 Voting","Exp021 best"]
    ax.bar(labels,[.843977,.847335,.848465,.850706,s.iloc[0].mean_validation_accuracy]);ax.set(ylim=(.8,.87),ylabel="CV Accuracy",title="Exploratory comparison (same CV)");er.save(fig,f"{PREFIX}_reference_comparison")


if __name__ == "__main__":
    main()
