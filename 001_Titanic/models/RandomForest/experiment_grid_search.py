"""Exp014：事前指定360条件の直積探索。探索の最良と未知性能の確定を区別する。"""

from pathlib import Path
from time import perf_counter
from itertools import combinations
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from forest_runner import run_grid_sweep, run_sweep
from experiment_baseline import load_cv_data, prepare_numeric_fold


SEARCH = {"max_depth": [3, 4, 5, 6, 7, 8, 9, 10, 12, None],
          "min_samples_leaf": [1, 2, 3, 5, 7, 10], "max_features": [1, 2, 3, 4, 5, 6]}
PREFIX = "exp014_randomforest_grid_search"
SEED_PREFIX = "exp014_randomforest_seed_stability"
SEEDS = [42, 43, 44, 45, 46]


def save(fig, output, name):
    """画像も生データ由来のため、Git除外済みanalysisにだけ保存する。"""
    fig.tight_layout()
    fig.savefig(output / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def rank(table):
    """丸め前の主指標→平均ノード→SD→既存条件→事前探索順。"""
    return table.sort_values(["mean_validation_accuracy", "mean_node_count", "std_validation_accuracy",
                              "is_exp012", "condition_id"], ascending=[False, True, True, False, True], kind="stable")


def reproduce(details, summary, trees, sampling, parameters, output):
    """探索内に含まれる過去条件だけ照合する。過去モデルの再学習は不要。"""
    rows = []
    past = [("010", "max_depth", "exp010_randomforest_max_depth"),
            ("011", "min_samples_leaf", "exp011_randomforest_min_samples_leaf"),
            ("012", "max_features", "exp012_randomforest_max_features")]
    for experiment, parameter, prefix in past:
        old_d = pd.read_csv(output / f"{prefix}_details.csv")
        old_t = pd.read_csv(output / f"{prefix}_tree_details.csv")
        old_c = pd.read_csv(output / f"{prefix}_sampling_checks.csv")
        old_s = pd.read_csv(output / f"{prefix}_summary.csv")
        for condition_id, params in parameters.items():
            # 過去のsqrt(6)は実効候補数2。今回は整数2として対応付ける。
            if experiment == "010" and not (params["min_samples_leaf"] == 1 and params["max_features"] == 2): continue
            if experiment == "011" and not (params["max_depth"] == 7 and params["max_features"] == 2): continue
            if experiment == "012" and not (params["max_depth"] == 7 and params["min_samples_leaf"] == 1): continue
            value = params[parameter]
            def select(frame):
                return frame[frame[parameter].isna()] if value is None else frame[frame[parameter] == value]
            od, ot, oc, os = [select(f) for f in [old_d, old_t, old_c, old_s]]
            if len(od) == 0: continue
            condition_id = int(condition_id)
            now = details[details.condition_id == condition_id]
            nt = trees[trees.condition_id == condition_id]
            nc = sampling[sampling.condition_id == condition_id]
            ns = summary[summary.condition_id == condition_id]
            for col in ["train_accuracy", "validation_accuracy", "mean_actual_depth", "mean_node_count",
                        "mean_leaf_count", "mean_tree_accuracy"]:
                np.testing.assert_allclose(now[col], od[col], atol=1e-14, rtol=0)
            for col in ["validation_accuracy", "actual_depth", "node_count", "leaf_count", "random_state"]:
                np.testing.assert_allclose(nt[col], ot[col], atol=1e-14, rtol=0)
            assert nt.root_feature.tolist() == ot.root_feature.tolist()
            assert nc.bootstrap_sha256.tolist() == oc.bootstrap_sha256.tolist()
            for col in ["mean_train_accuracy", "mean_validation_accuracy", "std_validation_accuracy",
                        "mean_node_count", "mean_leaf_count"]:
                np.testing.assert_allclose(ns[col], os[col], atol=1e-14, rtol=0)
            for fold in range(1, 6):
                rows.append({"source_experiment": experiment, "condition_id": condition_id,
                             "fold": fold, "checked_trees": 100, "fold_accuracy_matches": True,
                             "tree_metrics_and_roots_match": True, "seeds_and_bootstrap_hashes_match": True})
    return pd.DataFrame(rows)


def seed_stability(template, best_params, baseline_id, best_id, cache, prepared, train, splits, output):
    """既存Exp013の25評価と主探索のseed42を再利用。異なる最良条件だけ20fit。"""
    old_prefix = "exp013_randomforest_seed_stability"
    old_meta = json.loads((output / "exp013_randomforest_n_estimators_parameters.json").read_text())
    old_details = pd.read_csv(output / f"{old_prefix}_details.csv").query("n_estimators == 100")
    old_pred = pd.read_csv(output / f"{old_prefix}_predictions.csv").query("n_estimators == 100")
    assert old_meta["parameters_by_n_estimators"]["100"] == template.get_params()
    assert old_meta["features"] == train_features()
    assert old_meta["cv"] == {"n_splits": 5, "shuffle": True, "random_state": 42}
    for fold, (_, vi) in enumerate(splits, 1):
        assert old_meta["fold_passenger_ids"][str(fold)] == train.iloc[vi].PassengerId.tolist()
    rows, stored, model_parameters = [], {}, {}
    labels = ["Exp012"] if best_id == baseline_id else ["Exp012", "Exp014_best"]
    for label in labels:
        condition_id = baseline_id if label == "Exp012" else best_id
        for seed in SEEDS:
            params = (template.get_params() if label == "Exp012" else best_params).copy()
            params["random_state"] = seed
            model_parameters[f"{label}_{seed}"] = params
            if label == "Exp012":
                assert params == old_meta["stability_parameters"][f"100_{seed}"]
            for fold, (a, b, ya, yb) in enumerate(prepared, 1):
                if label == "Exp012":
                    old = old_pred[(old_pred.model_random_state == seed) & (old_pred.fold == fold)]
                    assert old.PassengerId.tolist() == train.iloc[splits[fold - 1][1]].PassengerId.tolist()
                    proba = old.survival_probability.to_numpy()
                    pred = old.prediction.to_numpy()
                    if seed == 42:
                        np.testing.assert_allclose(proba, cache[baseline_id, fold], atol=1e-14, rtol=0)
                    np.testing.assert_array_equal(pred, (proba > .5).astype(int))
                    old_accuracy = old_details[(old_details.model_random_state == seed) & (old_details.fold == fold)].validation_accuracy.iloc[0]
                    np.testing.assert_allclose(accuracy_score(yb, pred), old_accuracy, atol=1e-14, rtol=0)
                    source, seconds = "Exp013 saved OOF", 0.0
                elif seed == 42:
                    proba = cache[condition_id, fold]
                    pred = (proba > .5).astype(int)
                    source, seconds = "Exp014 main sweep", 0.0
                else:
                    model = RandomForestClassifier(**params)
                    begin = perf_counter(); model.fit(a, ya); seconds = perf_counter() - begin
                    proba = model.predict_proba(b)[:, 1]
                    pred = (proba > .5).astype(int)
                    source = "additional fit"
                stored[label, seed, fold] = (pred, proba)
                rows.append({"model": label, "condition_id": condition_id, "model_random_state": seed,
                             "fold": fold, "validation_count": len(b), "validation_accuracy": accuracy_score(yb, pred),
                             "source": source, "additional_fit_seconds": seconds})
            print(f"Stability: {label}, seed={seed}", flush=True)
    details = pd.DataFrame(rows)
    summary, disagreement, oof = [], [], []
    for label in labels:
        means = details[details.model == label].groupby("model_random_state").validation_accuracy.mean()
        row = {"model": label, "mean_seed_cv_accuracy": means.mean(), "sd_seed_cv_accuracy": means.std(ddof=0),
               "min_seed_cv_accuracy": means.min(), "max_seed_cv_accuracy": means.max()}
        for seed in SEEDS: row[f"seed_{seed}_cv_accuracy"] = means.loc[seed]
        probability_sds, mismatch, denominator = [], 0, 0
        for fold in range(1, 6):
            predictions = np.asarray([stored[label, seed, fold][0] for seed in SEEDS])
            probabilities = np.asarray([stored[label, seed, fold][1] for seed in SEEDS])
            per_person_sd = probabilities.std(axis=0, ddof=0)
            probability_sds.extend(per_person_sd.tolist())
            f = details[(details.model == label) & (details.fold == fold)]
            row[f"fold_{fold}_accuracy_seed_sd"] = f.validation_accuracy.std(ddof=0)
            for i, j in combinations(range(5), 2):
                count = int((predictions[i] != predictions[j]).sum())
                mismatch += count; denominator += predictions.shape[1]
                disagreement.append({"model": label, "fold": fold, "seed_a": SEEDS[i], "seed_b": SEEDS[j],
                                     "validation_count": predictions.shape[1], "disagreement_count": count,
                                     "disagreement_rate": count / predictions.shape[1],
                                     "mean_probability_seed_sd": per_person_sd.mean()})
            for seed in SEEDS:
                pred, prob = stored[label, seed, fold]
                for pid, prediction, probability in zip(train.iloc[splits[fold - 1][1]].PassengerId, pred, prob):
                    oof.append({"model": label, "fold": fold, "model_random_state": seed, "PassengerId": pid,
                                "prediction": prediction, "survival_probability": probability})
        row["pooled_seed_pair_disagreement"] = mismatch / denominator
        row["mean_passenger_probability_seed_sd"] = np.mean(probability_sds)
        row["max_passenger_probability_seed_sd"] = np.max(probability_sds)
        summary.append(row)
    for frame, suffix in [(details,"details"),(pd.DataFrame(summary),"summary"),
                          (pd.DataFrame(disagreement),"disagreement"),(pd.DataFrame(oof),"predictions")]:
        frame.to_csv(output / f"{SEED_PREFIX}_{suffix}.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    for label in labels:
        means = details[details.model == label].groupby("model_random_state").validation_accuracy.mean()
        ax.plot(means.index, means.values, "o-", label=label)
    ax.set(xlabel="Model random_state (CV splits fixed)", ylabel="Five-Fold mean validation accuracy",
           title="Exp014: Seed Stability (not seed selection)")
    ax.set_xticks(SEEDS);ax.legend();ax.grid(alpha=.3);save(fig, output, f"{SEED_PREFIX}_accuracy")
    return int(details.source.eq("additional fit").sum()), model_parameters


def train_features():
    return ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]


def regression(template, output):
    """既存の単一パラメータ呼び出しを、Exp012全6条件とExp013全10条件で確認。"""
    for parameter, values, prefix, base in [
        ("max_features", [1,2,3,4,5,6], "exp012_randomforest_max_features", clone(template).set_params(max_features="sqrt")),
        ("n_estimators", [1,5,10,20,50,100,200,300,500,1000], "exp013_randomforest_n_estimators", template),
    ]:
        # 全葉・ペア出力の既定経路はExp012、本数差経路はExp013で検証する。
        kwargs = {} if parameter == "max_features" else {"collect_leaves": False, "compute_tree_diversity": False}
        results = run_sweep(base, parameter, values, **kwargs)
        for current, suffix in zip(results[:6], ["details", "summary", "tree_details", "leaf_details", "sampling_checks", "diversity"]):
            if current.empty: continue
            old = pd.read_csv(output / f"{prefix}_{suffix}.csv")
            for col in current.columns:
                if "seconds" in col: continue
                if pd.api.types.is_integer_dtype(current[col]) or pd.api.types.is_bool_dtype(current[col]):
                    np.testing.assert_array_equal(current[col], old[col])
                elif pd.api.types.is_numeric_dtype(current[col]):
                    # 平均ノード数のような大きい値のCSV読戻しには1ULP程度の
                    # 誤差がある。相対許容差も使い、整数の構造値は上で完全一致。
                    np.testing.assert_allclose(current[col], old[col], atol=1e-14, rtol=1e-14, equal_nan=True)
                else:
                    assert current[col].tolist() == old[col].tolist(), (prefix, suffix, col)
        old_params = json.loads((output / f"{prefix}_parameters.json").read_text())
        assert results[6] == old_params[f"parameters_by_{parameter}"]
    return 80, 13930


def main():
    started = perf_counter()
    root = Path(__file__).resolve().parents[2]; output = root / "analysis"; output.mkdir(exist_ok=True)
    old = json.loads((output / "exp012_randomforest_max_features_parameters.json").read_text())
    template = RandomForestClassifier(**old["parameters_by_max_features"]["6"])
    adopted = json.loads((output / "exp012_submission_parameters.json").read_text())
    assert template.get_params() == adopted["model_parameters"]
    assert len(template.get_params()) == 19 and template.n_estimators == 100 and not template.warm_start
    train, X, y, splits = load_cv_data()
    assert len(train) == 891 and X.columns.tolist() == train_features()
    prepared = []
    for ti, vi in splits:
        a, b = prepare_numeric_fold(X.iloc[ti].copy(), X.iloc[vi].copy())
        prepared.append((a, b, y.iloc[ti], y.iloc[vi]))
    cache, importance = {}, []

    def diagnose(condition_id, fold, forest, features, truth, tree_predictions, forest_pred):
        # 保存するのは森のOOF確率だけ。全木の確率は永続保存しない。
        proba = forest.predict_proba(prepared[fold - 1][1])
        np.testing.assert_array_equal(forest.classes_[proba.argmax(axis=1)], forest_pred)
        cache[condition_id, fold] = proba[:, 1]
        for feature, value in zip(features, forest.feature_importances_):
            importance.append({"condition_id": condition_id, "fold": fold, "feature": feature, "importance": value})

    # 360条件を省略・追加せず直積で探索。共通runnerが前処理をFoldごとに再利用する。
    d, s, trees, _, checks, _, params = run_grid_sweep(template, SEARCH, diagnostic_callback=diagnose)
    assert len(s) == 360 and len(d) == 1800 and len(trees) == len(checks) == 180000
    assert checks.matches_reference.all()
    for setting in params.values():
        assert len(setting) == 19
        assert all(setting[k] == v for k, v in template.get_params().items() if k not in SEARCH)
    s["is_exp012"] = s.max_depth.eq(7) & s.min_samples_leaf.eq(1) & s.max_features.eq(6)
    baseline = s[s.is_exp012].iloc[0]; baseline_id = int(baseline.condition_id)
    reference = pd.read_csv(output / "exp009_randomforest_baseline_summary.csv")
    dt = reference.loc[reference.model == "DecisionTree", "mean_validation_accuracy"].iloc[0]
    s["improvement_vs_exp012"] = s.mean_validation_accuracy - baseline.mean_validation_accuracy
    s["improvement_vs_exp006"] = s.mean_validation_accuracy - dt
    baseline_folds = d[d.condition_id == baseline_id].set_index("fold").validation_accuracy
    d["difference_vs_exp012"] = d.validation_accuracy - d.fold.map(baseline_folds)
    ranked = rank(s); best = ranked.iloc[0]; best_id = int(best.condition_id)
    # 許容幅による単純モデルは最高精度条件とは区別。統計的同等性ではない。
    simple = s[s.mean_validation_accuracy >= best.mean_validation_accuracy - .002].sort_values(
        ["mean_node_count", "mean_validation_accuracy", "std_validation_accuracy", "is_exp012", "condition_id"],
        ascending=[True, False, True, False, True]).iloc[0]
    reproduction = reproduce(d, s, trees, checks, params, output)
    assert len(reproduction) == 110  # 過去22条件×5Fold（実験間の重複を含む）。
    print(f"All 360 conditions complete; Exp010/011/012 reproduced. Best condition_id={best_id}", flush=True)
    selected_ids = sorted({baseline_id, best_id})
    selected_trees = trees[trees.condition_id.isin(selected_ids)].copy()
    selected_trees["model"] = np.where(selected_trees.condition_id == baseline_id, "Exp012", "Exp014_best")
    selected_trees = selected_trees.merge(checks[["condition_id","fold","tree_number","bootstrap_sha256"]],
                                          on=["condition_id","fold","tree_number"], validate="one_to_one")
    imps = pd.DataFrame(importance).query("condition_id in @selected_ids").copy()
    imps["model"] = np.where(imps.condition_id == baseline_id, "Exp012", "Exp014_best")
    imp = imps.groupby(["model","feature"], as_index=False).agg(
        mean_importance=("importance","mean"), fold_sd_importance=("importance",lambda a:a.std(ddof=0)))
    roots = selected_trees.groupby(["model","root_feature"]).size().rename("tree_count").reset_index()
    # ルートに使われなかった特徴量も0として表示・保存する。
    index = pd.MultiIndex.from_product([selected_trees.model.unique(), X.columns], names=["model","root_feature"])
    roots = roots.set_index(["model","root_feature"]).reindex(index, fill_value=0).reset_index()
    roots["fraction"] = roots.tree_count / 500
    for frame, suffix in [(d,"details"),(s,"summary"),(ranked.head(20),"top20"),
                          (reproduction,"reproduction_checks"),(checks,"sampling_checks"),
                          (selected_trees,"selected_tree_details"),(imp,"selected_importance"),(roots,"selected_roots")]:
        frame.to_csv(output / f"{PREFIX}_{suffix}.csv", index=False)
    best_params = params[str(best_id)]
    (output / f"{PREFIX}_best_parameters.json").write_text(json.dumps({
        "best_condition_id": best_id, "model_parameters": best_params,
        "simple_within_0_2pp_condition_id": int(simple.condition_id),
        "simple_model_parameters": params[str(int(simple.condition_id))],
        "ranking": "mean validation desc, nodes asc, SD asc, Exp012 first, search order"}, indent=2),encoding="utf-8")
    main_finished = perf_counter()
    seed_fits, seed_params = seed_stability(template, best_params, baseline_id, best_id, cache, prepared, train, splits, output)
    assert seed_fits == (0 if best_id == baseline_id else 20)
    seed_finished = perf_counter()
    regression_fits, regression_trees = regression(template, output)
    regression_finished = perf_counter()
    metadata = {"sklearn_version": sklearn.__version__, "search_parameters": SEARCH,
                "parameters_by_condition": params, "features": X.columns.tolist(), "cv": old["cv"],
                "fold_passenger_ids": {str(f):train.iloc[vi].PassengerId.tolist() for f,(_,vi) in enumerate(splits,1)},
                "fold_train_medians": {str(f):X.iloc[ti].median().to_dict() for f,(ti,_) in enumerate(splits,1)},
                "baseline_condition_id": baseline_id, "best_condition_id": best_id,
                "simple_within_0_2pp_condition_id": int(simple.condition_id),
                "conditions_above_exp012": int((s.mean_validation_accuracy > baseline.mean_validation_accuracy).sum()),
                "conditions_equal_exp012": int((s.mean_validation_accuracy == baseline.mean_validation_accuracy).sum()),
                "conditions_below_exp012": int((s.mean_validation_accuracy < baseline.mean_validation_accuracy).sum()),
                "seed_parameters": seed_params, "main_fits":1800, "main_internal_trees":180000,
                "additional_seed_fits":seed_fits, "additional_seed_internal_trees":seed_fits*100,
                "regression_fits":regression_fits, "regression_internal_trees":regression_trees,
                "reproduction_past_condition_count":22, "reproduction_unique_condition_count":int(reproduction.condition_id.nunique()),
                "all_bootstrap_signatures_match":True, "regression_passed":True,
                "seed_reuse_note":"Exp013 parameters/version/CV IDs/features, unchanged Fold imputation source, saved OOF labels/accuracy; seed42 probabilities match current sweep"}
    (output / f"{PREFIX}_parameters.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    draw(s, d, ranked.head(20), best, baseline, selected_trees, imp, roots, output)
    timing=(f"main_conditions=360\nmain_fits=1800\nmain_internal_trees=180000\nadditional_seed_fits={seed_fits}\n"
            f"additional_seed_internal_trees={seed_fits*100}\nregression_fits={regression_fits}\nregression_internal_trees={regression_trees}\n"
            f"total_fits={1800+seed_fits+regression_fits}\ntotal_internal_trees={180000+seed_fits*100+regression_trees}\n"
            f"main_and_diagnostics_seconds={main_finished-started:.6f}\nseed_seconds={seed_finished-main_finished:.6f}\n"
            f"regression_seconds={regression_finished-seed_finished:.6f}\ntotal_seconds={perf_counter()-started:.6f}\n"
            "fit=one fit; inference=one validation predict; preprocessing/diagnostics excluded; seed choice not optimized\n")
    (output / f"{PREFIX}_timing.txt").write_text(timing,encoding="utf-8")
    print(ranked.head(20).to_string(index=False));print("Best:", best_params)
    print("Simple within 0.2pp:", params[str(int(simple.condition_id))]);print(timing)
    print("Completed; adopted model unchanged. Awaiting user/Owner decision.")


def draw(s, d, top, best, baseline, trees, importance, roots, output):
    """22枚の相互作用図は全条件で同じ精度カラースケールを使用する。"""
    fig,ax=plt.subplots(figsize=(10,6));ax.hist(s.mean_validation_accuracy,bins=25,label="360 conditions")
    ax.axvline(baseline.mean_validation_accuracy,color="red",linestyle="--",label="Exp012")
    ax.axvline(best.mean_validation_accuracy,color="black",label="Best")
    ax.set(xlabel="Mean validation accuracy",ylabel="Condition count",title="Exp014: CV Accuracy Distribution");ax.legend()
    save(fig,output,f"{PREFIX}_accuracy_distribution")
    fig,ax=plt.subplots(figsize=(13,9));labels=[f"id{int(r.condition_id)} d={r.max_depth}, leaf={r.min_samples_leaf}, mf={r.max_features}" for r in top.itertuples()]
    ax.barh(np.arange(len(top)),top.mean_validation_accuracy,xerr=top.std_validation_accuracy,label="Mean +/- Fold SD (not CI)")
    ax.set_yticks(np.arange(len(top)),labels);ax.invert_yaxis();ax.axvline(baseline.mean_validation_accuracy,color="red",linestyle="--",label="Exp012")
    ax.set(xlabel="Validation accuracy",title="Exp014: Top 20 Conditions");ax.legend();save(fig,output,f"{PREFIX}_top20")
    for col,suffix,label in [("mean_train_accuracy","train_validation","Mean training accuracy"),
                             ("accuracy_gap","gap_accuracy","Training - validation"),
                             ("mean_node_count","nodes_accuracy","Mean nodes per tree"),
                             ("std_validation_accuracy","sd_accuracy","Validation Fold SD")]:
        fig,ax=plt.subplots(figsize=(10,6));points=ax.scatter(s[col],s.mean_validation_accuracy,c=s.max_features,cmap="viridis",alpha=.65)
        ax.scatter(baseline[col],baseline.mean_validation_accuracy,s=180,marker="s",facecolors="none",edgecolors="red",linewidth=2,label="Exp012")
        ax.scatter(best[col],best.mean_validation_accuracy,s=180,marker="*",color="black",label="Best")
        ax.set(xlabel=label,ylabel="Mean validation accuracy",title=f"Exp014: {label} vs Validation");ax.legend()
        fig.colorbar(points,ax=ax,label="max_features");save(fig,output,f"{PREFIX}_{suffix}")
    fig,ax=plt.subplots(figsize=(10,6))
    for row,label in [(baseline,"Exp012"),(best,"Exp014 best")]:
        f=d[d.condition_id==row.condition_id];ax.plot(f.fold,f.validation_accuracy,"o-",label=label)
    ax.set(xlabel="Fold",ylabel="Validation accuracy",title="Exp014: Paired Fold Comparison");ax.set_xticks(range(1,6));ax.legend();ax.grid(alpha=.3)
    save(fig,output,f"{PREFIX}_fold_comparison")
    for fixed,xcol,ycol in [("max_features","max_depth","min_samples_leaf"),
                             ("max_depth","max_features","min_samples_leaf"),
                             ("min_samples_leaf","max_depth","max_features")]:
        for value in SEARCH[fixed]:
            label="None" if value is None else value
            part=s[s[fixed]==label];xs=["None" if a is None else a for a in SEARCH[xcol]];ys=SEARCH[ycol]
            grid=part.pivot(index=ycol,columns=xcol,values="mean_validation_accuracy").reindex(index=ys,columns=xs)
            fig,ax=plt.subplots(figsize=(13,7));im=ax.imshow(grid,cmap="viridis",vmin=s.mean_validation_accuracy.min(),vmax=s.mean_validation_accuracy.max(),aspect="auto")
            ax.set_xticks(range(len(xs)),[str(a) for a in xs]);ax.set_yticks(range(len(ys)),[str(a) for a in ys])
            midpoint=(s.mean_validation_accuracy.min()+s.mean_validation_accuracy.max())/2
            for iy in range(len(ys)):
                for ix in range(len(xs)):
                    v=grid.iloc[iy,ix];ax.text(ix,iy,f"{v:.2%}",ha="center",va="center",fontsize=8,color="white" if v<midpoint else "black")
            local=rank(part).iloc[0]
            ax.scatter(xs.index(local[xcol]),ys.index(local[ycol]),marker="*",s=260,facecolors="none",edgecolors="white",linewidths=2)
            inside=baseline[fixed]==label
            if inside:ax.scatter(xs.index(baseline[xcol]),ys.index(baseline[ycol]),marker="s",s=450,facecolors="none",edgecolors="red",linewidths=2)
            ax.set(xlabel=xcol,ylabel=ycol,title=f"Exp014: {fixed}={label}; Exp012 (depth=7, leaf=1, mf=6) {'in slice' if inside else 'outside slice'}")
            handles=[Line2D([0],[0],marker="*",linestyle="none",markeredgecolor="white",markerfacecolor="gray",markersize=12,label="Slice best")]
            if inside:handles.append(Line2D([0],[0],marker="s",linestyle="none",markeredgecolor="red",markerfacecolor="none",markersize=12,label="Exp012"))
            ax.legend(handles=handles,loc="upper left",bbox_to_anchor=(0,-.10),fontsize=8)
            fig.colorbar(im,ax=ax,label="Mean validation accuracy (same scale in all 22 maps)")
            save(fig,output,f"{PREFIX}_heatmap_{fixed}_{label}")
    fig,axes=plt.subplots(1,3,figsize=(18,6))
    for ax,col in zip(axes,["actual_depth","node_count","leaf_count"]):
        arrays=[trees[trees.model==name][col] for name in trees.model.unique()]
        ax.boxplot(arrays,tick_labels=trees.model.unique(),showmeans=True)
        ax.set(ylabel=col,title=f"Internal tree distribution: {col}")
    save(fig,output,f"{PREFIX}_selected_structure")
    fig,axes=plt.subplots(1,2,figsize=(16,6));features=train_features();positions=np.arange(6)
    for i,name in enumerate(importance.model.unique()):
        f=importance[importance.model==name].set_index("feature").reindex(features)
        axes[0].bar(positions+i*.35,f.mean_importance,width=.35,yerr=f.fold_sd_importance,label=name)
        r=roots[roots.model==name].set_index("root_feature").reindex(features)
        axes[1].bar(positions+i*.35,r.fraction,width=.35,label=name)
    for ax,title,ylabel in zip(axes,["Forest importance: mean +/- Fold SD","Root feature distribution (500 trees)"],["Impurity importance","Fraction"]):
        ax.set_xticks(positions+.175,features);ax.set(title=title,ylabel=ylabel);ax.legend()
    save(fig,output,f"{PREFIX}_selected_importance_roots")


if __name__ == "__main__":
    main()
