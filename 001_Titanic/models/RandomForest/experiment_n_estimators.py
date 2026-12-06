"""Exp013：木の本数、確率平均の収束、モデルシードへの安定性を分けて調べる。"""

from pathlib import Path
from time import perf_counter
from itertools import combinations
import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from forest_runner import run_sweep
from experiment_baseline import load_cv_data, prepare_numeric_fold


VALUES = [1, 5, 10, 20, 50, 100, 200, 300, 500, 1000]
STABILITY_VALUES = [10, 100, 500, 1000]
SEEDS = [42, 43, 44, 45, 46]
PREFIX = "exp013_randomforest_n_estimators"
SEED_PREFIX = "exp013_randomforest_seed_stability"


def save(fig, output, name):
    """学習結果の画像はGit除外済みanalysisだけに保存する。"""
    fig.tight_layout()
    fig.savefig(output / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def check_old_results(details, summary, trees, checks, output, parameter, value):
    """表示用の丸め値ではなく、保存CSVの丸め前の値と照合する。追加fitはない。"""
    old_prefix = "exp012_randomforest_max_features"
    for current, suffix, columns in [
        (details, "details", ["train_accuracy", "validation_accuracy", "mean_actual_depth",
                             "mean_node_count", "mean_leaf_count", "mean_tree_accuracy"]),
        (summary, "summary", ["mean_train_accuracy", "mean_validation_accuracy", "std_validation_accuracy",
                             "mean_node_count", "mean_leaf_count", "mean_tree_accuracy"]),
        (trees, "tree_details", ["validation_accuracy", "actual_depth", "node_count", "leaf_count", "random_state"]),
    ]:
        old = pd.read_csv(output / f"{old_prefix}_{suffix}.csv").query("max_features == 6")
        now = current[current[parameter] == value]
        for col in columns:
            np.testing.assert_allclose(now[col], old[col], atol=1e-14, rtol=0)
        if suffix == "tree_details":
            assert now.root_feature.tolist() == old.root_feature.tolist()
    old = pd.read_csv(output / f"{old_prefix}_sampling_checks.csv").query("max_features == 6")
    assert checks[checks[parameter] == value].bootstrap_sha256.tolist() == old.bootstrap_sha256.tolist()


def main():
    started = perf_counter()
    root = Path(__file__).resolve().parents[2]
    output = root / "analysis"
    output.mkdir(exist_ok=True)
    saved = json.loads((output / "exp012_randomforest_max_features_parameters.json").read_text())
    template = RandomForestClassifier(**saved["parameters_by_max_features"]["6"])
    assert len(template.get_params()) == 19
    assert template.get_params() == saved["parameters_by_max_features"]["6"]
    assert template.random_state == 42 and not template.warm_start

    # test.csvは読み込まない。共通関数はtrain.csvの891人だけを読み、
    # 過去実験と同じStratifiedKFold(5, shuffle=True, random_state=42)を返す。
    train, X, y, splits = load_cv_data()
    assert len(train) == 891 and X.columns.tolist() == saved["features"]
    prepared = []
    for ti, vi in splits:
        # 欠損補完は必ず学習側の中央値。全条件・全モデルシードで同じ分割を使う。
        a, b = prepare_numeric_fold(X.iloc[ti].copy(), X.iloc[vi].copy())
        prepared.append((a, b, y.iloc[ti], y.iloc[vi]))
    fitted, probabilities, sizes = {}, {}, []

    def diagnose(value, fold, forest, features, truth, predictions, forest_pred):
        # 主実験ですでにfitした森を保持し、追加学習なしで先頭木・確率を調べる。
        b = prepared[fold - 1][1]
        probs = np.asarray([tree.predict_proba(b.to_numpy()) for tree in forest.estimators_])
        forest_proba = forest.predict_proba(b)
        np.testing.assert_allclose(probs.mean(axis=0), forest_proba, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(forest.classes_[probs.mean(axis=0).argmax(axis=1)], forest_pred)
        if value == 1:
            # 1本の場合、確率平均も元の木そのもの。硬い多数決に置き換えていない。
            np.testing.assert_array_equal(probs[0], forest_proba)
            np.testing.assert_array_equal(forest.classes_[probs[0].argmax(axis=1)], forest_pred)
        fitted[value, fold] = forest
        probabilities[value, fold] = probs
        # 圧縮なしpickle protocol=5を全条件に共通適用。ファイル保存・再学習は不要。
        sizes.append({"n_estimators": value, "fold": fold,
                      "pickle_protocol5_bytes": len(pickle.dumps(forest, protocol=5))})

    # 50個の独立した森を学習する。warm_startは使わずfit時間を直接計測する。
    d, s, trees, _, checks, _, params = run_sweep(
        template, "n_estimators", VALUES, diagnostic_callback=diagnose,
        collect_leaves=False, compute_tree_diversity=False)
    assert len(d) == 50 and len(trees) == 10930
    check_old_results(d, s, trees, checks, output, "n_estimators", 100)
    d = d.merge(pd.DataFrame(sizes), on=["n_estimators", "fold"], validate="one_to_one")
    trees = trees.merge(checks[["n_estimators", "fold", "tree_number", "bootstrap_sha256"]],
                        on=["n_estimators", "fold", "tree_number"], validate="one_to_one")
    d["total_node_count"] = d.n_estimators * d.mean_node_count
    d["fraction_trees_beaten"] = d.trees_beaten_by_ensemble / d.n_estimators
    for n in VALUES:
        mask = s.n_estimators == n
        f = d[d.n_estimators == n]
        s.loc[mask, "total_node_count"] = f.total_node_count.sum()
        s.loc[mask, "fraction_trees_beaten"] = f.trees_beaten_by_ensemble.sum() / (5 * n)
        s.loc[mask, "mean_pickle_protocol5_bytes"] = f.pickle_protocol5_bytes.mean()
        # 各Fold内の木精度SDの平均と、全5*n本をまとめたSDは異なる統計量。
        s.loc[mask, "mean_within_fold_tree_accuracy_sd"] = f.std_tree_accuracy.mean()
    baseline = s[s.n_estimators == 100].iloc[0]
    dt_ref = pd.read_csv(output / "exp009_randomforest_baseline_summary.csv")
    dt_accuracy = dt_ref.loc[dt_ref.model == "DecisionTree", "mean_validation_accuracy"].iloc[0]
    s["improvement_vs_exp012"] = s.mean_validation_accuracy - baseline.mean_validation_accuracy
    s["improvement_vs_exp006"] = s.mean_validation_accuracy - dt_accuracy
    base_folds = d[d.n_estimators == 100].set_index("fold").validation_accuracy
    d["difference_vs_exp012"] = d.validation_accuracy - d.fold.map(base_folds)
    # 完全同点のみ本数、次にSDで選ぶ。追加シードや累積曲線は選出に使用しない。
    best = s.sort_values(["mean_validation_accuracy", "n_estimators", "std_validation_accuracy"],
                         ascending=[False, True, True]).iloc[0]
    efficient = s[s.mean_validation_accuracy >= best.mean_validation_accuracy - .002].sort_values("n_estimators").iloc[0]

    # 全条件の先頭木を1000本モデルと直接照合する。シードや抽出ハッシュだけでなく、
    # 実際の抽出配列、木のnodes/values配列、検証確率配列も同一であることを確認する。
    prefix_rows, cumulative = [], []
    for fold in range(1, 6):
        reference = fitted[1000, fold]
        draws = reference.estimators_samples_
        for n in VALUES:
            forest = fitted[n, fold]
            samples = forest.estimators_samples_
            for number, tree in enumerate(forest.estimators_):
                other = reference.estimators_[number]
                assert tree.random_state == other.random_state
                np.testing.assert_array_equal(samples[number], draws[number])
                for key in ["nodes", "values"]:
                    np.testing.assert_array_equal(tree.tree_.__getstate__()[key], other.tree_.__getstate__()[key])
                np.testing.assert_array_equal(probabilities[n, fold][number], probabilities[1000, fold][number])
            prefix_rows.append({"n_estimators": n, "fold": fold, "checked_tree_count": n,
                                "seeds_match": True, "bootstrap_arrays_match": True,
                                "tree_structures_match": True, "validation_probabilities_match": True})
        truth = prepared[fold - 1][3].to_numpy()
        sums = probabilities[1000, fold].cumsum(axis=0)
        for index in range(1000):
            mean_proba = sums[index] / (index + 1)
            pred = reference.classes_[mean_proba.argmax(axis=1)]
            cumulative.append({"n_estimators": index + 1, "fold": fold,
                               "validation_accuracy": accuracy_score(truth, pred)})
        for n in VALUES:
            np.testing.assert_allclose(sums[n - 1] / n, probabilities[n, fold].mean(axis=0), atol=1e-14, rtol=0)
    cumulative = pd.DataFrame(cumulative)
    for n in VALUES:
        np.testing.assert_array_equal(cumulative[cumulative.n_estimators == n].validation_accuracy,
                                      d[d.n_estimators == n].validation_accuracy)
    cumulative["mean_validation_accuracy"] = cumulative.groupby("n_estimators").validation_accuracy.transform("mean")
    marginal = []
    for a, b in [(100, 200), (200, 300), (300, 500), (500, 1000)]:
        left, right = s[s.n_estimators == a].iloc[0], s[s.n_estimators == b].iloc[0]
        marginal.append({"from_trees": a, "to_trees": b,
                         "accuracy_gain": right.mean_validation_accuracy - left.mean_validation_accuracy,
                         "additional_mean_fit_seconds": right.mean_fit_seconds - left.mean_fit_seconds,
                         "fit_time_ratio": right.mean_fit_seconds / left.mean_fit_seconds,
                         "additional_total_nodes": right.total_node_count - left.total_node_count})
    main_finished = perf_counter()

    # H3はCV分割の違いではなく、モデルシードの違いを評価する別枠の80fit。
    # seed42は主実験の予測を再利用し、重複学習しない。シードの最良値は選ばない。
    seed_details, seed_predictions = [], {}
    for n in STABILITY_VALUES:
        for seed in SEEDS:
            for fold, (a, b, ya, yb) in enumerate(prepared, start=1):
                if seed == 42:
                    model = fitted[n, fold]
                    proba = probabilities[n, fold].mean(axis=0)[:, 1]
                    fit_seconds = 0.0
                else:
                    model = clone(template).set_params(n_estimators=n, random_state=seed)
                    begin = perf_counter(); model.fit(a, ya); fit_seconds = perf_counter() - begin
                    proba = model.predict_proba(b)[:, 1]
                # classes_は[0,1]。確率同点ではargmaxと同じく0を返す。
                assert model.classes_.tolist() == [0, 1]
                pred = (proba > .5).astype(int)
                seed_predictions[n, seed, fold] = (pred, proba)
                seed_details.append({"n_estimators": n, "model_random_state": seed, "fold": fold,
                                     "validation_count": len(b), "validation_accuracy": accuracy_score(yb, pred),
                                     "reused_main_experiment": seed == 42, "additional_fit_seconds": fit_seconds})
            print(f"Stability: n_estimators={n}, model_random_state={seed}", flush=True)
    sd = pd.DataFrame(seed_details)
    seed_summary, disagreement, prediction_rows = [], [], []
    for n in STABILITY_VALUES:
        means = sd[sd.n_estimators == n].groupby("model_random_state").validation_accuracy.mean()
        row = {"n_estimators": n, "mean_across_seed_cv_means": means.mean(),
               "sd_across_seed_cv_means": means.std(ddof=0),
               "min_seed_cv_mean": means.min(), "max_seed_cv_mean": means.max()}
        for seed in SEEDS:
            row[f"seed_{seed}_cv_mean"] = means.loc[seed]
        probability_sds = []
        for fold in range(1, 6):
            preds = np.asarray([seed_predictions[n, seed, fold][0] for seed in SEEDS])
            probs = np.asarray([seed_predictions[n, seed, fold][1] for seed in SEEDS])
            fold_results = sd[(sd.n_estimators == n) & (sd.fold == fold)]
            row[f"fold_{fold}_accuracy_seed_sd"] = fold_results.validation_accuracy.std(ddof=0)
            passenger_sd = probs.std(axis=0, ddof=0)
            probability_sds.extend(passenger_sd.tolist())
            for i, j in combinations(range(5), 2):
                disagreement.append({"n_estimators": n, "fold": fold, "seed_a": SEEDS[i], "seed_b": SEEDS[j],
                                     "validation_count": preds.shape[1],
                                     "disagreement_count": int((preds[i] != preds[j]).sum()),
                                     "disagreement_rate": (preds[i] != preds[j]).mean(),
                                     "mean_passenger_probability_seed_sd": passenger_sd.mean()})
            # 検証対象のIDはtrain.csv由来。test.csvは使用せず、後から照合可能にする。
            vi = splits[fold - 1][1]
            for seed in SEEDS:
                pred, proba = seed_predictions[n, seed, fold]
                for pid, label, probability in zip(train.iloc[vi].PassengerId, pred, proba):
                    prediction_rows.append({"n_estimators": n, "fold": fold, "model_random_state": seed,
                                            "PassengerId": pid, "prediction": label, "survival_probability": probability})
        pairs = pd.DataFrame(disagreement).query("n_estimators == @n")
        # 10ペア×891人で重み付け。Foldの178/179人の違いを保持する。
        row["pooled_seed_pair_disagreement"] = pairs.disagreement_count.sum() / pairs.validation_count.sum()
        row["mean_passenger_probability_seed_sd"] = np.mean(probability_sds)
        row["max_passenger_probability_seed_sd"] = np.max(probability_sds)
        seed_summary.append(row)
    seed_summary = pd.DataFrame(seed_summary)
    seed_finished = perf_counter()

    # 共通runnerを変更したため、既存3引数のExp012全6条件を追加30fitで再現。
    # 既存成果物は読み取りだけで、回帰結果は過去ファイルへ保存しない。
    regression_template = clone(template).set_params(max_features="sqrt")
    rd, rs, rt, rl, rc, rv, rp = run_sweep(regression_template, "max_features", [1, 2, 3, 4, 5, 6])
    for current, suffix in [(rd,"details"),(rs,"summary"),(rt,"tree_details"),(rc,"sampling_checks"),
                            (rl,"leaf_details"),(rv,"diversity")]:
        old = pd.read_csv(output / f"exp012_randomforest_max_features_{suffix}.csv")
        for col in current.columns:
            if "seconds" in col: continue
            if pd.api.types.is_numeric_dtype(current[col]):
                np.testing.assert_allclose(current[col], old[col], atol=1e-14, rtol=0, equal_nan=True)
            else:
                assert current[col].tolist() == old[col].tolist(), (suffix, col)
    assert rp == saved["parameters_by_max_features"]
    regression_finished = perf_counter()
    print("PASS: Exp012 baseline, all prefixes, probability averages, and full legacy runner regression.", flush=True)

    for table, suffix in [(d,"details"),(s,"summary"),(trees,"tree_details"),(checks,"sampling_checks"),
                          (pd.DataFrame(prefix_rows),"prefix_checks"),(cumulative,"cumulative_accuracy"),
                          (pd.DataFrame(marginal),"marginal_gain")]:
        table.to_csv(output / f"{PREFIX}_{suffix}.csv", index=False)
    for table, suffix in [(sd,"details"),(seed_summary,"summary"),(pd.DataFrame(disagreement),"disagreement"),
                          (pd.DataFrame(prediction_rows),"predictions")]:
        table.to_csv(output / f"{SEED_PREFIX}_{suffix}.csv", index=False)
    metadata = {"sklearn_version": sklearn.__version__, "parameters_by_n_estimators": params,
                "stability_parameters": {f"{n}_{seed}": clone(template).set_params(n_estimators=n, random_state=seed).get_params()
                                         for n in STABILITY_VALUES for seed in SEEDS},
                "features": X.columns.tolist(), "cv": saved["cv"],
                "fold_passenger_ids": {str(f): train.iloc[vi].PassengerId.tolist() for f, (_, vi) in enumerate(splits,1)},
                "best_n_estimators": int(best.n_estimators), "efficient_within_0_2pp": int(efficient.n_estimators),
                "exp012_reproduced": True, "all_prefix_checks_passed": True, "legacy_regression_passed": True,
                "main_fits": 50, "main_internal_trees": 10930,
                "additional_seed_fits": 80, "additional_seed_internal_trees": 32200,
                "regression_fits": 30, "regression_internal_trees": 3000,
                "model_size_format": "pickle protocol=5, no compression, measured in memory"}
    (output / f"{PREFIX}_parameters.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    draw(s, d, cumulative, sd, seed_summary, output, baseline.mean_validation_accuracy, dt_accuracy, best)
    timing = (f"main_fits=50\nmain_internal_trees=10930\nadditional_seed_fits=80\nadditional_seed_internal_trees=32200\n"
              f"regression_fits=30\nregression_internal_trees=3000\ntotal_fits=160\ntotal_internal_trees=46130\n"
              f"main_and_diagnostics_seconds={main_finished-started:.6f}\nseed_seconds={seed_finished-main_finished:.6f}\n"
              f"regression_seconds={regression_finished-seed_finished:.6f}\ntotal_seconds={perf_counter()-started:.6f}\n"
              "fit timing excludes preprocessing/diagnostics; inference=one validation predict call per Fold\n"
              "tree SD in summary is pooled across all 5*n trees; within-Fold SD mean is separately recorded\n")
    (output / f"{PREFIX}_timing.txt").write_text(timing, encoding="utf-8")
    print(s.to_string(index=False)); print(seed_summary.to_string(index=False)); print(timing)
    print(f"Best n_estimators={int(best.n_estimators)}; within 0.2pp minimum={int(efficient.n_estimators)}. Adoption pending.")


def draw(s, d, cumulative, sd, ss, output, rf_ref, dt_ref, best):
    """主実験のFold間SDと、補助検証のシード間SDを別々の図・ラベルで示す。"""
    def axis(ax, title, ylabel, refs=False):
        ax.set(xscale="log", xlabel="n_estimators (log scale)", ylabel=ylabel, title=title)
        ax.set_xticks(VALUES, [str(n) for n in VALUES], rotation=45)
        ax.grid(alpha=.25)
        if refs:
            ax.axhline(rf_ref, color="black", linestyle="--", label="Exp012 RF")
            ax.axhline(dt_ref, color="gray", linestyle=":", label="Exp006 DT")
        ax.legend(fontsize=8)
    fig, ax = plt.subplots(figsize=(11,6))
    ax.plot(s.n_estimators,s.mean_train_accuracy,"o-",label="Mean training")
    ax.plot(s.n_estimators,s.mean_validation_accuracy,"o-",label="Mean validation")
    ax.fill_between(s.n_estimators,s.mean_validation_accuracy-s.std_validation_accuracy,
                    s.mean_validation_accuracy+s.std_validation_accuracy,alpha=.2,label="Fold SD (not CI)")
    ax.scatter(best.n_estimators,best.mean_validation_accuracy,marker="*",s=160,color="red",label=f"Best: {int(best.n_estimators)}")
    axis(ax,"Exp013: Main CV Accuracy","Accuracy",True); save(fig,output,f"{PREFIX}_accuracy")
    for col, suffix, label in [("accuracy_gap","gap","Training - validation"),
                               ("ensemble_gain","ensemble_gain","Forest - mean individual tree")]:
        fig,ax=plt.subplots(figsize=(11,6));ax.plot(s.n_estimators,s[col],"o-",label=label)
        axis(ax,f"Exp013: {label}","Accuracy difference");save(fig,output,f"{PREFIX}_{suffix}")
    for col,suffix,title in [("validation_accuracy","folds","Validation by Fold"),
                             ("difference_vs_exp012","fold_differences","Paired Difference vs Exp012")]:
        fig,ax=plt.subplots(figsize=(11,6))
        for fold in range(1,6):
            f=d[d.fold==fold];ax.plot(f.n_estimators,f[col],"o-",label=f"Fold {fold}")
        if suffix=="fold_differences":ax.axhline(0,color="black")
        axis(ax,f"Exp013: {title}","Accuracy" if suffix=="folds" else "Accuracy difference",suffix=="folds")
        save(fig,output,f"{PREFIX}_{suffix}")
    fig,ax=plt.subplots(figsize=(11,6));pos=np.arange(len(VALUES))
    arrays=[d[d.n_estimators==n].validation_accuracy.to_numpy() for n in VALUES]
    ax.boxplot(arrays,positions=pos,showfliers=False)
    for i,a in enumerate(arrays):ax.scatter(i+np.linspace(-.12,.12,5),a,s=15,color="tab:blue")
    ax.set_xticks(pos,[str(n) for n in VALUES]);ax.set(xlabel="n_estimators",ylabel="Validation accuracy",title="Exp013: Five Fold Distributions")
    ax.axhline(rf_ref,label="Exp012",linestyle="--",color="black");ax.axhline(dt_ref,label="Exp006",linestyle=":",color="gray");ax.legend()
    save(fig,output,f"{PREFIX}_boxplot")
    fig,ax=plt.subplots(figsize=(12,6))
    for fold in range(1,6):
        f=cumulative[cumulative.fold==fold];ax.plot(f.n_estimators,f.validation_accuracy,alpha=.45,linewidth=.8,label=f"Fold {fold}")
    mean=cumulative.groupby("n_estimators").validation_accuracy.mean()
    ax.plot(mean.index,mean.values,color="black",linewidth=2,label="Five-Fold mean")
    axis(ax,"Exp013: Cumulative Probability Mean (descriptive only)","Validation accuracy",True)
    save(fig,output,f"{PREFIX}_cumulative_accuracy")
    fig,axes=plt.subplots(2,3,figsize=(19,10))
    for ax,col,label in zip(axes.flat,["mean_fit_seconds","mean_validation_predict_seconds","total_node_count",
                                      "mean_pickle_protocol5_bytes","std_validation_accuracy","mean_tree_accuracy"],
                           ["Fit seconds / Fold","Predict seconds / Fold","Total nodes (5 Folds)",
                            "Pickle bytes / Fold","Validation Fold SD","Mean individual-tree accuracy"]):
        ax.plot(s.n_estimators,s[col],"o-",label=label);axis(ax,label,label,col=="mean_tree_accuracy")
    save(fig,output,f"{PREFIX}_computational_cost")
    fig,ax=plt.subplots(figsize=(10,6))
    for seed in SEEDS:
        a=sd[sd.model_random_state==seed].groupby("n_estimators").validation_accuracy.mean()
        ax.plot(a.index,a.values,"o-",label=f"Model seed {seed}")
    axis(ax,"Exp013: CV Means by Model Seed (fixed CV splits)","Mean validation accuracy",True)
    save(fig,output,f"{SEED_PREFIX}_accuracy")
    fig,axes=plt.subplots(1,2,figsize=(15,6))
    axes[0].plot(ss.n_estimators,ss.sd_across_seed_cv_means,"o-",label="SD of five seed CV means")
    axis(axes[0],"Between-seed SD (not Fold SD)","Accuracy SD")
    for fold in range(1,6):axes[1].plot(ss.n_estimators,ss[f"fold_{fold}_accuracy_seed_sd"],"o-",label=f"Fold {fold}")
    axis(axes[1],"Within each Fold: SD across model seeds","Accuracy SD")
    save(fig,output,f"{SEED_PREFIX}_sd")
    fig,axes=plt.subplots(1,2,figsize=(15,6))
    axes[0].plot(ss.n_estimators,ss.pooled_seed_pair_disagreement,"o-",label="10 pairs x 891 passengers")
    axis(axes[0],"Seed-pair Prediction Disagreement","Disagreement fraction")
    axes[1].plot(ss.n_estimators,ss.mean_passenger_probability_seed_sd,"o-",label="Mean passenger probability SD")
    axes[1].plot(ss.n_estimators,ss.max_passenger_probability_seed_sd,"o-",label="Max passenger probability SD")
    axis(axes[1],"Survival Probability Variation across Seeds","Probability SD")
    save(fig,output,f"{SEED_PREFIX}_disagreement")


if __name__ == "__main__":
    main()
