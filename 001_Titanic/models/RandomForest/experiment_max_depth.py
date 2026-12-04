"""Exp010：最大深さだけを変え、同一Foldで森の過学習・多様性を調べる。"""

from pathlib import Path
from time import perf_counter
import hashlib
import json
import subprocess
import sys

# Exp009の設定と、共通の読み込み・分割・補完をそのまま再利用する。
from experiment_baseline import MODELS, load_cv_data, prepare_numeric_fold
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import accuracy_score


MAX_DEPTH_VALUES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, None]
PREFIX = "exp010_randomforest_max_depth"


def save_plot(fig, output, filename):
    """旧実験の画像を上書きせず、Exp010専用名で保存する。"""
    fig.tight_layout()
    fig.savefig(output / f"{filename}.png", dpi=160)
    plt.close(fig)


def main():
    started = perf_counter()
    root = Path(__file__).resolve().parents[2]
    output = root / "analysis"
    output.mkdir(exist_ok=True)
    train, X, y, splits = load_cv_data()
    features = X.columns.tolist()
    # 同じFoldで繰り返し補完値を推定せず、全条件へ同じ入力を渡す。
    # 中央値を求めるのは各Foldの学習側だけで、全891件での補完はしない。
    prepared = []
    for ti, vi in splits:
        X_train, X_valid = prepare_numeric_fold(X.iloc[ti].copy(), X.iloc[vi].copy())
        prepared.append((X_train, X_valid, y.iloc[ti], y.iloc[vi]))

    previous_parameters = json.loads((output / "exp009_randomforest_baseline_parameters.json").read_text())
    template = MODELS["RandomForest"]
    assert template.get_params() == previous_parameters["models"]["RandomForest"]
    parameter_records = {}
    records, tree_records, diversity_rows, seed_rows = [], [], [], []
    # Foldごとに最初の条件のシードと抽出配列のハッシュを保存して照合する。
    # ハッシュはサンプル配列の比較用で、学習データ自体は出力しない。
    seed_reference, sample_reference = {}, {}
    for depth in MAX_DEPTH_VALUES:
        label = "None" if depth is None else str(depth)
        model_parameters = clone(template).set_params(max_depth=depth).get_params()
        assert all(model_parameters[k] == v for k, v in template.get_params().items() if k != "max_depth")
        parameter_records[label] = model_parameters
        for fold, (X_train, X_valid, y_train, y_valid) in enumerate(prepared, start=1):
            # cloneで毎回新しい森を用意し、前の条件やFoldの学習を持ち越さない。
            model = clone(template).set_params(max_depth=depth)
            begin = perf_counter()
            model.fit(X_train, y_train)
            fit_seconds = perf_counter() - begin
            begin = perf_counter()
            train_pred = model.predict(X_train)
            train_predict_seconds = perf_counter() - begin
            begin = perf_counter()
            valid_pred = model.predict(X_valid)
            predict_seconds = perf_counter() - begin
            ensemble_accuracy = accuracy_score(y_valid, valid_pred)

            seeds = [tree.random_state for tree in model.estimators_]
            bootstrap = model.estimators_samples_ if hasattr(model, "estimators_samples_") else None
            hashes = [hashlib.sha256(draw.tobytes()).hexdigest() for draw in bootstrap] if bootstrap is not None else None
            if fold not in seed_reference:
                seed_reference[fold] = seeds
                sample_reference[fold] = hashes
            assert seeds == seed_reference[fold]
            if hashes is not None:
                assert hashes == sample_reference[fold]

            individual_accuracies, individual_predictions = [], []
            for number, tree in enumerate(model.estimators_):
                # 内部木は符号化されたクラス番号を扱うので外側のクラスへ戻す。
                probabilities = tree.predict_proba(X_valid.to_numpy())
                pred = model.classes_[np.argmax(probabilities, axis=1)]
                tree_accuracy = accuracy_score(y_valid, pred)
                individual_accuracies.append(tree_accuracy)
                individual_predictions.append(pred)
                tree_records.append({
                    "max_depth": label, "fold": fold, "tree_number": number,
                    "actual_depth": tree.get_depth(), "node_count": tree.tree_.node_count,
                    "leaf_count": tree.get_n_leaves(), "validation_accuracy": tree_accuracy,
                    "root_feature": features[tree.tree_.feature[0]] if tree.tree_.feature[0] >= 0 else "Leaf",
                    "random_state": seeds[number],
                })
                seed_rows.append({"max_depth": label, "fold": fold, "tree_number": number,
                                  "random_state": seeds[number], "bootstrap_sha256": hashes[number] if hashes else None,
                                  "matches_reference_seed": seeds[number] == seed_reference[fold][number],
                                  "matches_reference_bootstrap": hashes[number] == sample_reference[fold][number] if hashes else None})
            accuracy = np.array(individual_accuracies)
            trees = model.estimators_
            records.append({
                "max_depth": label, "fold": fold, "train_count": len(X_train), "validation_count": len(X_valid),
                "feature_count": len(features), "train_accuracy": accuracy_score(y_train, train_pred),
                "validation_accuracy": ensemble_accuracy, "fit_seconds": fit_seconds,
                "train_predict_seconds": train_predict_seconds, "validation_predict_seconds": predict_seconds,
                "mean_actual_depth": np.mean([t.get_depth() for t in trees]),
                "max_actual_depth": max(t.get_depth() for t in trees),
                "mean_node_count": np.mean([t.tree_.node_count for t in trees]),
                "mean_leaf_count": np.mean([t.get_n_leaves() for t in trees]),
                "mean_tree_accuracy": accuracy.mean(), "std_tree_accuracy": accuracy.std(ddof=0),
                "min_tree_accuracy": accuracy.min(), "max_tree_accuracy": accuracy.max(),
                "ensemble_gain": ensemble_accuracy - accuracy.mean(),
                "trees_beaten_by_ensemble": int((accuracy < ensemble_accuracy).sum()),
            })
            if fold == 1:
                predictions = np.asarray(individual_predictions)
                disagreement = np.mean(predictions[:, None, :] != predictions[None, :, :], axis=2)
                pairs = disagreement[np.triu_indices(len(trees), k=1)]
                diversity_rows.append({"max_depth": label, "fold": 1, "pair_count": len(pairs),
                                       "mean_disagreement": pairs.mean(), "std_disagreement": pairs.std(ddof=0),
                                       "min_disagreement": pairs.min(), "max_disagreement": pairs.max()})
        print(f"Completed max_depth={label}", flush=True)
    fitting_finished = perf_counter()
    details = pd.DataFrame(records)
    trees = pd.DataFrame(tree_records)
    # Noneを含む文字列ラベルのまま扱い、集計順序は事前定義の順とする。
    summaries = []
    for label in ["None" if value is None else str(value) for value in MAX_DEPTH_VALUES]:
        part = details[details.max_depth == label]
        internal = trees[trees.max_depth == label]
        summaries.append({
            "max_depth": label, "mean_train_accuracy": part.train_accuracy.mean(),
            "mean_validation_accuracy": part.validation_accuracy.mean(),
            "std_validation_accuracy": part.validation_accuracy.std(ddof=0),
            "min_validation_accuracy": part.validation_accuracy.min(), "max_validation_accuracy": part.validation_accuracy.max(),
            "accuracy_gap": part.train_accuracy.mean() - part.validation_accuracy.mean(),
            "mean_fit_seconds": part.fit_seconds.mean(), "total_fit_seconds": part.fit_seconds.sum(),
            "mean_validation_predict_seconds": part.validation_predict_seconds.mean(),
            "mean_train_predict_seconds": part.train_predict_seconds.mean(),
            "mean_actual_depth": internal.actual_depth.mean(), "max_actual_depth": internal.actual_depth.max(),
            "mean_node_count": internal.node_count.mean(), "mean_leaf_count": internal.leaf_count.mean(),
            # 個別木のSDは条件ごとの全500本を母数にする（分割の難しさも含む）。
            "mean_tree_accuracy": internal.validation_accuracy.mean(),
            "std_tree_accuracy": internal.validation_accuracy.std(ddof=0),
            "min_tree_accuracy": internal.validation_accuracy.min(), "max_tree_accuracy": internal.validation_accuracy.max(),
            "ensemble_gain": part.validation_accuracy.mean() - internal.validation_accuracy.mean(),
            "trees_beaten_by_ensemble": part.trees_beaten_by_ensemble.sum(),
        })
    summary = pd.DataFrame(summaries)
    # NoneはExp009と平均だけでなく全Fold・内部500本まで照合する。
    baseline = summary[summary.max_depth == "None"].iloc[0]
    np.testing.assert_allclose(
        [baseline.mean_train_accuracy, baseline.mean_validation_accuracy, baseline.std_validation_accuracy,
         baseline.mean_actual_depth, baseline.mean_node_count, baseline.mean_leaf_count],
        [.981200, .826025, .018913, 17.842, 282.308, 141.654], atol=.0000005, rtol=0,
    )
    old = pd.read_csv(output / "exp009_randomforest_baseline_details.csv")
    old = old[old.model == "RandomForest"]
    current = details[details.max_depth == "None"]
    for now, before in [("train_accuracy", "train_accuracy"), ("validation_accuracy", "validation_accuracy"),
                        ("mean_actual_depth", "mean_tree_depth"), ("mean_node_count", "mean_tree_nodes"),
                        ("mean_leaf_count", "mean_tree_leaves")]:
        np.testing.assert_allclose(current[now], old[before], atol=1e-14, rtol=0)
    old_trees = pd.read_csv(output / "exp009_randomforest_tree_details.csv")
    current_trees = trees[trees.max_depth == "None"]
    for col in ["actual_depth", "node_count", "leaf_count", "validation_accuracy"]:
        np.testing.assert_allclose(current_trees[col], old_trees[col], atol=1e-14, rtol=0)
    assert current_trees.root_feature.tolist() == old_trees.root_feature.tolist()

    dt_reference = pd.read_csv(output / "exp009_randomforest_baseline_summary.csv")
    dt_accuracy = dt_reference.loc[dt_reference.model == "DecisionTree", "mean_validation_accuracy"].iloc[0]
    summary["improvement_vs_exp009"] = summary.mean_validation_accuracy - baseline.mean_validation_accuracy
    summary["improvement_vs_exp006"] = summary.mean_validation_accuracy - dt_accuracy
    for reference, values in [("exp009", current.set_index("fold").validation_accuracy),
                              ("exp006", pd.read_csv(output / "exp009_randomforest_baseline_details.csv").query("model == 'DecisionTree'").set_index("fold").validation_accuracy)]:
        details[f"difference_vs_{reference}"] = details.validation_accuracy - details.fold.map(values)
    # 丸め前の同率でノード数→SD→浅さを優先。Noneは浅さ比較で無制限扱い。
    ranked = summary.assign(depth_order=[np.inf if x == "None" else int(x) for x in summary.max_depth])
    ranked = ranked.sort_values(["mean_validation_accuracy", "mean_node_count", "std_validation_accuracy", "depth_order"],
                                ascending=[False, True, True, True], kind="stable")
    best = ranked.iloc[0]
    details.to_csv(output / f"{PREFIX}_details.csv", index=False)
    summary.to_csv(output / f"{PREFIX}_summary.csv", index=False)
    trees.to_csv(output / f"{PREFIX}_tree_details.csv", index=False)
    pd.DataFrame(diversity_rows).to_csv(output / f"{PREFIX}_diversity.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(output / f"{PREFIX}_sampling_checks.csv", index=False)
    (output / f"{PREFIX}_parameters.json").write_text(json.dumps({
        "sklearn_version": sklearn.__version__, "features": features,
        "cv": {"n_splits": 5, "shuffle": True, "random_state": 42},
        "parameters_by_max_depth": parameter_records,
        "non_depth_parameters_match_exp009": True,
        "all_seeds_match": True, "bootstrap_comparison_available": sample_reference[1] is not None,
        "all_bootstrap_samples_match": all(row["matches_reference_bootstrap"] for row in seed_rows) if sample_reference[1] is not None else None,
        "best_max_depth": best.max_depth,
    }, indent=2), encoding="utf-8")

    # Exp003が欠ける場合だけ既存スクリプトで再現し、追加70学習を別記する。
    dt_path = output / "exp003_cv_summary.csv"
    extra_dt_fits = 0
    if not dt_path.exists():
        subprocess.run([sys.executable, str(root / "models/DecisionTree/experiment_cross_validation.py")], check=True)
        extra_dt_fits = 70
    dt = pd.read_csv(dt_path, keep_default_na=False, dtype={"max_depth": str}).set_index("max_depth")
    comparison = summary[["max_depth", "mean_train_accuracy", "mean_validation_accuracy", "accuracy_gap"]].copy()
    comparison = comparison.rename(columns={name: f"rf_{name}" for name in comparison.columns if name != "max_depth"})
    for col in ["mean_train_accuracy", "mean_validation_accuracy", "mean_accuracy_gap"]:
        comparison[f"dt_{col}"] = comparison.max_depth.map(dt[col])
    assert comparison.notna().all().all()
    comparison.to_csv(output / "exp010_dt_rf_depth_comparison.csv", index=False)
    draw_results(summary, details, pd.DataFrame(diversity_rows), comparison, best, baseline, dt_accuracy, output)
    total = perf_counter() - started
    (output / f"{PREFIX}_timing.txt").write_text(
        f"conditions=14\nforest_fits={len(details)}\ninternal_trees={len(trees)}\n"
        f"training_and_diagnostics_seconds={fitting_finished-started:.6f}\ntotal_seconds={total:.6f}\n"
        f"additional_decisiontree_fits={extra_dt_fits}\n"
        "fit_time=fit only; inference=one validation predict call; internal diagnostics excluded\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"Best max_depth={best.max_depth}; total seconds={total:.3f}; Exp009 and all 500 baseline trees reproduced.")
    print("同一CVの反復探索で選択バイアスが残ります。RF全体の最適設定や未知データの改善は未確定です。")


def draw_results(s, details, diversity, comparison, best, baseline, dt_accuracy, output):
    positions = np.arange(len(s))
    labels = ["None\n(unlimited)" if x == "None" else x for x in s.max_depth]

    def finish(ax, title, ylabel):
        ax.set_xticks(positions, labels)
        ax.set(xlabel="max_depth (categorical)", ylabel=ylabel, title=title)
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.plot(positions, s.mean_train_accuracy, "o-", label="RF mean training")
    ax.plot(positions, s.mean_validation_accuracy, "o-", label="RF mean validation")
    ax.fill_between(positions, s.mean_validation_accuracy-s.std_validation_accuracy,
                    s.mean_validation_accuracy+s.std_validation_accuracy, alpha=.2, label="Validation +/- SD (not CI)")
    ax.axhline(baseline.mean_validation_accuracy, linestyle="--", color="gray", label="Exp009 RF baseline")
    ax.axhline(dt_accuracy, linestyle=":", color="black", label="Exp006 optimized DT")
    best_index = s.index[s.max_depth == best.max_depth][0]
    ax.scatter(best_index, best.mean_validation_accuracy, marker="*", color="red", s=180, zorder=5)
    ax.annotate(f"Best: {best.max_depth}, {best.mean_validation_accuracy:.2%}",
                (best_index, best.mean_validation_accuracy), xytext=(10,-30), textcoords="offset points")
    finish(ax, "Exp010: Depth and Accuracy", "Accuracy")
    save_plot(fig, output, f"{PREFIX}_accuracy")

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(positions, s.accuracy_gap, "o-", label="RF training - validation")
    ax.axhline(0, color="black", linewidth=1)
    finish(ax, "Exp010: Accuracy Gap", "Accuracy difference")
    save_plot(fig, output, f"{PREFIX}_gap")
    fig, ax = plt.subplots(figsize=(12, 6))
    for fold in range(1, 6):
        ax.plot(positions, details[details.fold == fold].validation_accuracy, "o-", label=f"Fold {fold}")
    finish(ax, "Exp010: Validation Folds", "Validation accuracy")
    save_plot(fig, output, f"{PREFIX}_folds")
    fig, ax = plt.subplots(figsize=(12, 6))
    arrays = [details[details.max_depth == depth].validation_accuracy.to_numpy() for depth in s.max_depth]
    ax.boxplot(arrays, positions=positions, showfliers=False)
    for position, vals in zip(positions, arrays):
        ax.scatter(position + np.linspace(-.15,.15,5), vals, s=15, color="tab:blue",
                   label="Five fold observations" if position == 0 else None)
    finish(ax, "Exp010: Five Fold Values per Depth", "Validation accuracy")
    save_plot(fig, output, f"{PREFIX}_boxplot")
    fig, axes = plt.subplots(1, 2, figsize=(20, 6), sharey=True)
    for ax, reference in zip(axes, ["exp009", "exp006"]):
        for fold in range(1, 6):
            ax.plot(positions, details[details.fold == fold][f"difference_vs_{reference}"], "o-", label=f"Fold {fold}")
        ax.axhline(0, color="black")
        finish(ax, f"Paired Differences vs {reference}", "Validation accuracy difference")
    save_plot(fig, output, f"{PREFIX}_fold_differences")
    fig, axes = plt.subplots(1, 3, figsize=(23, 6))
    for ax, cols, title in [(axes[0], ["mean_actual_depth", "max_actual_depth"], "Internal Tree Depth"),
                            (axes[1], ["mean_node_count"], "Mean Node Count"),
                            (axes[2], ["mean_leaf_count"], "Mean Leaf Count")]:
        for col in cols:
            ax.plot(positions, s[col], "o-", label=col)
        finish(ax, title, "Count")
    save_plot(fig, output, f"{PREFIX}_tree_structure")
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(positions, s.mean_tree_accuracy, "o-", label="Mean of 500 individual trees")
    ax.fill_between(positions, s.mean_tree_accuracy-s.std_tree_accuracy, s.mean_tree_accuracy+s.std_tree_accuracy,
                    alpha=.2, label="Individual-tree +/- SD (includes fold differences)")
    ax.plot(positions, s.mean_validation_accuracy, "o-", label="Ensemble validation mean")
    finish(ax, "Exp010: Individual Trees vs Ensemble", "Validation accuracy")
    save_plot(fig, output, f"{PREFIX}_tree_accuracy")
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(positions, s.ensemble_gain, "o-", label="Ensemble - individual-tree mean")
    ax.axhline(0, color="black")
    finish(ax, "Exp010: Ensemble Gain", "Accuracy difference")
    save_plot(fig, output, f"{PREFIX}_ensemble_gain")
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(positions, diversity.mean_disagreement, "o-", label="Fold 1 mean pair disagreement")
    finish(ax, "Exp010: Diversity of 100 Trees (4,950 pairs)", "Prediction disagreement fraction")
    save_plot(fig, output, f"{PREFIX}_diversity")
    fig, ax = plt.subplots(figsize=(12, 7))
    for col, label in [("dt_mean_train_accuracy", "DT training (leaf=1)"),
                       ("dt_mean_validation_accuracy", "DT validation (leaf=1)"),
                       ("rf_mean_train_accuracy", "RF training"), ("rf_mean_validation_accuracy", "RF validation")]:
        ax.plot(positions, comparison[col], "o-", label=label)
    ax.axhline(dt_accuracy, color="black", linestyle=":", label="Exp006 optimized DT")
    finish(ax, "Exp003 DT vs Exp010 RF: Same Depth, Different Learning Algorithms", "Accuracy")
    save_plot(fig, output, "exp010_dt_rf_depth_comparison")
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(positions, comparison.dt_mean_accuracy_gap, "o-", label="Exp003 DT gap")
    ax.plot(positions, comparison.rf_accuracy_gap, "o-", label="RF gap")
    finish(ax, "Exp010: Overfitting Gap Comparison", "Training - validation accuracy")
    save_plot(fig, output, "exp010_dt_rf_overfitting_comparison")
    fig, axes = plt.subplots(1, 2, figsize=(20, 6))
    axes[0].plot(positions, s.mean_fit_seconds, "o-", label="Mean fit seconds / fold")
    axes[1].plot(positions, s.mean_validation_predict_seconds, "o-", label="Mean predict seconds / validation fold")
    for ax in axes:
        finish(ax, "Exp010: Computational Cost (single timed call)", "Seconds")
    save_plot(fig, output, f"{PREFIX}_computational_cost")


if __name__ == "__main__":
    main()
