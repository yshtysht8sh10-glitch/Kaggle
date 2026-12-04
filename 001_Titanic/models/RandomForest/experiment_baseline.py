"""Exp009：同じFoldで単一木と森を比較し、500本の内部の木も調べる。"""

from pathlib import Path
from time import perf_counter
import json
import sys

# 大規模な配置変更はせず、既存runnerからモデル非依存の2関数を再利用する。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "DecisionTree"))
from experiment_runner import load_cv_data, prepare_numeric_fold
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier, plot_tree


MODELS = {
    "DecisionTree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=7, criterion="gini", random_state=42),
    "RandomForest": RandomForestClassifier(random_state=42),
}


def save_figure(fig, output, filename):
    """図の保存とクローズだけを共通化し、開いた図を残さない。"""
    fig.tight_layout()
    fig.savefig(output / f"exp009_{filename}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def analyze_forest(model, X_valid, y_valid, fold, output, features):
    """追加fitをせず、評価に使った森の全内部木と公開Bootstrap APIを調べる。"""
    # 内部木はnumpy配列で学習されているため、列順を維持してnumpyを渡す。
    values = X_valid.to_numpy()
    probabilities, predictions, rows, importances, boots = [], [], [], [], []
    # estimators_samples_は使用中のバージョンで提供される公開プロパティ。
    # 利用不可の場合はNoneとして扱い、非公開の生成関数に依存しない。
    samples = model.estimators_samples_ if hasattr(model, "estimators_samples_") else None
    for number, tree in enumerate(model.estimators_):
        prob = tree.predict_proba(values)
        # RF内部ではクラスが0..の番号へ符号化されるので、外側のクラスへ戻す。
        pred = model.classes_[np.argmax(prob, axis=1)]
        probabilities.append(prob)
        predictions.append(pred)
        rows.append({"fold": fold, "tree_number": number, "actual_depth": tree.get_depth(),
                     "node_count": tree.tree_.node_count, "leaf_count": tree.get_n_leaves(),
                     "validation_accuracy": accuracy_score(y_valid, pred),
                     "root_feature": features[tree.tree_.feature[0]] if tree.tree_.feature[0] >= 0 else "Leaf"})
        for feature, importance in zip(features, tree.feature_importances_):
            importances.append({"fold": fold, "tree_number": number, "feature": feature, "importance": importance})
        if samples is not None:
            draw = samples[number]
            unique = len(np.unique(draw))
            boots.append({"fold": fold, "tree_number": number, "draw_count": len(draw),
                          "unique_count": unique, "duplicate_count": len(draw) - unique,
                          "unique_fraction": unique / len(draw),
                          "finite_n_expected_fraction": 1 - (1 - 1 / len(draw)) ** len(draw)})
        if fold == 1 and number < 5:
            fig, ax = plt.subplots(figsize=(25, 13))
            plot_tree(tree, max_depth=3, feature_names=features, class_names=["Died (0)", "Survived (1)"],
                      filled=True, fontsize=8, node_ids=True, ax=ax)
            ax.set_title(f"Exp009: Fold 1, RF Tree {number}, Top 4 Levels (root = level 1)")
            save_figure(fig, output, f"randomforest_tree_{number:03d}")

    # 最終予測は「各木の硬いラベルの多数決」ではなく、クラス確率の平均。
    mean_proba = np.mean(probabilities, axis=0)
    forest_proba = model.predict_proba(X_valid)
    np.testing.assert_allclose(mean_proba, forest_proba, atol=1e-12, rtol=1e-12)
    ensemble_pred = model.predict(X_valid)
    assert np.array_equal(model.classes_[np.argmax(mean_proba, axis=1)], ensemble_pred)
    tree_predictions = np.asarray(predictions)
    accuracy = np.array([r["validation_accuracy"] for r in rows])
    summary = {"fold": fold, "mean_tree_accuracy": accuracy.mean(), "std_tree_accuracy": accuracy.std(ddof=0),
               "min_tree_accuracy": accuracy.min(), "max_tree_accuracy": accuracy.max(),
               "ensemble_accuracy": accuracy_score(y_valid, ensemble_pred),
               "probability_max_abs_error": np.max(np.abs(mean_proba - forest_proba)),
               "trees_beaten_by_ensemble": int((accuracy < accuracy_score(y_valid, ensemble_pred)).sum())}
    # 多数決との差も明示する。引き分けは最初のクラスへ（最終予測には使わない）。
    hard_vote = model.classes_[(np.mean(tree_predictions == model.classes_[1], axis=0) > .5).astype(int)]
    summary["hard_vote_disagrees_with_probability_average"] = int((hard_vote != ensemble_pred).sum())

    if fold == 1:
        # 100本すべてのペアについて、同じ179人への予測不一致率を計算する。
        disagreement = np.mean(tree_predictions[:, None, :] != tree_predictions[None, :, :], axis=2)
        pd.DataFrame(disagreement).to_csv(output / "exp009_randomforest_disagreement_matrix.csv", index=False)
        pairs = disagreement[np.triu_indices(len(rows), k=1)]
        pd.DataFrame({"disagreement_rate": pairs}).to_csv(output / "exp009_randomforest_disagreement_pairs.csv", index=False)
        fig, ax = plt.subplots(figsize=(9, 8))
        im = ax.imshow(disagreement, vmin=0, vmax=1, cmap="viridis")
        fig.colorbar(im, ax=ax, label="Prediction disagreement fraction")
        ax.set(xlabel="Tree number", ylabel="Tree number", title=f"Fold 1: 100 Trees, Mean Pair Disagreement={pairs.mean():.2%}")
        save_figure(fig, output, "randomforest_prediction_disagreement")
        roots = pd.Series([r["root_feature"] for r in rows]).value_counts().reindex(features, fill_value=0)
        roots.to_csv(output / "exp009_randomforest_root_features.csv", header=["tree_count"])
        fig, ax = plt.subplots(figsize=(9, 5))
        bars = ax.bar(roots.index, roots.values)
        ax.bar_label(bars)
        ax.set(ylabel="Number of trees", title="Fold 1: Root Split Feature (all 100 trees)")
        save_figure(fig, output, "randomforest_root_features")
        if samples is not None:
            unique_sets = [set(draw.tolist()) for draw in samples]
            jaccard = [len(unique_sets[i] & unique_sets[j]) / len(unique_sets[i] | unique_sets[j])
                       for i in range(100) for j in range(i + 1, 100)]
            pd.DataFrame({"unique_sample_jaccard": jaccard}).to_csv(output / "exp009_randomforest_bootstrap_jaccard.csv", index=False)
    return rows, importances, boots, summary


def main():
    started = perf_counter()
    root = Path(__file__).resolve().parents[2]
    output = root / "analysis"
    output.mkdir(exist_ok=True)
    prefix = "randomforest_baseline"
    train, X, y, splits = load_cv_data()
    features = X.columns.tolist()
    # 使用した全設定をget_params()で記録し、想定デフォルトとの差も保存する。
    expected = dict(n_estimators=100, criterion="gini", max_depth=None, min_samples_split=2,
                    min_samples_leaf=1, max_features="sqrt", bootstrap=True, max_samples=None,
                    oob_score=False, n_jobs=None)
    actual = MODELS["RandomForest"].get_params()
    differences = {k: {"expected": v, "actual": actual[k]} for k, v in expected.items() if actual[k] != v}
    metadata = {"sklearn_version": sklearn.__version__, "python_version": sys.version,
                "models": {name: model.get_params() for name, model in MODELS.items()},
                "expected_default_differences": differences, "features": features,
                "cv": dict(n_splits=5, shuffle=True, random_state=42),
                "bootstrap_api": "RandomForestClassifier.estimators_samples_ (public API)"}
    (output / "exp009_randomforest_baseline_parameters.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    records, importance_rows, tree_rows, tree_importances, bootstrap_rows, tree_summaries = [], [], [], [], [], []
    # 全モデルで同じ分割と補完済みデータを使い、モデル以外の条件をそろえる。
    for fold, (ti, vi) in enumerate(splits, start=1):
        X_train, X_valid = prepare_numeric_fold(X.iloc[ti].copy(), X.iloc[vi].copy())
        y_train, y_valid = y.iloc[ti], y.iloc[vi]
        for name, template in MODELS.items():
            model = clone(template)
            # 計測範囲：fitのみ。データ読込・補完・内部分析・描画は除外する。
            begin = perf_counter()
            model.fit(X_train, y_train)
            fit_seconds = perf_counter() - begin
            begin = perf_counter()
            train_pred = model.predict(X_train)
            train_predict_seconds = perf_counter() - begin
            # 推論時間は当該Foldの検証全件に対するpredict1回。繰返し平均ではない。
            begin = perf_counter()
            valid_pred = model.predict(X_valid)
            validation_predict_seconds = perf_counter() - begin
            trees = [model] if name == "DecisionTree" else model.estimators_
            records.append({"model": name, "fold": fold, "train_count": len(ti), "validation_count": len(vi),
                            "features": ", ".join(features), "feature_count": len(features),
                            "train_accuracy": accuracy_score(y_train, train_pred),
                            "validation_accuracy": accuracy_score(y_valid, valid_pred),
                            "fit_seconds": fit_seconds, "train_predict_seconds": train_predict_seconds,
                            "validation_predict_seconds": validation_predict_seconds,
                            "mean_tree_depth": np.mean([t.get_depth() for t in trees]),
                            "mean_tree_nodes": np.mean([t.tree_.node_count for t in trees]),
                            "mean_tree_leaves": np.mean([t.get_n_leaves() for t in trees])})
            for feature, importance in zip(features, model.feature_importances_):
                importance_rows.append({"model": name, "fold": fold, "feature": feature, "importance": importance})
            if name == "DecisionTree" and fold == 1:
                fig, ax = plt.subplots(figsize=(25, 13))
                plot_tree(model, max_depth=3, feature_names=features, class_names=["Died (0)", "Survived (1)"],
                          filled=True, node_ids=True, fontsize=8, ax=ax)
                ax.set_title("Exp009: DecisionTree Reference, Fold 1, Top 4 Levels")
                save_figure(fig, output, "decisiontree_reference")
            if name == "RandomForest":
                rows, imps, boots, summary = analyze_forest(model, X_valid, y_valid, fold, output, features)
                tree_rows.extend(rows)
                tree_importances.extend(imps)
                bootstrap_rows.extend(boots)
                tree_summaries.append(summary)
    details = pd.DataFrame(records)
    reference = details[details.model == "DecisionTree"]
    np.testing.assert_allclose([reference.train_accuracy.mean(), reference.validation_accuracy.mean(),
                               reference.validation_accuracy.std(ddof=0), reference.mean_tree_nodes.mean(),
                               reference.mean_tree_leaves.mean()], [.865881, .840613, .021600, 83.8, 42.4], atol=.0000005, rtol=0)
    previous = pd.read_csv(output / "exp006_grid_search_details.csv")
    previous = previous[(previous.max_depth == 8) & (previous.min_samples_leaf == 7)]
    for now, old in [("train_accuracy", "train_accuracy"), ("validation_accuracy", "validation_accuracy"),
                     ("mean_tree_depth", "actual_depth"), ("mean_tree_nodes", "node_count"), ("mean_tree_leaves", "leaf_count")]:
        np.testing.assert_allclose(reference[now], previous[old], atol=1e-14, rtol=0)
    base = reference.set_index("fold").validation_accuracy
    details["difference_vs_decisiontree"] = details.validation_accuracy - details.fold.map(base)
    details.to_csv(output / "exp009_randomforest_baseline_details.csv", index=False)
    summaries = []
    for name in MODELS:
        part = details[details.model == name]
        summaries.append({"model": name, "features": ", ".join(features), "feature_count": 6,
                          "parameters": json.dumps(MODELS[name].get_params()),
                          "mean_train_accuracy": part.train_accuracy.mean(),
                          "mean_validation_accuracy": part.validation_accuracy.mean(),
                          "std_validation_accuracy": part.validation_accuracy.std(ddof=0),
                          "min_validation_accuracy": part.validation_accuracy.min(), "max_validation_accuracy": part.validation_accuracy.max(),
                          "accuracy_gap": part.train_accuracy.mean() - part.validation_accuracy.mean(),
                          "improvement_vs_decisiontree": part.difference_vs_decisiontree.mean(),
                          "mean_fit_seconds": part.fit_seconds.mean(), "total_fit_seconds": part.fit_seconds.sum(),
                          "mean_validation_predict_seconds": part.validation_predict_seconds.mean(),
                          "mean_train_predict_seconds": part.train_predict_seconds.mean()})
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / "exp009_randomforest_baseline_summary.csv", index=False)
    internal = pd.DataFrame(tree_rows)
    internal.to_csv(output / "exp009_randomforest_tree_details.csv", index=False)
    pd.DataFrame(tree_summaries).to_csv(output / "exp009_randomforest_tree_summary.csv", index=False)
    tree_imp = pd.DataFrame(tree_importances)
    tree_imp.to_csv(output / "exp009_randomforest_tree_importance.csv", index=False)
    bootstrap = pd.DataFrame(bootstrap_rows)
    if len(bootstrap):
        bootstrap.to_csv(output / "exp009_randomforest_bootstrap_details.csv", index=False)

    draw_results(details, summary, internal, tree_summaries, bootstrap, importance_rows, tree_imp, output)
    total = perf_counter() - started
    (output / "exp009_randomforest_baseline_timing.txt").write_text(
        f"model_fits=10\nreference_tree_fits=5\nforest_fits=5\nforest_internal_trees={len(internal)}\n"
        f"total_seconds={total:.6f}\nfit_excludes_preprocessing_and_diagnostics=True\n"
        "inference=one predict call on each fold validation set; diagnostics predict_proba excluded\n", encoding="utf-8")
    print(summary.drop(columns="parameters").to_string(index=False))
    print("Fold differences:\n", details[details.model == "RandomForest"][["fold", "difference_vs_decisiontree"]].to_string(index=False))
    print("Internal-tree summary:\n", pd.DataFrame(tree_summaries).to_string(index=False))
    print("Defaults differences:", differences)
    print(f"DecisionTree reproduced. Total seconds: {total:.3f}; no submission generated.")


def draw_results(details, summary, internal, tree_summaries, bootstrap, importance_rows, tree_imp, output):
    """同じ軸でモデルを比較し、森の内部の分布を別図で確認する。"""
    names = list(MODELS)
    fig, ax = plt.subplots(figsize=(9, 6))
    x = np.arange(2)
    ax.bar(x - .18, summary.mean_train_accuracy, width=.36, label="Mean training")
    ax.bar(x + .18, summary.mean_validation_accuracy, width=.36, yerr=summary.std_validation_accuracy,
           label="Mean validation +/- SD (ddof=0)", capsize=5)
    ax.set_xticks(x, names)
    ax.set(ylim=(0, 1.05), ylabel="Accuracy", title="Exp009: Model Comparison")
    ax.legend()
    save_figure(fig, output, "randomforest_baseline_accuracy")
    fig, ax = plt.subplots(figsize=(9, 6))
    for name in names:
        part = details[details.model == name]
        ax.plot(part.fold, part.validation_accuracy, marker="o", label=name)
    ax.set(xlabel="Fold", ylabel="Validation accuracy", title="Exp009: Paired Validation Folds", ylim=(0, 1))
    ax.set_xticks(range(1, 6)); ax.legend()
    save_figure(fig, output, "randomforest_baseline_folds")
    fig, ax = plt.subplots(figsize=(9, 6))
    arrays = [details[details.model == name].validation_accuracy for name in names]
    ax.boxplot(arrays, tick_labels=names, showfliers=False)
    for i, array in enumerate(arrays):
        ax.scatter(np.arange(5) * .04 + i + .92, array, label=f"{names[i]} folds")
    ax.set(ylabel="Validation accuracy", title="Exp009: Five Observations per Model", ylim=(0, 1))
    ax.legend()
    save_figure(fig, output, "randomforest_baseline_boxplot")
    fig, ax = plt.subplots(figsize=(9, 6))
    part = details[details.model == "RandomForest"]
    ax.bar(part.fold, part.difference_vs_decisiontree)
    ax.axhline(0, color="black"); ax.set_xticks(range(1, 6))
    ax.set(xlabel="Fold", ylabel="RF - DecisionTree accuracy", title="Exp009: Paired Fold Differences")
    save_figure(fig, output, "randomforest_baseline_fold_differences")
    fig, ax = plt.subplots(figsize=(11, 6))
    for fold in range(1, 6):
        vals = internal[internal.fold == fold].validation_accuracy
        ax.hist(vals, bins=np.linspace(.5, 1, 26), histtype="step", label=f"Fold {fold} trees")
        ax.axvline(tree_summaries[fold-1]["ensemble_accuracy"], linestyle="--", color=f"C{fold-1}")
    ax.set(xlabel="Validation accuracy", ylabel="Tree count", title="RF Individual Trees; Dashed = Corresponding Ensemble")
    ax.legend(); save_figure(fig, output, "randomforest_tree_accuracy")
    for col, file in [("actual_depth", "depth"), ("node_count", "node"), ("leaf_count", "leaf")]:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(internal[col], bins=20, label="500 internal trees")
        ax.set(xlabel=col, ylabel="Tree count", title=f"Exp009: RF Tree {file.title()} Distribution")
        ax.legend(); save_figure(fig, output, f"randomforest_tree_{file}_distribution")
    if len(bootstrap):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(bootstrap.unique_fraction, bins=25, label="500 bootstrap samples")
        ax.axvline(1 - np.exp(-1), color="red", linestyle="--", label="Asymptotic 63.2%")
        ax.set(xlabel="Unique samples / draw count", ylabel="Tree count", title="Exp009: Bootstrap Unique Fraction")
        ax.legend(); save_figure(fig, output, "randomforest_bootstrap_distribution")
    raw = pd.DataFrame(importance_rows)
    raw.to_csv(output / "exp009_randomforest_model_importance_details.csv", index=False)
    importance = raw.groupby(["model", "feature"], as_index=False).agg(
        mean_importance=("importance", "mean"), std_importance=("importance", lambda x: x.std(ddof=0)))
    importance["rank"] = importance.groupby("model").mean_importance.rank(ascending=False, method="min").astype(int)
    importance.to_csv(output / "exp009_randomforest_importance.csv", index=False)
    tree_stats = tree_imp.groupby(["fold", "feature"], as_index=False).agg(
        mean_tree_importance=("importance", "mean"), std_tree_importance=("importance", lambda x: x.std(ddof=0)))
    tree_stats.to_csv(output / "exp009_randomforest_tree_importance_summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharex=True)
    for ax, name in zip(axes, names):
        part = importance[importance.model == name].sort_values("mean_importance")
        ax.barh(part.feature, part.mean_importance, xerr=part.std_importance)
        ax.set(xlim=(0, 1), xlabel="Mean importance +/- fold SD", title=name)
    fig.suptitle("Exp009: Impurity Importance (not causal contribution)")
    save_figure(fig, output, "randomforest_importance")


if __name__ == "__main__":
    main()
