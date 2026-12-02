"""Exp007：事前固定の6条件を同一Foldで比較し、重要度を分析する。"""

from pathlib import Path
from time import perf_counter

from experiment_runner import run_experiment
from feature_engineering import FEATURE_SETS
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


if __name__ == "__main__":
    started = perf_counter()
    root = Path(__file__).resolve().parents[2]
    output = root / "analysis"
    prefix = "exp007_feature_engineering"
    # EDAとは独立に定義した6条件。共通の学習ループ・分割・集計・描画を使う。
    # search_parametersの候補は固定のginiだけで、パラメータ再探索はしない。
    details, summary, best = run_experiment(
        {"max_depth": 8, "min_samples_leaf": 7, "random_state": 42},
        {"criterion": ["gini"]}, prefix, feature_sets=FEATURE_SETS,
    )
    cv_seconds = perf_counter() - started
    baseline = summary[summary.feature_set == "A"].iloc[0]
    # Exp006再現が成立するまで、新特徴量の比較結果を確定しない。
    np.testing.assert_allclose(
        [baseline.mean_train_accuracy, baseline.mean_validation_accuracy, baseline.std_validation_accuracy],
        [0.865881, 0.840613, 0.021600], atol=0.0000005, rtol=0,
    )
    previous_path = output / "exp006_grid_search_details.csv"
    if previous_path.exists():
        previous = pd.read_csv(previous_path)
        previous = previous[(previous.max_depth == 8) & (previous.min_samples_leaf == 7)]
        current = details[details.feature_set == "A"]
        for col in ["train_accuracy", "validation_accuracy", "actual_depth", "node_count", "leaf_count"]:
            np.testing.assert_allclose(current[col], previous[col], atol=1e-14, rtol=0)
    summary["improvement_vs_A"] = summary.mean_validation_accuracy - baseline.mean_validation_accuracy
    # 同じFold同士で差をとり、分割の難しさによる影響をなるべくそろえる。
    base_folds = details[details.feature_set == "A"].set_index("fold").validation_accuracy
    details["validation_difference_vs_A"] = details.validation_accuracy - details.fold.map(base_folds)
    details.to_csv(output / f"{prefix}_details.csv", index=False)
    summary.to_csv(output / f"{prefix}_summary.csv", index=False)
    differences = details.pivot(index="fold", columns="feature_set", values="validation_difference_vs_A")
    differences.to_csv(output / f"{prefix}_fold_differences.csv")
    fig, ax = plt.subplots(figsize=(10, 6))
    for name in FEATURE_SETS:
        ax.plot(differences.index, differences[name], marker="o", label=name)
    ax.axhline(0, color="black", linestyle="--", label="A baseline")
    ax.set(xlabel="Fold", ylabel="Validation accuracy difference vs A", title="Exp007: Paired Fold Differences")
    ax.set_xticks(range(1, 6))
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(output / f"{prefix}_fold_differences.png", dpi=180)
    plt.close(fig)

    # 各FoldでOHEのカテゴリ列が異なり得る。存在しなかった列の重要度は0。
    # 同じ特徴量名でそろえ、5Foldすべてを母数に平均・標準偏差を算出する。
    raw = pd.read_csv(output / f"{prefix}_importance_details.csv")
    individual = []
    for condition in FEATURE_SETS:
        part = raw[raw.feature_set == condition]
        table = part.pivot(index="fold", columns="feature", values="importance").fillna(0)
        for name in table:
            values = table[name]
            individual.append({"feature_set": condition, "feature": name, "level": "individual",
                               "mean_importance": values.mean(), "std_importance": values.std(ddof=0)})
        if any(name.startswith("Title_") for name in table):
            # 個別列の標準偏差を足さず、Foldごとに合計してから標準偏差を計算。
            values = table.filter(like="Title_").sum(axis=1)
            individual.append({"feature_set": condition, "feature": "Title (total)", "level": "aggregate",
                               "mean_importance": values.mean(), "std_importance": values.std(ddof=0)})
    importance = pd.DataFrame(individual)
    base_importance = importance[importance.feature_set == "A"].set_index("feature").mean_importance
    importance["change_vs_A"] = importance.mean_importance - importance.feature.map(base_importance).fillna(0)
    importance.to_csv(output / f"{prefix}_importance.csv", index=False)
    # 左：全条件（Titleは合計）、右：Aと最良条件（Titleは個別列も含む）。
    grouped = importance[~importance.feature.str.startswith("Title_")]
    matrix = grouped.pivot(index="feature", columns="feature_set", values="mean_importance").fillna(0)
    chosen = importance[(importance.feature_set.isin(["A", best.feature_set])) & (importance.level == "individual")]
    compare = chosen.pivot(index="feature", columns="feature_set", values="mean_importance").fillna(0)
    fig, axes = plt.subplots(1, 2, figsize=(20, max(8, len(compare) * .32)))
    matrix.plot.barh(ax=axes[0])
    compare.plot.barh(ax=axes[1])
    for ax in axes:
        ax.set(xlabel="Mean impurity-based importance", xlim=(0, 1))
        ax.legend(title="Feature set")
    axes[0].set_title("All conditions (Title summed)")
    axes[1].set_title(f"A vs best {best.feature_set} (individual OHE columns)")
    fig.suptitle("Exp007: Importances are associations, not causal contributions")
    fig.tight_layout()
    fig.savefig(output / f"{prefix}_importance.png", dpi=180)
    plt.close(fig)
    # 標準偏差を含む個別重要度も別図にし、稀少敬称の不安定さを確認する。
    fig, axes = plt.subplots(2, 3, figsize=(20, 14))
    for ax, condition in zip(axes.flat, FEATURE_SETS):
        part = importance[(importance.feature_set == condition) & (importance.level == "individual")]
        ax.barh(part.feature, part.mean_importance, xerr=part.std_importance)
        ax.set(xlim=(0, 1), xlabel="Mean importance +/- SD", title=f"Condition {condition}")
    fig.tight_layout()
    fig.savefig(output / f"{prefix}_importance_std.png", dpi=150)
    plt.close(fig)
    total = perf_counter() - started
    (output / f"{prefix}_timing.txt").write_text(
        f"conditions=6\nfits={len(details)}\ncv_and_common_plots_seconds={cv_seconds:.6f}\n"
        f"total_seconds={total:.6f}\n", encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print("Fold differences vs A:\n", differences)
    print(f"Best: {best.feature_set}; baseline verified; total seconds={total:.3f}")
