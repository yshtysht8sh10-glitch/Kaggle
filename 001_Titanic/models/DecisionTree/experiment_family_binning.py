"""Exp008：家族人数の固定区分化を25学習で検証し、実際の分岐も分析する。"""

from pathlib import Path
from time import perf_counter

from experiment_runner import run_experiment
from feature_engineering import BASE_FEATURES, FAMILY_GROUPS, create_family_bins
from analyze_features import draw_rates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import plot_tree


# 全trainのEDAから事前決定した境界。今回のCVの結果で変更しない。
FEATURE_SETS = {
    "A": [], "B": ["FamilySize"], "C": ["IsSmallFamily"],
    "D": ["FamilyGroup"], "E": ["FamilySize", "FamilyGroup"],
}


def family_eda(root, output):
    """人数区分の率を単純平均せず、生存人数合計÷人数合計で計算する。"""
    train = pd.read_csv(root / "data/train.csv")
    bins = create_family_bins(train)
    rates = []
    tables = {}
    for feature, filename in [("FamilySize", "size"), ("FamilyGroup", "group")]:
        frame = pd.DataFrame({feature: bins[feature], "Survived": train.Survived})
        table = frame.groupby(feature, sort=True)["Survived"].agg(sample_count="size", survivors="sum")
        if feature == "FamilyGroup":
            table = table.reindex(FAMILY_GROUPS)
        table["deaths"] = table.sample_count - table.survivors
        table["survival_rate"] = table.survivors / table.sample_count
        table = table.reset_index()
        tables[feature] = table
        table.to_csv(output / f"exp008_eda_family_{filename}.csv", index=False)
        for _, row in table.iterrows():
            rates.append({"feature": feature, "group": str(row[feature]),
                          "sample_count": int(row.sample_count), "survival_rate": row.survival_rate})
        print(f"\nEDA {feature}:\n{table.to_string(index=False)}")

    # Exp007の元集計と、人数・生存・死亡・率が変わっていないことを確認する。
    previous = pd.read_csv(output / "exp007_eda_survival_rates.csv")
    previous = previous[previous.feature == "FamilySize"].reset_index(drop=True)
    for col in ["sample_count", "survivors", "deaths", "survival_rate"]:
        np.testing.assert_allclose(tables["FamilySize"][col], previous[col], atol=1e-14, rtol=0)
    rates = pd.DataFrame(rates)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    draw_rates(axes[0], rates, "FamilySize")
    draw_rates(axes[1], rates, "FamilyGroup")
    fig.suptitle("Exp008: Predefined Family Bins (train only; rates weighted by passengers)")
    fig.tight_layout()
    fig.savefig(output / "exp008_eda_family_binning.png", dpi=180)
    plt.close(fig)
    return tables


def draw_subtree(model, names, root_node, node_depths, path):
    """追加特徴量の最初の分岐を起点に3階層を表示する（モデルは変更しない）。"""
    tree = model.tree_
    fig, ax = plt.subplots(figsize=(18, 9))

    def draw(node, left, right, level, parent=None):
        x, y = (left + right) / 2, -level
        if parent is not None:
            ax.annotate("", (x, y + .18), parent, arrowprops={"arrowstyle": "->"})
        feature = tree.feature[node]
        internal = feature >= 0
        label = f"node={node}, actual depth={node_depths[node]}\n"
        if internal:
            label += f"{names[feature]} <= {tree.threshold[node]:.3f}\n"
        label += (f"gini={tree.impurity[node]:.3f}\nsamples={tree.n_node_samples[node]}\n"
                  f"class={'Survived' if np.argmax(tree.value[node]) == 1 else 'Died'}")
        color = "lavender" if internal and names[feature] not in BASE_FEATURES else "white"
        ax.text(x, y, label, ha="center", va="center", fontsize=9,
                bbox={"boxstyle": "round", "facecolor": color, "edgecolor": "black"})
        if internal and level < 2:
            draw(tree.children_left[node], left, x, level + 1, (x, y - .18))
            draw(tree.children_right[node], x, right, level + 1, (x, y - .18))
        elif internal:
            ax.text(x, y - .4, "... continues", ha="center", fontsize=8)

    draw(root_node, 0, 1, 0)
    ax.set(xlim=(-.02, 1.02), ylim=(-2.8, .7), title="First New-feature Split: True/left, False/right (local view)")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def analyze_trees(models, output, prefix):
    """各Foldの実際の木を走査し、未使用の特徴量も0回として記録する。"""
    split_rows, node_rows, importance_rows = [], [], []
    for condition, fold, model, names in models:
        tree = model.tree_
        depths = np.zeros(tree.node_count, dtype=int)
        paths = {0: "root"}
        # 子ノードの深さは親+1。根の深さは0である。
        stack = [0]
        while stack:
            node = stack.pop()
            if tree.children_left[node] != -1:
                for child in [tree.children_left[node], tree.children_right[node]]:
                    depths[child] = depths[node] + 1
                    operator = "<=" if child == tree.children_left[node] else ">"
                    rule = f"{names[tree.feature[node]]} {operator} {tree.threshold[node]:.3f}"
                    paths[child] = paths[node] + " -> " + rule
                    stack.append(child)
        for node in np.flatnonzero(tree.feature >= 0):
            name = names[tree.feature[node]]
            node_rows.append({"feature_set": condition, "fold": fold, "node": node,
                              "feature": name, "depth": depths[node], "threshold": tree.threshold[node],
                              "samples": tree.n_node_samples[node], "is_new": name not in BASE_FEATURES,
                              "left_child": tree.children_left[node], "right_child": tree.children_right[node],
                              "path_to_node": paths[node]})
        for index, name in enumerate(names):
            nodes = np.flatnonzero(tree.feature == index)
            split_rows.append({"feature_set": condition, "fold": fold, "feature": name,
                               "is_new": name not in BASE_FEATURES, "level": "individual",
                               "split_count": len(nodes),
                               "first_depth": int(depths[nodes].min()) if len(nodes) else np.nan,
                               "used": len(nodes) > 0})
            importance_rows.append({"feature_set": condition, "fold": fold, "feature": name,
                                    "level": "individual", "importance": model.feature_importances_[index]})
        group_indices = [i for i, name in enumerate(names) if name.startswith("FamilyGroup_")]
        if group_indices:
            nodes = np.flatnonzero(np.isin(tree.feature, group_indices))
            split_rows.append({"feature_set": condition, "fold": fold, "feature": "FamilyGroup (total)",
                               "is_new": True, "level": "aggregate", "split_count": len(nodes),
                               "first_depth": int(depths[nodes].min()) if len(nodes) else np.nan,
                               "used": len(nodes) > 0})
            importance_rows.append({"feature_set": condition, "fold": fold, "feature": "FamilyGroup (total)",
                                    "level": "aggregate", "importance": model.feature_importances_[group_indices].sum()})
        if fold == 1:
            # 根=第1階層なので、上位4階層の表示深さは0〜3。学習の深さは不変。
            fig, ax = plt.subplots(figsize=(28, 14))
            artists = plot_tree(model, max_depth=3, feature_names=names,
                                class_names=["Died (0)", "Survived (1)"], node_ids=True,
                                filled=True, impurity=True, proportion=False, fontsize=9, ax=ax)
            for artist in artists:
                if any(name not in BASE_FEATURES and f"{name} <=" in artist.get_text() for name in names):
                    artist.get_bbox_patch().set_edgecolor("purple")
                    artist.get_bbox_patch().set_linewidth(3)
            ax.set_title(f"Exp008: {condition}, Fold 1, Top 4 Levels (root=level 1); purple=new feature")
            fig.tight_layout()
            fig.savefig(output / f"{prefix}_tree_{condition}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
            candidates = [n for n in np.flatnonzero(tree.feature >= 0) if names[tree.feature[n]] not in BASE_FEATURES]
            if candidates:
                first = min(candidates, key=lambda n: (depths[n], n))
                draw_subtree(model, names, first, depths, output / f"{prefix}_subtree_{condition}.png")

    splits = pd.DataFrame(split_rows)
    splits.to_csv(output / f"{prefix}_split_analysis.csv", index=False)
    pd.DataFrame(node_rows).to_csv(output / f"{prefix}_split_nodes.csv", index=False)
    split_summary = splits.groupby(["feature_set", "feature", "level", "is_new"], as_index=False).agg(
        total_splits=("split_count", "sum"), mean_splits=("split_count", "mean"),
        unused_folds=("used", lambda values: int((~values).sum())),
        first_depth_min=("first_depth", "min"), first_depth_max=("first_depth", "max"))
    split_summary.to_csv(output / f"{prefix}_split_summary.csv", index=False)
    raw = pd.DataFrame(importance_rows)
    raw.to_csv(output / f"{prefix}_importance_details.csv", index=False)
    importance = raw.groupby(["feature_set", "feature", "level"], as_index=False).agg(
        mean_importance=("importance", "mean"), std_importance=("importance", lambda values: values.std(ddof=0)))
    baseline = importance[importance.feature_set == "A"].set_index("feature").mean_importance
    importance["change_vs_A"] = importance.mean_importance - importance.feature.map(baseline).fillna(0)
    importance.to_csv(output / f"{prefix}_importance.csv", index=False)
    fig, axes = plt.subplots(1, 5, figsize=(25, 8), sharex=True)
    for ax, condition in zip(axes, FEATURE_SETS):
        part = importance[importance.feature_set == condition]
        ax.barh(part.feature, part.mean_importance, xerr=part.std_importance)
        ax.set(xlim=(0, 1), xlabel="Mean importance +/- SD", title=f"Condition {condition}")
    fig.suptitle("Exp008: Impurity Importance (FamilyGroup total duplicates its component columns)")
    fig.tight_layout()
    fig.savefig(output / f"{prefix}_importance.png", dpi=160)
    plt.close(fig)
    print("\nNew-feature split summary:\n", split_summary[split_summary.is_new].to_string(index=False))
    return importance, splits


def main():
    started = perf_counter()
    root = Path(__file__).resolve().parents[2]
    output = root / "analysis"
    output.mkdir(exist_ok=True)
    prefix = "exp008_family_binning"
    family_eda(root, output)
    eda_seconds = perf_counter() - started
    models = []

    def retain_tree(condition, fold, model, names):
        # 学習済み木をメモリ内だけで保持する。保存モデルや追加学習は作らない。
        models.append((condition, fold, model, names))

    details, summary, best = run_experiment(
        {"max_depth": 8, "min_samples_leaf": 7, "random_state": 42},
        {"criterion": ["gini"]}, prefix, feature_sets=FEATURE_SETS, fold_callback=retain_tree,
    )
    cv_finished = perf_counter()
    # A・Bを平均だけでなく各Foldの精度・構造までExp007保存値と照合する。
    previous = pd.read_csv(output / "exp007_feature_engineering_details.csv")
    expected = {"A": [0.865881, 0.840613, 0.021600], "B": [0.864758, 0.827136, 0.015883]}
    for condition, values in expected.items():
        row = summary[summary.feature_set == condition].iloc[0]
        np.testing.assert_allclose([row.mean_train_accuracy, row.mean_validation_accuracy, row.std_validation_accuracy],
                                   values, atol=.0000005, rtol=0)
        current = details[details.feature_set == condition]
        old = previous[previous.feature_set == condition]
        for col in ["train_accuracy", "validation_accuracy", "actual_depth", "node_count", "leaf_count"]:
            np.testing.assert_allclose(current[col], old[col], atol=1e-14, rtol=0)
    for baseline in ["A", "B"]:
        value = summary.loc[summary.feature_set == baseline, "mean_validation_accuracy"].iloc[0]
        summary[f"improvement_vs_{baseline}"] = summary.mean_validation_accuracy - value
        fold_values = details[details.feature_set == baseline].set_index("fold").validation_accuracy
        details[f"validation_difference_vs_{baseline}"] = details.validation_accuracy - details.fold.map(fold_values)
    summary.to_csv(output / f"{prefix}_summary.csv", index=False)
    details.to_csv(output / f"{prefix}_details.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    for ax, baseline in zip(axes, ["A", "B"]):
        for condition in FEATURE_SETS:
            part = details[details.feature_set == condition]
            ax.plot(part.fold, part[f"validation_difference_vs_{baseline}"], marker="o", label=condition)
        ax.axhline(0, color="black", linestyle="--")
        ax.set(xlabel="Fold", ylabel="Validation accuracy difference", title=f"Paired difference vs {baseline}")
        ax.set_xticks(range(1, 6))
        ax.legend()
        ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(output / f"{prefix}_fold_differences.png", dpi=180)
    plt.close(fig)
    importance, splits = analyze_trees(models, output, prefix)
    total_seconds = perf_counter() - started
    (output / f"{prefix}_timing.txt").write_text(
        f"conditions=5\nfits={len(details)}\neda_seconds={eda_seconds:.6f}\n"
        f"cv_and_common_plots_seconds={cv_finished-started-eda_seconds:.6f}\n"
        f"total_seconds={total_seconds:.6f}\nadditional_fits_in_this_script=0\n", encoding="utf-8")
    print("\nFinal summary:\n", summary.to_string(index=False))
    print(f"Best: {best.feature_set}; A/B reproduced; fits={len(details)}; total seconds={total_seconds:.3f}")
    print("区分は全trainのEDA由来で選択バイアスが残ります。未知データの改善は未証明、採用判断は保留です。")


if __name__ == "__main__":
    main()
