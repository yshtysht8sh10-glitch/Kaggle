"""Exp006：木の深さと葉の最小人数を同時に比較する。"""

from pathlib import Path
from time import perf_counter

from experiment_runner import rank_conditions, run_experiment
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


fixed_parameters = {"criterion": "gini", "random_state": 42}
search_parameters = {
    "max_depth": [3, 4, 5, 6, 7, 8, 9, 10, 12],
    "min_samples_leaf": [1, 2, 3, 5, 7, 10, 15, 20],
}
preferred_parameters = {"max_depth": 7, "min_samples_leaf": 7}


if __name__ == "__main__":
    started = perf_counter()
    # 学習・前処理・組み合わせ生成・同じ5分割による評価は共通処理へ委ねる。
    # 従来の72条件の折れ線等は省略し、下で2次元のヒートマップを作成する。
    details, summary, best = run_experiment(
        fixed_parameters, search_parameters, "exp006_grid_search",
        make_plots=False, preferred_parameters=preferred_parameters,
    )
    cv_seconds = perf_counter() - started
    # Exp004の条件はこの探索に含まれるので、追加学習せずに再現を検証する。
    baseline = summary.loc[(summary["max_depth"] == 7) & (summary["min_samples_leaf"] == 7)].iloc[0]
    expected = {
        "mean_train_accuracy": 0.859144,
        "mean_validation_accuracy": 0.836125,
        "std_validation_accuracy": 0.027463,
    }
    for name, value in expected.items():
        # 提示値は小数点以下6桁なので、その丸め幅だけを許容する。
        if abs(baseline[name] - value) > 0.0000005:
            raise AssertionError(f"Exp004の再現値が一致しません: {name}")

    output_dir = Path(__file__).resolve().parents[2] / "analysis"
    # 改善幅は丸め前のExp004再現値から引く。単位は割合（0〜1）。
    summary["improvement_vs_exp004"] = summary["mean_validation_accuracy"] - baseline["mean_validation_accuracy"]
    summary.to_csv(output_dir / "exp006_grid_search_summary.csv", index=False)
    ranked = rank_conditions(summary, preferred_parameters)
    top10 = ranked.head(10)
    top10.to_csv(output_dir / "exp006_grid_search_top10.csv", index=False)
    print("\n上位10条件（同率は既存条件、次に平均ノード数を優先）:")
    print(top10.to_string(index=False, float_format=lambda value: f"{value:.6f}"))

    # 横軸を深さ、縦軸を葉の最小人数に固定し、各セルの数値も表示する。
    # 色は各図内の相対比較。赤枠は最良、黒破線枠は既存のExp004条件。
    metrics = [
        ("mean_validation_accuracy", "accuracy_heatmap", "Mean Validation Accuracy", "viridis"),
        ("std_validation_accuracy", "std_heatmap", "Validation Standard Deviation (ddof=0)", "magma_r"),
        ("mean_accuracy_gap", "gap_heatmap", "Mean Training - Validation Accuracy", "magma_r"),
    ]
    depths = search_parameters["max_depth"]
    leaves = search_parameters["min_samples_leaf"]
    for metric, filename, title, color_map in metrics:
        table = summary.pivot(index="min_samples_leaf", columns="max_depth", values=metric)
        table = table.reindex(index=leaves, columns=depths)
        fig, ax = plt.subplots(figsize=(12, 8))
        im = ax.imshow(table.to_numpy(), cmap=color_map, aspect="auto")
        fig.colorbar(im, ax=ax, label="Accuracy fraction (0-1)")
        ax.set_xticks(range(len(depths)), depths)
        ax.set_yticks(range(len(leaves)), leaves)
        ax.set(xlabel="max_depth", ylabel="min_samples_leaf", title=f"Exp006: {title}")
        for row in range(len(leaves)):
            for col in range(len(depths)):
                value = table.iloc[row, col]
                # セルの色に合わせて文字を白黒に切り替え、数値を読みやすくする。
                red, green, blue, _ = im.cmap(im.norm(value))
                text_color = "black" if 0.299 * red + 0.587 * green + 0.114 * blue > 0.55 else "white"
                ax.text(col, row, f"{value:.4f}", ha="center", va="center", color=text_color)
        x = depths.index(int(best["max_depth"]))
        y = leaves.index(int(best["min_samples_leaf"]))
        ax.add_patch(Rectangle((x - 0.47, y - 0.47), 0.94, 0.94, fill=False,
                               edgecolor="red", linewidth=3, label="Best CV condition"))
        x, y = depths.index(7), leaves.index(7)
        ax.add_patch(Rectangle((x - 0.4, y - 0.4), 0.8, 0.8, fill=False,
                               edgecolor="black", linewidth=2, linestyle="--", label="Exp004 (7, 7)"))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
        fig.tight_layout()
        fig.savefig(output_dir / f"exp006_grid_search_{filename}.png", dpi=180)
        plt.close(fig)

    total_seconds = perf_counter() - started
    # 実行時間もローカルに保存し、学習回数は詳細結果の件数から確認する。
    timing = (f"conditions={len(summary)}\nfits={len(details)}\n"
              f"cv_and_csv_seconds={cv_seconds:.6f}\ntotal_seconds={total_seconds:.6f}\n")
    (output_dir / "exp006_grid_search_timing.txt").write_text(timing, encoding="utf-8")
    print(timing)
    print("Exp004の3指標を再現しました。未知データの性能改善は未確定です。")
