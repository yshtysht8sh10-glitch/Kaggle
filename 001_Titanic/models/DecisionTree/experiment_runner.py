"""決定木の条件比較に共通する、読み込み・CV・集計・保存処理。"""

from itertools import product
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier


def rank_conditions(summary, preferred_parameters=None):
    """平均検証正解率を主指標に並べる。既定では従来の記載順を維持。"""
    if preferred_parameters is None:
        return summary.sort_values("mean_validation_accuracy", ascending=False, kind="stable")
    ranked = summary.copy()
    # 完全に同率のときだけ既存条件を優先し、次に平均ノード数を比較する。
    # 同率判定は丸め前の値を使う。最後まで同じなら元の記載順を維持する。
    ranked["_preferred"] = True
    for name, value in preferred_parameters.items():
        ranked["_preferred"] &= ranked[name].eq(value)
    return ranked.sort_values(
        ["mean_validation_accuracy", "_preferred", "mean_node_count"],
        ascending=[False, False, True], kind="stable",
    ).drop(columns="_preferred")


def load_cv_data():
    """既存6特徴量と同じ5分割を返す。test.csvは読まない。"""
    project_dir = Path(__file__).resolve().parents[2]
    train = pd.read_csv(project_dir / "data" / "train.csv")
    # 特徴量は予測の入力、Survivedは正解（死亡0、生存1）を表す。
    features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]
    X = train[features].copy()
    y = train["Survived"]
    # 固定の対応表なので全体へ適用できる。統計量はここでは算出しない。
    X["Sex"] = X["Sex"].map({"male": 0, "female": 1})

    # 生存・死亡の割合を各区画で可能な限りそろえ、全員を1回ずつ検証する。
    # 同じ分割を全条件で使い、条件以外の違いによる評価の変動を避ける。
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(cv.split(X, y))
    return train, X, y, splits


def prepare_numeric_fold(X_train, X_valid):
    """学習側の中央値だけで両データを補完し、列順も維持する。"""
    medians = X_train.median()
    return X_train.fillna(medians), X_valid.fillna(medians)


def run_experiment(fixed_parameters, search_parameters, output_prefix,
                   *, make_plots=True, preferred_parameters=None, feature_sets=None,
                   fold_callback=None):
    """共通CVを実行。追加オプションを省略したExp005の動作は維持する。"""
    # 固定値と探索値を混同しないよう、同じパラメータの重複指定は拒否する。
    if set(fixed_parameters) & set(search_parameters):
        raise ValueError("固定パラメータと探索パラメータは重複させないでください。")
    if not search_parameters or any(not values for values in search_parameters.values()):
        raise ValueError("探索パラメータには1つ以上の候補を指定してください。")
    # 出力はanalysis直下に限定する。過去の実験とは異なる接頭辞を指定する。
    if not output_prefix or Path(output_prefix).name != output_prefix:
        raise ValueError("output_prefixにはフォルダーを含めないでください。")

    project_dir = Path(__file__).resolve().parents[2]
    train, X, y, splits = load_cv_data()
    names = list(search_parameters)
    # productは探索値の直積。将来2項目以上を探索する場合にも対応する。
    combinations = list(product(*(search_parameters[name] for name in names)))
    if feature_sets is not None:
        # 特徴量比較時はハイパーパラメータを固定し、同じCVループを再利用する。
        from feature_engineering import prepare_fold
        if len(combinations) != 1:
            raise ValueError("特徴量比較ではハイパーパラメータを1条件に固定してください。")
        fixed_parameters = {**fixed_parameters, **dict(zip(names, combinations[0]))}
        combinations = [(label,) for label in feature_sets]
    importance_records = []
    records = []
    summaries = []
    labels = []
    for condition, values in enumerate(combinations, start=1):
        parameters = dict(fixed_parameters)
        if feature_sets is None:
            parameters.update(zip(names, values))
        additions = feature_sets[values[0]] if feature_sets is not None else None
        condition_started = perf_counter()
        labels.append((str(values[0]) + (" (baseline)" if values[0] == "A" else "")) if feature_sets is not None else
                      ", ".join(f"{name}={value}" for name, value in zip(names, values)))
        fold_records = []
        for fold, (train_indices, valid_indices) in enumerate(splits, start=1):
            X_train = X.iloc[train_indices].copy()
            X_valid = X.iloc[valid_indices].copy()
            y_train = y.iloc[train_indices]
            y_valid = y.iloc[valid_indices]
            # 各Foldの学習側だけで中央値を算出し、検証側にも同じ値を使う。
            # 全データから算出すると、検証情報が学習へ漏れてしまう。
            X_train, X_valid = prepare_numeric_fold(X_train, X_valid)
            if feature_sets is not None:
                X_train, X_valid = prepare_fold(
                    train.iloc[train_indices], train.iloc[valid_indices], additions
                )
            # 前Foldの学習結果を持ち越さず、毎回新しいモデルをfitする。
            model = DecisionTreeClassifier(**parameters)
            model.fit(X_train, y_train)
            # 任意の追加分析へ、実際に評価する学習済み木を渡す。
            # これにより木構造を見るための追加学習は不要。省略時の挙動は不変。
            if fold_callback is not None:
                fold_callback(labels[-1].split()[0], fold, model, X_train.columns.tolist())
            record = {
                "condition": condition, **parameters, "fold": fold,
                "train_count": len(X_train), "validation_count": len(X_valid),
                # predictの結果と正解を比較し、正答人数÷全人数を計算する。
                "train_accuracy": accuracy_score(y_train, model.predict(X_train)),
                "validation_accuracy": accuracy_score(y_valid, model.predict(X_valid)),
                "actual_depth": model.get_depth(),
                "node_count": model.tree_.node_count, "leaf_count": model.get_n_leaves(),
            }
            if feature_sets is not None:
                record.update(feature_set=values[0], feature_count=X_train.shape[1])
                for feature, importance in zip(X_train.columns, model.feature_importances_):
                    importance_records.append({"feature_set": values[0], "fold": fold,
                                               "feature": feature, "importance": importance})
            records.append(record)
            fold_records.append(record)

        folds = pd.DataFrame(fold_records)
        mean_train = folds["train_accuracy"].mean()
        mean_valid = folds["validation_accuracy"].mean()
        summaries.append({
            "condition": condition, **parameters,
            "mean_train_accuracy": mean_train, "mean_validation_accuracy": mean_valid,
            # ddof=0は5回の実測値に対する標準偏差。信頼区間ではない。
            "std_validation_accuracy": folds["validation_accuracy"].std(ddof=0),
            "min_validation_accuracy": folds["validation_accuracy"].min(),
            "max_validation_accuracy": folds["validation_accuracy"].max(),
            "mean_accuracy_gap": mean_train - mean_valid,
            "mean_node_count": folds["node_count"].mean(),
            "mean_leaf_count": folds["leaf_count"].mean(),
        })

        if feature_sets is not None:
            summaries[-1].update(
                feature_set=values[0], features=", ".join(["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"] + additions),
                added_feature_count=len(additions),
                min_feature_count=folds["feature_count"].min(),
                max_feature_count=folds["feature_count"].max(),
                mean_feature_count=folds["feature_count"].mean(),
                mean_actual_depth=folds["actual_depth"].mean(),
                elapsed_seconds=perf_counter() - condition_started,
            )

    details = pd.DataFrame(records)
    summary = pd.DataFrame(summaries)
    if feature_sets is not None:
        summary["_baseline"] = summary["feature_set"].eq("A")
        best_index = summary.sort_values(
            ["mean_validation_accuracy", "_baseline", "added_feature_count", "mean_node_count"],
            ascending=[False, False, True, True], kind="stable",
        ).index[0]
        summary = summary.drop(columns="_baseline")
    else:
        best_index = rank_conditions(summary, preferred_parameters).index[0]
    best = summary.loc[best_index].copy()
    print(details.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print("\n集計結果（標準偏差ddof=0）:")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"最良条件: {labels[best_index]}")
    print("同じCVで条件を選んだ結果であり、独立した未知データでの性能保証ではありません。")
    output_dir = project_dir / "analysis"
    output_dir.mkdir(exist_ok=True)
    details.to_csv(output_dir / f"{output_prefix}_details.csv", index=False)
    summary.to_csv(output_dir / f"{output_prefix}_summary.csv", index=False)
    if feature_sets is not None:
        pd.DataFrame(importance_records).to_csv(
            output_dir / f"{output_prefix}_importance_details.csv", index=False
        )

    # 多条件探索では折れ線等が読みにくいため、省略して専用図を作れる。
    if not make_plots:
        print(f"保存先: {output_dir}")
        return details, summary, best

    # すべて同じカテゴリ軸で表示し、比較する条件を明示する。
    positions = list(range(len(summary)))
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(positions, summary["mean_train_accuracy"], marker="o", label="Mean training")
    ax.plot(positions, summary["mean_validation_accuracy"], marker="o", label="Mean validation")
    if feature_sets is not None:
        baseline_accuracy = summary.loc[summary["feature_set"] == "A", "mean_validation_accuracy"].iloc[0]
        ax.axhline(baseline_accuracy, linestyle="--", color="black", label="A baseline")
    ax.fill_between(positions,
                    summary["mean_validation_accuracy"] - summary["std_validation_accuracy"],
                    summary["mean_validation_accuracy"] + summary["std_validation_accuracy"],
                    alpha=0.2, label="Validation +/- 1 SD (ddof=0)")
    ax.scatter(best_index, best["mean_validation_accuracy"], marker="*", s=180, color="red", zorder=5)
    ax.set_xticks(positions, labels)
    ax.set(ylabel="Accuracy", title=f"{output_prefix}: Stratified 5-Fold CV")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / f"{output_prefix}_accuracy.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    for fold in range(1, 6):
        ax.plot(positions, details.loc[details["fold"] == fold, "validation_accuracy"],
                marker="o", label=f"Fold {fold}")
    ax.set_xticks(positions, labels)
    ax.set(ylabel="Validation accuracy", title=f"{output_prefix}: Each Fold")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / f"{output_prefix}_folds.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    distributions = [details.loc[details["condition"] == condition, "validation_accuracy"].to_numpy()
                     for condition in summary["condition"]]
    ax.boxplot(distributions, positions=positions, widths=0.5, showfliers=False)
    for position, values in zip(positions, distributions):
        # 5個の実測値が重なりにくいよう横へずらす。縦の値は変更しない。
        ax.scatter([position + offset for offset in [-0.16, -0.08, 0, 0.08, 0.16]],
                   values, s=24, zorder=3)
    ax.set_xticks(positions, labels)
    ax.set(ylabel="Validation accuracy", title=f"{output_prefix}: Five Observations per Condition")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / f"{output_prefix}_boxplot.png", dpi=180)
    plt.close(fig)
    print(f"保存先: {output_dir}")
    return details, summary, best
