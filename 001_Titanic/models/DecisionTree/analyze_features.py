"""Exp007：train.csvだけを用いた探索的な関連性の観察。因果推論ではない。"""

from pathlib import Path
import json
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from feature_engineering import create_features


def draw_rates(ax, rates, feature):
    """生存率と人数を併記。全比較で生存率軸を0〜1にそろえる。"""
    rows = rates[rates.feature == feature]
    positions = np.arange(len(rows))
    bars = ax.bar(positions, rows.survival_rate, color="steelblue", label="Survival rate")
    ax.bar_label(bars, labels=[f"n={n}" for n in rows.sample_count], fontsize=7, padding=2)
    ax.set_xticks(positions, rows.group, rotation=45, ha="right", fontsize=8)
    ax.set(ylim=(0, 1.15), ylabel="Survival rate", title=feature)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.set_xlabel("Group (n = sample count)")
    ax.legend(fontsize=7)


def analyze():
    started = perf_counter()
    root = Path(__file__).resolve().parents[2]
    output = root / "analysis"
    output.mkdir(exist_ok=True)
    train = pd.read_csv(root / "data/train.csv")
    features = create_features(train)
    # EDAでは性別を元の表記に戻す。相関を計算するときだけ0/1へ戻す。
    features["Sex"] = train.Sex
    stats = []
    for name in features:
        column = features[name]
        numeric = pd.api.types.is_numeric_dtype(column)
        stats.append({
            "feature": name, "dtype": str(column.dtype), "sample_count": len(column),
            "non_missing_count": int(column.notna().sum()), "missing_count": int(column.isna().sum()),
            "missing_rate": column.isna().mean(), "unique_count": column.nunique(),
            "mean": column.mean() if numeric else None,
            "median": column.median() if numeric else None,
            "std_ddof1": column.std(ddof=1) if numeric else None,
            "min": column.min() if numeric else None, "max": column.max() if numeric else None,
            # 件数をJSONで保存し、文字列カテゴリ・離散値を確認できるようにする。
            "category_counts": json.dumps({str(k): int(v) for k, v in column.value_counts(dropna=False).items()}, ensure_ascii=False),
        })
    pd.DataFrame(stats).to_csv(output / "exp007_eda_statistics.csv", index=False)

    # 観察前に固定する区間。左閉右開[a,b)、最終区間は上限なし。
    # 欠損は補完せずMissingとして別集計し、全891人を保持する。
    bins = {"Age": [0, 10, 20, 30, 40, 50, 60, 80, np.inf],
            "Fare": [0, 10, 20, 40, 80, 160, np.inf],
            "FarePerPerson": [0, 10, 20, 40, 80, 160, np.inf]}
    rows = []
    for name in features:
        if name in bins:
            groups = pd.cut(features[name], bins[name], right=False).astype("string").fillna("Missing")
            order = [str(interval) for interval in pd.IntervalIndex.from_breaks(bins[name], closed="left")]
            order += ["Missing"]
        else:
            groups = features[name].astype("string").fillna("Missing")
            order = [str(v) for v in sorted(features[name].dropna().unique())] + ["Missing"]
        frame = pd.DataFrame({"group": groups, "Survived": train.Survived})
        for label in order:
            part = frame[frame.group == label]
            if len(part) == 0:
                continue
            survivors = int(part.Survived.sum())
            rows.append({"feature": name, "group": label, "sample_count": len(part),
                         "survivors": survivors, "deaths": len(part) - survivors,
                         "survival_rate": survivors / len(part),
                         "small_group_lt20": len(part) < 20})
    rates = pd.DataFrame(rows)
    rates.to_csv(output / "exp007_eda_survival_rates.csv", index=False)

    panels = {
        "original_features": ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"],
        "engineered_features": ["FamilySize", "IsAlone", "Title", "FarePerPerson"],
        "family_comparison": ["SibSp", "Parch", "FamilySize", "IsAlone"],
        "fare_comparison": ["Fare", "FarePerPerson"],
        "title_comparison": ["Sex", "Age", "Title"],
    }
    for filename, names in panels.items():
        # 横並びで同じ生存率軸を使い、加工前後を比較できるようにする。
        columns = 2 if len(names) > 3 else len(names)
        nrows = (len(names) + columns - 1) // columns
        fig, axes = plt.subplots(nrows, columns, figsize=(8 * columns, 6 * nrows), squeeze=False)
        for ax, name in zip(axes.flat, names):
            draw_rates(ax, rates, name)
        for ax in list(axes.flat)[len(names):]:
            ax.set_visible(False)
        fig.suptitle("Exp007 EDA: train only; descriptive associations; small groups are unstable")
        fig.tight_layout(rect=(0, 0, 1, .97))
        fig.savefig(output / f"exp007_eda_{filename}.png", dpi=150)
        plt.close(fig)

    # Pearsonは線形な関連のみを測る。数値欠損はペアごとに除外し補完しない。
    numeric = features.drop(columns="Title").copy()
    numeric.Sex = numeric.Sex.map({"male": 0, "female": 1})
    numeric["Survived"] = train.Survived
    corr = numeric.corr(method="pearson")
    corr.to_csv(output / "exp007_eda_correlations.csv")
    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Exp007: Pearson Correlation (pairwise complete observations)")
    fig.colorbar(image, ax=ax, label="Pearson r")
    fig.tight_layout()
    fig.savefig(output / "exp007_eda_correlation_heatmap.png", dpi=150)
    plt.close(fig)
    elapsed = perf_counter() - started
    (output / "exp007_eda_timing.txt").write_text(f"eda_seconds={elapsed:.6f}\n", encoding="utf-8")
    print(rates.to_string(index=False))
    print("Pearson correlation with Survived:\n", corr.Survived)
    print(f"EDA seconds: {elapsed:.3f}")
    return rates, corr


if __name__ == "__main__":
    analyze()
