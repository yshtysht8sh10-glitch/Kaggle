"""Exp015のEDA。train全体の記述統計であり、CV変換器へのfitや条件選択には使わない。"""

from pathlib import Path
import json

import feature_engineering as fe
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PREFIX = "exp015_unused_features_eda"


def save(fig, output, name):
    fig.tight_layout(); fig.savefig(output / f"{PREFIX}_{name}.png", dpi=160, bbox_inches="tight"); plt.close(fig)


def grouped(frame, column):
    """件数を必ず併記し、少数群の極端な率を過大解釈しない。"""
    f = pd.DataFrame({"category": frame[column].astype("string").fillna("Unknown"),
                      "Survived": frame.Survived})
    result = f.groupby("category", dropna=False, sort=True).Survived.agg(["size", "sum", "mean"]).reset_index()
    result.columns = ["category", "count", "survivors", "survival_rate"]
    result["deaths"] = result["count"] - result.survivors
    result.insert(0, "feature", column)
    return result


def main():
    root = Path(__file__).resolve().parents[2]; output = root / "analysis"; output.mkdir(exist_ok=True)
    raw = pd.read_csv(root / "data/train.csv")
    assert len(raw) == 891
    f = fe.create_row_features(raw.drop(columns="Survived"))
    # EDAだけはtrain全891件の同一Ticket人数を観察する。Foldの辞書には渡さない。
    counts = f.TicketKey.dropna().value_counts()
    f["TicketGroupSize"] = f.TicketKey.map(counts).fillna(1).astype(int)
    f["FamilySize_EDA_only"] = raw.SibSp + raw.Parch + 1
    f["Survived"] = raw.Survived
    # Titleは既存Exp007の処理と全行一致することを確認する。
    pd.testing.assert_series_equal(f.Title, fe.exp007.create_features(raw).Title)
    stats, distributions = [], []
    for column in raw:
        a = raw[column]
        row = {"column":column,"dtype":str(a.dtype),"row_count":len(a),"non_missing_count":a.count(),
               "missing_count":a.isna().sum(),"missing_rate":a.isna().mean(),"unique_count":a.nunique()}
        if pd.api.types.is_numeric_dtype(a):
            row.update(mean=a.mean(),median=a.median(),std=a.std(ddof=0),minimum=a.min(),maximum=a.max())
        stats.append(row)
        distributions.append(grouped(raw, column))
    pd.DataFrame(stats).to_csv(output / f"{PREFIX}_all_columns.csv",index=False)
    pd.concat(distributions,ignore_index=True).to_csv(output / f"{PREFIX}_raw_category_counts_survival.csv",index=False)
    # 連続値は解釈可能な事前固定区間で集計。欠損をUnknownの独立群とする。
    original = raw.copy()
    original["Age"] = pd.cut(raw.Age,[-np.inf,12,18,30,45,60,np.inf],right=False).astype("string").fillna("Unknown")
    original["Fare"] = pd.cut(raw.Fare,[-np.inf,8,15,30,60,100,np.inf],right=False).astype("string").fillna("Unknown")
    rates = [grouped(original,c) for c in fe.BASE_FEATURES]
    rates += [grouped(f,c) for c in fe.ADDITIONS]
    rates = pd.concat(rates,ignore_index=True)
    rates.to_csv(output / f"{PREFIX}_survival_rates.csv",index=False)
    relations = []
    for name in fe.ADDITIONS:
        relation = f.groupby([name,"Sex","Pclass"],dropna=False).Survived.agg(["size","sum","mean"]).reset_index()
        relation.columns = ["category","Sex","Pclass","count","survivors","survival_rate"]
        relation["deaths"] = relation["count"]-relation.survivors;relation.insert(0,"feature",name)
        relations.append(relation)
    stratified = pd.concat(relations,ignore_index=True)
    stratified.to_csv(output / f"{PREFIX}_sex_pclass_stratified.csv",index=False)
    # 関連性を記述するための集計。生存率をモデルの入力として渡してはいけない。
    numeric = f[fe.BASE_FEATURES+["HasCabin","CabinCount","TicketGroupSize","FamilySize_EDA_only","Survived"]]
    corr = numeric.corr()
    corr.to_csv(output / f"{PREFIX}_numeric_correlation.csv")
    for name in ["CabinDeck","TicketGroupSize","TicketPrefix","Embarked","Title"]:
        raw.assign(**{name:f[name]},FamilySize_EDA_only=f.FamilySize_EDA_only).groupby([name,"Pclass","Sex"],dropna=False).agg(
            count=("PassengerId","size"),mean_age=("Age","mean"),median_fare=("Fare","median"),
            mean_sibsp=("SibSp","mean"),mean_parch=("Parch","mean"),mean_family_size=("FamilySize_EDA_only","mean")
        ).to_csv(output / f"{PREFIX}_{name}_relationships.csv")
    # FamilySizeはTicketとの関係を観察するEDA専用。主実験の入力には含めない。
    f.groupby("TicketGroupSize").agg(count=("Survived","size"),mean_family_size=("FamilySize_EDA_only","mean"),
                                    mean_sibsp=("SibSp","mean"),mean_parch=("Parch","mean")).to_csv(output / f"{PREFIX}_ticket_family_relationship.csv")
    fig,ax=plt.subplots(figsize=(11,5));missing=raw.isna().mean()
    bars=ax.bar(missing.index,missing.values);ax.bar_label(bars,labels=[f"{a:.1%}" for a in missing],fontsize=8)
    ax.set(ylabel="Missing fraction",title="Exp015: All Raw Columns Missingness");ax.tick_params(axis="x",rotation=45)
    save(fig,output,"missingness")
    columns=raw.select_dtypes("number").columns;fig,axes=plt.subplots(2,4,figsize=(17,8))
    for ax,name in zip(axes.flat,columns):
        ax.hist(raw[name].dropna(),bins=20);ax.set(title=name,ylabel="Passenger count")
    for ax in list(axes.flat)[len(columns):]:ax.axis("off")
    save(fig,output,"numeric_distributions")
    for name in fe.ADDITIONS:
        a=rates[rates.feature==name];x=np.arange(len(a))
        fig,axes=plt.subplots(2,1,figsize=(max(10,len(a)*.45),8),sharex=True)
        bars=axes[0].bar(x,a["count"]);axes[0].bar_label(bars,fontsize=7)
        axes[0].set(ylabel="Passenger count",title=f"{name}: train-only exploratory groups")
        axes[1].plot(x,a.survival_rate,"o-",label="Survival rate")
        axes[1].axhline(raw.Survived.mean(),color="gray",linestyle="--",label="Train overall")
        axes[1].set(ylim=(0,1),ylabel="Survival rate",xlabel=f"{name} (small counts: descriptive only)")
        axes[1].set_xticks(x,a.category,rotation=70,ha="right");axes[1].legend()
        save(fig,output,name)
        # 性別・等級をそろえても関連が見えるか。無観測セルは空白、0%とは区別する。
        a=stratified[stratified.feature==name].copy();a["stratum"]=a.Sex.map({0:"male",1:"female"})+" / class "+a.Pclass.astype(str)
        grid=a.pivot(index="stratum",columns="category",values="survival_rate")
        counts=a.pivot(index="stratum",columns="category",values="count").reindex_like(grid)
        fig,ax=plt.subplots(figsize=(max(11,len(grid.columns)*.55),6));im=ax.imshow(grid,vmin=0,vmax=1,cmap="viridis",aspect="auto")
        for iy in range(len(grid)):
            for ix in range(len(grid.columns)):
                v=grid.iloc[iy,ix]
                if pd.notna(v):ax.text(ix,iy,f"{v:.0%}\nn={int(counts.iloc[iy,ix])}",ha="center",va="center",fontsize=6,color="white" if v<.5 else "black")
        ax.set_xticks(range(len(grid.columns)),grid.columns,rotation=70,ha="right");ax.set_yticks(range(len(grid)),grid.index)
        ax.set_title(f"{name}: Survival by Sex/Pclass (blank = no sample)");fig.colorbar(im,ax=ax,label="Survival rate")
        save(fig,output,f"{name}_stratified")
    fig,ax=plt.subplots(figsize=(12,10));im=ax.imshow(corr,vmin=-1,vmax=1,cmap="coolwarm")
    ax.set_xticks(range(len(corr)),corr.columns,rotation=75,ha="right");ax.set_yticks(range(len(corr)),corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):ax.text(j,i,f"{corr.iloc[i,j]:.2f}",ha="center",va="center",fontsize=7)
    ax.set_title("Pearson Correlation (EDA only, not causal; nonlinear relations may remain)");fig.colorbar(im,ax=ax)
    save(fig,output,"correlation")
    definitions={**fe.DEFINITIONS,"AgeBins":"[-inf,12,18,30,45,60,inf), left-closed; missing Unknown",
                 "FareBins":"[-inf,8,15,30,60,100,inf), left-closed; missing Unknown",
                 "EDA_ticket_counts":"all 891 train rows only; never reused by CV preprocessing",
                 "EDA_limit":"exploratory associations, not independent evaluation or causation; small groups unstable"}
    (output / f"{PREFIX}_definitions.json").write_text(json.dumps(definitions,ensure_ascii=False,indent=2),encoding="utf-8")
    print(pd.DataFrame(stats).to_string(index=False));print(rates.to_string(index=False))
    print("PASS: train-only EDA complete, Exp007 Title identical; no model fit and no test.csv access.")


if __name__ == "__main__":main()
