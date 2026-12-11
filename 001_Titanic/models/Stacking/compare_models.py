"""Exp016〜020総合比較。保存OOFを採点・可視化するだけで追加fitはしない。"""

from pathlib import Path
import sys
import json
from itertools import combinations
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import ensemble_runner as er
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

PREFIX="exp016_020_comparison"
SOURCES=["exp016_references","exp016_gradientboosting","exp017_xgboost","exp018_lightgbm","exp019_catboost","exp020_stacking"]


def main():
    p=er.OUTPUT;tables=[];folds=[];predictions=[]
    for prefix in SOURCES:
        s=pd.read_csv(p/f"{prefix}_summary.csv",dtype={"experiment":str});d=pd.read_csv(p/f"{prefix}_details.csv",dtype={"experiment":str})
        oof=pd.read_csv(p/f"{prefix}_oof.csv")
        for frame in [s,d,oof]:
            frame["label"]=frame.model+"/"+frame.condition
            if prefix=="exp016_references":frame["experiment"]=frame.model.map({"DecisionTree":"006","RandomForest":"012"})
        s["source_prefix"]=prefix;tables.append(s);folds.append(d);predictions.append(oof)
    summary=pd.concat(tables,ignore_index=True);details=pd.concat(folds,ignore_index=True);oof=pd.concat(predictions,ignore_index=True)
    summary["difference_vs_RF"]=summary.mean_validation_accuracy-.8484652564183038
    summary.to_csv(p/f"{PREFIX}_summary.csv",index=False);details.to_csv(p/f"{PREFIX}_details.csv",index=False)
    assert len(summary)==21 and len(oof)==21*891
    for label,g in oof.groupby("label"):
        assert len(g)==891 and g.PassengerId.is_unique
    # 標準単体6種・Catカテゴリ2種・統合3種を同じ乗客にそろえる。
    selected=summary[summary.role.isin(["reference","standard","categorical","integration"])].label.tolist()
    matrix=oof[oof.label.isin(selected)].pivot(index="PassengerId",columns="label",values="prediction").reindex(columns=selected)
    raw=pd.read_csv(er.ROOT/"data/train.csv").set_index("PassengerId");truth=raw.loc[matrix.index,"Survived"]
    error=matrix.ne(truth,axis=0).astype(int);correlation=error.corr()
    disagreement=pd.DataFrame(index=selected,columns=selected,dtype=float)
    for a in selected:
        for b in selected:disagreement.loc[a,b]=(matrix[a]!=matrix[b]).mean()
    disagreement.to_csv(p/f"{PREFIX}_disagreement.csv");correlation.to_csv(p/f"{PREFIX}_error_correlation.csv")
    changes=[];strata=[]
    singles=summary[summary.role.isin(["reference","standard","categorical"])].label.tolist()
    integrated=summary[summary.role.eq("integration")].label.tolist()
    for single in singles:
        for ensemble in integrated:
            before=matrix[single].eq(truth);after=matrix[ensemble].eq(truth)
            up=~before & after;down=before & ~after
            changes.append({"single":single,"ensemble":ensemble,"wrong_to_correct":int(up.sum()),"correct_to_wrong":int(down.sum()),
                            "net_correct_count":int(up.sum()-down.sum()),"prediction_changes":int((matrix[single]!=matrix[ensemble]).sum())})
            for (sex,pclass),g in raw.loc[matrix.index].groupby(["Sex","Pclass"]):
                strata.append({"single":single,"ensemble":ensemble,"Sex":sex,"Pclass":pclass,"count":len(g),
                               "wrong_to_correct":int(up.loc[g.index].sum()),"correct_to_wrong":int(down.loc[g.index].sum())})
    changes=pd.DataFrame(changes);changes.to_csv(p/f"{PREFIX}_corrections.csv",index=False)
    pd.DataFrame(strata).to_csv(p/f"{PREFIX}_correction_strata.csv",index=False)
    for col,suffix,ylabel in [("mean_fit_seconds","fit_seconds","Fit seconds / Fold (attributed for stacking)"),
                              ("mean_predict_seconds","predict_seconds","Inference seconds / Fold"),
                              ("mean_model_bytes","model_bytes","Mean serialized model bytes / Fold")]:
        fig,ax=plt.subplots(figsize=(16,7));ax.bar(summary.label,summary[col]);ax.set_yscale("log")
        ax.set(ylabel=ylabel,title=f"All Conditions: {ylabel}");ax.tick_params(axis="x",rotation=80);er.save(fig,f"{PREFIX}_{suffix}")
    colors={"reference":"gray","standard":"tab:blue","adjusted":"tab:orange","categorical":"tab:green","integration":"tab:purple"}
    fig,ax=plt.subplots(figsize=(17,7));x=np.arange(len(summary))
    for role,g in summary.groupby("role",sort=False):
        ax.errorbar(g.index,g.mean_validation_accuracy,yerr=g.std_validation_accuracy,fmt="o",capsize=3,color=colors[role],label=f"{role} +/- Fold SD (not CI)")
    ax.axhline(.8484652564183038,color="black",linestyle="--",label="Exp012 RF")
    ax.axhline(.8406126420187056,color="gray",linestyle=":",label="Exp006 DT")
    ax.set_xticks(x,summary.label,rotation=80);ax.set(ylabel="Mean validation accuracy",title="Exp016-020: Standard vs Adjusted vs Integrated")
    ax.legend(fontsize=8);er.save(fig,f"{PREFIX}_accuracy")
    fig,ax=plt.subplots(figsize=(17,7));ax.plot(x,summary.mean_train_accuracy,"s-",label="Training (stacking: meta OOF resubstitution)")
    ax.plot(x,summary.mean_validation_accuracy,"o-",label="Outer validation")
    ax.set_xticks(x,summary.label,rotation=80);ax.set(ylabel="Accuracy",title="Training / Validation: Training Definitions Differ for Stacking")
    ax.legend();er.save(fig,f"{PREFIX}_train_validation")
    fig,ax=plt.subplots(figsize=(16,7))
    for label,g in details[details.label.isin(selected)].groupby("label",sort=False):ax.plot(g.fold,g.validation_accuracy,"o-",label=label)
    ax.set(xlabel="Outer Fold",ylabel="Validation accuracy",title="Paired Fold Accuracy: Standard and Integrated Models");ax.set_xticks(range(1,6));ax.legend(fontsize=7,ncol=2)
    er.save(fig,f"{PREFIX}_folds")
    for frame,suffix,title,lo,hi,cmap in [(disagreement,"disagreement","OOF Prediction Disagreement",0,float(disagreement.to_numpy().max()),"viridis"),
                                         (correlation,"error_correlation","OOF Error Correlation (Pearson)",-1,1,"coolwarm")]:
        fig,ax=plt.subplots(figsize=(13,11));im=ax.imshow(frame,vmin=lo,vmax=hi,cmap=cmap)
        ax.set_xticks(range(len(frame)),frame.columns,rotation=80);ax.set_yticks(range(len(frame)),frame.index)
        for i in range(len(frame)):
            for j in range(len(frame)):ax.text(j,i,f"{frame.iloc[i,j]:.2f}",ha="center",va="center",fontsize=7)
        ax.set_title(title);fig.colorbar(im,ax=ax);er.save(fig,f"{PREFIX}_{suffix}")
    fig,axes=plt.subplots(2,3,figsize=(18,10))
    for ax,(prefix,condition,name) in zip(axes.flat,[("exp016_references","DT","DecisionTree"),("exp016_references","RF","RandomForest"),
           ("exp016_gradientboosting","standard","GradientBoosting"),("exp017_xgboost","standard","XGBoost"),
           ("exp018_lightgbm","standard","LightGBM"),("exp019_catboost","standard","CatBoost")]):
        f=pd.read_csv(p/f"{prefix}_importance.csv");f=f[f.condition==condition];g=f.groupby("feature").importance.mean().reindex(er.BASE)
        ax.bar(g.index,g.values);ax.tick_params(axis="x",rotation=45);ax.set(title=f"{name}\n{f.method.iloc[0]}",ylabel="Raw importance (scales differ)")
    er.save(fig,f"{PREFIX}_importance")
    fig,axes=plt.subplots(2,2,figsize=(17,11))
    for ax,prefix in zip(axes.flat,SOURCES[1:5]):
        curves=pd.read_csv(p/f"{prefix}_learning_curves.csv")
        for condition,g in curves.groupby("condition",sort=False):
            a=g.groupby("iteration").validation_accuracy.mean();ax.plot(a.index,a.values,label=condition)
        ax.set(title=prefix,xlabel="Added trees / iterations",ylabel="Mean validation accuracy");ax.legend(fontsize=7);ax.grid(alpha=.3)
    er.save(fig,f"{PREFIX}_learning_curves")
    c=changes[changes.single.eq("RandomForest/RF")];fig,ax=plt.subplots(figsize=(11,6));positions=np.arange(len(c))
    ax.bar(positions-.18,c.wrong_to_correct,width=.36,label="RF wrong -> ensemble correct")
    ax.bar(positions+.18,c.correct_to_wrong,width=.36,label="RF correct -> ensemble wrong")
    ax.set_xticks(positions,c.ensemble,rotation=20);ax.set(ylabel="Passenger count",title="Integrated vs RF: Paired OOF Changes");ax.legend()
    er.save(fig,f"{PREFIX}_corrections")
    coefficients=pd.read_csv(p/"exp020_stacking_meta_coefficients.csv");fig,ax=plt.subplots(figsize=(12,6))
    names=coefficients.base_model.unique()
    for i,(condition,g) in enumerate(coefficients.groupby("condition",sort=False)):
        stats=g.groupby("base_model").coefficient.agg(["mean",lambda x:x.std(ddof=0)]).reindex(names).fillna(0)
        ax.bar(np.arange(len(names))+i*.35,stats["mean"],yerr=stats.iloc[:,1],width=.35,label=condition)
    ax.set_xticks(np.arange(len(names))+.175,names,rotation=30);ax.set(ylabel="LR coefficient +/- Fold SD (not probability weights)",title="Stacking Meta Coefficients")
    ax.legend();er.save(fig,f"{PREFIX}_meta_coefficients")
    cat=summary[summary.model.eq("CatBoost") & summary.role.isin(["standard","categorical"])];fig,ax=plt.subplots(figsize=(10,6))
    ax.errorbar(cat.condition,cat.mean_validation_accuracy,yerr=cat.std_validation_accuracy,fmt="o",capsize=4)
    ax.axhline(.8484652564183038,color="black",linestyle="--",label="RF");ax.set(ylabel="Validation accuracy",title="CatBoost: Numeric / Native Categories / Added Categories")
    ax.legend();er.save(fig,f"{PREFIX}_catboost_categories")
    timing={}
    for prefix in SOURCES:timing[prefix]=json.loads((p/f"{prefix}_timing.json").read_text(encoding="utf-8"))
    er.write_json(p/f"{PREFIX}_execution_totals.json",{"actual_model_fits":sum(a["actual_model_fits"] for a in timing.values()),
                   "internal_trees":sum(a["internal_trees"] for a in timing.values()),"per_experiment":timing,
                   "sum_completed_run_wall_seconds":sum(a["wall_seconds"] for a in timing.values()),
                   "note":"cached resumes avoid repeated fits; sum of completed invocation wall times excludes earlier diagnostic attempts/install/manual work; fit_seconds audits retain actual model training costs"})
    print(summary[["experiment","model","condition","mean_train_accuracy","mean_validation_accuracy","std_validation_accuracy","mean_fit_seconds","difference_vs_RF"]].to_string(index=False))
    print(changes.to_string(index=False));print("No additional model fits in cross-model comparison.")


if __name__=="__main__":main()
