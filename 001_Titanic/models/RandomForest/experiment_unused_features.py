"""Exp015：固定11構成×max_features 2設定。EDAから条件を追加・削除しない。"""

from pathlib import Path
from time import perf_counter
import json

# 同名のDecisionTreeモジュールより先に、今回のRF変換器を読み込む。
import feature_engineering as fe
# 基盤読込がDecisionTreeの検索パスを追加する前に、RF側の同名実験を確定する。
from experiment_grid_search import regression
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from forest_runner import run_feature_sweep, run_grid_sweep
from experiment_baseline import load_cv_data
from experiment_n_estimators import check_old_results


PREFIX = "exp015_randomforest_unused_features"


def save(fig, output, name):
    fig.tight_layout();fig.savefig(output / f"{PREFIX}_{name}.png",dpi=160,bbox_inches="tight");plt.close(fig)


def main():
    started=perf_counter();root=Path(__file__).resolve().parents[2];output=root/"analysis";output.mkdir(exist_ok=True)
    assert (output/"exp015_unused_features_eda_all_columns.csv").exists(), "先にanalyze_unused_features.pyを実行してください。"
    saved=json.loads((output/"exp012_submission_parameters.json").read_text())
    template=RandomForestClassifier(**saved["model_parameters"])
    assert len(template.get_params())==19 and template.max_features==6
    train,X,y,splits=load_cv_data()
    assert len(train)==891 and X.columns.tolist()==fe.BASE_FEATURES
    prepared,preprocessing,feature_rows,importance_rows,oof,reference_models,equivalence={},{},[],[],[],{},[]

    def prepare(a,b,label,fold):
        # max_featuresが違っても、同じ構成/Foldの変換器・列順を使う。
        if (label,fold) not in prepared:
            prep=fe.FoldPreprocessor(fe.FEATURE_SETS[label])
            aa=prep.fit_transform(a);bb=prep.transform(b)
            prepared[label,fold]=(aa,bb)
            preprocessing[f"{label}_{fold}"]=prep.metadata()
            # 辞書と中央値が学習側だけに依存することをその場で確認する。
            raw=fe.create_row_features(a)
            assert prep.ticket_counts==raw.TicketKey.dropna().value_counts().to_dict()
            assert prep.prefix_counts==raw.TicketPrefix.value_counts().to_dict()
            assert prep.medians.to_dict()==X.loc[a.index].median().to_dict()
        return prepared[label,fold]

    def diagnose(condition_id,fold,forest,features,truth,tree_predictions,pred):
        label=list(fe.FEATURE_SETS)[(condition_id-1)//2];setting="6" if condition_id%2 else "None"
        a,b=prepared[label,fold];meta=preprocessing[f"{label}_{fold}"]
        effective=6 if setting=="6" else len(features)
        assert all(tree.max_features_==effective for tree in forest.estimators_)
        feature_rows.append({"condition_id":condition_id,"fold":fold,"effective_max_features":effective,
                             "feature_columns":json.dumps(features),
                             "source_columns":json.dumps(list(dict.fromkeys(meta["column_origins"].values())))})
        for feature,value in zip(features,forest.feature_importances_):
            importance_rows.append({"condition_id":condition_id,"fold":fold,"feature":feature,
                                    "origin":meta["column_origins"][feature],"importance":value})
        probs=forest.predict_proba(b)
        np.testing.assert_array_equal(forest.classes_[probs.argmax(axis=1)],pred)
        vi=splits[fold-1][1]
        for pid,actual,prediction,proba in zip(train.iloc[vi].PassengerId,truth,pred,probs[:,1]):
            oof.append({"condition_id":condition_id,"feature_set":label,"max_features_setting":setting,"fold":fold,
                        "PassengerId":pid,"actual":actual,"prediction":prediction,"survival_probability":proba})
        if condition_id==1:reference_models[fold]=forest
        if condition_id==2:
            reference=reference_models[fold]
            np.testing.assert_array_equal(probs,reference.predict_proba(b))
            np.testing.assert_array_equal(pred,reference.predict(b))
            for left,right in zip(forest.estimators_,reference.estimators_):
                for key in ["nodes","values"]:
                    np.testing.assert_array_equal(left.tree_.__getstate__()[key],right.tree_.__getstate__()[key])
                np.testing.assert_array_equal(left.predict_proba(b.to_numpy()),right.predict_proba(b.to_numpy()))
            equivalence.append({"check":"A_None_equals_6","fold":fold,"probabilities_match":True,
                                "predictions_match":True,"all_100_tree_structures_match":True})

    d,s,trees,_,checks,_,params=run_feature_sweep(template,fe.FEATURE_SETS,[6,None],prepare,diagnostic_callback=diagnose)
    assert len(d)==110 and len(s)==22 and len(trees)==len(checks)==11000
    check_old_results(d,s,trees,checks,output,"condition_id",1)
    for fold in range(1,6):equivalence.append({"check":"A6_reproduces_Exp012","fold":fold,
        "fold_accuracy_and_tree_metrics_match":True,"tree_seeds_and_bootstrap_hashes_match":True})
    for condition_id,setting in params.items():
        assert len(setting)==19
        assert all(setting[k]==v for k,v in template.get_params().items() if k!="max_features")
    d=d.merge(pd.DataFrame(feature_rows),on=["condition_id","fold"],validate="one_to_one")
    baseline=s[s.condition_id==1].iloc[0]
    baseline_folds=d[d.condition_id==1].set_index("fold").validation_accuracy
    d["difference_vs_exp012"]=d.validation_accuracy-d.fold.map(baseline_folds)
    for condition_id in s.condition_id:
        f=d[d.condition_id==condition_id];mask=s.condition_id==condition_id
        s.loc[mask,"min_feature_count"]=f.feature_count.min();s.loc[mask,"max_feature_count"]=f.feature_count.max()
        s.loc[mask,"mean_feature_count"]=f.feature_count.mean()
        s.loc[mask,"min_effective_max_features"]=f.effective_max_features.min()
        s.loc[mask,"max_effective_max_features"]=f.effective_max_features.max()
    s["additional_feature_count"]=s.feature_set.map(lambda label:len(fe.FEATURE_SETS[label]))
    s["is_exp012"]=s.condition_id.eq(1)
    s["improvement_vs_exp012"]=s.mean_validation_accuracy-baseline.mean_validation_accuracy
    ranked=s.sort_values(["mean_validation_accuracy","additional_feature_count","mean_node_count",
                          "std_validation_accuracy","is_exp012","condition_id"],
                         ascending=[False,True,True,True,False,True],kind="stable")
    best=ranked.iloc[0];best_id=int(best.condition_id)
    predictions=pd.DataFrame(oof)
    base=predictions[predictions.condition_id==1].set_index("PassengerId")
    selected=predictions[predictions.condition_id==best_id].set_index("PassengerId")
    comparison=selected.join(base[["prediction","survival_probability"]],rsuffix="_exp012")
    comparison["correct_exp012"]=comparison.prediction_exp012.eq(comparison.actual)
    comparison["correct_best"]=comparison.prediction.eq(comparison.actual)
    comparison["change"]=np.select([~comparison.correct_exp012 & comparison.correct_best,
                                   comparison.correct_exp012 & ~comparison.correct_best],
                                  ["wrong_to_correct","correct_to_wrong"],default="no_correctness_change")
    comparison=comparison.join(train.set_index("PassengerId")[["Sex","Pclass","Age","SibSp","Parch","Fare"]]).reset_index()
    changed=comparison[comparison.prediction!=comparison.prediction_exp012]
    strata=comparison.groupby(["Sex","Pclass","change"]).size().rename("count").reset_index()
    # FoldごとにOHEの列が異なる場合、存在しない列を重要度0として5Fold平均する。
    raw_imp=pd.DataFrame(importance_rows);expanded=[]
    for condition_id,f in raw_imp.groupby("condition_id"):
        origins=f.drop_duplicates("feature").set_index("feature").origin
        index=pd.MultiIndex.from_product([[condition_id],range(1,6),origins.index],names=["condition_id","fold","feature"])
        a=f.set_index(["condition_id","fold","feature"])[["importance"]].reindex(index,fill_value=0).reset_index()
        a["origin"]=a.feature.map(origins);expanded.append(a)
    detailed_imp=pd.concat(expanded,ignore_index=True)
    imp=detailed_imp.groupby(["condition_id","feature","origin"],as_index=False).agg(
        mean_importance=("importance","mean"),fold_sd_importance=("importance",lambda a:a.std(ddof=0)))
    source_detail=raw_imp.groupby(["condition_id","fold","origin"],as_index=False).importance.sum()
    source_imp=source_detail.groupby(["condition_id","origin"],as_index=False).agg(
        mean_importance=("importance","mean"),fold_sd_importance=("importance",lambda a:a.std(ddof=0)))
    roots=trees.groupby(["condition_id","root_feature"]).size().rename("tree_count").reset_index()
    # 各Foldでの元データ対応を使い、Cabin系3種類等の重要度も元列へ合算する。
    trees["root_origin"]=[preprocessing[f"{label}_{fold}"]["column_origins"].get(root,"Leaf")
                           for label,fold,root in zip(trees.feature_set,trees.fold,trees.root_feature)]
    source_roots=trees.groupby(["condition_id","root_origin"]).size().rename("tree_count").reset_index()
    main_finished=perf_counter()
    # 共通処理の影響確認。既存単一API全6/全10条件を既存回帰関数で再利用する。
    reg_fits,reg_trees=regression(template,output)
    # Exp014直積入口も2つの保存済み条件（基準とleaf3）で確認する。探索には含めない。
    gd,gs,gt,_,gc,_,gp=run_grid_sweep(template,{"max_depth":[7],"min_samples_leaf":[1,3],"max_features":[6]})
    old_grid_d=pd.read_csv(output/"exp014_randomforest_grid_search_details.csv")
    old_grid_s=pd.read_csv(output/"exp014_randomforest_grid_search_summary.csv")
    for current_id,old_id in [(1,150),(2,162)]:
        for current,old_frame,cols in [(gd,old_grid_d,["train_accuracy","validation_accuracy","mean_node_count","mean_leaf_count","mean_tree_accuracy"]),
                                       (gs,old_grid_s,["mean_train_accuracy","mean_validation_accuracy","std_validation_accuracy","mean_node_count","mean_leaf_count"])]:
            for col in cols:np.testing.assert_allclose(current[current.condition_id==current_id][col],old_frame[old_frame.condition_id==old_id][col],atol=1e-14,rtol=1e-14)
    reg_fits+=10;reg_trees+=1000;reg_finished=perf_counter()
    for frame,suffix in [(d,"details"),(s,"summary"),(trees,"tree_details"),(checks,"sampling_checks"),
                         (pd.DataFrame(equivalence),"reproduction_checks"),(imp,"importance"),(detailed_imp,"importance_details"),
                         (source_imp,"source_importance"),(roots,"roots"),(source_roots,"source_roots"),
                         (predictions,"all_oof_predictions"),(selected.reset_index(),"best_oof_predictions"),
                         (comparison,"oof_comparison_vs_exp012"),(changed,"prediction_differences_vs_exp012"),(strata,"oof_change_strata")]:
        frame.to_csv(output/f"{PREFIX}_{suffix}.csv",index=False)
    metadata={"sklearn_version":sklearn.__version__,"parameters_by_condition":params,"feature_sets":fe.FEATURE_SETS,
              "cv":{"n_splits":5,"shuffle":True,"random_state":42},"features_base":fe.BASE_FEATURES,
              "fold_passenger_ids":{str(f):train.iloc[vi].PassengerId.tolist() for f,(_,vi) in enumerate(splits,1)},
              "best_condition_id":best_id,"conditions_above_exp012":int((s.mean_validation_accuracy>baseline.mean_validation_accuracy).sum()),
              "conditions_equal_exp012":int((s.mean_validation_accuracy==baseline.mean_validation_accuracy).sum()),
              "conditions_below_exp012":int((s.mean_validation_accuracy<baseline.mean_validation_accuracy).sum()),
              "wrong_to_correct":int(comparison.change.eq("wrong_to_correct").sum()),
              "correct_to_wrong":int(comparison.change.eq("correct_to_wrong").sum()),
              "main_fits":110,"main_internal_trees":11000,"regression_fits":reg_fits,"regression_internal_trees":reg_trees,
              "regression_passed":True,"all_sampling_matches":bool(checks.matches_reference.all()),
              "feature_definitions":fe.DEFINITIONS}
    for data,suffix in [(metadata,"parameters"),(preprocessing,"fold_preprocessing"),(fe.DEFINITIONS,"feature_definitions"),
                        ({"condition_id":best_id,"feature_set":best.feature_set,"additions":fe.FEATURE_SETS[best.feature_set],
                          "model_parameters":params[str(best_id)],"selection":"mean validation desc, added feature count, nodes, SD, Exp012, predefined order"},"best_condition")]:
        (output/f"{PREFIX}_{suffix}.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    draw(s,d,baseline,best,imp,source_imp,output)
    timing=(f"main_fits=110\nmain_internal_trees=11000\nregression_fits={reg_fits}\nregression_internal_trees={reg_trees}\n"
            f"total_fits={110+reg_fits}\ntotal_internal_trees={11000+reg_trees}\nmain_and_diagnostics_seconds={main_finished-started:.6f}\n"
            f"regression_seconds={reg_finished-main_finished:.6f}\ntotal_seconds={perf_counter()-started:.6f}\n"
            "fit=one model fit only; predict=one validation predict, preprocessing/diagnostics excluded; EDA separate, no fits\n")
    (output/f"{PREFIX}_timing.txt").write_text(timing,encoding="utf-8")
    print(ranked.to_string(index=False));print("Best",best_id,best.feature_set,params[str(best_id)])
    print("OOF wrong->correct",metadata["wrong_to_correct"],"correct->wrong",metadata["correct_to_wrong"]);print(timing)
    print("PASS: A reproduces Exp012; A6 and ANone probability/structure equality; all sampling and legacy regressions passed. Adoption pending.")


def draw(s,d,baseline,best,importance,source_importance,output):
    x=np.arange(22);labels=[f"{r.feature_set}/{r.max_features_setting}" for r in s.itertuples()]
    def finish(ax,title,ylabel):
        ax.set_xticks(x,labels,rotation=55);ax.set(xlabel="Feature set / max_features",ylabel=ylabel,title=title);ax.grid(alpha=.25)
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8)
    fig,ax=plt.subplots(figsize=(15,6))
    ax.errorbar(x,s.mean_validation_accuracy,yerr=s.std_validation_accuracy,fmt="o-",capsize=3,label="Validation mean +/- Fold SD (not CI)")
    ax.axhline(baseline.mean_validation_accuracy,color="black",linestyle="--",label="Exp012")
    ax.scatter(int(best.condition_id)-1,best.mean_validation_accuracy,marker="*",s=180,color="red",label="Best")
    finish(ax,"Exp015: All 22 Conditions","Validation accuracy");save(fig,output,"accuracy")
    for cols,suffix,title in [(["mean_train_accuracy","mean_validation_accuracy"],"train_validation","Training / Validation"),
                              (["accuracy_gap"],"gap","Training - Validation"),
                              (["mean_tree_accuracy","mean_validation_accuracy"],"ensemble_gain","Individual Tree Mean / Forest")]:
        fig,ax=plt.subplots(figsize=(15,6))
        for col in cols:ax.plot(x,s[col],"o-",label=col)
        ax.axhline(baseline.mean_validation_accuracy if suffix!="gap" else baseline.accuracy_gap,color="black",linestyle="--",label="Exp012")
        finish(ax,f"Exp015: {title}","Accuracy" if suffix!="gap" else "Accuracy difference");save(fig,output,suffix)
    fig,ax=plt.subplots(figsize=(15,6))
    for fold in range(1,6):ax.plot(x,d[d.fold==fold].validation_accuracy,"o-",label=f"Fold {fold}")
    ax.axhline(baseline.mean_validation_accuracy,color="black",linestyle="--",label="Exp012 mean")
    finish(ax,"Exp015: Paired Fold Accuracy","Validation accuracy");save(fig,output,"folds")
    fig,ax=plt.subplots(figsize=(11,6))
    for setting in ["6","None"]:
        f=s[s.max_features_setting==setting];ax.plot(np.arange(11),f.mean_validation_accuracy,"o-",label=f"max_features={setting}")
    ax.axhline(baseline.mean_validation_accuracy,color="black",linestyle="--",label="Exp012")
    ax.set_xticks(range(11),fe.FEATURE_SETS);ax.set(xlabel="Feature set",ylabel="Validation accuracy",title="Exp015: Candidate Count Changes after One-Hot Encoding")
    ax.legend();ax.grid(alpha=.3);save(fig,output,"max_features_comparison")
    fig,ax=plt.subplots(figsize=(11,6))
    for r in s.itertuples():
        ax.scatter(r.mean_feature_count,r.mean_validation_accuracy,marker="o" if r.max_features_setting=="6" else "s")
        ax.annotate(f"{r.feature_set}/{r.max_features_setting}",(r.mean_feature_count,r.mean_validation_accuracy),fontsize=7)
    ax.axhline(baseline.mean_validation_accuracy,color="black",linestyle="--",label="Exp012");ax.legend()
    ax.set(xlabel="Mean encoded feature count (varies by Fold)",ylabel="Validation accuracy",title="Exp015: Feature Count vs Accuracy")
    save(fig,output,"feature_count_accuracy")
    for frame,key,suffix in [(importance,"feature","importance"),(source_importance,"origin","source_importance")]:
        # 全条件はヒートマップ。存在しない入力列の重要度は表示用0で埋める。
        a=frame.pivot(index="condition_id",columns=key,values="mean_importance").fillna(0)
        fig,ax=plt.subplots(figsize=(max(11,len(a.columns)*.45),10));im=ax.imshow(a,aspect="auto",vmin=0,cmap="viridis")
        ax.set_xticks(range(len(a.columns)),a.columns,rotation=80,ha="right");ax.set_yticks(range(22),labels)
        ax.set_title(f"Exp015: Mean Impurity Importance by {key} (not causal)");fig.colorbar(im,ax=ax,label="Mean importance")
        save(fig,output,suffix)
        ids=list(dict.fromkeys([1,int(best.condition_id)]));b=frame[frame.condition_id.isin(ids)].copy()
        names=b[key].unique();fig,ax=plt.subplots(figsize=(max(11,len(names)*.5),6))
        for i,condition in enumerate(ids):
            a=b[b.condition_id==condition].set_index(key).reindex(names).fillna(0)
            ax.bar(np.arange(len(names))+i*.35,a.mean_importance,width=.35,yerr=a.fold_sd_importance,label="Exp012" if condition==1 else "Best")
        ax.set_xticks(np.arange(len(names))+.175,names,rotation=70,ha="right");ax.set(ylabel="Mean importance +/- Fold SD",title=f"Exp012 vs Best: {key}");ax.legend()
        save(fig,output,f"{suffix}_best_comparison")


if __name__=="__main__":main()
