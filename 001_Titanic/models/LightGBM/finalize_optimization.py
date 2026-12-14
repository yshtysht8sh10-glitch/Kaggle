"""全条件から候補を固定した後、追加CV分割とOOF補完性を診断する。

既存RF/GB/XGBの追加分割は再学習せず再利用する。候補選択に追加分割を戻さない。
"""
from pathlib import Path
from time import perf_counter
from itertools import product
import json
import hashlib
import subprocess
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
import optimization_runner as r

OUT=r.er.OUTPUT
FILES={33:"learning_rate_n_estimators",34:"tree_structure",35:"leaf_constraints",36:"sampling",37:"regularization",38:"min_split_gain",39:"grid_search"}


def collect():
    frames=[]
    for n in range(33,40):
        table=r.read(f"{r.prefix(n)}_summary.csv");table["experiment_number"]=n
        table["implementation_sha"]=subprocess.check_output(["git","log","-1","--format=%H","--",f"001_Titanic/models/LightGBM/experiment_{FILES[n]}.py"],text=True).strip() or "pending_current_commit"
        frames.append(table)
    old=r.read("exp018_lightgbm_summary.csv")
    for order,row in enumerate(old.to_dict("records")):
        payloads=[r.load(OUT/f"exp018_lightgbm/models/{row['condition']}_outer_fold{fold}.pkl") for fold in range(1,6)]
        trees=[t for p in payloads for t in r.tree_records(p["model"])[0]]
        row.update(total_nodes=sum(t["nodes"] for t in trees),total_leaves=sum(t["leaves"] for t in trees),total_actual_trees=len(trees),order=order,
                   experiment_number=18,parameter_key=r.key(payloads[0]["params"]),implementation_sha=subprocess.check_output(["git","log","-1","--format=%H","--","001_Titanic/models/LightGBM/experiment_baseline.py"],text=True).strip())
        row.update({name:payloads[0]["params"][name] for name in r.TARGETS});frames.append(pd.DataFrame([row]))
    frame=pd.concat(frames,ignore_index=True);frame["source_order"]=np.arange(len(frame))
    frame["order"]=frame["source_order"]
    frame=r.ranked(frame).drop_duplicates("parameter_key")
    frame.to_csv(OUT/"exp039_all_lightgbm_conditions.csv",index=False)
    return frame


def find_oof(row):
    table=r.read(f"exp{int(row.experiment_number):03d}_lightgbm_oof.csv")
    return table[table.condition==row.condition].sort_values("PassengerId").reset_index(drop=True)


def choose(frame):
    ordered=r.ranked(frame);best=ordered.iloc[0];near=ordered[ordered.mean_validation_accuracy>=best.mean_validation_accuracy-.002]
    # 各目的の指標が同じなら、先に確定した共通順位を維持する。
    return dict(A=best,B=near.sort_values("total_nodes",kind="stable").iloc[0],
        C=near.sort_values("std_validation_accuracy",kind="stable").iloc[0],
        D=ordered.sort_values("oof_log_loss",kind="stable").iloc[0])


def select_candidates():
    choices=choose(collect());path=OUT/"exp039_final_candidates.json";assert not path.exists()
    candidates={};oofs=[]
    for label,row in choices.items():
        n=int(row.experiment_number);name=f"exp{n:03d}_lightgbm"
        if n==18:
            native={str(f):r.native_parameters(r.load(OUT/name/"models"/f"{row.condition}_outer_fold{f}.pkl")["model"]) for f in range(1,6)}
        else:
            pars=json.loads((OUT/f"{name}_parameters.json").read_text(encoding="utf-8"))["parameters_by_fold"]
            native={str(f):pars[f"{row.condition}_{f}"]["native"] for f in range(1,6)}
        candidates[label]=dict(parameters=json.loads(row.parameter_key),native_by_fold=native,metrics=row.to_dict())
        p=find_oof(row);p["candidate"]=label;oofs.append(p)
    r.er.write_json(path,dict(selection_before_additional_seeds=True,candidates=candidates,
        duplicates={a:b for a,b in product(choices,choices) if a<b and choices[a].parameter_key==choices[b].parameter_key}))
    pd.concat(oofs).to_csv(OUT/"exp039_final_candidates_oof.csv",index=False)
    return candidates


def stability(candidates):
    started=perf_counter();folder=OUT/"exp039_seed_stability";folder.mkdir(exist_ok=False);(folder/"models").mkdir()
    train,y,_=r.er.data();unique={};aliases={}
    old_settings=json.loads((OUT/"exp032_seed_stability_parameters.json").read_text(encoding="utf-8"))
    old_xgb=json.loads((OUT/"exp032_final_candidates.json").read_text(encoding="utf-8"))["candidates"]
    old_gb=json.loads((OUT/"exp026_final_candidates.json").read_text(encoding="utf-8"))
    expected={"RF_Exp012":r.er.clean(r.er.factory("RandomForest").get_params()),
              **{f"XGB_{label}":c["parameters"] for label,c in old_xgb.items()},
              **{f"GB_Exp026_{label}":old_gb[label]["parameters"] for label in ["A","B"]}}
    ref_checks=[]
    for name,setting in old_settings.items():
        model,seed,fold=name.rsplit("_",2)
        assert setting["specified"]==expected[model] and setting["specified"]["random_state"]==42
        splits=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=int(seed)).split(train,y));ti,vi=splits[int(fold)-1]
        _,_,info=r.er.prepare(train.iloc[ti],train.iloc[vi]);assert setting["preprocessing"]==info
        ref_checks.append(dict(model=model,cv_seed=int(seed),fold=int(fold),status="PASS"))
    r.er.write_json(OUT/"exp039_reference_configuration_verification.json",dict(status="PASS",checks=ref_checks,reference_fits=0))
    for label,c in candidates.items():
        signature=r.key(c["parameters"])
        if signature in unique:aliases[label]=unique[signature][0]
        else:unique[signature]=(label,c)
    details=[];oofs=[];audit=[];parameters={};costs=[];profile={}
    primary=sum(json.loads((OUT/f"{r.prefix(n)}_timing.json").read_text(encoding="utf-8"))["wall_seconds"] for n in range(33,40))
    for label,c in unique.values():
        for seed in [42,43,44,45,46]:
            begin=perf_counter();splits=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=seed).split(train,y))
            for fold,(ti,vi) in enumerate(splits,1):
                a,b,info=r.er.prepare(train.iloc[ti],train.iloc[vi]);params=c["parameters"]
                if seed==42:
                    saved=find_oof(pd.Series(c["metrics"])).set_index("PassengerId").loc[train.iloc[vi].PassengerId]
                    assert saved.fold.eq(fold).all();np.testing.assert_array_equal(saved.actual,y.iloc[vi]);pb=saved.probability.to_numpy();fit_time=0
                else:
                    total_fits=sum(len(json.loads(p.read_text(encoding="utf-8"))) for p in OUT.glob("exp03[3-9]_lightgbm/fit_audit.json"))+len(audit)
                    total_fits+=sum(len(json.loads(p.read_text(encoding="utf-8")).get("discarded_fits",[])) for p in OUT.glob("exp03[3-9]_lightgbm/resume_state.json"))
                    assert total_fits<1450
                    model=r.lgb.LGBMClassifier(**params);assert model.get_params()["random_state"]==42
                    logger=r.er.LIGHT_LOGGER;logger.context=f"seed/{label}/{seed}/{fold}";start_logs=len(logger.rows);r.lgb.register_logger(logger)
                    with threadpool_limits(limits=1):
                        start=perf_counter();model.fit(a,y.iloc[ti]);fit_time=perf_counter()-start
                        start=perf_counter();pb=model.predict_proba(b)[:,1];pred_time=perf_counter()-start
                    profile["model_fit_including_warning_callback"]=profile.get("model_fit_including_warning_callback",0)+fit_time
                    profile["validation_inference"]=profile.get("validation_inference",0)+pred_time
                    path=folder/"models"/f"{label}_seed{seed}_fold{fold}.pkl"
                    payload=dict(model=model,params=params,preprocessing=info,probability=pb,native=r.native_parameters(model),logs=logger.rows[start_logs:])
                    start=perf_counter();model.booster_.save_model(str(path.with_suffix(".txt")))
                    with path.open("xb") as f:pickle.dump(payload,f,protocol=5)
                    profile["model_save"]=profile.get("model_save",0)+perf_counter()-start
                    # 両保存形式で独立再予測。追加fitは行わない。
                    start=perf_counter();loaded=r.load(path)
                    with threadpool_limits(limits=1):
                        np.testing.assert_array_equal(loaded["model"].predict_proba(b)[:,1],pb)
                        native=r.lgb.Booster(model_file=str(path.with_suffix(".txt")));np.testing.assert_array_equal(native.predict(b,num_threads=1),pb)
                    profile["independent_reprediction"]=profile.get("independent_reprediction",0)+perf_counter()-start
                    audit.append(dict(candidate=label,cv_seed=seed,fold=fold,fit_seconds=fit_time,predict_seconds=pred_time,internal_trees=model.booster_.num_trees()))
                    r.er.write_json(folder/"fit_audit.json",audit);parameters[f"{label}_{seed}_{fold}"]=dict(specified=params,native=payload["native"],preprocessing=info)
                metrics=r.er.metrics(y.iloc[vi],pb);details.append(dict(model=f"LGB_{label}",cv_seed=seed,model_seed=42,fold=fold,fit_seconds=fit_time,**metrics))
                for pid,truth,prob in zip(train.iloc[vi].PassengerId,y.iloc[vi],pb):oofs.append(dict(model=f"LGB_{label}",cv_seed=seed,fold=fold,PassengerId=int(pid),actual=int(truth),probability=float(prob),prediction=int(prob>.5)))
            elapsed=primary+perf_counter()-started
            r.er.write_json(OUT/"exp039_seed_time_budget.json",dict(actual_seconds=elapsed,limit_seconds=1800,estimated_remaining_seconds=np.mean(costs)*(len(unique)*4-len(costs)) if costs else None))
            if seed!=42:costs.append(perf_counter()-begin)
            print(f"LGB {label} CVseed{seed}: {np.mean([d['accuracy'] for d in details if d['model']==f'LGB_{label}' and d['cv_seed']==seed]):.9f}",flush=True)
            if elapsed>=1800:raise RuntimeError("実測累計30分。現在の追加CV条件を保存して停止")
    d,p=pd.DataFrame(details),pd.DataFrame(oofs)
    for label,source in aliases.items():
        d=pd.concat([d,d[d.model==f"LGB_{source}"].assign(model=f"LGB_{label}")]);p=pd.concat([p,p[p.model==f"LGB_{source}"].assign(model=f"LGB_{label}")])
    seeds=[];summary=[]
    for (model,seed),f in d.groupby(["model","cv_seed"],sort=False):
        probs=p[(p.model==model)&(p.cv_seed==seed)]
        seeds.append(dict(model=model,cv_seed=seed,mean_cv_accuracy=f.accuracy.mean(),fold_sd=f.accuracy.std(ddof=0),oof_log_loss=r.er.metrics(probs.actual,probs.probability)["log_loss"]))
    seeds=pd.DataFrame(seeds)
    for model,f in seeds.groupby("model",sort=False):
        base=f[f.cv_seed==42].mean_cv_accuracy.iloc[0];other=f[f.cv_seed!=42].mean_cv_accuracy.mean()
        summary.append(dict(model=model,all_seed_mean_cv=f.mean_cv_accuracy.mean(),between_seed_sd=f.mean_cv_accuracy.std(ddof=0),all_25_fold_sd=d[d.model==model].accuracy.std(ddof=0),
            min_seed_cv=f.mean_cv_accuracy.min(),max_seed_cv=f.mean_cv_accuracy.max(),seed42_cv=base,other4_seed_mean=other,seed42_minus_other4=base-other,mean_oof_log_loss=f.oof_log_loss.mean()))
    summary=pd.DataFrame(summary)
    # 比較元の再学習はしない。同じID・ラベル・分割を全シードで検査してから結合。
    oldp=r.read("exp032_seed_stability_oof.csv")
    for (model,seed),f in oldp.groupby(["model","cv_seed"]):
        for fold,(ti,vi) in enumerate(StratifiedKFold(n_splits=5,shuffle=True,random_state=int(seed)).split(train,y),1):
            a=f[f.fold==fold];assert a.PassengerId.tolist()==train.iloc[vi].PassengerId.tolist();np.testing.assert_array_equal(a.actual,y.iloc[vi])
    all_summary=pd.concat([summary,r.read("exp032_seed_stability_summary.csv")]);all_seeds=pd.concat([seeds,r.read("exp032_seed_stability_by_seed.csv")])
    for frame,suffix in [(d,"details"),(p,"oof"),(seeds,"by_seed"),(summary,"summary"),(all_summary,"comparison_summary"),(all_seeds,"comparison_by_seed")]:frame.to_csv(OUT/f"exp039_seed_stability_{suffix}.csv",index=False)
    r.er.write_json(OUT/"exp039_seed_stability_parameters.json",parameters)
    r.er.write_json(OUT/"exp039_seed_stability_timing.json",dict(wall_seconds=perf_counter()-started,actual_classifier_fits=len(audit),internal_trees=sum(x["internal_trees"] for x in audit),aliases=aliases,profile_seconds=profile,seed42_reused=True,reference_model_fits=0))
    fig,ax=plt.subplots(figsize=(13,6))
    for model,f in all_seeds.groupby("model"):ax.plot(f.cv_seed,f.mean_cv_accuracy,"o-",label=model)
    ax.set(xlabel="CV split seed (estimator seed42)",ylabel="Mean CV Accuracy",title="Same891 rows: already observed splits, not independent test");ax.legend(fontsize=8);r.er.save(fig,"exp039_seed_stability_accuracy")
    fig,ax=plt.subplots(figsize=(13,6));x=np.arange(len(all_summary));ax.bar(x,all_summary.all_seed_mean_cv,yerr=all_summary.between_seed_sd,label="5-seed mean +/- seed SD");ax.scatter(x,all_summary.seed42_cv,color="red",label="seed42")
    ax.set_xticks(x,all_summary.model,rotation=45);ax.legend();ax.set_ylabel("Accuracy");r.er.save(fig,"exp039_seed_stability_comparison")


def complementarity(candidates):
    refs={}
    frame=r.read("exp016_references_oof.csv")
    for label,cid in [("DT_Exp006","DT"),("RF_Exp012","RF")]:refs[label]=frame[frame.condition==cid]
    gb=json.loads((OUT/"exp026_final_candidates.json").read_text(encoding="utf-8"));frame=r.read("exp026_gradientboosting_oof.csv")
    for label in ["A","B"]:refs[f"GB_{label}"]=frame[frame.condition==gb[label]["metrics"]["condition"]]
    frame=r.read("exp032_final_candidates_oof.csv")
    for label in ["A","B","C","D"]:refs[f"XGB_{label}"]=frame[frame.candidate==label]
    results=[]
    for label,c in candidates.items():
        x=find_oof(pd.Series(c["metrics"]))
        for reference,raw in refs.items():
            other=raw.sort_values("PassengerId").reset_index(drop=True)
            for column in ["PassengerId","fold","actual"]:np.testing.assert_array_equal(x[column],other[column])
            cx=x.prediction==x.actual;co=other.prediction==other.actual
            results.append(dict(candidate=label,reference=reference,prediction_disagreement=(x.prediction!=other.prediction).mean(),reference_wrong_lgb_correct=int((~co&cx).sum()),
                reference_correct_lgb_wrong=int((co&~cx).sum()),both_wrong=int((~co&~cx).sum()),both_correct=int((co&cx).sum()),probability_correlation=np.corrcoef(x.probability,other.probability)[0,1]))
    pd.DataFrame(results).to_csv(OUT/"exp039_complementarity.csv",index=False)


def final_plots(candidates):
    frame=r.read("exp039_all_lightgbm_conditions.csv")
    fig,ax=plt.subplots(figsize=(10,6));ax.scatter(frame.total_nodes,frame.mean_validation_accuracy,alpha=.4,label="Evaluated conditions")
    ordered=frame.sort_values(["total_nodes","mean_validation_accuracy"],ascending=[True,False])
    frontier=ordered[ordered.mean_validation_accuracy>ordered.mean_validation_accuracy.cummax().shift(fill_value=-np.inf)]
    ax.plot(frontier.total_nodes,frontier.mean_validation_accuracy,"k--",label="Nodes / accuracy Pareto frontier")
    for label,c in candidates.items():
        row=c["metrics"];ax.scatter(row["total_nodes"],row["mean_validation_accuracy"],marker="*",s=180,label=f"Candidate{label}")
    ax.set(xlabel="5-Fold total nodes",ylabel="CV Accuracy",title="Fixed-CV exploration, not unknown performance");ax.legend();r.er.save(fig,"exp039_pareto")
    fig,ax=plt.subplots(figsize=(10,6));best=frame.groupby("experiment_number").mean_validation_accuracy.max()
    ax.plot(best.index,best,"o-",label="LightGBM experiment best")
    for name,value in [("RF/XGB",.848465256418304),("GB",.8529470843010483),("SoftVoting",.8507061703596761)]:ax.axhline(value,ls=":",label=name)
    ax.set(xlabel="Experiment",ylabel="CV Accuracy",title="LightGBM progression (repeated selection on same CV)");ax.legend();r.er.save(fig,"exp039_model_progression")
    labels=list(candidates);fig,axs=plt.subplots(1,3,figsize=(15,5))
    for ax,metric in zip(axs,["mean_validation_accuracy","std_validation_accuracy","total_nodes"]):
        ax.bar(labels,[candidates[k]["metrics"][metric] for k in labels]);ax.set(xlabel="Candidate",ylabel=metric)
    r.er.save(fig,"exp039_candidate_comparison")
    comp=r.read("exp039_complementarity.csv")
    for metric in ["prediction_disagreement","probability_correlation"]:
        r.heatmap(comp,"reference","candidate",metric,f"OOF complementarity: {metric}",f"exp039_{metric}")
    limits=r.read("exp034_lightgbm_leaf_diagnostics.csv").groupby("condition").mean(numeric_only=True)
    fig,axs=plt.subplots(1,2,figsize=(16,5))
    for ax,metric in zip(axs,["leaf_limit_fraction","depth_limit_fraction"]):
        ax.bar(limits.index,limits[metric]);ax.tick_params(axis="x",rotation=90);ax.set(ylabel="Fraction of actual trees reaching limit",title=metric)
    r.er.save(fig,"exp039_exp034_structure_limit_fractions")


def finalize():
    candidates=select_candidates();digest=hashlib.sha256((OUT/"exp039_final_candidates.json").read_bytes()).hexdigest()
    stability(candidates);assert hashlib.sha256((OUT/"exp039_final_candidates.json").read_bytes()).hexdigest()==digest
    complementarity(candidates);final_plots(candidates)
    main=[json.loads((OUT/f"{r.prefix(n)}_timing.json").read_text(encoding="utf-8")) for n in range(33,40)];seed=json.loads((OUT/"exp039_seed_stability_timing.json").read_text(encoding="utf-8"))
    totals=dict(main_fits=sum(t["actual_classifier_fits"] for t in main),main_internal_trees=sum(t["internal_trees"] for t in main),main_wall_seconds=sum(t["wall_seconds"] for t in main),
        seed_fits=seed["actual_classifier_fits"],seed_internal_trees=seed["internal_trees"],seed_wall_seconds=seed["wall_seconds"],verification_fits=0,
        main_reused_folds=sum(t["reused_folds"] for t in main),initial_10_fits_retrained=False,
        discarded_fits=[entry for t in main for entry in t.get("discarded_fits",[])],
        internal_trees_scope="successfully saved models; tree count of one discarded fit unavailable",
        profile_by_experiment={str(n):t.get("profile_seconds",{}) for n,t in zip(range(33,40),main)})
    assert totals["main_fits"]+totals["seed_fits"]<=1450;r.er.write_json(OUT/"exp039_batch_totals.json",totals)
    r.er.write_json(OUT/"exp039_final_quality_checks.json",dict(status="PASS",candidate_hash_unchanged=True,reference_splits_labels="exact",native_pickle_predictions="exact",csv_atol=1e-14,csv_rtol=1e-14,extra_verification_fits=0))
    print("FINALIZATION COMPLETE",flush=True)


if __name__=="__main__":finalize()
