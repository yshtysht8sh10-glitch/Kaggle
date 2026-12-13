"""Exp032の最終候補固定・別CV分割での補助評価・補完性診断。

追加シードの結果は候補の再選択に使わない。同じ891件であるため、
独立した未知性能の評価やモデル選択バイアスの解消を意味しない。
"""
from pathlib import Path
from itertools import product
from time import perf_counter
import sys
import json
import pickle
import hashlib
import subprocess
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import GradientBoostingClassifier
from threadpoolctl import threadpool_limits
import optimization_runner as r

OUT = r.er.OUTPUT


def collect():
    """全探索条件とExp017を比較。同一指定条件は最初の検証済み実験へ統合する。"""
    frames = []
    for n in range(27,33):
        table = r.read(f"{r.prefix(n)}_summary.csv")
        table["experiment_number"] = n
        table["implementation_sha"] = subprocess.check_output(["git","log","-1","--format=%H","--",f"001_Titanic/models/XGBoost/experiment_{ {27:'learning_rate_n_estimators',28:'tree_structure',29:'sampling',30:'regularization',31:'gamma',32:'grid_search'}[n] }.py"],text=True).strip()
        # Exp032の実装コミット前に実行する場合、最終記録時に確定SHAを補う。
        if not table.implementation_sha.iloc[0]:
            table["implementation_sha"] = "pending_current_implementation_commit"
        frames.append(table)
    old = r.read("exp017_xgboost_summary.csv")
    for order,row in enumerate(old.to_dict("records")):
        models = [r.load(OUT/f"exp017_xgboost/models/{row['condition']}_outer_fold{fold}.pkl") for fold in range(1,6)]
        trees = [t for m in models for t in r.tree_records(m["model"])[0]]
        row.update(parameter_key=r.key(models[0]["params"]),total_nodes=sum(t["nodes"] for t in trees),
                   total_leaves=sum(t["leaves"] for t in trees),mean_tree_depth=np.mean([t["depth"] for t in trees]),
                   order=order,experiment_number=17,implementation_sha=subprocess.check_output(
                       ["git","log","-1","--format=%H","--","001_Titanic/models/XGBoost/experiment_baseline.py"],text=True).strip())
        row.update(r.effective(models[0]["params"]))
        frames.append(pd.DataFrame([row]))
    allrows = pd.concat(frames,ignore_index=True)
    allrows["source_order"] = np.arange(len(allrows))
    # 総ノード・SD・木数で同率決定、最終的には実験番号・候補順で固定。
    allrows = allrows.sort_values(["mean_validation_accuracy","total_nodes","std_validation_accuracy","n_estimators","experiment_number","order"],
                                  ascending=[False,True,True,True,True,True])
    unique = allrows.drop_duplicates("parameter_key").copy()
    allrows.to_csv(OUT/"exp032_all_xgboost_conditions.csv",index=False)
    unique.to_csv(OUT/"exp032_unique_xgboost_conditions.csv",index=False)
    return unique


def find_oof(row):
    name = f"exp{int(row.experiment_number):03d}_xgboost"
    table = r.read(f"{name}_oof.csv")
    return table[table.condition==row.condition].sort_values("PassengerId").reset_index(drop=True)


def candidate_selection():
    frame = collect()
    best = frame.iloc[0]
    near = frame[frame.mean_validation_accuracy >= best.mean_validation_accuracy-.002]
    choices = {
        "A": best,
        "B": near.sort_values(["total_nodes","std_validation_accuracy","n_estimators","source_order"]).iloc[0],
        "C": near.sort_values(["std_validation_accuracy","total_nodes","n_estimators","source_order"]).iloc[0],
        "D": frame.sort_values(["oof_log_loss","total_nodes","std_validation_accuracy","source_order"]).iloc[0],
    }
    path = OUT/"exp032_final_candidates.json"
    assert not path.exists(),"候補は追加シードを見る前に一度だけ固定する"
    candidates = {}
    oofs = []
    for label,row in choices.items():
        p = json.loads(row.parameter_key)
        name = f"exp{int(row.experiment_number):03d}_xgboost"
        pars = json.loads((OUT/f"{name}_parameters.json").read_text(encoding="utf-8"))["parameters_by_fold"]
        candidates[label] = dict(purpose={"A":"CV Accuracy","B":"minimum nodes within 0.2pt","C":"minimum Fold SD within 0.2pt","D":"OOF Log Loss"}[label],
                                 parameters=p,effective_by_fold={str(f):pars[f"{row.condition}_{f}"]["resolved"] for f in range(1,6)},
                                 metrics=row.to_dict(),oof_path=str(OUT/"exp032_final_candidates_oof.csv"))
        oof = find_oof(row)
        oof["candidate"] = label
        oofs.append(oof)
    r.er.write_json(path,dict(selection_before_additional_seeds=True,candidates=candidates,
                             duplicates={a:b for a,b in product(choices,choices) if a<b and choices[a].parameter_key==choices[b].parameter_key}))
    pd.concat(oofs).to_csv(OUT/"exp032_final_candidates_oof.csv",index=False)
    return candidates


def reference_oof(label):
    if label=="RF_Exp012":
        frame = r.read("exp016_references_oof.csv")
        return frame[frame.condition=="RF"].sort_values("PassengerId").reset_index(drop=True)
    letter = label[-1]
    data = json.loads((OUT/"exp026_final_candidates.json").read_text(encoding="utf-8"))[letter]
    frame = r.read("exp026_gradientboosting_oof.csv")
    return frame[frame.condition==data["metrics"]["condition"]].sort_values("PassengerId").reset_index(drop=True)


def specs(candidates):
    result = []
    for label,c in candidates.items():
        row = pd.Series(c["metrics"])
        result.append(dict(name=f"XGB_{label}",kind="XGBoost",params=c["parameters"],oof=find_oof(row)))
    rf = r.er.factory("RandomForest")
    result.append(dict(name="RF_Exp012",kind="RandomForest",params=r.er.clean(rf.get_params()),oof=reference_oof("RF_Exp012")))
    gb = json.loads((OUT/"exp026_final_candidates.json").read_text(encoding="utf-8"))
    for letter in ["A","B"]:
        result.append(dict(name=f"GB_Exp026_{letter}",kind="GradientBoosting",params=gb[letter]["parameters"],oof=reference_oof(f"GB_Exp026_{letter}")))
    # 比較元のシード42も、保存モデルと現在の前処理で再予測してから利用する。
    train,y,splits=r.er.data()
    reference_checks=[]
    for spec in result:
        if spec["kind"]=="XGBoost":continue
        for fold,(ti,vi) in enumerate(splits,1):
            a,b,info=r.er.prepare(train.iloc[ti],train.iloc[vi])
            if spec["kind"]=="RandomForest":
                path=OUT/f"exp016_references/models/RF_outer_fold{fold}.pkl"
            else:
                cid=gb[spec["name"][-1]]["metrics"]["condition"]
                path=OUT/f"exp026_gradientboosting/models/{cid}_fold{fold}.pkl"
            payload=r.load(path)
            assert r.er.clean(payload["model"].get_params())==spec["params"]
            with threadpool_limits(limits=1):probability=payload["model"].predict_proba(b)[:,1]
            saved=spec["oof"].set_index("PassengerId").loc[train.iloc[vi].PassengerId]
            assert saved.fold.eq(fold).all()
            np.testing.assert_array_equal(saved.actual,y.iloc[vi])
            np.testing.assert_allclose(saved.probability,probability,atol=1e-14,rtol=1e-14)
            old_info=payload.get("preprocessing",payload.get("signature",{}).get("preprocessing"))
            assert old_info==info
            reference_checks.append(dict(model=spec["name"],fold=fold,status="PASS"))
    r.er.write_json(OUT/"exp032_reference_reprediction.json",dict(status="PASS",checks=reference_checks,extra_fits=0))
    return result


def stability(candidates):
    started = perf_counter()
    folder = OUT/"exp032_seed_stability"
    assert not folder.exists(),"追加検証成果物を上書きしない"
    (folder/"models").mkdir(parents=True)
    train,y,_ = r.er.data()
    allspecs = specs(candidates)
    distinct = {}
    aliases = {}
    for spec in allspecs:
        identity = spec["kind"]+r.key(spec["params"])
        if identity in distinct:
            aliases[spec["name"]] = distinct[identity]["name"]
        else:
            distinct[identity] = spec
    detail, oofs, audit, parameters = [], [], [], {}
    primary_seconds = sum(json.loads((OUT/f"{r.prefix(n)}_timing.json").read_text(encoding="utf-8"))["wall_seconds"] for n in range(27,33))
    costs = []
    for model_index,spec in enumerate(distinct.values()):
        for seed in [42,43,44,45,46]:
            splits = list(StratifiedKFold(n_splits=5,shuffle=True,random_state=seed).split(train,y))
            begin = perf_counter()
            # シード42は既存OOFを再利用する。その他のシードでの結果を探索には戻さない。
            if seed!=42:
                remaining = (len(distinct)-model_index)*4-(seed-43)
                estimate = primary_seconds+perf_counter()-started+(max(costs[-4:]) if costs else 0)*remaining
                r.er.write_json(OUT/"exp032_seed_time_budget.json",dict(primary_seconds=primary_seconds,stability_seconds=perf_counter()-started,
                                forecast_seconds=estimate,limit_seconds=1800))
                if estimate>1800:
                    raise RuntimeError("累計30分超の見込み。追加CVの新条件へ進まず停止。")
            for fold,(ti,vi) in enumerate(splits,1):
                a,b,info = r.er.prepare(train.iloc[ti],train.iloc[vi])
                if seed==42:
                    ref = spec["oof"]
                    p = ref.set_index("PassengerId").loc[train.iloc[vi].PassengerId]
                    assert p.fold.eq(fold).all()
                    np.testing.assert_array_equal(p.actual,y.iloc[vi])
                    probability = p.probability.to_numpy()
                    fit_time = 0
                    effective = "reused verified seed42"
                else:
                    factory = {"XGBoost":r.XGBClassifier,"RandomForest":type(r.er.factory("RandomForest")),"GradientBoosting":GradientBoostingClassifier}[spec["kind"]]
                    model = factory(**r.restore(spec["params"]))
                    assert r.er.clean(model.get_params())==spec["params"]
                    assert model.get_params()["random_state"]==42
                    with threadpool_limits(limits=1):
                        start=perf_counter();model.fit(a,y.iloc[ti]);fit_time=perf_counter()-start
                        probability=model.predict_proba(b)[:,1]
                    trees = r.tree_records(model)[0] if spec["kind"]=="XGBoost" else r.er.structure(model,spec["kind"])
                    effective = json.loads(model.get_booster().save_config()) if spec["kind"]=="XGBoost" else spec["params"]
                    payload = dict(model=model,preprocessing=info,probability=probability,params=spec["params"],resolved=effective)
                    path=folder/"models"/f"{spec['name']}_seed{seed}_fold{fold}.pkl"
                    with path.open("xb") as f:pickle.dump(payload,f,protocol=5)
                    saved=r.load(path)
                    with threadpool_limits(limits=1):
                        np.testing.assert_array_equal(saved["model"].predict_proba(b)[:,1],probability)
                    audit.append(dict(model=spec["name"],cv_seed=seed,fold=fold,fit_seconds=fit_time,internal_trees=len(trees)))
                    r.er.write_json(folder/"fit_audit.json",audit)
                metrics=r.er.metrics(y.iloc[vi],probability)
                detail.append(dict(model=spec["name"],cv_seed=seed,model_seed=42,fold=fold,fit_seconds=fit_time,**metrics))
                for pid,truth,prob in zip(train.iloc[vi].PassengerId,y.iloc[vi],probability):
                    oofs.append(dict(model=spec["name"],cv_seed=seed,fold=fold,PassengerId=int(pid),actual=int(truth),probability=float(prob),prediction=int(prob>.5)))
                parameters[f"{spec['name']}_{seed}_{fold}"]=dict(specified=spec["params"],resolved=effective,preprocessing=info)
            if seed!=42:costs.append(perf_counter()-begin)
            print(f"Stability {spec['name']} CVseed{seed}: {np.mean([x['accuracy'] for x in detail if x['model']==spec['name'] and x['cv_seed']==seed]):.9f}",flush=True)
    # 候補が同一なら、その結果を参照する別名として明示し、重複fitしない。
    d,p=pd.DataFrame(detail),pd.DataFrame(oofs)
    for alias,source in aliases.items():
        d=pd.concat([d,d[d.model==source].assign(model=alias)],ignore_index=True)
        p=pd.concat([p,p[p.model==source].assign(model=alias)],ignore_index=True)
    seed_summary=[];summary=[]
    for (model,seed),f in d.groupby(["model","cv_seed"],sort=False):
        probs=p[(p.model==model)&(p.cv_seed==seed)]
        seed_summary.append(dict(model=model,cv_seed=seed,mean_cv_accuracy=f.accuracy.mean(),fold_sd=f.accuracy.std(ddof=0),
                                 oof_log_loss=r.er.metrics(probs.actual,probs.probability)["log_loss"]))
    seeds=pd.DataFrame(seed_summary)
    for model,f in seeds.groupby("model",sort=False):
        base=f[f.cv_seed==42].mean_cv_accuracy.iloc[0]
        others=f[f.cv_seed!=42].mean_cv_accuracy.mean()
        summary.append(dict(model=model,all_seed_mean_cv=f.mean_cv_accuracy.mean(),between_seed_sd=f.mean_cv_accuracy.std(ddof=0),
                            all_25_fold_sd=d[d.model==model].accuracy.std(ddof=0),min_seed_cv=f.mean_cv_accuracy.min(),max_seed_cv=f.mean_cv_accuracy.max(),
                            seed42_cv=base,other4_seed_mean=others,seed42_minus_other4=base-others,mean_oof_log_loss=f.oof_log_loss.mean()))
    summary=pd.DataFrame(summary)
    for frame,suffix in [(d,"details"),(seeds,"by_seed"),(summary,"summary"),(p,"oof")]:
        frame.to_csv(OUT/f"exp032_seed_stability_{suffix}.csv",index=False)
    r.er.write_json(OUT/"exp032_seed_stability_parameters.json",parameters)
    r.er.write_json(OUT/"exp032_seed_stability_timing.json",dict(wall_seconds=perf_counter()-started,actual_classifier_fits=len(audit),
                       internal_trees=sum(x["internal_trees"] for x in audit),seed42_reused=True,aliases=aliases,
                       scope="CV split seeds only; estimator random_state always42; no seed-based model selection"))
    assert len(audit)<=140
    fig,ax=plt.subplots(figsize=(12,6))
    for model,f in seeds.groupby("model",sort=False):ax.plot(f.cv_seed,f.mean_cv_accuracy,"o-",label=model)
    ax.set(xlabel="CV split seed (estimator seed42)",ylabel="Mean 5-Fold Accuracy",title="Additional seeds: diagnostic, not independent test");ax.legend()
    r.er.save(fig,"exp032_seed_stability_accuracy")
    fig,ax=plt.subplots(figsize=(12,6));x=np.arange(len(summary))
    ax.bar(x,summary.all_seed_mean_cv,yerr=summary.between_seed_sd,label="5 seed mean +/- between-seed SD")
    ax.scatter(x,summary.seed42_cv,color="red",label="Selection split seed42")
    ax.set_xticks(x,summary.model,rotation=30);ax.set(ylabel="Accuracy",title="Seed42 versus other splits");ax.legend();r.er.save(fig,"exp032_seed_stability_comparison")
    return summary


def complementarity(candidates):
    rows=[]
    for label,candidate in candidates.items():
        x=find_oof(pd.Series(candidate["metrics"]))
        for reference in ["RF_Exp012","GB_Exp026_A","GB_Exp026_B"]:
            other=reference_oof(reference)
            np.testing.assert_array_equal(x.PassengerId,other.PassengerId)
            np.testing.assert_array_equal(x.fold,other.fold)
            np.testing.assert_array_equal(x.actual,other.actual)
            cx=x.prediction==x.actual;co=other.prediction==other.actual
            rows.append(dict(candidate=label,reference=reference,prediction_disagreement=(x.prediction!=other.prediction).mean(),
                             reference_wrong_xgb_correct=int((~co&cx).sum()),reference_correct_xgb_wrong=int((co&~cx).sum()),
                             both_wrong=int((~co&~cx).sum()),probability_correlation=np.corrcoef(x.probability,other.probability)[0,1]))
    frame=pd.DataFrame(rows);frame.to_csv(OUT/"exp032_complementarity.csv",index=False)
    return frame


def final_plots(candidates):
    frame=r.read("exp032_unique_xgboost_conditions.csv")
    fig,ax=plt.subplots(figsize=(10,6));ax.scatter(frame.total_nodes,frame.mean_validation_accuracy,alpha=.5,label="Evaluated conditions")
    for label,c in candidates.items():
        row=c["metrics"];ax.scatter(row["total_nodes"],row["mean_validation_accuracy"],s=100,label=f"Candidate {label}")
    # パレート境界：これより少ないノードの条件に精度で上回られる点を除く。
    ascending=frame.sort_values(["total_nodes","mean_validation_accuracy"],ascending=[True,False])
    pareto=ascending[ascending.mean_validation_accuracy>ascending.mean_validation_accuracy.cummax().shift(fill_value=-np.inf)]
    ax.plot(pareto.total_nodes,pareto.mean_validation_accuracy,"k--",label="Accuracy/nodes Pareto frontier")
    ax.set(xlabel="Total nodes across5 Folds",ylabel="CV Accuracy",title="Fixed-CV exploration; not independent performance");ax.legend();r.er.save(fig,"exp032_pareto")
    fig,ax=plt.subplots(figsize=(10,6))
    bests=frame.groupby("experiment_number").mean_validation_accuracy.max()
    ax.plot(bests.index,bests,"o-",label="XGBoost experiment best")
    for label,value in [("RF Exp012",.8484652564183038),("GB Exp026",.8529470843010483),("Soft Voting Exp020",.8507061703596761)]:
        ax.axhline(value,ls=":",label=label)
    ax.set(xlabel="Experiment",ylabel="CV Accuracy",title="Repeated selection on the same split");ax.legend();r.er.save(fig,"exp032_model_progression")


def verify_final():
    """追加CVのOOFを保存モデルから独立照合。学習回数は増やさない。"""
    train,y,_=r.er.data()
    d=r.read("exp032_seed_stability_details.csv")
    p=r.read("exp032_seed_stability_oof.csv")
    seeds=r.read("exp032_seed_stability_by_seed.csv")
    checks=[]
    for (name,seed),frame in p.groupby(["model","cv_seed"],sort=False):
        assert len(frame)==891 and not frame.PassengerId.duplicated().any()
        splits=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=int(seed)).split(train,y))
        values=[]
        aliases=json.loads((OUT/"exp032_seed_stability_timing.json").read_text(encoding="utf-8"))["aliases"]
        canonical=aliases.get(name,name)
        for fold,(ti,vi) in enumerate(splits,1):
            rows=frame[frame.fold==fold]
            assert rows.PassengerId.tolist()==train.iloc[vi].PassengerId.tolist()
            np.testing.assert_array_equal(rows.actual,y.iloc[vi])
            if seed!=42:
                a,b,info=r.er.prepare(train.iloc[ti],train.iloc[vi])
                payload=r.load(OUT/f"exp032_seed_stability/models/{canonical}_seed{seed}_fold{fold}.pkl")
                assert payload["preprocessing"]==info and payload["model"].get_params()["random_state"]==42
                with threadpool_limits(limits=1):prob=payload["model"].predict_proba(b)[:,1]
                np.testing.assert_array_equal(prob,payload["probability"])
                np.testing.assert_allclose(prob,rows.probability,atol=1e-14,rtol=1e-14)
            metrics=r.er.metrics(rows.actual,rows.probability)
            recorded=d[(d.model==name)&(d.cv_seed==seed)&(d.fold==fold)].iloc[0]
            for key,value in metrics.items():np.testing.assert_allclose(recorded[key],value,atol=1e-14,rtol=1e-14)
            values.append(metrics["accuracy"])
            checks.append(dict(model=name,cv_seed=int(seed),fold=fold,status="PASS"))
        recorded=seeds[(seeds.model==name)&(seeds.cv_seed==seed)].iloc[0]
        np.testing.assert_allclose(recorded.mean_cv_accuracy,np.mean(values),atol=1e-14,rtol=1e-14)
        np.testing.assert_allclose(recorded.fold_sd,np.std(values,ddof=0),atol=1e-14,rtol=1e-14)
    totals=json.loads((OUT/"exp032_batch_totals.json").read_text(encoding="utf-8"))
    assert totals["main_fits"]+totals["seed_fits"]<=1115
    r.er.write_json(OUT/"exp032_final_quality_checks.json",dict(status="PASS",checks=checks,extra_fits=0,
                       independent_reprediction="exact native arrays; CSV1e-14",candidate_selection="fixed before extra CV",fit_budget="PASS"))


def finalize():
    candidates=candidate_selection()
    candidate_hash=hashlib.sha256((OUT/"exp032_final_candidates.json").read_bytes()).hexdigest()
    stability(candidates)
    assert hashlib.sha256((OUT/"exp032_final_candidates.json").read_bytes()).hexdigest()==candidate_hash
    complementarity(candidates)
    final_plots(candidates)
    timing=[json.loads((OUT/f"{r.prefix(n)}_timing.json").read_text(encoding="utf-8")) for n in range(27,33)]
    seed=json.loads((OUT/"exp032_seed_stability_timing.json").read_text(encoding="utf-8"))
    r.er.write_json(OUT/"exp032_batch_totals.json",dict(main_fits=sum(x["actual_classifier_fits"] for x in timing),
                       main_internal_trees=sum(x["internal_trees"] for x in timing),main_wall_seconds=sum(x["wall_seconds"] for x in timing),
                       seed_fits=seed["actual_classifier_fits"],seed_internal_trees=seed["internal_trees"],seed_wall_seconds=seed["wall_seconds"],
                       main_reused_folds=sum(x["reused_folds"] for x in timing),verification_fits=0,fit_limit=1115))
    verify_final()
    print("FINALIZATION COMPLETE",flush=True)


if __name__=="__main__":
    finalize()
