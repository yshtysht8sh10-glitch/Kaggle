"""Exp022〜026の明示的CV処理。既存runnerは変更せず、評価・前処理を再利用する。"""
from pathlib import Path
from time import perf_counter
from itertools import product
from collections import Counter
import sys
import json
import pickle
import hashlib
import math

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ensemble_runner as er
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier
from threadpoolctl import threadpool_limits

SEARCH = {22: ("max_depth", [1,2,3,4,5,6,7,8,10]),
          23: ("min_samples_leaf", [1,2,3,4,5,7,10,15,20,30]),
          24: ("subsample", [.4,.5,.6,.7,.8,.9,1.0]),
          25: ("max_features", [1,2,3,4,5,6,None])}
PREFIX = lambda number: f"exp{number:03d}_gradientboosting"
PARAMS = ["n_estimators","learning_rate","max_depth","min_samples_leaf","subsample","max_features"]


def read(name):
    return pd.read_csv(er.OUTPUT / name, float_precision="round_trip")


def key(params):
    return json.dumps(er.clean(params), sort_keys=True, separators=(",", ":"))


def digest_tree(tree):
    state=tree.tree_.__getstate__(); h=hashlib.sha256()
    for name in ["nodes","values"]: h.update(state[name].tobytes())
    return h.hexdigest()


def ranked(frame):
    # 順位は丸めない。最後は事前の候補列挙順で決定し、再実行でも変わらない。
    return frame.sort_values(["mean_validation_accuracy","total_nodes","std_validation_accuracy","n_estimators","order"],
                             ascending=[False,True,True,True,True]).reset_index(drop=True)


def select(frame):
    order=ranked(frame); best=order.iloc[0]
    balanced=order[order.mean_validation_accuracy >= best.mean_validation_accuracy-.002].sort_values(
        ["total_nodes","std_validation_accuracy","n_estimators","order"]).iloc[0]
    return order,best,balanced


def previous(number):
    if number==22:
        report=json.loads((er.OUTPUT/"exp021_gradientboosting_verification.json").read_text(encoding="utf-8"))
        cid=report["best"]["condition"]
        data=json.loads((er.OUTPUT/"exp021_gradientboosting_parameters.json").read_text(encoding="utf-8"))
        return "exp021_gradientboosting",cid,data["parameters_by_fold"][f"{cid}_1"]
    data=json.loads((er.OUTPUT/f"{PREFIX(number-1)}_selection.json").read_text(encoding="utf-8"))
    return PREFIX(number-1),data["best"]["condition"],data["best_parameters"]


def grid_candidates(base, tables):
    """Exp026の候補生成規則を実行前に固定。結果を見た任意の追加・削除は禁止。"""
    pairs=ranked(tables[21]).head(3)[["n_estimators","learning_rate"]].to_records(index=False).tolist()
    assert (base["n_estimators"],base["learning_rate"]) in pairs
    choices={}
    for num,name in [(22,"max_depth"),(23,"min_samples_leaf"),(24,"subsample")]:
        choices[name]=[json.loads(value)[name] for value in ranked(tables[num]).head(2).parameter_key]
        assert base[name] in choices[name]
    # Noneと6は実効6候補としてまとめる。同効率グループは現在の設定表現を優先。
    table=ranked(tables[25]); effective=[]; groups={}
    for row in table.itertuples():
        value=json.loads(row.parameter_key)["max_features"]; count=6 if value is None else value
        if count not in groups: groups[count]=[]; effective.append(count)
        groups[count].append(value)
    values=[]
    for count in effective[:2]:
        members=groups[count]
        values.append(base["max_features"] if base["max_features"] in members else members[0])
    choices["max_features"]=values
    result=[]
    for pair,depth,leaf,subsample,features in product(pairs,choices["max_depth"],choices["min_samples_leaf"],choices["subsample"],values):
        params=dict(base);params.update(n_estimators=int(pair[0]),learning_rate=float(pair[1]),max_depth=depth,
            min_samples_leaf=leaf,subsample=subsample,max_features=features)
        result.append(params)
    assert len(result)<=48 and key(base) in [key(p) for p in result]
    return result,{"pairs":pairs,"choices":choices}


def local_candidates(base):
    # 四捨五入（0.5は切上げ）、最低1本。丸め重複は固定順のまま除く。
    numbers=list(dict.fromkeys(max(1,math.floor(base["n_estimators"]*m+.5)) for m in [.5,.75,1,1.25,1.5]))
    result=[]
    for n,rate in product(numbers,[base["learning_rate"]*m for m in [.5,1,1.5]]):
        p=dict(base);p.update(n_estimators=n,learning_rate=rate);result.append(p)
    return result


def run(number):
    started=perf_counter();prefix=PREFIX(number);folder=er.OUTPUT/prefix
    if folder.exists():raise FileExistsError(f"既存成果物を保持: {folder}")
    (folder/"models").mkdir(parents=True)
    prev_prefix,prev_id,base=previous(number)
    assert len(base)==20 and base["n_iter_no_change"] is None and not base["warm_start"]
    original=json.loads((er.OUTPUT/"exp021_gradientboosting_parameters.json").read_text(encoding="utf-8"))["environment"]
    env=er.environment()
    assert all(env["versions"][p]==v for p,v in original["versions"].items())
    if number<26:
        name,values=SEARCH[number];configs=[]
        for value in values:
            p=dict(base);p[name]=value;configs.append(p)
        candidate_rule={"target":name,"values":values}
    else:
        tables={i:read(f"{PREFIX(i)}_summary.csv") for i in range(21,26)}
        # Exp021には今回の共通キー/順序を補う。値自体は変えない。
        tables[21]["order"]=range(len(tables[21]))
        configs,candidate_rule=grid_candidates(base,tables)
    er.write_json(er.OUTPUT/f"{prefix}_candidate_rules.json",{"base":base,"rules":candidate_rule,"grid_parameters":configs})
    train,y,splits=er.data();details=[];oof=[];curves=[];importance=[];structures=[];leaves=[];preprocessing={};parameters={};audit=[];repro=[];aliases=[]
    index={}; condition_costs=[]
    previous_d=read(f"{prev_prefix}_details.csv");previous_oof=read(f"{prev_prefix}_oof.csv")
    previous_pre_path=er.OUTPUT/f"{prev_prefix}_preprocessing.json"
    if previous_pre_path.exists(): previous_pre=json.loads(previous_pre_path.read_text(encoding="utf-8"))
    else: previous_pre=json.loads((er.OUTPUT/f"{prev_prefix}_parameters.json").read_text(encoding="utf-8"))["preprocessing"]
    # 基準条件を先に実行し、照合失敗時は新しい条件へ進まない。
    base_index=next(i for i,p in enumerate(configs) if key(p)==key(base))
    execution=[base_index]+[i for i in range(len(configs)) if i!=base_index]
    for ix in execution:
        _condition(number,configs[ix],ix,"grid" if number==26 else "single",base,prev_prefix,prev_id,
            previous_d,previous_oof,previous_pre,train,y,splits,folder,details,oof,curves,importance,structures,leaves,
            preprocessing,parameters,audit,repro,index,aliases,started,condition_costs,len(configs)-len(index))
    d,p,s=_frames(details,oof)
    grid_best=select(s)[1];grid_params=parameters[f"{grid_best.condition}_1"]
    grid_unique=len(index)
    if number==26:
        local=local_candidates(grid_params)
        er.write_json(er.OUTPUT/f"{prefix}_local_rules.json",{"grid_best":grid_params,"rounding":"floor(x+0.5), min1; fixed order dedup", "local_parameters":local})
        for i,params in enumerate(local,len(configs)):
            _condition(number,params,i,"local",base,prev_prefix,prev_id,previous_d,previous_oof,previous_pre,
                train,y,splits,folder,details,oof,curves,importance,structures,leaves,preprocessing,parameters,
                audit,repro,index,aliases,started,condition_costs,len(local)-(i-len(configs)))
        d,p,s=_frames(details,oof)
    s,best,balanced=select(s)
    for frame,suffix in [(d,"details"),(p,"oof"),(s,"summary"),(s.head(10),"top10"),(pd.DataFrame(curves),"learning_curves"),
        (pd.DataFrame(importance),"importance"),(pd.DataFrame(structures),"structure"),(pd.DataFrame(leaves),"leaf_samples")]:
        frame.to_csv(er.OUTPUT/f"{prefix}_{suffix}.csv",index=False)
    er.write_json(er.OUTPUT/f"{prefix}_parameters.json",{"environment":env,"parameters_by_fold":parameters,"preprocessing":preprocessing,
        "cv":{"n_splits":5,"shuffle":True,"random_state":42},"ddof":0,"probability_threshold":">0.5; tie0"})
    er.write_json(er.OUTPUT/f"{prefix}_preprocessing.json",preprocessing)
    er.write_json(er.OUTPUT/f"{prefix}_reproduction.json",{"status":"PASS","checks":repro,"atol":1e-14,"rtol":1e-14,
        "integer_labels_params_preprocessing_tree_structure":"exact","float_reason":"float64 CSV roundtrip only"})
    selection={"best":best.to_dict(),"balanced":balanced.to_dict(),"best_parameters":parameters[f"{best.condition}_1"],
        "balanced_parameters":parameters[f"{balanced.condition}_1"],"grid_best":grid_best.to_dict(),"aliases":aliases,
        "grid_unique_conditions":grid_unique,"unique_conditions":len(index)}
    er.write_json(er.OUTPUT/f"{prefix}_selection.json",selection)
    draw(number,d,s,pd.DataFrame(curves),pd.DataFrame(importance))
    diagnostic_plots(number)
    elapsed=perf_counter()-started
    er.write_json(er.OUTPUT/f"{prefix}_timing.json",{"wall_seconds":elapsed,"actual_classifier_fits":len(audit),
        "internal_trees":sum(x["tree_count"] for x in audit),"total_fit_seconds":sum(x["fit_seconds"] for x in audit),
        "grid_unique_conditions":grid_unique,"unique_conditions":len(index),"aliases":aliases,"additional_verification_fits":0})
    print(f"Exp{number}: best {best.condition} CV={best.mean_validation_accuracy:.9f} params={selection['best_parameters']}",flush=True)


def _condition(number,params,order,phase,base,prev_prefix,prev_id,old_d,old_p,old_pre,train,y,splits,folder,
               details,oof,curves,importance,structures,leaves,preprocessing,parameters,audit,repro,index,aliases,
               started,costs,remaining):
    prefix=PREFIX(number);signature=key(params);cid=f"c{order:03d}"
    if signature in index:
        aliases.append({"condition":cid,"reuse_condition":index[signature],"phase":phase,"parameters":params});return
    # 主実験の累計見積りを新条件のfit前に確認する。範囲縮小で回避しない。
    completed=sum(json.loads(p.read_text(encoding="utf-8"))["wall_seconds"] for p in er.OUTPUT.glob("exp0[2][2-5]_gradientboosting_timing.json")
                  if int(p.name[3:6])<number)
    elapsed=perf_counter()-started
    recent=max(costs[-3:]) if costs else 0
    # 後続実験も含む主条件上限で保守的に見積る。単一実験だけの時間にしない。
    future={22:87,23:77,24:70,25:63,26:0}[number]
    estimate=completed+elapsed+recent*(remaining+future)
    er.write_json(er.OUTPUT/f"{prefix}_time_budget.json",{"completed_prior_seconds":completed,"current_seconds":elapsed,
        "forecast_seconds":estimate,"remaining_current_conditions":remaining,"limit_seconds":1800})
    if completed+elapsed>1800 or estimate>1800:
        raise RuntimeError("30分を超える見込みのため新条件へ着手せず停止。完了済みモデル/監査は保持。")
    begin=perf_counter();index[signature]=cid
    for fold,(ti,vi) in enumerate(splits,1):
        a,b,info=er.prepare(train.iloc[ti],train.iloc[vi])
        model=GradientBoostingClassifier(**params);assert er.clean(model.get_params())==params
        with threadpool_limits(limits=1):
            start=perf_counter();model.fit(a,y.iloc[ti]);fit_seconds=perf_counter()-start
            start=perf_counter();pb=model.predict_proba(b)[:,1];pred_seconds=perf_counter()-start
            pa=model.predict_proba(a)[:,1]
            stages=er.stage_curves(model,"GradientBoosting",a,b,y.iloc[ti],y.iloc[vi])
        assert model.classes_.tolist()==[0,1] and len(model.estimators_)==params["n_estimators"]
        assert np.isfinite(pb).all() and ((pb>=0)&(pb<=1)).all()
        ma,mb=er.metrics(y.iloc[ti],pa),er.metrics(y.iloc[vi],pb)
        trees=er.structure(model,"GradientBoosting"); roots=Counter(); samples=Counter()
        for i,t in enumerate(model.estimators_[:,0]):
            root=t.tree_.feature[0];roots[er.BASE[root] if root>=0 else "Leaf"]+=1
            samples.update(map(int,t.tree_.n_node_samples[t.tree_.children_left==-1]))
            structures.append(dict(condition=cid,fold=fold,root_feature=er.BASE[root] if root>=0 else "Leaf",**trees[i]))
        for count,frequency in sorted(samples.items()):leaves.append(dict(condition=cid,fold=fold,leaf_sample_count=count,leaf_frequency=frequency))
        row={"experiment":str(number).zfill(3),"model":"GradientBoosting","condition":cid,"role":phase,"order":order,
            "parameter_key":signature,"fold":fold,"train_count":len(a),"validation_count":len(b),
            "train_accuracy":ma["accuracy"],"fit_seconds":fit_seconds,"predict_seconds":pred_seconds,
            "model_bytes":len(pickle.dumps(model,protocol=5)),"tree_count":len(trees),"total_nodes":sum(t["nodes"] for t in trees),
            **{f"mean_tree_{k}":np.mean([t[k] for t in trees]) for k in ["depth","nodes","leaves"]},
            **{k:params[k] for k in PARAMS},**{f"validation_{k}":v for k,v in mb.items()}}
        details.append(row)
        for pid,truth,prob in zip(train.iloc[vi].PassengerId,y.iloc[vi],pb):
            oof.append(dict(condition=cid,fold=fold,PassengerId=int(pid),actual=int(truth),probability=float(prob),prediction=int(prob>.5)))
        for stage in stages:curves.append(dict(condition=cid,fold=fold,accuracy_gap=stage["train_accuracy"]-stage["validation_accuracy"],**stage))
        for feature,value in zip(er.BASE,model.feature_importances_):importance.append(dict(condition=cid,fold=fold,feature=feature,importance=float(value)))
        preprocessing[f"{cid}_{fold}"]=info;parameters[f"{cid}_{fold}"]=params
        payload={"model":model,"params":params,"preprocessing":info,"train_proba":pa,"valid_proba":pb}
        with (folder/"models"/f"{cid}_fold{fold}.pkl").open("xb") as f:pickle.dump(payload,f,protocol=5)
        audit.append(dict(condition=cid,fold=fold,fit_seconds=fit_seconds,tree_count=len(trees),status="completed"))
        er.write_json(folder/"fit_audit.json",audit)
        if signature==key(base):
            old=old_d[(old_d.condition==prev_id)&(old_d.fold==fold)].iloc[0]
            for col in ["train_accuracy","validation_accuracy"]:np.testing.assert_allclose(row[col],old[col],atol=1e-14,rtol=1e-14)
            old=old_p[(old_p.condition==prev_id)&(old_p.fold==fold)]
            assert old.PassengerId.tolist()==train.iloc[vi].PassengerId.tolist()
            np.testing.assert_array_equal(old.actual,y.iloc[vi]);np.testing.assert_array_equal(old.prediction,pb>.5)
            np.testing.assert_allclose(old.probability,pb,atol=1e-14,rtol=1e-14)
            assert info==old_pre[f"{prev_id}_{fold}"]
            old_model_path=er.OUTPUT/prev_prefix/"models"/(f"{prev_id}_outer_fold{fold}.pkl" if prev_prefix.startswith("exp021") else f"{prev_id}_fold{fold}.pkl")
            with old_model_path.open("rb") as f:old_model=pickle.load(f)["model"]
            assert model.get_params()==old_model.get_params()
            assert [digest_tree(t) for t in model.estimators_[:,0]]==[digest_tree(t) for t in old_model.estimators_[:,0]]
            repro.append(dict(fold=fold,previous=prev_prefix,condition=cid,status="PASS"))
        print(f"Exp{number} {cid} {phase} fold{fold} CV={mb['accuracy']:.6f}",flush=True)
    costs.append(perf_counter()-begin)
    # 途中結果を保持。新しい条件に入る前に少なくとも完了Foldはディスクに残す。
    pd.DataFrame(details).to_csv(er.OUTPUT/f"{prefix}_partial_details.csv",index=False)


def _frames(details,oof):
    d,p=pd.DataFrame(details),pd.DataFrame(oof);s=er.summary(d,p)
    extra=d.groupby("condition",sort=False).agg(order=("order","first"),parameter_key=("parameter_key","first"),
        total_nodes=("total_nodes","sum"),mean_tree_depth=("mean_tree_depth","mean"),mean_tree_nodes=("mean_tree_nodes","mean"),
        mean_tree_leaves=("mean_tree_leaves","mean"),**{name:(name,"first") for name in PARAMS})
    return d,p,s.merge(extra,on="condition",validate="one_to_one")


def draw(number,d,s,curves,imp):
    prefix=PREFIX(number);s=ranked(s);target=SEARCH[number][0] if number<26 else "condition"
    ordered=s.sort_values("order");x=np.arange(len(ordered));labels=[str(json.loads(p)[target]) for p in ordered.parameter_key] if number<26 else ordered.condition
    for metric in ["accuracy","std_validation_accuracy","accuracy_gap"]:
        fig,ax=plt.subplots(figsize=(12,5))
        if metric=="accuracy":
            ax.plot(x,ordered.mean_train_accuracy,"o--",label="Train");ax.errorbar(x,ordered.mean_validation_accuracy,yerr=ordered.std_validation_accuracy,fmt="o-",label="CV +/- SD")
            ax.axhline(.8484652564183038,ls=":",color="black",label="RF Exp012")
        else:ax.plot(x,ordered[metric],"o-",label=metric)
        ax.set_xticks(x,labels,rotation=90 if number==26 else 0);ax.set(xlabel=target,ylabel=metric,title=prefix);ax.legend();er.save(fig,f"{prefix}_{metric}")
    for cost in ["total_nodes","mean_fit_seconds","mean_model_bytes"]:
        fig,ax=plt.subplots(figsize=(9,5));ax.scatter(s[cost],s.mean_validation_accuracy,c=s.order,cmap="viridis")
        ax.scatter(s.iloc[0][cost],s.iloc[0].mean_validation_accuracy,marker="*",s=200,label="Best");ax.set(xlabel=cost,ylabel="CV Accuracy",title=prefix);ax.legend();er.save(fig,f"{prefix}_{cost}")
    best=s.iloc[0].condition;f=imp[imp.condition==best].groupby("feature").importance
    fig,ax=plt.subplots(figsize=(8,5));ax.bar(f.mean().index,f.mean(),yerr=f.std(ddof=0));ax.set(ylabel="Impurity importance +/- Fold SD",title=f"{prefix} {best}");er.save(fig,f"{prefix}_importance")
    representatives=list(dict.fromkeys([best]+ordered.condition.head(1).tolist()+ordered.condition.tail(1).tolist()))
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    for cid in representatives:
        f=curves[curves.condition==cid].groupby("iteration").mean(numeric_only=True)
        for ax,metric in zip(axes,["accuracy","log_loss"]):
            ax.plot(f.index,f[f"validation_{metric}"],label=f"{cid} valid");ax.plot(f.index,f[f"train_{metric}"],ls="--",label=f"{cid} train")
            ax.set(xlabel="Added trees",ylabel=metric,title="Diagnostic only; no post-hoc stopping");ax.legend(fontsize=7)
    er.save(fig,f"{prefix}_learning_curves")
    if number==26:
        fig,ax=plt.subplots(figsize=(12,6))
        for cid in s.head(10).condition:
            f=d[d.condition==cid];ax.plot(f.fold,f.validation_accuracy,"o-",label=cid)
        ax.set(xlabel="Fold",ylabel="CV Accuracy",title="Top10");ax.legend(fontsize=8);er.save(fig,f"{prefix}_top10_folds")
        local=s[s.role=="local"]
        # 重複する中心条件の結果もヒートマップには再利用して表示する。
        rules=json.loads((er.OUTPUT/f"{prefix}_local_rules.json").read_text(encoding="utf-8"))
        lookup={row.parameter_key:row for row in s.itertuples()};rows=[]
        for params in rules["local_parameters"]:
            row=lookup[key(params)];rows.append(dict(n=params["n_estimators"],lr=params["learning_rate"],cv=row.mean_validation_accuracy))
        t=pd.DataFrame(rows).pivot(index="lr",columns="n",values="cv");fig,ax=plt.subplots(figsize=(10,5));im=ax.imshow(t,aspect="auto")
        for i in range(len(t)):
            for j in range(len(t.columns)):ax.text(j,i,f"{t.iloc[i,j]:.4f}",ha="center",va="center",color="white")
        ax.set_xticks(range(len(t.columns)),t.columns);ax.set_yticks(range(len(t)),t.index);ax.set(xlabel="n_estimators",ylabel="learning_rate",title="Predefined local search");fig.colorbar(im,ax=ax);er.save(fig,f"{prefix}_local_heatmap")
        fig,axes=plt.subplots(1,2,figsize=(13,5))
        for depth,f in s[s.role=="grid"].groupby("max_depth"):
            g=f.groupby("min_samples_leaf").mean_validation_accuracy.max();axes[0].plot(g.index,g,"o-",label=f"depth={depth}")
        for features,f in s[s.role=="grid"].groupby("max_features",dropna=False):
            g=f.groupby("subsample").mean_validation_accuracy.max();axes[1].plot(g.index,g,"o-",label=f"features={features}")
        for ax in axes:ax.set(ylabel="Max CV over other grid settings",title="Exploratory interaction (not marginal causal effect)");ax.legend()
        axes[0].set_xlabel("min_samples_leaf");axes[1].set_xlabel("subsample");er.save(fig,f"{prefix}_interactions")


def diagnostic_plots(number):
    """全条件の学習過程、葉サンプル分布、重要度、根分岐を補助図へ残す。"""
    prefix=PREFIX(number);curves=read(f"{prefix}_learning_curves.csv");summary=read(f"{prefix}_summary.csv")
    if number<26:
        order=summary.sort_values("order");cols=3;rows=math.ceil(len(order)/cols)
        for metric in ["accuracy","log_loss"]:
            fig,axes=plt.subplots(rows,cols,figsize=(15,rows*3.5),sharey=True)
            for ax,row in zip(axes.ravel(),order.itertuples()):
                f=curves[curves.condition==row.condition].groupby("iteration").mean(numeric_only=True)
                ax.plot(f.index,f[f"train_{metric}"],label="Train");ax.plot(f.index,f[f"validation_{metric}"],label="Validation")
                ax.set(title=f"{SEARCH[number][0]}={json.loads(row.parameter_key)[SEARCH[number][0]]}",xlabel="Added trees",ylabel=metric);ax.legend(fontsize=7)
            for ax in axes.ravel()[len(order):]:ax.set_visible(False)
            er.save(fig,f"{prefix}_all_staged_{metric}")
    if number==23:
        counts=read(f"{prefix}_leaf_samples.csv");fig,ax=plt.subplots(figsize=(12,5))
        for cid,f in counts.groupby("condition"):
            g=f.groupby("leaf_sample_count").leaf_frequency.sum();ax.plot(g.index,g/g.sum(),label=cid)
        ax.set(xlabel="Actual training samples per leaf",ylabel="Leaf fraction",xscale="log",title="Leaf sample distribution (all trees / Folds)");ax.legend(fontsize=7);er.save(fig,f"{prefix}_leaf_distribution")
    if number==25:
        imp=read(f"{prefix}_importance.csv").groupby(["feature","condition"]).importance.mean().unstack()
        ax=imp.plot.bar(figsize=(12,6));ax.set(ylabel="Mean impurity importance",title="Feature importance changes");er.save(ax.figure,f"{prefix}_importance_changes")
        root=read(f"{prefix}_structure.csv").groupby(["condition","root_feature"]).size().unstack(fill_value=0)
        root.to_csv(er.OUTPUT/f"{prefix}_root_distribution.csv")
        ax=root.div(root.sum(axis=1),axis=0).plot.bar(stacked=True,figsize=(12,5));ax.set(ylabel="Root fraction",title="Root split features across all trees");er.save(ax.figure,f"{prefix}_root_features")
