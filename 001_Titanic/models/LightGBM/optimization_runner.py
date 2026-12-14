"""Exp033〜039：既存の前処理・指標を再利用したLightGBMの明示的CV。

検証ラベルはfitへ渡さない。警告と実際の木数を保存し、段階別評価は診断に限定。
指定パラメータ、nativeモデルに記録された実効設定、実際の木構造を分ける。
"""
from pathlib import Path
from itertools import product
from time import perf_counter
from collections import Counter
import sys
import json
import pickle
import hashlib
import re
import math
import warnings

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import ensemble_runner as er
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
from threadpoolctl import threadpool_limits
from staged_diagnostics import staged_curves

# 候補列挙、JSON、CSV往復、ヒートマップは既存の検証済み処理を再利用する。
common=er.load_module("xgb_optimization_reference",Path(__file__).resolve().parents[1]/"XGBoost/optimization_runner.py")
read,key,load,heatmap,local_candidates=common.read,common.key,common.load,common.heatmap,common.local_candidates
SEARCH={33:{"n_estimators":[50,100,200,300,500,1000],"learning_rate":[.01,.03,.05,.1,.2]},
        34:{"num_leaves":[3,5,7,15,31,63],"max_depth":[2,3,4,5,6,8,-1]},
        35:{"min_child_samples":[1,3,5,10,20,30,50],"min_child_weight":[.001,.01,.1,1,5]},
        36:{"subsample":[.5,.7,.8,.9,1.0],"colsample_bytree":[.5,.67,.84,1.0]},
        37:{"reg_alpha":[0,.01,.1,.5,1,5],"reg_lambda":[0,.1,1,3,5,10]},
        38:{"min_split_gain":[0,.01,.05,.1,.3,.5,1,2,5,10]}}
TARGETS=list(dict.fromkeys(n for grid in SEARCH.values() for n in grid))+["subsample_freq"]
ALIASES={"min_child_samples":"min_data_in_leaf","min_child_weight":"min_sum_hessian_in_leaf",
         "subsample":"bagging_fraction","subsample_freq":"bagging_freq","colsample_bytree":"feature_fraction",
         "reg_alpha":"lambda_l1","reg_lambda":"lambda_l2","min_split_gain":"min_gain_to_split"}


def prefix(n):return f"exp{n:03d}_lightgbm"


def original():return load(er.OUTPUT/"exp018_lightgbm/models/standard_outer_fold1.pkl")


def check_aliases(params):
    for name,alias in ALIASES.items():
        if name in params and alias in params:raise ValueError(f"別名を重複指定: {name}/{alias}")


def native_parameters(model):
    # booster.paramsだけでは既定値が省略されるため、native保存本文の実効値も保持する。
    text=model.booster_.model_to_string()
    return dict(re.findall(r"^\[([^:\]]+): (.*)\]$",text,re.MULTILINE))


def assert_effective(params,resolved):
    for name in TARGETS:
        alias=ALIASES.get(name,"num_iterations" if name=="n_estimators" else name)
        if isinstance(params[name],float):
            # nativeモデルの設定欄は小数表示を丸める（例 .15000000000000002→.15）。
            # 予測/CSVと同じ既存1e-14以内だけを許容し、許容幅は広げない。
            np.testing.assert_allclose(float(resolved[alias]),params[name],atol=1e-14,rtol=1e-14)
        else:assert float(resolved[alias])==float(params[name]),(name,params[name],resolved[alias])
    assert resolved["early_stopping_round"]=="0" and resolved["num_threads"]=="1"
    assert resolved["device_type"]=="cpu" and resolved["boosting"]=="gbdt"


def ranked(frame):
    return frame.sort_values(["mean_validation_accuracy","total_nodes","std_validation_accuracy","total_actual_trees","n_estimators","order"],
                             ascending=[False,True,True,True,True,True]).reset_index(drop=True)


def select(frame):
    table=ranked(frame);best=table.iloc[0]
    near=table[table.mean_validation_accuracy>=best.mean_validation_accuracy-.002]
    simple=near.sort_values(["total_nodes","std_validation_accuracy","total_actual_trees","n_estimators","order"]).iloc[0]
    return table,best,simple


def sampling(params):
    result=dict(params);result["subsample_freq"]=1 if result["subsample"]<1 else 0
    return result


def grid_candidates(n,base):
    if n<39:
        names=list(SEARCH[n]);configs=[]
        for values in product(*SEARCH[n].values()):
            # 0と0.0等は同じ指定値。基準と等しい値は元の表現を保ち、
            # JSONキーの型表現だけで基準条件や再利用を見失わないようにする。
            p=dict(base,**{name:base[name] if base[name]==value else value for name,value in zip(names,values)})
            if n==34 and p["max_depth"]>0 and p["num_leaves"]>2**p["max_depth"]:continue
            if n==36:p=sampling(p)
            configs.append(p)
        # 基準が格子に入らない場合は無断で追加しない（ユーザーの停止条件）。
        assert key(base) in [key(p) for p in configs],"基準が候補外。範囲変更せず停止して報告"
        return configs,dict(axes=SEARCH[n],valid_conditions=len(configs))
    groups=[]
    for exp,size in [(33,3),(34,2),(35,2),(36,2),(37,2),(38,2)]:
        frame=ranked(read(f"{prefix(exp)}_summary.csv"));names=list(SEARCH[exp])
        if exp==36:names.append("subsample_freq")
        groups.append([{name:json.loads(row.parameter_key)[name] for name in names} for row in frame.head(size).itertuples()])
    configs=[]
    for choices in product(*groups):
        p=dict(base)
        for choice in choices:p.update(choice)
        configs.append(p)
    assert len(configs)<=96 and key(base) in [key(p) for p in configs]
    return configs,dict(ranked_choices=groups,rule="top3 x top2^5; fixed order; no manual changes")


def tree_records(model):
    trees,nodes=[],[]
    for i,tree in enumerate(model.booster_.dump_model()["tree_info"]):
        stack=[(tree["tree_structure"],0)];count=leaves=depth=0
        while stack:
            node,level=stack.pop();leaf="split_index" not in node
            count+=1;leaves+=int(leaf);depth=max(depth,level)
            nodes.append(dict(tree=i,node=node.get("leaf_index",node.get("split_index")),depth=level,is_leaf=leaf,
                leaf_output=node.get("leaf_value",np.nan),sample_count=node.get("leaf_count",node.get("internal_count",np.nan)),
                hessian_sum=node.get("leaf_weight",node.get("internal_weight",np.nan)),gain=node.get("split_gain",np.nan),
                feature=er.BASE[node["split_feature"]] if not leaf else "Leaf"))
            if not leaf:stack.extend([(node["left_child"],level+1),(node["right_child"],level+1)])
        trees.append(dict(tree=i,nodes=count,leaves=leaves,depth=depth,
            root_feature=er.BASE[tree["tree_structure"]["split_feature"]] if "split_feature" in tree["tree_structure"] else "Leaf",
            sha256=hashlib.sha256(json.dumps(tree,sort_keys=True).encode()).hexdigest()))
    return trees,nodes


def verify_payload(payload,a,b,info,ya,path):
    model=payload["model"]
    assert er.clean(model.get_params())==payload["params"] and payload["preprocessing"]==info
    assert payload["target_sha256"]==hashlib.sha256(np.asarray(ya).tobytes()).hexdigest()
    assert_effective(payload["params"],payload["native_parameters"])
    with threadpool_limits(limits=1):
        np.testing.assert_array_equal(model.predict_proba(a)[:,1],payload["train_proba"])
        np.testing.assert_array_equal(model.predict_proba(b)[:,1],payload["valid_proba"])
        np.testing.assert_array_equal(model.predict(b),payload["valid_proba"]>.5)
        # native形式からの再読み込みも独立して確認。pickleと同じ基準で完全一致。
        native=lgb.Booster(model_file=str(Path(path).with_suffix(".txt")))
        np.testing.assert_array_equal(native.predict(b,num_threads=1),payload["valid_proba"])
    assert model.classes_.tolist()==[0,1]
    assert model.booster_.num_trees()==payload["tree_count"]<=payload["params"]["n_estimators"]
    assert np.isfinite(payload["valid_proba"]).all() and ((payload["valid_proba"]>=0)&(payload["valid_proba"]<=1)).all()


def registry():
    entries={}
    for path in sorted(er.OUTPUT.glob("exp03[3-9]_lightgbm/checkpoints.json")):
        for row in json.loads(path.read_text(encoding="utf-8")):entries.setdefault(row["parameter_key"],row)
    return entries


def reproduction(n,p,cid,fold,payload,row,train,vi,info):
    if n==33:
        old_id={(100,.1):"standard",(300,.05):"tuned_B",(500,.03):"tuned_C"}.get((p["n_estimators"],p["learning_rate"]))
        if old_id is None:return None
        old_prefix="exp018_lightgbm";old=load(er.OUTPUT/old_prefix/"models"/f"{old_id}_outer_fold{fold}.pkl")
        old_info=old["signature"]["preprocessing"]
    else:
        selection=json.loads((er.OUTPUT/f"{prefix(n-1)}_selection.json").read_text(encoding="utf-8"))
        if key(p)!=key(selection["best_parameters"]):return None
        old_prefix=prefix(n-1);old_id=selection["best"]["condition"]
        checkpoint=next(x for x in json.loads((er.OUTPUT/old_prefix/"checkpoints.json").read_text(encoding="utf-8")) if x["condition"]==old_id)
        old=load(checkpoint["paths"][str(fold)]);old_info=old["preprocessing"]
    assert info==old_info and key(payload["params"])==key(old["params"])
    np.testing.assert_array_equal(payload["train_proba"],old["train_proba"])
    np.testing.assert_array_equal(payload["valid_proba"],old["valid_proba"])
    assert tree_records(payload["model"])[0]==tree_records(old["model"])[0]
    previous=read(f"{old_prefix}_details.csv");previous=previous[(previous.condition==old_id)&(previous.fold==fold)].iloc[0]
    for column in ["train_accuracy","validation_accuracy"]:np.testing.assert_allclose(row[column],previous[column],atol=1e-14,rtol=1e-14)
    oof=read(f"{old_prefix}_oof.csv");oof=oof[(oof.condition==old_id)&(oof.fold==fold)]
    assert oof.PassengerId.tolist()==train.iloc[vi].PassengerId.tolist()
    np.testing.assert_array_equal(oof.prediction,payload["valid_proba"]>.5)
    np.testing.assert_allclose(oof.probability,payload["valid_proba"],atol=1e-14,rtol=1e-14)
    return dict(previous=old_prefix,condition=cid,fold=fold,status="PASS",native_probabilities_and_structure="exact",csv_atol=1e-14,csv_rtol=1e-14)


def frames(details,oof):
    d,p=pd.DataFrame(details),pd.DataFrame(oof);s=er.summary(d,p)
    extra=d.groupby("condition",sort=False).agg(order=("order","first"),parameter_key=("parameter_key","first"),total_nodes=("total_nodes","sum"),
        total_leaves=("total_leaves","sum"),total_actual_trees=("tree_count","sum"),max_tree_depth=("max_tree_depth","max"),
        mean_tree_depth=("mean_tree_depth","mean"),mean_tree_leaves=("mean_tree_leaves","mean"),warning_count=("warning_count","sum"),
        **{name:(name,"first") for name in TARGETS})
    return d,p,s.merge(extra,on="condition",validate="one_to_one")


def run(n):
    started=perf_counter();name=prefix(n);folder=er.OUTPUT/name
    resume=folder.exists()
    if resume and (er.OUTPUT/f"{name}_selection.json").exists():raise FileExistsError("完了済み実験は上書きしない")
    (folder/"models").mkdir(parents=True,exist_ok=resume)
    resume_state=json.loads((folder/"resume_state.json").read_text(encoding="utf-8")) if (folder/"resume_state.json").exists() else {}
    carried_seconds=resume_state.get("carried_seconds",13.554425099981017 if n==33 and resume else 0)
    discarded_fits=resume_state.get("discarded_fits",[])
    profile=Counter()
    def measured(label,func):
        start=perf_counter();result=func();profile[label]+=perf_counter()-start;return result
    oldenv=json.loads((er.OUTPUT/"exp018_lightgbm_parameters.json").read_text(encoding="utf-8"))["environment"]
    env=er.environment();assert all(env["versions"][p]==v for p,v in oldenv["versions"].items())
    base=original()["params"] if n==33 else json.loads((er.OUTPUT/f"{prefix(n-1)}_selection.json").read_text(encoding="utf-8"))["best_parameters"]
    configs,rules=grid_candidates(n,base)
    rule_path=er.OUTPUT/f"{name}_candidate_rules.json";request=dict(base=base,rules=rules,grid_parameters=configs)
    if rule_path.exists():assert json.loads(rule_path.read_text(encoding="utf-8"))==er.clean(request)
    else:er.write_json(rule_path,request)
    train,y,splits=er.data();prepared=[er.prepare(train.iloc[ti],train.iloc[vi]) for ti,vi in splits]
    prior=registry();details=[];oof=[];curves=[];imps=[];structures=[];diags=[];warns=[];checkpoints=[];checks=[];aliases=[];audit=[]
    parameters={};preprocessing={};index={};costs=[]
    if (folder/"fit_audit.json").exists():audit=json.loads((folder/"fit_audit.json").read_text(encoding="utf-8"))
    existing_fits=len(audit)
    baseline=[i for i,p in enumerate(configs) if ((p["n_estimators"],p["learning_rate"]) in [(100,.1),(300,.05),(500,.03)] if n==33 else key(p)==key(base))]
    execution=baseline+[i for i in range(len(configs)) if i not in baseline]

    def condition(order,params,role,remaining):
        cid=f"c{order:03d}";signature=key(params)
        if signature in index:
            aliases.append(dict(condition=cid,reuse_condition=index[signature],phase=role,parameters=params));return
        prior_seconds=sum(json.loads(p.read_text(encoding="utf-8"))["wall_seconds"] for p in er.OUTPUT.glob("exp03[3-9]_lightgbm_timing.json") if int(p.name[3:6])<n)
        elapsed=carried_seconds+perf_counter()-started
        future={33:244+16,34:212+16,35:177+16,36:157+16,37:121+16,38:111+16,39:16}[n]
        estimate=prior_seconds+elapsed+(max(costs[-5:]) if costs else 0)*(remaining+future)
        er.write_json(er.OUTPUT/f"{name}_{'resume_' if resume else ''}time_budget.json",dict(prior_seconds=prior_seconds,current_seconds=elapsed,forecast_seconds=estimate,limit_seconds=1800,policy="actual elapsed; finish current condition; estimate informative only"))
        if prior_seconds+elapsed>=1800:raise RuntimeError("実測累計30分。新しい条件を開始せず停止。")
        begin=perf_counter();check_aliases(params);paths={}
        for fold,((ti,vi),(a,b,info)) in enumerate(zip(splits,prepared),1):
            path=folder/"models"/f"{cid}_fold{fold}.pkl";reused=signature in prior
            if reused:path=Path(prior[signature]["paths"][str(fold)]);payload=load(path)
            else:
                total_fits=sum(len(json.loads(p.read_text(encoding="utf-8"))) for p in er.OUTPUT.glob("exp03[3-9]_lightgbm/fit_audit.json"))
                discarded_total=sum(len(json.loads(p.read_text(encoding="utf-8")).get("discarded_fits",[])) for p in er.OUTPUT.glob("exp03[3-9]_lightgbm/resume_state.json"))
                assert total_fits+discarded_total<1450,"fit上限を超えて学習しない"
                model=lgb.LGBMClassifier(**params);assert er.clean(model.get_params())==params
                logger=er.LIGHT_LOGGER;logger.context=f"{name}/{cid}/{fold}";before=len(logger.rows)
                lgb.register_logger(logger)
                with threadpool_limits(limits=1),warnings.catch_warnings(record=True) as caught:
                    start=perf_counter();model.fit(a,y.iloc[ti]);fit_time=perf_counter()-start
                    start=perf_counter();pb=model.predict_proba(b)[:,1];predict_time=perf_counter()-start
                    pa=model.predict_proba(a)[:,1]
                profile["model_fit_including_warning_callback"]+=fit_time
                profile["validation_inference"]+=predict_time
                warning_start=perf_counter()
                logs=logger.rows[before:];resolved=native_parameters(model);assert_effective(params,resolved)
                # Pythonから渡した実際の値は丸め前も保持して完全照合する。
                assert er.clean(model.booster_.params["learning_rate"])==params["learning_rate"]
                payload=dict(model=model,params=params,preprocessing=info,train_proba=pa,valid_proba=pb,fit_seconds=fit_time,
                    predict_seconds=predict_time,tree_count=model.booster_.num_trees(),model_bytes=len(pickle.dumps(model,protocol=5)),
                    resolved_params=er.clean(model.booster_.params),native_parameters=resolved,
                    target_sha256=hashlib.sha256(np.asarray(y.iloc[ti]).tobytes()).hexdigest(),
                    warnings=[dict(category=w.category.__name__,message=str(w.message)) for w in caught],lightgbm_logs=logs)
                profile["warning_and_parameter_collection"]+=perf_counter()-warning_start
                save_start=perf_counter()
                model.booster_.save_model(str(path.with_suffix(".txt")))
                with path.open("xb") as f:pickle.dump(payload,f,protocol=5)
                profile["model_save"]+=perf_counter()-save_start
                audit.append(dict(condition=cid,fold=fold,fit_seconds=fit_time,tree_count=payload["tree_count"]))
                er.write_json(folder/"fit_audit.json",audit)
            payload=load(path);assert key(payload["params"])==signature
            measured("independent_reprediction",lambda:verify_payload(payload,a,b,info,y.iloc[ti],path))
            ma,mb=er.metrics(y.iloc[ti],payload["train_proba"]),er.metrics(y.iloc[vi],payload["valid_proba"])
            trees,nodes=measured("tree_structure_analysis",lambda:tree_records(payload["model"]))
            nodeframe=pd.DataFrame(nodes);nodepath=folder/f"{cid}_fold{fold}_nodes.csv"
            if nodepath.exists():
                pd.testing.assert_frame_equal(pd.read_csv(nodepath,float_precision="round_trip"),nodeframe,check_dtype=False)
            else:measured("csv_json_output",lambda:nodeframe.to_csv(nodepath,index=False))
            leaf=nodeframe[nodeframe.is_leaf];split=nodeframe[~nodeframe.is_leaf]
            diags.append(dict(condition=cid,fold=fold,leaf_abs_mean=leaf.leaf_output.abs().mean(),leaf_abs_max=leaf.leaf_output.abs().max(),
                zero_leaf_fraction=leaf.leaf_output.eq(0).mean(),min_leaf_samples=leaf.sample_count.min(),below_sample_limit_fraction=leaf.sample_count.lt(params["min_child_samples"]).mean(),
                root_only_fraction=np.mean([t["nodes"]==1 for t in trees]),leaf_limit_fraction=np.mean([t["leaves"]==params["num_leaves"] for t in trees]),
                depth_limit_fraction=np.mean([t["depth"]==params["max_depth"] for t in trees]) if params["max_depth"]>0 else np.nan,
                mean_leaf_hessian=leaf.hessian_sum.mean(),mean_split_gain=split.gain.mean()))
            warnings_list=[dict(category="LightGBM",message=w["message"]) for w in payload["lightgbm_logs"] if w["level"]=="warning"]+payload["warnings"]
            for (category,message),count in Counter((w["category"],w["message"]) for w in warnings_list).items():warns.append(dict(condition=cid,fold=fold,category=category,message=message,count=count))
            row=dict(experiment=f"{n:03d}",model="LightGBM",condition=cid,role=role,order=order,parameter_key=signature,fold=fold,
                train_count=len(a),validation_count=len(b),train_accuracy=ma["accuracy"],fit_seconds=payload["fit_seconds"],predict_seconds=payload["predict_seconds"],
                model_bytes=payload["model_bytes"],tree_count=len(trees),total_nodes=sum(t["nodes"] for t in trees),total_leaves=sum(t["leaves"] for t in trees),
                mean_tree_depth=np.mean([t["depth"] for t in trees]),max_tree_depth=max(t["depth"] for t in trees),mean_tree_leaves=np.mean([t["leaves"] for t in trees]),
                warning_count=len(warnings_list),reused=reused,**{k:params[k] for k in TARGETS},**{f"validation_{k}":v for k,v in mb.items()})
            check=reproduction(n,params,cid,fold,payload,row,train,vi,info)
            if check:checks.append(check)
            details.append(row)
            for pid,truth,prob in zip(train.iloc[vi].PassengerId,y.iloc[vi],payload["valid_proba"]):oof.append(dict(condition=cid,fold=fold,PassengerId=int(pid),actual=int(truth),probability=float(prob),prediction=int(prob>.5)))
            with threadpool_limits(limits=1):
                for stage in measured("staged_diagnostic_curves",lambda:staged_curves(payload["model"],a,b,y.iloc[ti],y.iloc[vi],nodes)):curves.append(dict(condition=cid,fold=fold,accuracy_gap=stage["train_accuracy"]-stage["validation_accuracy"],**stage))
            for method in ["split","gain"]:
                for feature,value in zip(er.BASE,payload["model"].booster_.feature_importance(importance_type=method)):
                    imps.append(dict(condition=cid,fold=fold,feature=feature,method=method,importance=float(value)))
            structures.extend(dict(condition=cid,fold=fold,**tree) for tree in trees)
            parameters[f"{cid}_{fold}"]=dict(specified=params,resolved=payload["resolved_params"],native=payload["native_parameters"])
            preprocessing[f"{cid}_{fold}"]=info;paths[str(fold)]=str(path)
        index[signature]=cid;entry=dict(condition=cid,parameter_key=signature,paths=paths);checkpoints.append(entry);prior.setdefault(signature,entry)
        er.write_json(folder/"checkpoints.json",checkpoints)
        pd.DataFrame(details).to_csv(er.OUTPUT/f"{name}_{'resume_' if resume else ''}partial_details.csv",index=False)
        costs.append(perf_counter()-begin)
        print(f"Exp{n} {cid}: CV={np.mean([r['validation_accuracy'] for r in details if r['condition']==cid]):.9f} params={ {k:params[k] for k in TARGETS} } reused={reused}",flush=True)
        if prior_seconds+carried_seconds+perf_counter()-started>=1800:
            er.write_json(er.OUTPUT/f"{name}_actual_time_stop.json",dict(elapsed=prior_seconds+carried_seconds+perf_counter()-started,completed_conditions=len(index),profile=profile))
            raise RuntimeError("実測累計30分に到達。現在の条件を完了・保存して停止。")

    for position,ix in enumerate(execution):condition(ix,configs[ix],"grid",len(execution)-position)
    d,p,s=frames(details,oof);grid_best=select(s)[1];grid_params=json.loads(grid_best.parameter_key);grid_unique=len(index)
    if n==39:
        local=local_candidates(grid_params)
        local_path=er.OUTPUT/f"{name}_local_rules.json";local_request=dict(grid_best=grid_params,local_parameters=local,rounding="floor(x+0.5), min1")
        if local_path.exists():assert json.loads(local_path.read_text(encoding="utf-8"))==er.clean(local_request)
        else:er.write_json(local_path,local_request)
        for i,params in enumerate(local,len(configs)):condition(i,params,"local",len(local)-(i-len(configs)))
        d,p,s=frames(details,oof)
    s,best,simple=select(s)
    export_start=perf_counter()
    for frame,suffix in [(d,"details"),(p,"oof"),(s,"summary"),(s.head(10),"top10"),(pd.DataFrame(curves),"learning_curves"),
                         (pd.DataFrame(imps),"importance"),(pd.DataFrame(structures),"structure"),(pd.DataFrame(diags),"leaf_diagnostics"),
                         (pd.DataFrame(warns,columns=["condition","fold","category","message","count"]),"warnings")]:frame.to_csv(er.OUTPUT/f"{name}_{suffix}.csv",index=False)
    er.write_json(er.OUTPUT/f"{name}_parameters.json",dict(environment=env,parameters_by_fold=parameters,cv=dict(n_splits=5,shuffle=True,random_state=42),ddof=0,probability_policy="float64; >0.5 tie0"))
    er.write_json(er.OUTPUT/f"{name}_preprocessing.json",preprocessing)
    assert len(checks)==(15 if n==33 else 5)
    er.write_json(er.OUTPUT/f"{name}_reproduction.json",dict(status="PASS",checks=checks,csv_atol=1e-14,csv_rtol=1e-14,raw_prediction_structure="exact",native_reload="exact"))
    er.write_json(er.OUTPUT/f"{name}_selection.json",dict(best=best.to_dict(),simple=simple.to_dict(),best_parameters=json.loads(best.parameter_key),simple_parameters=json.loads(simple.parameter_key),
        grid_best=grid_best.to_dict(),aliases=aliases,unique_conditions=len(index),grid_unique=grid_unique))
    profile["csv_json_output"]+=perf_counter()-export_start
    measured("graph_generation",lambda:draw(n,d,s,pd.DataFrame(curves),pd.DataFrame(imps),pd.DataFrame(diags)))
    er.write_json(er.OUTPUT/f"{name}_timing.json",dict(wall_seconds=carried_seconds+perf_counter()-started,actual_classifier_fits=len(audit)+len(discarded_fits),successful_fits=len(audit),discarded_fits=discarded_fits,internal_trees=sum(x["tree_count"] for x in audit),
        internal_trees_scope="successfully saved models; discarded fit tree count unavailable" if discarded_fits else "all fits",
        unique_conditions=len(index),reused_folds=int(d.reused.sum()),additional_verification_fits=0,aliases=aliases,previous_fits_reused=existing_fits,new_fits=len(audit)-existing_fits,profile_seconds=profile,carried_seconds=carried_seconds))
    print(f"COMPLETE Exp{n}: {best.condition} CV={best.mean_validation_accuracy:.9f}, fits={len(audit)}",flush=True)


def draw(n,d,s,curves,imp,diags):
    name=prefix(n);order=s.sort_values("order");x=np.arange(len(order))
    axis_names=list(SEARCH[n]) if n<39 else []
    labels=[str(json.loads(p)[axis_names[0]]) for p in order.parameter_key] if len(axis_names)==1 else order.condition
    for metric in ["accuracy","std_validation_accuracy","accuracy_gap","warning_count"]:
        fig,ax=plt.subplots(figsize=(12,5))
        if metric=="accuracy":
            ax.plot(x,order.mean_train_accuracy,"o--",label="Train");ax.errorbar(x,order.mean_validation_accuracy,yerr=order.std_validation_accuracy,fmt="o-",label="CV +/- SD")
            ax.axhline(.8484652564183038,ls=":",color="black",label="RF Exp012")
        else:ax.plot(x,order[metric],"o-",label=metric)
        ax.set_xticks(x,labels,rotation=90);ax.set(xlabel=axis_names[0] if len(axis_names)==1 else "Predefined condition (summary CSV)",ylabel=metric,title=name);ax.legend();er.save(fig,f"{name}_{metric}")
    axes=list(SEARCH[n]) if n<39 else []
    if len(axes)==2:
        for metric in ["mean_validation_accuracy","mean_train_accuracy","std_validation_accuracy","accuracy_gap","oof_log_loss","mean_fit_seconds"]:
            heatmap(s,axes[0],axes[1],metric,name,f"{name}_{metric}_heatmap")
    for metric in ["total_nodes","mean_fit_seconds","mean_model_bytes"]:
        fig,ax=plt.subplots(figsize=(8,5));ax.scatter(s[metric],s.mean_validation_accuracy,c=s.order,cmap="viridis")
        ax.scatter(s.iloc[0][metric],s.iloc[0].mean_validation_accuracy,s=150,marker="*",label="Best")
        ax.set(xlabel=metric,ylabel="CV Accuracy",title=name);ax.legend();er.save(fig,f"{name}_{metric}")
    best=s.iloc[0].condition
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    for ax,method in zip(axs,["split","gain"]):
        f=imp[(imp.condition==best)&(imp.method==method)].groupby("feature").importance
        ax.bar(f.mean().index,f.mean(),yerr=f.std(ddof=0));ax.set(ylabel=f"{method} importance +/- Fold SD",title=f"{name} {best}")
    er.save(fig,f"{name}_importance")
    representatives=list(dict.fromkeys([best]+order.condition.head(1).tolist()+order.condition.tail(1).tolist()))
    fig,axs=plt.subplots(1,2,figsize=(14,5))
    for cid in representatives:
        f=curves[curves.condition==cid].groupby("iteration").mean(numeric_only=True)
        for ax,metric in zip(axs,["accuracy","log_loss"]):
            ax.plot(f.index,f[f"validation_{metric}"],label=f"{cid} valid");ax.plot(f.index,f[f"train_{metric}"],ls="--",label=f"{cid} train")
            ax.set(xlabel="Actual added trees",ylabel=metric,title="Diagnostic only; no post-hoc stopping");ax.legend(fontsize=7)
    er.save(fig,f"{name}_learning_curves")
    root=read(f"{name}_structure.csv").groupby(["condition","root_feature"]).size().unstack(fill_value=0)
    root.to_csv(er.OUTPUT/f"{name}_root_distribution.csv")
    if n==38:
        ordered=s.sort_values("min_split_gain");fig,axs=plt.subplots(1,3,figsize=(15,5))
        for ax,metric in zip(axs,["total_nodes","total_actual_trees","warning_count"]):
            ax.plot(ordered.min_split_gain,ordered[metric],"o-");ax.set(xlabel="min_split_gain",ylabel=metric,title=name)
        er.save(fig,f"{name}_gain_complexity_actual_trees")
    if n==39:
        rules=json.loads((er.OUTPUT/f"{name}_local_rules.json").read_text(encoding="utf-8"));lookup={r.parameter_key:r for r in s.itertuples()}
        local=pd.DataFrame([dict(n_estimators=p["n_estimators"],learning_rate=p["learning_rate"],accuracy=lookup[key(p)].mean_validation_accuracy) for p in rules["local_parameters"]])
        heatmap(local,"n_estimators","learning_rate","accuracy","Predefined local search",f"{name}_local_heatmap")
        fig,ax=plt.subplots(figsize=(12,6))
        for cid in s.head(10).condition:
            f=d[d.condition==cid];ax.plot(f.fold,f.validation_accuracy,"o-",label=cid)
        ax.set(xlabel="Fold",ylabel="Validation Accuracy",title="Top10 final conditions");ax.legend(fontsize=8);er.save(fig,f"{name}_top10_folds")


if __name__=="__main__":run(int(sys.argv[1]))
