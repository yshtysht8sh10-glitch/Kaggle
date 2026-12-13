"""Exp027〜032：既存の前処理・指標を使った、明示的なXGBoost比較。

検証ラベルは採点専用で、fitには渡さない。段階別評価は診断専用であり、
Early Stoppingや、結果を見た探索範囲の変更には使用しない。
"""
from pathlib import Path
from itertools import product
from collections import Counter
from time import perf_counter
import sys
import json
import pickle
import hashlib
import math
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ensemble_runner as er
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

SEARCH = {
    27: {"n_estimators": [50,100,200,300,500,1000], "learning_rate": [.01,.03,.05,.1,.2]},
    28: {"max_depth": [1,2,3,4,5,6,8], "min_child_weight": [1,2,3,5,10]},
    29: {"subsample": [.5,.7,.8,.9,1.0], "colsample_bytree": [.5,.67,.84,1.0]},
    30: {"reg_alpha": [0,.01,.1,.5,1,5], "reg_lambda": [0,.1,1,3,5,10]},
    31: {"gamma": [0,.01,.05,.1,.3,.5,1,2,5,10]},
}
TARGETS = list(dict.fromkeys(k for grid in SEARCH.values() for k in grid))
LIMIT = 1800


def prefix(number):
    return f"exp{number:03d}_xgboost"


def read(name):
    # float32の値をfloat64の十進表記に保存したCSVも、元の値へ丸め戻す。
    return pd.read_csv(er.OUTPUT / name, float_precision="round_trip")


def load(path):
    with Path(path).open("rb") as f:
        return pickle.load(f)


def key(params):
    return json.dumps(er.clean(params), sort_keys=True, separators=(",", ":"))


def restore(params):
    # JSONではNaNを非標準リテラルにせず文字列保存する既存方針を維持する。
    result = dict(params)
    if result.get("missing") == "nan":
        result["missing"] = np.nan
    return result


def original():
    return load(er.OUTPUT / "exp017_xgboost/models/tuned_A_outer_fold1.pkl")


def effective(params):
    """未指定値を推測せず、Exp017の保存済み実効設定から取得する。"""
    old = original()
    tree = old["resolved_params"]["learner"]["gradient_booster"]["tree_train_param"]
    defaults = {n: float(tree[n]) for n in TARGETS if n not in ["n_estimators", "learning_rate"]}
    defaults.update(n_estimators=old["tree_count"], learning_rate=float(tree["learning_rate"]))
    result = {n: params[n] if params.get(n) is not None else defaults[n] for n in TARGETS}
    result["n_estimators"] = int(result["n_estimators"])
    result["max_depth"] = int(result["max_depth"])
    return result


def ranked(frame):
    # 表示用の丸めを行う前に順位を決定する。候補順序はproductの固定順。
    return frame.sort_values(["mean_validation_accuracy", "total_nodes", "std_validation_accuracy", "n_estimators", "order"],
                             ascending=[False, True, True, True, True]).reset_index(drop=True)


def select(frame):
    table = ranked(frame)
    best = table.iloc[0]
    near = table[table.mean_validation_accuracy >= best.mean_validation_accuracy - .002]
    simple = near.sort_values(["total_nodes", "std_validation_accuracy", "n_estimators", "order"]).iloc[0]
    return table, best, simple


def set_values(base, changes):
    result = dict(base)
    current = effective(base)
    for name, value in changes.items():
        # 既存のNone（自動設定）を同じ実効値へ固定し直さず、その指定方針も保持。
        # 例：max_depth=Noneは保存済み実効6である。6候補の再現時はNoneのまま。
        result[name] = base[name] if current[name] == value else value
    return result


def grid_candidates(number, base):
    if number < 32:
        names = list(SEARCH[number])
        configs = [set_values(base, dict(zip(names, values))) for values in product(*SEARCH[number].values())]
        # Exp028だけは、既存実効値が指定格子にない場合の基準追加が承認されている。
        extra = key(base) not in [key(p) for p in configs]
        if extra:
            assert number == 28, "探索範囲外の基準追加は停止して報告する"
            configs.append(base)
        return configs, {"axes": SEARCH[number], "baseline_added": extra}
    groups = []
    for n, size in [(27,3),(28,2),(29,2),(30,2),(31,2)]:
        table = ranked(read(f"{prefix(n)}_summary.csv"))
        names = list(SEARCH[n])
        choices = [dict(zip(names, [json.loads(row.parameter_key)[k] for k in names])) for row in table.head(size).itertuples()]
        # 各逐次最良は当該パラメータ対の1位なので、必ず直積に残る。
        groups.append(choices)
    configs = []
    for values in product(*groups):
        p = dict(base)
        for change in values:
            p.update(change)
        configs.append(p)
    assert len(configs) <= 48 and key(base) in [key(p) for p in configs]
    return configs, {"ranked_choices": groups, "selection": "top3/top2 pairs; deterministic ranking; no manual changes"}


def local_candidates(base):
    numbers = list(dict.fromkeys(max(1, math.floor(base["n_estimators"] * m + .5)) for m in [.5,.75,1,1.25,1.5]))
    return [dict(base, n_estimators=n, learning_rate=rate)
            for n, rate in product(numbers, [base["learning_rate"] * m for m in [.5,1,1.5]])]


def tree_records(model):
    """JSON dumpの全ノードを保存。coverは人数でなくHessian合計である。"""
    trees, nodes = [], []
    dumps = model.get_booster().get_dump(dump_format="json", with_stats=True)
    for index, raw in enumerate(dumps):
        root = json.loads(raw)
        stack = [(root, 0)]
        count = leaves = depth = 0
        while stack:
            node, level = stack.pop()
            count += 1
            depth = max(depth, level)
            leaf = "leaf" in node
            leaves += int(leaf)
            nodes.append({"tree": index, "node": node["nodeid"], "depth": level, "is_leaf": leaf,
                          "leaf_output": node.get("leaf", np.nan), "gain": node.get("gain", np.nan),
                          "cover": node["cover"], "feature": node.get("split", "Leaf")})
            stack.extend((c, level + 1) for c in node.get("children", []))
        trees.append({"tree": index, "nodes": count, "leaves": leaves, "depth": depth,
                      "root_feature": root.get("split", "Leaf"),
                      "sha256": hashlib.sha256(raw.encode()).hexdigest()})
    return trees, nodes


def verify_payload(payload, a, b, info, ya):
    """独立した保存モデル再予測。再学習せず、float32配列を完全一致で照合する。"""
    model = payload["model"]
    assert er.clean(model.get_params()) == payload["params"]
    assert payload["preprocessing"] == info
    assert payload["target_sha256"] == hashlib.sha256(np.asarray(ya).tobytes()).hexdigest()
    with threadpool_limits(limits=1):
        np.testing.assert_array_equal(model.predict_proba(a)[:, 1], payload["train_proba"])
        np.testing.assert_array_equal(model.predict_proba(b)[:, 1], payload["valid_proba"])
        np.testing.assert_array_equal(model.predict(b), payload["valid_proba"] > .5)
    assert model.classes_.tolist() == [0,1]
    assert model.get_booster().num_boosted_rounds() == payload["tree_count"]
    assert np.isfinite(payload["valid_proba"]).all()
    assert ((payload["valid_proba"] >= 0) & (payload["valid_proba"] <= 1)).all()


def registry():
    """今回の検証済み同一条件のみ再利用。既存Exp017との3条件比較は新規fitする。"""
    entries = {}
    for path in sorted(er.OUTPUT.glob("exp0[23][789012]_xgboost/checkpoints.json")):
        for row in json.loads(path.read_text(encoding="utf-8")):
            entries.setdefault(row["parameter_key"], row)
    return entries


def budget(number, started, costs, remaining, base):
    prior = sum(json.loads(p.read_text(encoding="utf-8"))["wall_seconds"]
                for p in er.OUTPUT.glob("exp0*_xgboost_timing.json") if 27 <= int(p.name[3:6]) < number)
    elapsed = perf_counter() - started
    # 最大残条件数と直近の実測条件時間で保守的に予測する。
    # Exp027は1000本条件の時間を観測するまでは、木数に比例した外挿を使う。
    future = {27:164+28, 28:129+28, 29:109+28, 30:73+28, 31:63+28, 32:28}[number]
    unit = max(costs[-5:]) if costs else 0
    estimate = prior + elapsed + unit * (remaining + future)
    er.write_json(er.OUTPUT / f"{prefix(number)}_time_budget.json",
                  dict(prior_seconds=prior, current_seconds=elapsed, forecast_seconds=estimate,
                       remaining_conditions=remaining, limit_seconds=LIMIT, basis="recent max condition wall; all future grids + max seed groups"))
    if prior + elapsed > LIMIT or estimate > LIMIT:
        raise RuntimeError("累計30分超の見込み。新条件に着手せず停止し、途中結果を保持。")


def reproduce(number, params, cid, fold, payload, row, train, vi, info):
    if number == 27:
        old_ids = {(100,.1): "tuned_A", (300,.05): "tuned_B", (500,.03): "tuned_C"}
        old_id = old_ids.get((params["n_estimators"], params["learning_rate"]))
        if old_id is None:
            return None
        old_prefix = "exp017_xgboost"
        old = load(er.OUTPUT / old_prefix / "models" / f"{old_id}_outer_fold{fold}.pkl")
        old_info = old["signature"]["preprocessing"]
    else:
        selection = json.loads((er.OUTPUT / f"{prefix(number-1)}_selection.json").read_text(encoding="utf-8"))
        if key(params) != key(selection["best_parameters"]):
            return None
        old_prefix = prefix(number-1)
        old_id = selection["best"]["condition"]
        checkpoint = next(r for r in json.loads((er.OUTPUT / old_prefix / "checkpoints.json").read_text(encoding="utf-8")) if r["condition"] == old_id)
        old = load(checkpoint["paths"][str(fold)])
        old_info = old["preprocessing"]
    assert info == old_info and key(payload["params"]) == key(old["params"])
    # 生のfloat32同士は完全一致。CSVは既存規則の1e-14だけを許容する。
    np.testing.assert_array_equal(payload["train_proba"], old["train_proba"])
    np.testing.assert_array_equal(payload["valid_proba"], old["valid_proba"])
    assert payload["model"].get_booster().get_dump(dump_format="json",with_stats=True) == old["model"].get_booster().get_dump(dump_format="json",with_stats=True)
    d = read(f"{old_prefix}_details.csv")
    previous = d[(d.condition == old_id) & (d.fold == fold)].iloc[0]
    for column in ["train_accuracy", "validation_accuracy"]:
        np.testing.assert_allclose(row[column], previous[column], atol=1e-14, rtol=1e-14)
    oof = read(f"{old_prefix}_oof.csv")
    oof = oof[(oof.condition == old_id) & (oof.fold == fold)]
    assert oof.PassengerId.tolist() == train.iloc[vi].PassengerId.tolist()
    np.testing.assert_array_equal(oof.prediction, payload["valid_proba"] > .5)
    np.testing.assert_allclose(oof.probability, payload["valid_proba"], atol=1e-14, rtol=1e-14)
    return dict(previous=old_prefix, previous_condition=old_id, condition=cid, fold=fold,
                status="PASS", float32_arrays_and_tree_dump="exact", csv_atol=1e-14, csv_rtol=1e-14)


def run(number):
    started = perf_counter()
    name = prefix(number)
    folder = er.OUTPUT / name
    if folder.exists():
        raise FileExistsError(f"既存成果物を保持するため停止: {folder}")
    (folder / "models").mkdir(parents=True)
    env = er.environment()
    saved = json.loads((er.OUTPUT / "exp017_xgboost_parameters.json").read_text(encoding="utf-8"))
    assert all(env["versions"][p] == v for p,v in saved["environment"]["versions"].items())
    base = original()["params"] if number == 27 else json.loads((er.OUTPUT / f"{prefix(number-1)}_selection.json").read_text(encoding="utf-8"))["best_parameters"]
    assert base["early_stopping_rounds"] is None and base["n_jobs"] == 1 and base["random_state"] == 42
    configs, rules = grid_candidates(number, base)
    er.write_json(er.OUTPUT / f"{name}_candidate_rules.json", dict(base=base, rules=rules, grid_parameters=configs))
    train, y, splits = er.data()
    prepared = [er.prepare(train.iloc[ti],train.iloc[vi]) for ti,vi in splits]
    prior = registry()
    details, oof, curves, imps, structures, diagnostics = [], [], [], [], [], []
    params_by_fold, preprocessing, checks, checkpoints, aliases, audit = {}, {}, [], [], [], []
    costs = []
    index = {}
    # Exp017の3条件、または直前最良を先に照合し、重大不一致時は新条件へ進まない。
    if number == 27:
        baseline = [i for i,p in enumerate(configs) if (p["n_estimators"],p["learning_rate"]) in [(100,.1),(300,.05),(500,.03)]]
    else:
        baseline = [i for i,p in enumerate(configs) if key(p) == key(base)]
    execution = baseline + [i for i in range(len(configs)) if i not in baseline]

    def condition(order, params, role, remaining):
        cid = f"c{order:03d}"
        signature = key(params)
        if signature in index:
            aliases.append(dict(condition=cid,reuse_condition=index[signature],phase=role,parameters=params))
            return
        budget(number,started,costs,remaining,base)
        begin = perf_counter()
        paths = {}
        for fold, ((ti,vi),(a,b,info)) in enumerate(zip(splits,prepared),1):
            path = folder / "models" / f"{cid}_fold{fold}.pkl"
            reused = signature in prior
            if reused:
                path = Path(prior[signature]["paths"][str(fold)])
                payload = load(path)
            else:
                model = XGBClassifier(**restore(params))
                assert er.clean(model.get_params()) == params
                with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
                    start = perf_counter(); model.fit(a, y.iloc[ti]); fit_time = perf_counter()-start
                    start = perf_counter(); pb = model.predict_proba(b)[:,1]; pred_time = perf_counter()-start
                    pa = model.predict_proba(a)[:,1]
                payload = dict(model=model,params=params,preprocessing=info,train_proba=pa,valid_proba=pb,
                               fit_seconds=fit_time,predict_seconds=pred_time,tree_count=model.get_booster().num_boosted_rounds(),
                               resolved_params=json.loads(model.get_booster().save_config()),model_bytes=len(pickle.dumps(model,protocol=5)),
                               target_sha256=hashlib.sha256(np.asarray(y.iloc[ti]).tobytes()).hexdigest(),
                               warnings=[dict(category=w.category.__name__,message=str(w.message)) for w in caught])
                with path.open("xb") as f:
                    pickle.dump(payload,f,protocol=5)
                audit.append(dict(condition=cid,fold=fold,fit_seconds=fit_time,tree_count=payload["tree_count"]))
                er.write_json(folder / "fit_audit.json", audit)
            # モデルをディスクから読み直して独立予測。再fitではない。
            payload = load(path)
            assert key(params) == key(payload["params"])
            verify_payload(payload,a,b,info,y.iloc[ti])
            assert payload["tree_count"] == effective(params)["n_estimators"]
            ma,mb = er.metrics(y.iloc[ti],payload["train_proba"]),er.metrics(y.iloc[vi],payload["valid_proba"])
            trees,nodes = tree_records(payload["model"])
            nodeframe = pd.DataFrame(nodes)
            nodeframe.to_csv(folder / f"{cid}_fold{fold}_nodes.csv",index=False)
            leaf = nodeframe[nodeframe.is_leaf].leaf_output.to_numpy()
            split = nodeframe[~nodeframe.is_leaf]
            diagnostics.append(dict(condition=cid,fold=fold,leaf_abs_mean=np.abs(leaf).mean(),leaf_abs_max=np.abs(leaf).max(),
                                    zero_leaf_fraction=(leaf==0).mean(),root_only_fraction=np.mean([t["nodes"]==1 for t in trees]),
                                    mean_split_gain=split.gain.mean(),mean_leaf_cover=nodeframe[nodeframe.is_leaf].cover.mean()))
            row = dict(experiment=f"{number:03d}",model="XGBoost",condition=cid,role=role,order=order,parameter_key=signature,
                       fold=fold,train_count=len(a),validation_count=len(b),train_accuracy=ma["accuracy"],
                       fit_seconds=payload["fit_seconds"],predict_seconds=payload["predict_seconds"],model_bytes=payload["model_bytes"],
                       tree_count=len(trees),total_nodes=sum(t["nodes"] for t in trees),total_leaves=sum(t["leaves"] for t in trees),
                       mean_tree_depth=np.mean([t["depth"] for t in trees]),mean_tree_nodes=np.mean([t["nodes"] for t in trees]),
                       mean_tree_leaves=np.mean([t["leaves"] for t in trees]),reused=reused,**effective(params),
                       **{f"validation_{k}":v for k,v in mb.items()})
            check = reproduce(number,params,cid,fold,payload,row,train,vi,info)
            if check:
                checks.append(check)
            details.append(row)
            for pid,truth,prob in zip(train.iloc[vi].PassengerId,y.iloc[vi],payload["valid_proba"]):
                oof.append(dict(condition=cid,fold=fold,PassengerId=int(pid),actual=int(truth),probability=float(prob),prediction=int(prob>.5)))
            with threadpool_limits(limits=1):
                for stage in er.stage_curves(payload["model"],"XGBoost",a,b,y.iloc[ti],y.iloc[vi]):
                    curves.append(dict(condition=cid,fold=fold,accuracy_gap=stage["train_accuracy"]-stage["validation_accuracy"],**stage))
            for method in ["gain","weight","cover","total_gain","total_cover"]:
                values = payload["model"].get_booster().get_score(importance_type=method)
                for feature in er.BASE:
                    imps.append(dict(condition=cid,fold=fold,feature=feature,method=method,importance=values.get(feature,0)))
            structures.extend(dict(condition=cid,fold=fold,**t) for t in trees)
            params_by_fold[f"{cid}_{fold}"] = dict(specified=params,resolved=payload["resolved_params"])
            preprocessing[f"{cid}_{fold}"] = info
            paths[str(fold)] = str(path)
        index[signature] = cid
        entry = dict(condition=cid,parameter_key=signature,paths=paths)
        checkpoints.append(entry)
        prior.setdefault(signature,entry)
        er.write_json(folder / "checkpoints.json",checkpoints)
        pd.DataFrame(details).to_csv(er.OUTPUT / f"{name}_partial_details.csv",index=False)
        costs.append(perf_counter()-begin)
        print(f"Exp{number} {cid} CV={np.mean([r['validation_accuracy'] for r in details if r['condition']==cid]):.9f} params={effective(params)} reused={reused}",flush=True)

    for position,ix in enumerate(execution):
        condition(ix,configs[ix],"grid",len(execution)-position)
    d,p,s = frames(details,oof)
    grid_best = select(s)[1]
    grid_params = json.loads(grid_best.parameter_key)
    grid_unique = len(index)
    if number == 32:
        local = local_candidates(grid_params)
        er.write_json(er.OUTPUT / f"{name}_local_rules.json",dict(grid_best=grid_params,local_parameters=local,rounding="floor(x+0.5); min1"))
        for i,params in enumerate(local,len(configs)):
            condition(i,params,"local",len(local)-(i-len(configs)))
        d,p,s = frames(details,oof)
    s,best,simple = select(s)
    for frame,suffix in [(d,"details"),(p,"oof"),(s,"summary"),(s.head(10),"top10"),(pd.DataFrame(curves),"learning_curves"),
                          (pd.DataFrame(imps),"importance"),(pd.DataFrame(structures),"structure"),(pd.DataFrame(diagnostics),"leaf_diagnostics")]:
        frame.to_csv(er.OUTPUT / f"{name}_{suffix}.csv",index=False)
    er.write_json(er.OUTPUT / f"{name}_parameters.json",dict(environment=env,parameters_by_fold=params_by_fold,
                   cv=dict(n_splits=5,shuffle=True,random_state=42),ddof=0,probability_policy="float32 output; metrics float64; threshold >0.5 tie0"))
    er.write_json(er.OUTPUT / f"{name}_preprocessing.json",preprocessing)
    assert len(checks) == (15 if number==27 else 5)
    er.write_json(er.OUTPUT / f"{name}_reproduction.json",dict(status="PASS",checks=checks,atol=1e-14,rtol=1e-14,
                   rationale="raw float32 probabilities/tree JSON exact; float64 CSV round trip only",independent_saved_model_prediction="all Folds exact"))
    er.write_json(er.OUTPUT / f"{name}_selection.json",dict(best=best.to_dict(),simple=simple.to_dict(),best_parameters=json.loads(best.parameter_key),
                   simple_parameters=json.loads(simple.parameter_key),grid_best=grid_best.to_dict(),aliases=aliases,grid_unique=grid_unique,unique_conditions=len(index)))
    draw(number,d,s,pd.DataFrame(curves),pd.DataFrame(imps),pd.DataFrame(diagnostics))
    er.write_json(er.OUTPUT / f"{name}_timing.json",dict(wall_seconds=perf_counter()-started,actual_classifier_fits=len(audit),
                   internal_trees=sum(x["tree_count"] for x in audit),unique_conditions=len(index),reused_folds=int(d.reused.sum()),
                   additional_verification_fits=0,grid_unique=grid_unique,aliases=aliases))
    print(f"COMPLETE Exp{number}: {best.condition} CV={best.mean_validation_accuracy:.9f}; fits={len(audit)}",flush=True)


def frames(details,oof):
    d,p = pd.DataFrame(details),pd.DataFrame(oof)
    s = er.summary(d,p)
    extra = d.groupby("condition",sort=False).agg(order=("order","first"),parameter_key=("parameter_key","first"),
              total_nodes=("total_nodes","sum"),total_leaves=("total_leaves","sum"),mean_tree_depth=("mean_tree_depth","mean"),
              mean_tree_nodes=("mean_tree_nodes","mean"),mean_tree_leaves=("mean_tree_leaves","mean"),
              **{n:(n,"first") for n in TARGETS})
    return d,p,s.merge(extra,on="condition",validate="one_to_one")


def heatmap(frame,x,y,metric,title,name):
    table = frame.pivot(index=y,columns=x,values=metric)
    fig,ax = plt.subplots(figsize=(10,6))
    im = ax.imshow(table,aspect="auto")
    for i in range(len(table)):
        for j in range(len(table.columns)):
            ax.text(j,i,f"{table.iloc[i,j]:.4f}",ha="center",va="center",fontsize=8,color="white")
    ax.set_xticks(range(len(table.columns)),table.columns)
    ax.set_yticks(range(len(table)),table.index)
    ax.set(xlabel=x,ylabel=y,title=title)
    fig.colorbar(im,ax=ax)
    er.save(fig,name)


def draw(number,d,s,curves,imp,diagnostics):
    name = prefix(number)
    order = s.sort_values("order")
    x = np.arange(len(order))
    for metric in ["accuracy","std_validation_accuracy","accuracy_gap"]:
        fig,ax = plt.subplots(figsize=(12,5))
        if metric == "accuracy":
            ax.plot(x,order.mean_train_accuracy,"o--",label="Train")
            ax.errorbar(x,order.mean_validation_accuracy,yerr=order.std_validation_accuracy,fmt="o-",label="CV +/- Fold SD")
            ax.axhline(.8484652564183038,ls=":",color="black",label="RF Exp012")
        else:
            ax.plot(x,order[metric],"o-",label=metric)
        ax.set_xticks(x,order.condition,rotation=90)
        ax.set(xlabel="Predefined condition (see summary CSV)",ylabel=metric,title=name)
        ax.legend();er.save(fig,f"{name}_{metric}")
    axes = list(SEARCH[number]) if number < 32 else []
    if len(axes) == 2:
        for metric in ["mean_validation_accuracy","mean_train_accuracy","std_validation_accuracy","accuracy_gap","oof_log_loss","mean_fit_seconds"]:
            heatmap(s,axes[0],axes[1],metric,name,f"{name}_{metric}_heatmap")
    for cost in ["total_nodes","mean_fit_seconds","mean_model_bytes"]:
        fig,ax = plt.subplots(figsize=(8,5));ax.scatter(s[cost],s.mean_validation_accuracy,c=s.order,cmap="viridis")
        ax.scatter(s.iloc[0][cost],s.iloc[0].mean_validation_accuracy,marker="*",s=180,label="Best")
        ax.set(xlabel=cost,ylabel="CV Accuracy",title=name);ax.legend();er.save(fig,f"{name}_{cost}")
    best = s.iloc[0].condition
    f = imp[(imp.condition==best)&(imp.method=="gain")].groupby("feature").importance
    fig,ax = plt.subplots(figsize=(8,5));ax.bar(f.mean().index,f.mean(),yerr=f.std(ddof=0))
    ax.set(ylabel="Mean split gain +/- Fold SD (not impurity)",title=f"{name} {best}");er.save(fig,f"{name}_importance")
    representatives = list(dict.fromkeys([best]+order.condition.head(1).tolist()+order.condition.tail(1).tolist()))
    fig,axs = plt.subplots(1,2,figsize=(14,5))
    for cid in representatives:
        f = curves[curves.condition==cid].groupby("iteration").mean(numeric_only=True)
        for ax,metric in zip(axs,["accuracy","log_loss"]):
            ax.plot(f.index,f[f"validation_{metric}"],label=f"{cid} valid")
            ax.plot(f.index,f[f"train_{metric}"],ls="--",label=f"{cid} train")
            ax.set(xlabel="Added trees",ylabel=metric,title="Diagnostic only; no post-hoc stopping");ax.legend(fontsize=7)
    er.save(fig,f"{name}_learning_curves")
    if number == 27:
        fig,axs = plt.subplots(1,3,figsize=(18,5))
        for rate,group in s.groupby("learning_rate"):
            ordered = group.sort_values("n_estimators")
            axs[0].plot(ordered.n_estimators,ordered.mean_validation_accuracy,"o-",label=f"lr={rate}")
            cid = group[group.n_estimators==1000].iloc[0].condition
            stages = curves[curves.condition==cid].groupby("iteration").mean(numeric_only=True)
            for ax,metric in zip(axs[1:],["accuracy","log_loss"]):
                ax.plot(stages.index,stages[f"validation_{metric}"],label=f"lr={rate} valid")
                ax.plot(stages.index,stages[f"train_{metric}"],ls="--",alpha=.6,label=f"lr={rate} train")
                ax.set(xlabel="Added trees",ylabel=metric,title="1000-tree diagnostic (not selection)")
        axs[0].set(xlabel="n_estimators",ylabel="CV Accuracy",title="Learning-rate / tree-count interaction")
        for ax in axs:ax.legend(fontsize=7)
        er.save(fig,f"{name}_learning_rate_interaction")
    root = read(f"{name}_structure.csv").groupby(["condition","root_feature"]).size().unstack(fill_value=0)
    root.to_csv(er.OUTPUT / f"{name}_root_distribution.csv")
    ax = root.div(root.sum(axis=1),axis=0).plot.bar(stacked=True,figsize=(12,5))
    ax.set(ylabel="Root fraction",title=name);er.save(ax.figure,f"{name}_root_features")
    if number in [28,30,31]:
        # 葉出力と木構造の効果を分ける。ゼロ化は入力特徴量の除去とは異なる。
        fig,axs = plt.subplots(1,3,figsize=(15,5))
        diagnostic = diagnostics.groupby("condition").mean(numeric_only=True).reindex(order.condition)
        for ax,metric in zip(axs,["leaf_abs_mean","zero_leaf_fraction","root_only_fraction"]):
            ax.plot(x,diagnostic[metric],"o-");ax.set_xticks(x,order.condition,rotation=90);ax.set(title=metric,xlabel="Condition")
        er.save(fig,f"{name}_leaf_effects")
    if number == 32:
        rules = json.loads((er.OUTPUT / f"{name}_local_rules.json").read_text(encoding="utf-8"))
        lookup = {r.parameter_key:r for r in s.itertuples()}
        local = pd.DataFrame([dict(n_estimators=p["n_estimators"],learning_rate=p["learning_rate"],accuracy=lookup[key(p)].mean_validation_accuracy) for p in rules["local_parameters"]])
        heatmap(local,"n_estimators","learning_rate","accuracy","Predefined local grid",f"{name}_local_heatmap")
        fig,ax = plt.subplots(figsize=(12,6))
        for cid in s.head(10).condition:
            f = d[d.condition==cid];ax.plot(f.fold,f.validation_accuracy,"o-",label=cid)
        ax.set(xlabel="Fold",ylabel="Validation Accuracy",title="Top10 predefined final conditions");ax.legend(fontsize=8)
        er.save(fig,f"{name}_top10_folds")


if __name__ == "__main__":
    run(int(sys.argv[1]))
