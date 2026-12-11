"""Exp020：外側5Fold/内側5Foldを明示し、OOF確率だけでメタ学習する。"""

from pathlib import Path
from time import perf_counter
import sys
import json
import pickle
import hashlib
import warnings

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import ensemble_runner as er
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

MODELS=["RandomForest","GradientBoosting","XGBoost","LightGBM","CatBoost"]
PREFIX="exp020_stacking"


def fit_meta(matrix,truth,valid,condition,fold,folder,audit):
    """メタ入力は確率だけ。全データOOFを分割して学習/評価する近道は使わない。"""
    path=folder/f"meta_{condition}_fold{fold}.pkl"
    model=LogisticRegression(random_state=42)
    signature={"input_sha256":hashlib.sha256(matrix.tobytes()).hexdigest(),
               "target_sha256":hashlib.sha256(np.asarray(truth).tobytes()).hexdigest(),"params":model.get_params()}
    if path.exists():
        with path.open("rb") as f:payload=pickle.load(f)
        assert payload["signature"]==signature
        return payload
    with warnings.catch_warnings(record=True) as caught,threadpool_limits(limits=1):
        started=perf_counter();model.fit(matrix,truth);seconds=perf_counter()-started
        started=perf_counter();prob=model.predict_proba(valid)[:,1];predict_seconds=perf_counter()-started
        train_prob=model.predict_proba(matrix)[:,1]
    payload={"signature":signature,"model":model,"fit_seconds":seconds,"predict_seconds":predict_seconds,
             "valid_proba":prob,"train_proba":train_prob,"model_bytes":len(pickle.dumps(model,protocol=5)),
             "warnings":[{"category":w.category.__name__,"message":str(w.message)} for w in caught]}
    with path.open("xb") as f:pickle.dump(payload,f,protocol=5)
    audit.append({"condition":condition,"outer_fold":fold,"fit_seconds":seconds,"status":"completed"})
    er.write_json(folder.parent/"meta_fit_audit.json",audit)
    return payload


def main():
    started=perf_counter();folder=er.OUTPUT/PREFIX;cache=folder/"models";cache.mkdir(parents=True,exist_ok=True)
    train,y,outer_splits=er.data();base_audit=[];meta_audit=[]
    for file,rows in [(folder/"fit_audit.json",base_audit),(folder/"meta_fit_audit.json",meta_audit)]:
        if file.exists():rows.extend(json.loads(file.read_text(encoding="utf-8")))
    details=[];oof=[];inner_oof=[];split_checks=[];coefficients=[];outer_preprocessing={};inner_preprocessing={};resolved={};warnings_rows=[]
    reference_prefix={"RandomForest":"exp016_references","GradientBoosting":"exp016_gradientboosting",
                      "XGBoost":"exp017_xgboost","LightGBM":"exp018_lightgbm","CatBoost":"exp019_catboost"}
    reference_oof={name:pd.read_csv(er.OUTPUT/f"{prefix}_oof.csv") for name,prefix in reference_prefix.items()}
    reference_params={name:json.loads((er.OUTPUT/f"{prefix}_parameters.json").read_text(encoding="utf-8")) for name,prefix in reference_prefix.items()}
    for outer_fold,(oti,ovi) in enumerate(outer_splits,1):
        raw_train=train.iloc[oti];raw_valid=train.iloc[ovi];ya=y.iloc[oti];yb=y.iloc[ovi]
        # 外側学習データだけで5分割し、その中でベースモデルのOOFを生成する。
        inner=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
        z_train=np.full((len(oti),5),np.nan);coverage=np.zeros(len(oti),dtype=int)
        inner_cost=np.zeros(5)
        for inner_fold,(iti,ivi) in enumerate(inner.split(raw_train,ya),1):
            ia=raw_train.iloc[iti];ib=raw_train.iloc[ivi]
            er.assert_nested_split(raw_train.PassengerId,raw_valid.PassengerId,ia.PassengerId,ib.PassengerId)
            a,b,info=er.prepare(ia,ib)
            inner_preprocessing[f"outer{outer_fold}_inner{inner_fold}"]=info
            coverage[ivi]+=1
            split_checks.append({"outer_fold":outer_fold,"inner_fold":inner_fold,"outer_train_count":len(oti),
                                 "outer_valid_count":len(ovi),"inner_train_count":len(iti),"inner_valid_count":len(ivi),
                                 "inner_train_valid_disjoint":True,"no_outer_valid_in_inner":True})
            for number,name in enumerate(MODELS):
                config={"id":name,"model":name,"variant":"A","role":"standard_base"}
                payload=er.fit_cached(name,config,a,b,ya.iloc[iti],inner_fold,cache,base_audit,info,context=f"outer{outer_fold}_inner")
                z_train[ivi,number]=payload["valid_proba"];inner_cost[number]+=payload["fit_seconds"]
                resolved[f"outer{outer_fold}_inner{inner_fold}_{name}"]={"specified":payload["params"],"resolved":payload["resolved_params"]}
                for w in payload["warnings"]:warnings_rows.append(dict(model=name,outer_fold=outer_fold,inner_fold=inner_fold,**w))
                for w in payload["lightgbm_logs"]:warnings_rows.append(dict(model=name,outer_fold=outer_fold,inner_fold=inner_fold,category=f"LightGBM {w['level']}",message=w["message"]))
        assert np.isfinite(z_train).all() and (coverage==1).all()
        for row,(pid,truth) in enumerate(zip(raw_train.PassengerId,ya)):
            inner_oof.append({"outer_fold":outer_fold,"PassengerId":pid,"actual":truth,
                              **{name:float(z_train[row,i]) for i,name in enumerate(MODELS)}})
        # 各ベースを外側学習の全体で改めてfitし、完全未使用の外側検証へ予測する。
        # 過去の標準OOFは再現照合だけに使い、メタの訓練入力へ混ぜない。
        a,b,info=er.prepare(raw_train,raw_valid);outer_preprocessing[str(outer_fold)]=info
        z_valid=np.zeros((len(ovi),5));full_train=np.zeros((len(oti),5));fit_cost=[];pred_cost=[];sizes=[];tree_counts=[]
        for number,name in enumerate(MODELS):
            config={"id":name,"model":name,"variant":"A","role":"standard_base"}
            payload=er.fit_cached(name,config,a,b,ya,outer_fold,cache,base_audit,info,context="outer_refit")
            z_valid[:,number]=payload["valid_proba"];full_train[:,number]=payload["train_proba"]
            fit_cost.append(payload["fit_seconds"]);pred_cost.append(payload["predict_seconds"]);sizes.append(payload["model_bytes"])
            tree_counts.append(payload["tree_count"])
            condition="RF" if name=="RandomForest" else "standard"
            old=reference_oof[name];old=old[(old.condition==condition)&(old.fold==outer_fold)]
            assert old.PassengerId.tolist()==raw_valid.PassengerId.tolist()
            np.testing.assert_allclose(old.probability,payload["valid_proba"],atol=1e-14,rtol=1e-14)
            expected=reference_params[name]["parameters_by_fold"][f"{condition}_{outer_fold}"]["specified"]
            assert payload["params"]==expected,"調整最高条件ではなく標準設定を使う。"
            resolved[f"outer{outer_fold}_refit_{name}"]={"specified":payload["params"],"resolved":payload["resolved_params"]}
            for w in payload["warnings"]:warnings_rows.append(dict(model=name,outer_fold=outer_fold,inner_fold=0,**w))
            for w in payload["lightgbm_logs"]:warnings_rows.append(dict(model=name,outer_fold=outer_fold,inner_fold=0,category=f"LightGBM {w['level']}",message=w["message"]))
        # Aは確率単純平均。B/Cは同じOOF行列の5列/2列をそれぞれメタに使う。
        for condition,columns in [("soft_voting_5",list(range(5))),("stacking_5",list(range(5))),("stacking_RF_CB",[0,4])]:
            if condition=="soft_voting_5":
                begin=perf_counter();proba=z_valid.mean(axis=1);meta_predict=perf_counter()-begin
                train_prob=full_train.mean(axis=1);meta_fit=0.;meta_size=0
                train_definition="in-sample outer-refit base probability average"
            else:
                payload=fit_meta(z_train[:,columns],ya,z_valid[:,columns],condition,outer_fold,cache,meta_audit)
                proba=payload["valid_proba"];train_prob=payload["train_proba"]
                meta_fit=payload["fit_seconds"];meta_predict=payload["predict_seconds"];meta_size=payload["model_bytes"]
                model=payload["model"];train_definition="meta resubstitution on inner OOF base features (not ordinary base in-sample training accuracy)"
                for name,coefficient in zip([MODELS[i] for i in columns],model.coef_[0]):
                    coefficients.append({"condition":condition,"outer_fold":outer_fold,"base_model":name,"coefficient":float(coefficient),"intercept":float(model.intercept_[0])})
                resolved[f"outer{outer_fold}_{condition}_meta"]={"specified":model.get_params(),"n_iter":model.n_iter_.tolist()}
                for w in payload["warnings"]:warnings_rows.append(dict(model=condition,outer_fold=outer_fold,inner_fold=0,**w))
            mb=er.metrics(yb,proba)
            # 条件間で共有した計算は実際のfit数を別監査へ記録。費用の二重集計をしない。
            required_inner=0 if condition=="soft_voting_5" else inner_cost[columns].sum()
            row={"experiment":"020","model":"Stacking","condition":condition,"role":"integration","fold":outer_fold,
                 "train_count":len(oti),"validation_count":len(ovi),"feature_count":len(columns),
                 "train_accuracy":er.metrics(ya,train_prob)["accuracy"],"train_accuracy_definition":train_definition,
                 "fit_seconds":float(required_inner+np.asarray(fit_cost)[columns].sum()+meta_fit),
                 "predict_seconds":float(np.asarray(pred_cost)[columns].sum()+meta_predict),
                 "model_bytes":int(np.asarray(sizes)[columns].sum()+meta_size),"tree_count":int(np.asarray(tree_counts)[columns].sum()),
                 "fit_time_definition":"attributed necessary inner+refit+meta cost; shared across integration conditions"}
            row.update({f"validation_{k}":v for k,v in mb.items()});details.append(row)
            for pid,truth,probability in zip(raw_valid.PassengerId,yb,proba):
                oof.append({"experiment":"020","model":"Stacking","condition":condition,"fold":outer_fold,"PassengerId":pid,
                            "actual":truth,"probability":float(probability),"prediction":int(probability>.5)})
            print(f"Exp020 outerFold{outer_fold} {condition}: {mb['accuracy']:.6f}",flush=True)
    d=pd.DataFrame(details);p=pd.DataFrame(oof);s=er.summary(d,p)
    assert len(base_audit)==150 and len(meta_audit)==10
    for frame,suffix in [(d,"details"),(p,"oof"),(s,"summary"),(pd.DataFrame(inner_oof),"inner_oof"),
                          (pd.DataFrame(split_checks),"split_checks"),(pd.DataFrame(coefficients),"meta_coefficients"),
                          (pd.DataFrame(warnings_rows,columns=["model","outer_fold","inner_fold","category","message"]),"warnings")]:
        frame.to_csv(er.OUTPUT/f"{PREFIX}_{suffix}.csv",index=False)
    env=er.environment();env["model_size"]="sum of constituent model pickle protocol5 bytes, uncompressed; external preprocessing excluded"
    er.write_json(er.OUTPUT/f"{PREFIX}_parameters.json",{"environment":env,"base_models":MODELS,"parameters_by_fold":resolved,
        "configs":[{"id":a,"model":"Stacking"} for a in ["soft_voting_5","stacking_5","stacking_RF_CB"]],
        "outer_cv":{"n_splits":5,"shuffle":True,"random_state":42},"inner_cv":{"n_splits":5,"shuffle":True,"random_state":42},
        "outer_preprocessing":outer_preprocessing,"inner_preprocessing":inner_preprocessing,
        "meta_input":"base survival probabilities only; no passthrough","no_best_tuned_base_parameters":True,
        "training_accuracy_caution":"stacking meta resubstitution on inner OOF vs other models full-base in-sample training; not directly comparable"})
    er.write_json(er.OUTPUT/f"{PREFIX}_preprocessing.json",outer_preprocessing)
    er.draw_experiment(PREFIX,d,s,pd.DataFrame(),pd.DataFrame())
    timing_path=er.OUTPUT/f"{PREFIX}_timing.json"
    prior=json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else {}
    history=prior.get("invocation_wall_seconds",[prior["wall_seconds"]] if prior else []);history.append(perf_counter()-started)
    er.write_json(timing_path,{"wall_seconds":sum(history),"latest_invocation_wall_seconds":history[-1],"invocation_wall_seconds":history,"actual_model_fits":160,
        "base_inner_fits":125,"base_outer_refits":25,"meta_fits":10,"internal_trees":sum(a.get("tree_count",0) for a in base_audit),
        "actual_fit_seconds":sum(a["fit_seconds"] for a in base_audit)+sum(a["fit_seconds"] for a in meta_audit),
        "note":"condition-wise attributed costs share base fits and must not be summed for actual runtime"})
    print(s.to_string(index=False));print("PASS: external folds never used in inner preprocessing/base/meta fit. 150 bases+10 meta fits.")


if __name__=="__main__":main()
