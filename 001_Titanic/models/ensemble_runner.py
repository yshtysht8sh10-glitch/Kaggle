"""Exp016〜020共通：同じ分割・Fold内補完・評価・CPU条件を保つ。

標準設定の比較と小規模な指定比較を区別する。検証データはfitへ渡さず、
学習過程はfit後に調べる。Early Stoppingや検証精度による木の切詰めはしない。
"""

import os
for _name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_name] = "1"
from pathlib import Path
from time import perf_counter
import importlib.util
import importlib.metadata
import json
import hashlib
import pickle
import platform
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score, log_loss
from threadpoolctl import threadpool_limits, threadpool_info

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "analysis"
BASE = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]
MODEL_NAMES = {"016":"GradientBoosting", "017":"XGBoost", "018":"LightGBM", "019":"CatBoost"}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


NUMERIC = load_module("numeric_reference", ROOT / "models/DecisionTree/experiment_runner.py")
FEATURES = load_module("exp015_native_features", ROOT / "models/RandomForest/feature_engineering.py")


def clean(value):
    """JSONには非標準NaNやnumpy型を残さず、未指定値も明示する。"""
    if isinstance(value, dict): return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value): return str(value)
    if isinstance(value, Path): return str(value)
    if value is None or isinstance(value,(str,int,float,bool)): return value
    return repr(value)


def write_json(path, data):
    path.write_text(json.dumps(clean(data),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def environment():
    return {"python":platform.python_version(),"platform":platform.platform(),"processor":platform.processor(),
            "logical_cpu_count":os.cpu_count(),"cpu_only":True,"thread_policy":"1 for native libraries and threadpool_limits; RF n_jobs=None preserved",
            "versions":{p:importlib.metadata.version(p) for p in ["numpy","scipy","pandas","scikit-learn","matplotlib","xgboost","lightgbm","catboost","threadpoolctl"]},
            "threadpools":threadpool_info(),"model_size":"pickle protocol=5, no compression; mean bytes/Fold; preprocessing excluded for every ordinary model",
            "timing":"fit only; validation predict_proba only; curves/serialization/preprocessing excluded; same CPU thread limit"}


def data():
    train,X,y,splits=NUMERIC.load_cv_data()
    assert len(train)==891 and X.columns.tolist()==BASE
    return train,y,splits


def assert_nested_split(outer_train,outer_valid,inner_train,inner_valid):
    """内側で外側検証行を使う誤りを早期に検出する。ID集合で明示的に検査。"""
    ot,ov,it,iv=map(set,[outer_train,outer_valid,inner_train,inner_valid])
    assert ot.isdisjoint(ov) and it.isdisjoint(iv)
    assert it | iv == ot and (it | iv).isdisjoint(ov)


def prepare(a,b,variant="A"):
    """数値は既存関数そのものを再利用。カテゴリCのRare辞書も学習側だけ。"""
    a=a.drop(columns="Survived",errors="ignore");b=b.drop(columns="Survived",errors="ignore")
    aa=a[BASE].copy();bb=b[BASE].copy()
    for f in [aa,bb]:f["Sex"]=f.Sex.map({"male":0,"female":1})
    medians=aa.median();aa,bb=NUMERIC.prepare_numeric_fold(aa,bb)
    info={"medians":medians.to_dict(),"training_ids":a.PassengerId.tolist(),"validation_ids":b.PassengerId.tolist(),"variant":variant}
    assert set(info["training_ids"]).isdisjoint(info["validation_ids"])
    if variant in ["B","C"]:
        for f,raw in [(aa,a),(bb,b)]:
            f["Sex"]=raw.Sex.astype("string").fillna("Unknown").astype(str)
            f["Pclass"]=raw.Pclass.astype("string").fillna("Unknown").astype(str)
        info["cat_features"]=["Sex","Pclass"]
        if variant=="C":
            additions=["Embarked","Title","CabinDeck","TicketPrefix"]
            prep=FEATURES.FoldPreprocessor(additions).fit(a)
            # OHEせず同じ行単位抽出・学習頻度によるRare変換をネイティブカテゴリへ。
            # CatBoost内部のカテゴリ統計もfitに渡す学習データだけから計算される。
            for f,raw in [(aa,a),(bb,b)]:
                cats=prep._categorical(FEATURES.create_row_features(raw))
                for name in additions:f[name]=cats[name].fillna("Unknown").astype(str)
            info["cat_features"]+=additions;info["exp015_fit_metadata"]=prep.metadata()
    else:info["cat_features"]=[]
    assert aa.index.equals(a.index) and bb.index.equals(b.index) and aa.columns.equals(bb.columns)
    assert not aa.isna().any().any() and not bb.isna().any().any()
    info["columns"]=aa.columns.tolist()
    return aa,bb,info


def factory(model,config=None):
    c=config or {};variant=c.get("variant","A")
    if model=="DecisionTree": return DecisionTreeClassifier(max_depth=8,min_samples_leaf=7,random_state=42)
    if model=="RandomForest":
        expected=json.loads((OUTPUT/"exp012_submission_parameters.json").read_text(encoding="utf-8"))["model_parameters"]
        result=RandomForestClassifier(**expected);assert result.get_params()==expected and len(expected)==19
        return result
    if model=="GradientBoosting": result=GradientBoostingClassifier(random_state=42)
    elif model=="XGBoost":
        from xgboost import XGBClassifier
        result=XGBClassifier(objective="binary:logistic",eval_metric="logloss",random_state=42,device="cpu",n_jobs=1)
    elif model=="LightGBM":
        from lightgbm import LGBMClassifier
        result=LGBMClassifier(objective="binary",random_state=42,device_type="cpu",n_jobs=1)
    elif model=="CatBoost":
        from catboost import CatBoostClassifier
        cats=[] if variant=="A" else ["Sex","Pclass"]
        if variant=="C":cats += ["Embarked","Title","CabinDeck","TicketPrefix"]
        # verbose/allow_writing_filesは出力制御だけ。eval_setなしなので最良木への切詰めなし。
        result=CatBoostClassifier(random_seed=42,task_type="CPU",thread_count=1,verbose=False,
                                 allow_writing_files=False,cat_features=cats)
    else: raise ValueError(model)
    if "trees" in c:result.set_params(**{"iterations" if model=="CatBoost" else "n_estimators":c["trees"],"learning_rate":c["learning_rate"]})
    return result


def configurations(experiment):
    name=MODEL_NAMES[experiment]
    rows=[{"id":"standard","role":"standard","model":name,"variant":"A"}]
    aliases={}
    for label,n,lr in [("A",100,.1),("B",300,.05),("C",500,.03)]:
        if name in ["GradientBoosting","LightGBM"] and label=="A":
            aliases["tuned_A"]="standard";continue
        rows.append({"id":f"tuned_{label}","role":"adjusted","model":name,"variant":"A","trees":n,"learning_rate":lr})
    if name=="CatBoost":
        rows += [{"id":"categorical_B","role":"categorical","model":name,"variant":"B"},
                 {"id":"extended_C","role":"categorical","model":name,"variant":"C"}]
    return rows,aliases


def metrics(truth,proba):
    # 各モデルのpredictと同じく、確率同点はclasses_[0]へ。正解ラベルは採点時だけ。
    proba=np.asarray(proba,dtype=np.float64)
    prediction=(proba>.5).astype(int)
    tn,fp,fn,tp=confusion_matrix(truth,prediction,labels=[0,1]).ravel()
    return {"accuracy":accuracy_score(truth,prediction),"precision":precision_score(truth,prediction,zero_division=0),
            "recall":recall_score(truth,prediction,zero_division=0),"f1":f1_score(truth,prediction,zero_division=0),
            "roc_auc":roc_auc_score(truth,proba),"log_loss":log_loss(truth,proba,labels=[0,1]),
            "tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}


class LightLogger:
    """警告を無条件抑制せず、全メッセージをモデル/Foldとともに記録する。"""
    def __init__(self):self.rows=[];self.context=""
    def info(self,message):self.rows.append({"context":self.context,"level":"warning" if "[Warning]" in message else "info","message":message})
    def warning(self,message):self.rows.append({"context":self.context,"level":"warning","message":message})


LIGHT_LOGGER=LightLogger()


def fit_cached(model_name,config,a,b,ya,fold,folder,audit,info,context="outer"):
    """自作チェックポイントのみ再利用し、失敗時にも既存Foldを重複学習しない。

    キャッシュの訓練/検証ID・前処理・設定一致を検査する。過去実験のモデルを
    メタ学習へ流用せず、Stackingの内側は専用の別パスに保存する。
    """
    key=f"{config['id']}_{context}_fold{fold}";path=folder/f"{key}.pkl"
    model=factory(model_name,config)
    signature=clean({"config":config,"params":model.get_params(),"preprocessing":info,
                     "training_target_sha256":hashlib.sha256(np.asarray(ya).tobytes()).hexdigest()})
    if path.exists():
        with path.open("rb") as f:payload=pickle.load(f)
        assert payload["signature"]==signature,"既存キャッシュと条件が異なります。上書きせず停止します。"
        # CatBoostの予測APIは学習時thread_countとは別に指定が必要。
        # 既に学習済みなら追加fitなしで1スレッド推論を計測し直す。
        if model_name=="CatBoost" and payload.get("prediction_thread_count")!=1:
            fitted=payload["model"]
            begin=perf_counter();prob=fitted.predict_proba(b,thread_count=1)[:,1];seconds=perf_counter()-begin
            np.testing.assert_allclose(prob,payload["valid_proba"],atol=1e-14,rtol=1e-14)
            payload.update(valid_proba=prob,train_proba=fitted.predict_proba(a,thread_count=1)[:,1],
                           predict_seconds=seconds,prediction_thread_count=1)
            with path.open("wb") as f:pickle.dump(payload,f,protocol=5)
            for entry in audit:
                if entry["key"]==key:entry.update(predict_seconds=seconds,prediction_thread_count=1)
            write_json(folder.parent/"fit_audit.json",audit)
        return payload
    LIGHT_LOGGER.context=key
    if model_name=="LightGBM":
        import lightgbm
        lightgbm.register_logger(LIGHT_LOGGER)
    entry={"key":key,"model":model_name,"condition":config["id"],"context":context,"fold":fold,"status":"started"}
    audit.append(entry);write_json(folder.parent/"fit_audit.json",audit)
    with warnings.catch_warnings(record=True) as caught,threadpool_limits(limits=1):
        start=perf_counter();model.fit(a,ya);fit_seconds=perf_counter()-start
        predict_args={"thread_count":1} if model_name=="CatBoost" else {}
        start=perf_counter();valid_proba=model.predict_proba(b,**predict_args)[:,1];predict_seconds=perf_counter()-start
        train_proba=model.predict_proba(a,**predict_args)[:,1]
    warning_rows=[{"category":w.category.__name__,"message":str(w.message)} for w in caught]
    assert model.classes_.tolist()==[0,1]
    assert np.isfinite(valid_proba).all() and ((valid_proba>=0)&(valid_proba<=1)).all()
    # 実際のpredictも確認。全モデルで確率平均とラベルの対応を確定する。
    with threadpool_limits(limits=1):
        np.testing.assert_array_equal(model.predict(b,**predict_args).ravel(),(valid_proba>.5).astype(int))
    resolved={}
    if model_name=="CatBoost":resolved=model.get_all_params();count=model.tree_count_
    elif model_name=="XGBoost":resolved=json.loads(model.get_booster().save_config());count=model.get_booster().num_boosted_rounds()
    elif model_name=="LightGBM":resolved=model.booster_.params;count=model.booster_.num_trees()
    elif model_name=="GradientBoosting":count=model.n_estimators_
    elif model_name=="RandomForest":count=len(model.estimators_)
    else:count=1
    model_bytes=pickle.dumps(model,protocol=5)
    entry.update(status="completed",fit_seconds=fit_seconds,predict_seconds=predict_seconds,tree_count=int(count))
    payload={"signature":signature,"model":model,"train_proba":train_proba,"valid_proba":valid_proba,
             "fit_seconds":fit_seconds,"predict_seconds":predict_seconds,"model_bytes":len(model_bytes),
             "params":clean(model.get_params()),"resolved_params":clean(resolved),"tree_count":int(count),
             "warnings":warning_rows,"prediction_thread_count":1,
             "lightgbm_logs":[r for r in LIGHT_LOGGER.rows if r["context"]==key]}
    with path.open("xb") as f:pickle.dump(payload,f,protocol=5)
    write_json(folder.parent/"fit_audit.json",audit)
    return payload


def stage_curves(model,name,a,b,ya,yb):
    """学習済みモデルから追加fitなしで曲線を計算。検証の最良反復を採用しない。"""
    rows=[]
    def add(n,pa,pb):
        def loss(y,p):
            # float32を返すXGBoost等では手計算のclipとsklearnのclipが
            # 異なり得る。最終指標と同じ関数・同じdtypeで一貫して採点する。
            return float(log_loss(y,np.asarray(p,dtype=np.float64),labels=[0,1]))
        rows.append({"iteration":n,"train_accuracy":(np.asarray(ya)==(pa>.5)).mean(),
                     "validation_accuracy":(np.asarray(yb)==(pb>.5)).mean(),
                     "train_log_loss":loss(ya,pa),"validation_log_loss":loss(yb,pb)})
    if name=="GradientBoosting":
        for n,(pa,pb) in enumerate(zip(model.staged_predict_proba(a),model.staged_predict_proba(b)),1):add(n,pa[:,1],pb[:,1])
    elif name=="CatBoost":
        for n,(pa,pb) in enumerate(zip(model.staged_predict_proba(a,thread_count=1),model.staged_predict_proba(b,thread_count=1)),1):add(n,pa[:,1],pb[:,1])
    elif name in ["XGBoost","LightGBM"]:
        total=model.get_booster().num_boosted_rounds() if name=="XGBoost" else model.booster_.num_trees()
        for n in sorted(set([1,total]+list(range(10,total+1,10)))):
            args={"iteration_range":(0,n)} if name=="XGBoost" else {"num_iteration":n}
            add(n,model.predict_proba(a,**args)[:,1],model.predict_proba(b,**args)[:,1])
    if rows:
        args={"thread_count":1} if name=="CatBoost" else {}
        np.testing.assert_allclose(rows[-1]["validation_log_loss"],log_loss(yb,np.asarray(model.predict_proba(b,**args)[:,1],dtype=np.float64)),rtol=1e-10,atol=1e-12)
    return rows


def structure(model,name):
    """木の成長方式が異なるため、同じ木数でも複雑さが同じとは扱わない。"""
    if name=="LightGBM":
        def depth(node):return 0 if "leaf_index" in node or "split_index" not in node else 1+max(depth(node["left_child"]),depth(node["right_child"]))
        return [{"tree":i,"depth":depth(t["tree_structure"]),"leaves":t["num_leaves"]} for i,t in enumerate(model.booster_.dump_model()["tree_info"])]
    if name in ["GradientBoosting","RandomForest","DecisionTree"]:
        estimators=[model] if name=="DecisionTree" else np.asarray(model.estimators_,dtype=object).ravel()
        return [{"tree":i,"depth":t.get_depth(),"leaves":t.get_n_leaves(),"nodes":t.tree_.node_count} for i,t in enumerate(estimators)]
    if name=="CatBoost":return [{"tree":i,"leaves":int(n),"depth":int(np.log2(n))} for i,n in enumerate(model.get_tree_leaf_counts())]
    return []


def summary(details,oof):
    rows=[]
    for condition,f in details.groupby("condition",sort=False):
        p=oof[oof.condition==condition];row={"experiment":str(f.experiment.iloc[0]),"model":f.model.iloc[0],"condition":condition,"role":f.role.iloc[0],
            "mean_train_accuracy":f.train_accuracy.mean(),"mean_validation_accuracy":f.validation_accuracy.mean(),
            "std_validation_accuracy":f.validation_accuracy.std(ddof=0),"min_validation_accuracy":f.validation_accuracy.min(),
            "max_validation_accuracy":f.validation_accuracy.max(),"accuracy_gap":f.train_accuracy.mean()-f.validation_accuracy.mean(),
            "mean_fit_seconds":f.fit_seconds.mean(),"total_fit_seconds":f.fit_seconds.sum(),"mean_predict_seconds":f.predict_seconds.mean(),
            "mean_model_bytes":f.model_bytes.mean(),"mean_tree_count":f.tree_count.mean()}
        row.update({f"oof_{k}":v for k,v in metrics(p.actual,p.probability).items()});rows.append(row)
    return pd.DataFrame(rows)


def run_cv(experiment,configs,prefix=None):
    started=perf_counter();prefix=prefix or f"exp{experiment}_{MODEL_NAMES[experiment].lower()}"
    folder=OUTPUT/prefix;cache=folder/"models";cache.mkdir(parents=True,exist_ok=True)
    requested=folder/"request.json"
    if requested.exists():assert json.loads(requested.read_text(encoding="utf-8"))==clean(configs)
    else:write_json(requested,configs)
    train,y,splits=data();details=[];oof=[];curves=[];imps=[];structures=[];preprocessing={};parameters={};warnings_rows=[];audit=[]
    audit_path=folder/"fit_audit.json"
    if audit_path.exists():audit=json.loads(audit_path.read_text(encoding="utf-8"))
    for config in configs:
        name=config["model"];condition=config["id"]
        for fold,(ti,vi) in enumerate(splits,1):
            a,b,info=prepare(train.iloc[ti],train.iloc[vi],config.get("variant","A"))
            payload=fit_cached(name,config,a,b,y.iloc[ti],fold,cache,audit,info)
            model=payload["model"];ma=metrics(y.iloc[ti],payload["train_proba"]);mb=metrics(y.iloc[vi],payload["valid_proba"])
            row={"experiment":experiment,"model":name,"condition":condition,"role":config.get("role","standard"),"fold":fold,
                 "train_count":len(a),"validation_count":len(b),"feature_count":len(a.columns),"train_accuracy":ma["accuracy"],
                 "fit_seconds":payload["fit_seconds"],"predict_seconds":payload["predict_seconds"],"model_bytes":payload["model_bytes"],"tree_count":payload["tree_count"]}
            row.update({f"validation_{k}":v for k,v in mb.items()});details.append(row)
            for pid,actual,proba in zip(train.iloc[vi].PassengerId,y.iloc[vi],payload["valid_proba"]):
                oof.append({"experiment":experiment,"model":name,"condition":condition,"fold":fold,"PassengerId":pid,
                            "actual":actual,"probability":float(proba),"prediction":int(proba>.5)})
            preprocessing[f"{condition}_{fold}"]=info
            parameters[f"{condition}_{fold}"]={"specified":payload["params"],"resolved":payload["resolved_params"]}
            for warning in payload["warnings"]:warnings_rows.append(dict(condition=condition,fold=fold,**warning))
            for warning in payload["lightgbm_logs"]:warnings_rows.append(dict(condition=condition,fold=fold,category=f"LightGBM {warning['level']}",message=warning["message"]))
            with threadpool_limits(limits=1):
                for row in stage_curves(model,name,a,b,y.iloc[ti],y.iloc[vi]):curves.append(dict(condition=condition,fold=fold,**row))
            method={"GradientBoosting":"normalized impurity reduction","RandomForest":"mean normalized impurity reduction", "DecisionTree":"normalized impurity reduction",
                    "XGBoost":"normalized gain (wrapper default)","LightGBM":"split count (wrapper default)","CatBoost":"PredictionValuesChange"}[name]
            importance=model.feature_importances_
            for feature,value in zip(a.columns,importance):imps.append({"condition":condition,"fold":fold,"feature":feature,"importance":float(value),"method":method})
            for row in structure(model,name):structures.append(dict(condition=condition,fold=fold,**row))
            # 途中結果を保持。既にfit済みのモデルは署名照合後に再利用できる。
            pd.DataFrame(details).to_csv(OUTPUT/f"{prefix}_details.csv",index=False)
            print(f"Exp{experiment} {name}/{condition} Fold{fold} accuracy={mb['accuracy']:.6f}",flush=True)
    d=pd.DataFrame(details);p=pd.DataFrame(oof);s=summary(d,p)
    for frame,suffix in [(d,"details"),(p,"oof"),(s,"summary"),(pd.DataFrame(curves),"learning_curves"),
                          (pd.DataFrame(imps),"importance"),(pd.DataFrame(structures),"structure"),
                          (pd.DataFrame(warnings_rows,columns=["condition","fold","category","message"]),"warnings")]:
        frame.to_csv(OUTPUT/f"{prefix}_{suffix}.csv",index=False)
    write_json(OUTPUT/f"{prefix}_parameters.json",{"environment":environment(),"configs":configs,"parameters_by_fold":parameters})
    write_json(OUTPUT/f"{prefix}_preprocessing.json",preprocessing)
    draw_experiment(prefix,d,s,pd.DataFrame(curves),pd.DataFrame(imps))
    timing_path=OUTPUT/f"{prefix}_timing.json"
    previous=json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else {}
    history=previous.get("invocation_wall_seconds",[previous["wall_seconds"]] if previous else [])
    latest=perf_counter()-started;history.append(latest)
    write_json(timing_path,{"wall_seconds":sum(history),"latest_invocation_wall_seconds":latest,
               "invocation_wall_seconds":history,"actual_model_fits":len(audit),
               "completed_model_fits":sum(a["status"]=="completed" for a in audit),"internal_trees":sum(a.get("tree_count",0) for a in audit)})
    print(s.to_string(index=False));return d,s,p


def save(fig,name):
    fig.tight_layout();fig.savefig(OUTPUT/f"{name}.png",dpi=160,bbox_inches="tight");plt.close(fig)


def draw_experiment(prefix,d,s,curves,importance):
    fig,axes=plt.subplots(1,2,figsize=(15,6));x=np.arange(len(s))
    axes[0].errorbar(x,s.mean_validation_accuracy,yerr=s.std_validation_accuracy,fmt="o",label="Validation +/- Fold SD (not CI)")
    axes[0].plot(x,s.mean_train_accuracy,"s--",label="Training")
    axes[0].axhline(.8484652564183038,color="black",linestyle=":",label="Exp012 RF")
    axes[0].set_xticks(x,s.condition,rotation=35);axes[0].set(ylabel="Accuracy",title=prefix);axes[0].legend(fontsize=8)
    for condition,f in d.groupby("condition"):axes[1].plot(f.fold,f.validation_accuracy,"o-",label=condition)
    axes[1].set(xlabel="Fold",ylabel="Validation accuracy",title="Paired Fold Accuracy");axes[1].legend(fontsize=8)
    save(fig,f"{prefix}_accuracy")
    if not curves.empty:
        fig,axes=plt.subplots(1,2,figsize=(15,6))
        for condition,f in curves.groupby("condition"):
            c=f.groupby("iteration").mean(numeric_only=True)
            axes[0].plot(c.index,c.validation_accuracy,label=f"{condition} valid")
            axes[0].plot(c.index,c.train_accuracy,linestyle="--",alpha=.5,label=f"{condition} train")
            axes[1].plot(c.index,c.validation_log_loss,label=f"{condition} valid")
            axes[1].plot(c.index,c.train_log_loss,linestyle="--",alpha=.5,label=f"{condition} train")
        for ax,ylabel in zip(axes,["Accuracy","Log Loss"]):ax.set(xlabel="Added trees / iterations",ylabel=ylabel);ax.legend(fontsize=7);ax.grid(alpha=.3)
        save(fig,f"{prefix}_learning_curves")
    if not importance.empty:
        table=importance.groupby(["condition","feature"]).importance.mean().unstack("condition")
        ax=table.plot.bar(figsize=(12,6));ax.set(ylabel="Importance (definition depends on model)",title=f"{prefix}: Within-model Feature Importance")
        save(ax.figure,f"{prefix}_importance")


def check_references(d,s):
    """同じ6特徴量・同じFoldで丸め前の過去値を照合。不一致なら後続を停止。"""
    for name,prefix,parameter,value in [("DecisionTree","exp006_grid_search",None,None),
                                         ("RandomForest","exp012_randomforest_max_features","max_features",6)]:
        old_d=pd.read_csv(OUTPUT/f"{prefix}_details.csv");old_s=pd.read_csv(OUTPUT/f"{prefix}_summary.csv")
        if name=="DecisionTree":
            old_d=old_d[(old_d.max_depth==8)&(old_d.min_samples_leaf==7)]
            old_s=old_s[(old_s.max_depth==8)&(old_s.min_samples_leaf==7)]
        else:old_d=old_d[old_d[parameter]==value];old_s=old_s[old_s[parameter]==value]
        current=d[d.model==name];current_s=s[s.model==name]
        for col in ["train_accuracy","validation_accuracy"]:np.testing.assert_allclose(current[col],old_d[col],atol=1e-14,rtol=1e-14)
        for col in ["mean_train_accuracy","mean_validation_accuracy","std_validation_accuracy"]:
            np.testing.assert_allclose(current_s[col],old_s[col],atol=1e-14,rtol=1e-14)
    write_json(OUTPUT/"exp016_reference_verification.json",{"DT_Exp006_reproduced":True,"RF_Exp012_reproduced":True,"RF_full_19_params_match":True})


def run_experiment(experiment):
    if experiment=="016":
        configs=[{"id":"DT","model":"DecisionTree","role":"reference"},{"id":"RF","model":"RandomForest","role":"reference"}]
        d,s,_=run_cv("references",configs,"exp016_references");check_references(d,s)
    assert (OUTPUT/"exp016_reference_verification.json").exists(),"まずExp016で既存基準の再現を確認してください。"
    configs,aliases=configurations(experiment)
    result=run_cv(experiment,configs)
    write_json(OUTPUT/f"exp{experiment}_condition_aliases.json",aliases)
    return result
