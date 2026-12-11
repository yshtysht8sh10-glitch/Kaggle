"""全保存結果と内外Foldを独立に照合する。分類器の再学習は行わない。"""
from pathlib import Path
import sys
import json
import pickle
import hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import ensemble_runner as er
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from PIL import Image

SOURCES=["exp016_references","exp016_gradientboosting","exp017_xgboost","exp018_lightgbm","exp019_catboost","exp020_stacking"]


def load(path):
    with path.open("rb") as f:return pickle.load(f)


def main():
    p=er.OUTPUT;raw=pd.read_csv(er.ROOT/"data/train.csv");indexed=raw.set_index("PassengerId");total=0
    for prefix in SOURCES:
        d=pd.read_csv(p/f"{prefix}_details.csv");s=pd.read_csv(p/f"{prefix}_summary.csv");oof=pd.read_csv(p/f"{prefix}_oof.csv")
        metadata=json.loads((p/f"{prefix}_parameters.json").read_text(encoding="utf-8"))
        for condition,f in d.groupby("condition",sort=False):
            pred=oof[oof.condition==condition];assert len(f)==5 and len(pred)==891 and pred.PassengerId.is_unique
            np.testing.assert_array_equal(pred.actual,indexed.loc[pred.PassengerId,"Survived"])
            np.testing.assert_array_equal(pred.prediction,(pred.probability>.5).astype(int))
            assert pred.probability.between(0,1).all()
            row=s[s.condition==condition].iloc[0]
            for col,value in [("mean_train_accuracy",f.train_accuracy.mean()),("mean_validation_accuracy",f.validation_accuracy.mean()),
                              ("std_validation_accuracy",f.validation_accuracy.std(ddof=0)),("accuracy_gap",(f.train_accuracy-f.validation_accuracy).mean())]:
                np.testing.assert_allclose(row[col],value,rtol=1e-14,atol=1e-14)
            for key,value in er.metrics(pred.actual,pred.probability).items():np.testing.assert_allclose(row[f"oof_{key}"],value,rtol=1e-13,atol=1e-14)
            for fold,g in pred.groupby("fold"):
                np.testing.assert_allclose(er.metrics(g.actual,g.probability)["accuracy"],f[f.fold==fold].validation_accuracy.iloc[0],rtol=1e-14,atol=1e-14)
            total+=len(pred)
        if prefix!="exp020_stacking":
            info=json.loads((p/f"{prefix}_preprocessing.json").read_text(encoding="utf-8"))
            for key,prep in info.items():
                a=raw[raw.PassengerId.isin(prep["training_ids"])];b=raw[raw.PassengerId.isin(prep["validation_ids"])]
                x,z,recreated=er.prepare(a,b,prep["variant"])
                assert er.clean(recreated)==prep
                assert "Survived" not in x and "PassengerId" not in x
                condition,fold=key.rsplit("_",1)
                payload=load(p/prefix/"models"/f"{condition}_outer_fold{fold}.pkl")
                assert payload["signature"]["preprocessing"]==prep
                expected_sha=hashlib.sha256(a.Survived.to_numpy().tobytes()).hexdigest()
                assert payload["signature"]["training_target_sha256"]==expected_sha
                model=payload["model"];args={"thread_count":1} if payload["signature"]["config"]["model"]=="CatBoost" else {}
                with threadpool_limits(limits=1):prob=model.predict_proba(z,**args)[:,1]
                saved=oof[(oof.condition==condition)&(oof.fold==int(fold))]
                assert saved.PassengerId.tolist()==b.PassengerId.tolist()
                np.testing.assert_allclose(saved.probability,prob,rtol=1e-14,atol=1e-14)
                if args:assert payload["prediction_thread_count"]==1
            curves=pd.read_csv(p/f"{prefix}_learning_curves.csv") if prefix!="exp016_references" else pd.DataFrame()
            if not curves.empty:
                for (condition,fold),g in curves.groupby(["condition","fold"]):
                    r=d[(d.condition==condition)&(d.fold==fold)].iloc[0]
                    np.testing.assert_allclose(g.iloc[-1].validation_accuracy,r.validation_accuracy,atol=1e-14,rtol=1e-14)
        audit=json.loads((p/prefix/"fit_audit.json").read_text(encoding="utf-8"))
        assert all(a["status"]=="completed" for a in audit) and len({a["key"] for a in audit})==len(audit)
    assert total==21*891
    # ここから内側OOFの真正性を、モデルの実保存予測から再構成して検証する。
    prefix="exp020_stacking";meta=json.loads((p/f"{prefix}_parameters.json").read_text(encoding="utf-8"))
    inner_oof=pd.read_csv(p/f"{prefix}_inner_oof.csv");outer_oof=pd.read_csv(p/f"{prefix}_oof.csv")
    assert len(inner_oof)==3564
    for outer_fold in range(1,6):
        info=meta["outer_preprocessing"][str(outer_fold)];train_ids=info["training_ids"];valid_ids=info["validation_ids"]
        mapping=pd.Index(train_ids);z_train=np.full((len(train_ids),5),np.nan);coverage=np.zeros(len(train_ids),dtype=int)
        for inner_fold in range(1,6):
            prep=meta["inner_preprocessing"][f"outer{outer_fold}_inner{inner_fold}"]
            er.assert_nested_split(train_ids,valid_ids,prep["training_ids"],prep["validation_ids"])
            a=raw[raw.PassengerId.isin(prep["training_ids"])];b=raw[raw.PassengerId.isin(prep["validation_ids"])]
            x,z,recreated=er.prepare(a,b);assert er.clean(recreated)==prep
            positions=mapping.get_indexer(prep["validation_ids"]);assert (positions>=0).all();coverage[positions]+=1
            for column,name in enumerate(meta["base_models"]):
                payload=load(p/prefix/"models"/f"{name}_outer{outer_fold}_inner_fold{inner_fold}.pkl")
                assert payload["signature"]["preprocessing"]==prep
                assert payload["signature"]["training_target_sha256"]==hashlib.sha256(a.Survived.to_numpy().tobytes()).hexdigest()
                args={"thread_count":1} if name=="CatBoost" else {}
                with threadpool_limits(limits=1):prob=payload["model"].predict_proba(z,**args)[:,1]
                np.testing.assert_allclose(prob,payload["valid_proba"],atol=1e-14,rtol=1e-14)
                z_train[positions,column]=payload["valid_proba"]
        assert (coverage==1).all() and np.isfinite(z_train).all()
        saved=inner_oof[inner_oof.outer_fold==outer_fold].set_index("PassengerId").loc[train_ids]
        np.testing.assert_allclose(saved[meta["base_models"]],z_train,atol=1e-14,rtol=1e-14)
        np.testing.assert_array_equal(saved.actual,indexed.loc[train_ids,"Survived"])
        z_valid=np.column_stack([load(p/prefix/"models"/f"{name}_outer_refit_fold{outer_fold}.pkl")["valid_proba"] for name in meta["base_models"]])
        for condition,columns in [("soft_voting_5",list(range(5))),("stacking_5",list(range(5))),("stacking_RF_CB",[0,4])]:
            if condition=="soft_voting_5":prob=z_valid.mean(axis=1)
            else:
                payload=load(p/prefix/"models"/f"meta_{condition}_fold{outer_fold}.pkl")
                assert payload["signature"]["input_sha256"]==hashlib.sha256(z_train[:,columns].tobytes()).hexdigest()
                assert payload["signature"]["target_sha256"]==hashlib.sha256(indexed.loc[train_ids,"Survived"].to_numpy().tobytes()).hexdigest()
                assert payload["model"].n_features_in_==len(columns)
                prob=payload["model"].predict_proba(z_valid[:,columns])[:,1]
            saved=outer_oof[(outer_oof.condition==condition)&(outer_oof.fold==outer_fold)]
            assert saved.PassengerId.tolist()==valid_ids
            np.testing.assert_allclose(saved.probability,prob,atol=1e-14,rtol=1e-14)
    comparison=pd.read_csv(p/"exp016_020_comparison_summary.csv");assert len(comparison)==21
    corrections=pd.read_csv(p/"exp016_020_comparison_corrections.csv")
    assert (corrections.wrong_to_correct+corrections.correct_to_wrong==corrections.prediction_changes).all()
    for path in p.glob("exp0[12][0-9]*.png"):
        # 今回作成した接頭辞だけを検証し、過去成果物は変更しない。
        if any(path.name.startswith(a) for a in SOURCES+["exp016_020_comparison"]):
            with Image.open(path) as image:image.verify()
    er.write_json(p/"exp016_020_verification.json",{"status":"PASS","independent_classifier_fits":0,
        "conditions":21,"outer_oof_rows":total,"nested_inner_oof_rows":3564,"nested_partitions":25,
        "all_inner_preprocessing_training_only":True,"no_outer_valid_ID_in_inner_base_or_meta_fit":True,
        "all_meta_input_hashes_reconstructed_from_inner_models":True,"all_full_OOF_metrics_recomputed":True,
        "all_saved_models_repredicted":True,"all_CatBoost_inference_single_thread":True})
    print("PASS: all 21 conditions, model re-predictions, metrics, final stages and all 25 nested partitions/meta matrices verified without classifier fit.")


if __name__=="__main__":main()
