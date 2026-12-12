"""Exp022〜026の保存結果を、追加fitせず独立に再採点する。"""
import sys
import json
import pickle
from time import perf_counter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import optimization_runner as opt


def verify(number):
    begin=perf_counter();prefix=opt.PREFIX(number);er=opt.er
    d=opt.read(f"{prefix}_details.csv");p=opt.read(f"{prefix}_oof.csv");s=opt.read(f"{prefix}_summary.csv")
    stages=opt.read(f"{prefix}_learning_curves.csv");structures=opt.read(f"{prefix}_structure.csv")
    metadata=json.loads((er.OUTPUT/f"{prefix}_parameters.json").read_text(encoding="utf-8"))
    selection=json.loads((er.OUTPUT/f"{prefix}_selection.json").read_text(encoding="utf-8"))
    train,y,splits=er.data();count=0;trees=0;max_features_models={}
    with threadpool_limits(limits=1):
        for cid,f in d.groupby("condition",sort=False):
            for fold,(ti,vi) in enumerate(splits,1):
                a,b,info=er.prepare(train.iloc[ti],train.iloc[vi]);row=f[f.fold==fold].iloc[0]
                with (er.OUTPUT/prefix/"models"/f"{cid}_fold{fold}.pkl").open("rb") as file:payload=pickle.load(file)
                model=payload["model"];params=model.get_params()
                assert params==metadata["parameters_by_fold"][f"{cid}_{fold}"]==json.loads(row.parameter_key)
                assert info==metadata["preprocessing"][f"{cid}_{fold}"]==payload["preprocessing"]
                pa,pb=model.predict_proba(a)[:,1],model.predict_proba(b)[:,1]
                old=p[(p.condition==cid)&(p.fold==fold)]
                assert old.PassengerId.tolist()==train.iloc[vi].PassengerId.tolist()
                np.testing.assert_array_equal(old.actual,y.iloc[vi]);np.testing.assert_array_equal(old.prediction,pb>.5)
                np.testing.assert_array_equal(payload["valid_proba"],pb)
                np.testing.assert_allclose(old.probability,pb,atol=1e-14,rtol=1e-14)
                np.testing.assert_allclose(row.train_accuracy,er.metrics(y.iloc[ti],pa)["accuracy"],atol=1e-14,rtol=1e-14)
                for metric,value in er.metrics(y.iloc[vi],pb).items():np.testing.assert_allclose(row[f"validation_{metric}"],value,atol=1e-14,rtol=1e-14)
                actual=er.structure(model,"GradientBoosting");saved=structures[(structures.condition==cid)&(structures.fold==fold)]
                assert len(actual)==int(row.tree_count)==params["n_estimators"]
                for col in ["depth","nodes","leaves"]:np.testing.assert_array_equal(saved[col],[t[col] for t in actual])
                assert row.total_nodes==sum(t["nodes"] for t in actual)
                last=stages[(stages.condition==cid)&(stages.fold==fold)].iloc[-1]
                assert int(last.iteration)==params["n_estimators"]
                np.testing.assert_allclose(last.validation_accuracy,row.validation_accuracy,atol=1e-14,rtol=1e-14)
                np.testing.assert_allclose(last.validation_log_loss,row.validation_log_loss,atol=1e-14,rtol=1e-14)
                if number==25 and params["max_features"] in [6,None]:max_features_models[(str(params["max_features"]),fold)]=(pb,[opt.digest_tree(t) for t in model.estimators_[:,0]])
                count+=1;trees+=len(actual)
    if number==25:
        for fold in range(1,6):
            x,z=max_features_models[("6",fold)],max_features_models[("None",fold)]
            np.testing.assert_array_equal(x[0],z[0]);assert x[1]==z[1]
    calc=er.summary(d,p).set_index("condition")
    for row in s.itertuples():
        for col in ["mean_train_accuracy","mean_validation_accuracy","std_validation_accuracy","accuracy_gap","oof_accuracy","oof_log_loss"]:
            np.testing.assert_allclose(getattr(row,col),calc.loc[row.condition,col],atol=1e-14,rtol=1e-13)
    ranked,best,balanced=opt.select(s)
    assert best.condition==selection["best"]["condition"] and balanced.condition==selection["balanced"]["condition"]
    assert len(p)==len(s)*891 and len(d)==len(s)*5
    audit=json.loads((er.OUTPUT/prefix/"fit_audit.json").read_text(encoding="utf-8"));assert len(audit)==count
    opt.er.write_json(er.OUTPUT/f"{prefix}_independent_verification.json",{"status":"PASS","models":count,"trees":trees,
        "oof_rows":len(p),"additional_fits":0,"max_features_6_None_probability_structure_exact":True if number==25 else None,
        "all_metrics_parameters_folds_preprocessing_structures_checked":True,"wall_seconds":perf_counter()-begin})
    print(f"PASS Exp{number}: {count} saved models, {len(p)} OOF rows, 0 additional fits")


if __name__=="__main__":verify(int(sys.argv[1]))
