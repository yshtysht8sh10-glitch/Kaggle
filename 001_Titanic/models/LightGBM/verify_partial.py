"""時間制限で停止したチェックポイントを検証し、再fitせず途中結果を保存する。"""
import json
import hashlib
import subprocess
import numpy as np
import pandas as pd
import optimization_runner as r


def verify():
    out=r.er.OUTPUT;folder=out/"exp033_lightgbm"
    train,y,splits=r.er.data();d=r.read("exp033_lightgbm_partial_details.csv")
    oof=[];checks=[];parameters={};preprocessing={};warnings=[];structures=[]
    for entry in json.loads((folder/"checkpoints.json").read_text(encoding="utf-8")):
        cid=entry["condition"]
        for fold,(ti,vi) in enumerate(splits,1):
            path=entry["paths"][str(fold)];payload=r.load(path)
            a,b,info=r.er.prepare(train.iloc[ti],train.iloc[vi])
            r.verify_payload(payload,a,b,info,y.iloc[ti],path)
            row=d[(d.condition==cid)&(d.fold==fold)].iloc[0]
            check=r.reproduction(33,payload["params"],cid,fold,payload,row,train,vi,info)
            assert check is not None;checks.append(check)
            for metric,value in r.er.metrics(y.iloc[vi],payload["valid_proba"]).items():
                np.testing.assert_allclose(row[f"validation_{metric}"],value,atol=1e-14,rtol=1e-14)
            for pid,truth,prob in zip(train.iloc[vi].PassengerId,y.iloc[vi],payload["valid_proba"]):
                oof.append(dict(condition=cid,fold=fold,PassengerId=int(pid),actual=int(truth),probability=float(prob),prediction=int(prob>.5)))
            parameters[f"{cid}_{fold}"]=dict(specified=payload["params"],resolved=payload["resolved_params"],native=payload["native_parameters"])
            preprocessing[f"{cid}_{fold}"]=info
            for message in payload["lightgbm_logs"]:
                if message["level"]=="warning":warnings.append(dict(condition=cid,fold=fold,category="LightGBM",message=message["message"]))
            trees,nodes=r.tree_records(payload["model"])
            structures.extend(dict(condition=cid,fold=fold,**tree) for tree in trees)
    p=pd.DataFrame(oof);_,_,s=r.frames(d.to_dict("records"),p.to_dict("records"))
    for cid,part in p.groupby("condition"):
        assert len(part)==891 and not part.PassengerId.duplicated().any()
    p.to_csv(out/"exp033_lightgbm_partial_oof.csv",index=False)
    s.to_csv(out/"exp033_lightgbm_partial_summary.csv",index=False)
    pd.DataFrame(warnings,columns=["condition","fold","category","message"]).to_csv(out/"exp033_lightgbm_partial_warnings.csv",index=False)
    pd.DataFrame(structures).to_csv(out/"exp033_lightgbm_partial_structure.csv",index=False)
    r.er.write_json(out/"exp033_lightgbm_partial_parameters.json",dict(environment=r.er.environment(),parameters_by_fold=parameters))
    r.er.write_json(out/"exp033_lightgbm_partial_preprocessing.json",preprocessing)
    manifest=json.loads((out/"exp033_lightgbm_protection.json").read_text(encoding="utf-8"));root=out.parents[1]
    for name,digest in manifest["files"].items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
    assert subprocess.check_output(["git","show-ref","--tags"],text=True)==manifest["tags"]
    audit=json.loads((folder/"fit_audit.json").read_text(encoding="utf-8"))
    report=dict(status="verified_partial_not_completed",conditions=len(s),completed_folds=len(d),actual_fits=len(audit),
                internal_trees=sum(x["tree_count"] for x in audit),fit_seconds=sum(x["fit_seconds"] for x in audit),
                warning_count=len(warnings),extra_verification_fits=0,reproduction_checks=checks,
                native_reload="exact",raw_probabilities_tree_structure="exact",csv_atol=1e-14,csv_rtol=1e-14,
                protected_files=len(manifest["files"]),preservation="PASS",tags="unchanged",
                budget=json.loads((out/"exp033_lightgbm_time_budget.json").read_text(encoding="utf-8")))
    r.er.write_json(out/"exp033_lightgbm_partial_verification.json",report)
    print(s[["condition","n_estimators","learning_rate","mean_train_accuracy","mean_validation_accuracy","std_validation_accuracy","warning_count"]].to_string(index=False))
    print(json.dumps({k:v for k,v in report.items() if k!="reproduction_checks"},ensure_ascii=False))


if __name__=="__main__":verify()
