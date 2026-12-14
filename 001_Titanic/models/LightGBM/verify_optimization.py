"""保存モデルとCSVを独立照合する。検証のための追加fitは行わない。"""
import sys
import json
import hashlib
import subprocess
import numpy as np
import optimization_runner as runner


def verify(number):
    name = runner.prefix(number)
    output = runner.er.OUTPUT
    train,y,splits = runner.er.data()
    details = runner.read(f"{name}_details.csv")
    oof = runner.read(f"{name}_oof.csv")
    summary = runner.read(f"{name}_summary.csv")
    expected_parameters = json.loads((output/f"{name}_parameters.json").read_text(encoding="utf-8"))
    expected_pre = json.loads((output/f"{name}_preprocessing.json").read_text(encoding="utf-8"))
    structures = runner.read(f"{name}_structure.csv")
    checks = []
    for entry in json.loads((output/name/"checkpoints.json").read_text(encoding="utf-8")):
        cid = entry["condition"]
        for fold,(ti,vi) in enumerate(splits,1):
            a,b,info = runner.er.prepare(train.iloc[ti],train.iloc[vi])
            payload = runner.load(entry["paths"][str(fold)])
            runner.verify_payload(payload,a,b,info,y.iloc[ti],entry["paths"][str(fold)])
            assert expected_pre[f"{cid}_{fold}"] == info
            assert expected_parameters["parameters_by_fold"][f"{cid}_{fold}"]["specified"] == payload["params"]
            assert expected_parameters["parameters_by_fold"][f"{cid}_{fold}"]["resolved"] == payload["resolved_params"]
            p = oof[(oof.condition==cid)&(oof.fold==fold)]
            assert p.PassengerId.tolist() == train.iloc[vi].PassengerId.tolist()
            np.testing.assert_array_equal(p.actual,y.iloc[vi])
            np.testing.assert_array_equal(p.prediction,payload["valid_proba"]>.5)
            np.testing.assert_allclose(p.probability,payload["valid_proba"],atol=1e-14,rtol=1e-14)
            row = details[(details.condition==cid)&(details.fold==fold)].iloc[0]
            for key,value in runner.er.metrics(y.iloc[vi],payload["valid_proba"]).items():
                np.testing.assert_allclose(row[f"validation_{key}"],value,atol=1e-14,rtol=1e-14)
            trees,nodes = runner.tree_records(payload["model"])
            assert all(t["leaves"]<=payload["params"]["num_leaves"] for t in trees)
            if payload["params"]["max_depth"]>0:
                assert all(t["depth"]<=payload["params"]["max_depth"] for t in trees)
            stored = structures
            stored = stored[(stored.condition==cid)&(stored.fold==fold)]
            assert stored.sha256.tolist() == [t["sha256"] for t in trees]
            assert row.total_nodes == sum(t["nodes"] for t in trees)
            assert row.total_leaves == sum(t["leaves"] for t in trees)
            assert row.tree_count == len(trees) <= payload["params"]["n_estimators"]
            checks.append(dict(condition=cid,fold=fold,status="PASS"))
        p = oof[oof.condition==cid]
        assert len(p)==891 and not p.PassengerId.duplicated().any()
    recomputed = runner.er.summary(details,oof)
    for row in recomputed.itertuples():
        saved = summary[summary.condition==row.condition].iloc[0]
        for col in ["mean_train_accuracy","mean_validation_accuracy","std_validation_accuracy","accuracy_gap","oof_accuracy","oof_log_loss","oof_roc_auc"]:
            np.testing.assert_allclose(saved[col],getattr(row,col),atol=1e-14,rtol=1e-14)
    selected = json.loads((output/f"{name}_selection.json").read_text(encoding="utf-8"))
    assert runner.select(summary)[1].condition == selected["best"]["condition"]
    assert not details.isna().any().any() and not oof.isna().any().any()
    protected = json.loads((output/"exp033_lightgbm_protection.json").read_text(encoding="utf-8"))
    # README/台帳は正規の追記のみ別途検査するため、ここではモデル等を検査。
    excluded = {"001_Titanic/README.md","001_Titanic/experiments.csv"}
    # 今回の本人承認で再開処理・時間管理を変更したソースだけは保護対象外。
    # Exp018など過去実験コード、元データ、既存モデルは引き続きSHA256照合する。
    authorized_resume_sources={"001_Titanic/models/LightGBM/optimization_runner.py",
                               "001_Titanic/models/LightGBM/test_optimization.py",
                               "001_Titanic/models/LightGBM/verify_optimization.py"}
    root = output.parents[1]
    for relative,digest in protected["files"].items():
        if relative.replace("\\","/") not in excluded | authorized_resume_sources:
            assert hashlib.sha256((root/relative).read_bytes()).hexdigest()==digest,relative
    assert subprocess.check_output(["git","show-ref","--tags"],text=True)==protected["tags"]
    report = dict(status="PASS",conditions=len(summary),folds_checked=len(checks),checks=checks,
                  recomputed_metrics="PASS",saved_model_predictions="exact",tree_hashes="exact",protected_files="PASS",
                  tags="unchanged",extra_fits=0,csv_atol=1e-14,csv_rtol=1e-14)
    runner.er.write_json(output/f"{name}_independent_verification.json",report)
    print(json.dumps({k:v for k,v in report.items() if k!="checks"},ensure_ascii=False))


if __name__ == "__main__":
    verify(int(sys.argv[1]))
