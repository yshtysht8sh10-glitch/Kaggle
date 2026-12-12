"""GB全条件の最終候補A〜CとRFの補完性を診断する。学習やVoting生成はしない。"""
from pathlib import Path
import sys
import csv
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optimization_runner as opt


def final_candidates(current_implementation_sha):
    er=opt.er;outputs=er.OUTPUT
    ledger=list(csv.DictReader((er.ROOT/"experiments.csv").open(encoding="utf-8-sig")))
    shas={int(r["experiment_id"].replace("Exp","")):r["git_commit"] for r in ledger}
    shas[26]=current_implementation_sha
    all_rows=[];frames={};order=0
    for number in [16,21,22,23,24,25,26]:
        prefix="exp016_gradientboosting" if number==16 else opt.PREFIX(number)
        summary=opt.read(f"{prefix}_summary.csv");oof=opt.read(f"{prefix}_oof.csv")
        metadata=json.loads((outputs/f"{prefix}_parameters.json").read_text(encoding="utf-8"))
        tree=opt.read(f"{prefix}_structure.csv")
        for row in summary.to_dict("records"):
            cid=row["condition"]
            if number==16:params=metadata["parameters_by_fold"][f"{cid}_1"]["specified"]
            else:params=metadata["parameters_by_fold"][f"{cid}_1"]
            row.update(experiment=number,condition=cid,parameter_key=opt.key(params),
                total_nodes=int(tree[tree.condition==cid].nodes.sum()),n_estimators=params["n_estimators"],
                implementation_sha=shas[number],order=order,source_prefix=prefix)
            order+=1;all_rows.append(row);frames[(number,cid)]=oof[oof.condition==cid].copy()
    all_conditions=pd.DataFrame(all_rows)
    # 完全同一パラメータは同じ評価結果であることを確認して最初の出典を保持する。
    for _,f in all_conditions.groupby("parameter_key"):
        first=f.iloc[0];baseline=frames[(first.experiment,first.condition)].sort_values("PassengerId")
        for r in f.iloc[1:].itertuples():
            other=frames[(r.experiment,r.condition)].sort_values("PassengerId")
            np.testing.assert_array_equal(baseline.PassengerId,other.PassengerId)
            np.testing.assert_array_equal(baseline.fold,other.fold);np.testing.assert_array_equal(baseline.prediction,other.prediction)
            np.testing.assert_allclose(baseline.probability,other.probability,atol=1e-14,rtol=1e-14)
    unique=all_conditions.drop_duplicates("parameter_key",keep="first")
    ranked,best,balanced=opt.select(unique)
    loss=unique.sort_values(["oof_log_loss","total_nodes","std_validation_accuracy","n_estimators","order"]).iloc[0]
    rf=opt.read("exp016_references_oof.csv");rf=rf[rf.condition=="RF"].sort_values("PassengerId")
    result={};comparisons=[];candidate_oof=[]
    for label,row in [("A",best),("B",balanced),("C",loss)]:
        gb=frames[(row.experiment,row.condition)].sort_values("PassengerId")
        assert rf.PassengerId.tolist()==gb.PassengerId.tolist()
        np.testing.assert_array_equal(rf.actual,gb.actual);np.testing.assert_array_equal(rf.fold,gb.fold)
        rf_wrong=rf.prediction.to_numpy()!=rf.actual.to_numpy();gb_wrong=gb.prediction.to_numpy()!=gb.actual.to_numpy()
        comp={"candidate":label,"experiment":int(row.experiment),"condition":row.condition,
            "disagreement_count":int((rf.prediction.to_numpy()!=gb.prediction.to_numpy()).sum()),
            "disagreement_rate":float((rf.prediction.to_numpy()!=gb.prediction.to_numpy()).mean()),
            "RF_wrong_GB_correct":int((rf_wrong & ~gb_wrong).sum()),"RF_correct_GB_wrong":int((~rf_wrong & gb_wrong).sum()),
            "both_wrong":int((rf_wrong & gb_wrong).sum()),"survival_probability_correlation":float(np.corrcoef(rf.probability,gb.probability)[0,1])}
        comparisons.append(comp)
        result[label]={"purpose":{"A":"CV Accuracy first","B":"within0.2pp, minimum total nodes","C":"OOF Log Loss first"}[label],
            "parameters":json.loads(row.parameter_key),"metrics":er.clean(row.to_dict()),"RF_complementarity":comp,
            "OOF_file":"exp026_final_candidates_oof.csv","implementation_sha":row.implementation_sha}
        for record in gb.to_dict("records"):
            candidate_oof.append(dict(candidate=label,source_experiment=int(row.experiment),source_condition=row.condition,**record))
    all_conditions.to_csv(outputs/"exp026_all_gradientboosting_conditions.csv",index=False)
    ranked.to_csv(outputs/"exp026_unique_gradientboosting_conditions.csv",index=False)
    pd.DataFrame(comparisons).to_csv(outputs/"exp026_final_candidates_rf_comparison.csv",index=False)
    pd.DataFrame(candidate_oof).to_csv(outputs/"exp026_final_candidates_oof.csv",index=False)
    er.write_json(outputs/"exp026_final_candidates.json",result)
    timings={n:json.loads((outputs/f"{opt.PREFIX(n)}_timing.json").read_text(encoding="utf-8")) for n in range(22,27)}
    totals={"classifier_fits":sum(t["actual_classifier_fits"] for t in timings.values()),
        "internal_trees":sum(t["internal_trees"] for t in timings.values()),
        "main_script_wall_seconds":sum(t["wall_seconds"] for t in timings.values()),
        "actual_fit_seconds":sum(t["total_fit_seconds"] for t in timings.values()),
        "unique_new_conditions":sum(t["unique_conditions"] for t in timings.values()),"additional_test_or_verification_fits":0,
        "all_gb_condition_records":len(all_conditions),"all_gb_unique_full_parameter_sets":len(unique)}
    assert totals["classifier_fits"]<=480 and totals["main_script_wall_seconds"]<1800
    er.write_json(outputs/"exp026_batch_totals.json",totals)
    progression=[all_conditions[all_conditions.experiment==n].sort_values("mean_validation_accuracy",ascending=False).iloc[0] for n in [16,21,22,23,24,25,26]]
    fig,ax=plt.subplots(figsize=(10,5));ax.plot([r.experiment for r in progression],[r.mean_validation_accuracy for r in progression],"o-")
    ax.axhline(.8484652564183038,ls=":",label="RF Exp012");ax.axhline(.8507061703609315,ls="--",label="Voting Exp020")
    ax.set(xlabel="Experiment",ylabel="Best CV Accuracy",title="Sequential and joint optimization (exploratory)");ax.legend();er.save(fig,"exp026_accuracy_progression")
    fig,ax=plt.subplots(figsize=(10,5));names=["DT006","RF012","GB standard","GB final A","Voting020"]
    ax.bar(names,[.840613,.848465,.843977,best.mean_validation_accuracy,.850706]);ax.set(ylim=(.8,.9),ylabel="CV Accuracy",title="Final comparison; unknown performance not established");er.save(fig,"exp026_model_comparison")
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for number,f in all_conditions.groupby("experiment"):
        axes[0].scatter(f.mean_fit_seconds,f.mean_validation_accuracy,label=f"Exp{number:03d}")
        axes[1].scatter(f.mean_model_bytes/1000,f.mean_validation_accuracy,label=f"Exp{number:03d}")
    axes[0].set(xlabel="fit seconds/Fold",ylabel="CV Accuracy");axes[1].set(xlabel="Model KB/Fold",ylabel="CV Accuracy")
    for ax in axes:ax.legend(fontsize=7);ax.set_title("All GB conditions: accuracy vs cost")
    er.save(fig,"exp026_all_accuracy_cost")
    return result,totals


if __name__=="__main__":
    result,totals=final_candidates(sys.argv[1]);print(json.dumps({"candidates":result,"totals":totals},ensure_ascii=False,indent=2))
