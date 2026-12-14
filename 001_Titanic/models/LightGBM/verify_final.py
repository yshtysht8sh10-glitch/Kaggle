"""追加CVの保存モデル・CSV・Fold対応を独立照合する（追加fitなし）。"""
import json
import numpy as np
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
import optimization_runner as r
OUT=r.er.OUTPUT

def verify_final():
    """追加CVのOOFを保存モデルから独立照合。学習回数は増やさない。"""
    train,y,_=r.er.data()
    d=r.read("exp039_seed_stability_details.csv")
    p=r.read("exp039_seed_stability_oof.csv")
    seeds=r.read("exp039_seed_stability_by_seed.csv")
    checks=[]
    for (name,seed),frame in p.groupby(["model","cv_seed"],sort=False):
        assert len(frame)==891 and not frame.PassengerId.duplicated().any()
        splits=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=int(seed)).split(train,y))
        values=[]
        aliases=json.loads((OUT/"exp039_seed_stability_timing.json").read_text(encoding="utf-8"))["aliases"]
        canonical=aliases.get(name.removeprefix("LGB_"),name.removeprefix("LGB_"))
        for fold,(ti,vi) in enumerate(splits,1):
            rows=frame[frame.fold==fold]
            assert rows.PassengerId.tolist()==train.iloc[vi].PassengerId.tolist()
            np.testing.assert_array_equal(rows.actual,y.iloc[vi])
            if seed!=42:
                a,b,info=r.er.prepare(train.iloc[ti],train.iloc[vi])
                payload=r.load(OUT/f"exp039_seed_stability/models/{canonical}_seed{seed}_fold{fold}.pkl")
                assert payload["preprocessing"]==info and payload["model"].get_params()["random_state"]==42
                with threadpool_limits(limits=1):prob=payload["model"].predict_proba(b)[:,1]
                np.testing.assert_array_equal(prob,payload["probability"])
                np.testing.assert_allclose(prob,rows.probability,atol=1e-14,rtol=1e-14)
            metrics=r.er.metrics(rows.actual,rows.probability)
            recorded=d[(d.model==name)&(d.cv_seed==seed)&(d.fold==fold)].iloc[0]
            for key,value in metrics.items():np.testing.assert_allclose(recorded[key],value,atol=1e-14,rtol=1e-14)
            values.append(metrics["accuracy"])
            checks.append(dict(model=name,cv_seed=int(seed),fold=fold,status="PASS"))
        recorded=seeds[(seeds.model==name)&(seeds.cv_seed==seed)].iloc[0]
        np.testing.assert_allclose(recorded.mean_cv_accuracy,np.mean(values),atol=1e-14,rtol=1e-14)
        np.testing.assert_allclose(recorded.fold_sd,np.std(values,ddof=0),atol=1e-14,rtol=1e-14)
    totals=json.loads((OUT/"exp039_batch_totals.json").read_text(encoding="utf-8"))
    assert totals["main_fits"]+totals["seed_fits"]<=1450
    r.er.write_json(OUT/"exp039_final_quality_checks.json",dict(status="PASS",checks=checks,extra_fits=0,
                       independent_reprediction="exact native arrays; CSV1e-14",candidate_selection="fixed before extra CV",fit_budget="PASS"))


if __name__=="__main__":verify_final()
