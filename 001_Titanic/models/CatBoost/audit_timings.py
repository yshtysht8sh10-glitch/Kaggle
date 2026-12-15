"""保存モデルの検証側だけの推論を追加fitなしで計測し、時間の定義を明示する。"""
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import optimization_runner as r

def audit():
    start=perf_counter();train,y,_=r.er.data();rows=[]
    for entry in r.registry().values():
        c=entry['config'];seed=entry['cv_seed'];splits=StratifiedKFold(n_splits=5,shuffle=True,random_state=seed).split(train,y)
        for fold,(ti,vi) in enumerate(splits,1):
            p=r.load(entry['paths'][str(fold)]);_,b,info=r.prepare(train.iloc[ti],train.iloc[vi],c['variant'])
            tick=perf_counter();prob=p['model'].predict_proba(b,thread_count=1)[:,1];seconds=perf_counter()-tick
            np.testing.assert_array_equal(prob,p['valid_proba'])
            rows.append(dict(config_key=r.key(c),cv_seed=seed,fold=fold,path=entry['paths'][str(fold)],validation_inference_seconds=seconds,original_train_plus_validation_seconds=p['predict_seconds']))
    f=pd.DataFrame(rows).drop_duplicates('path');f.to_csv(r.OUT/'exp046_validation_inference_timings.csv',index=False)
    r.er.write_json(r.OUT/'exp046_timing_definitions.json',dict(
        fit='model.fit only, CPU/thread_count1',
        original_predict_seconds='train predict_proba + validation predict_proba combined; model loading/preprocessing excluded',
        validation_inference_seconds='this audit: validation predict_proba only, CPU1; same definition as Exp019, but reloaded model and single measurement',
        correction='Initial per-phase environment header inherited the old validation-only description. For Exp040-046 original predict_seconds, this definition takes precedence. Original models/CSVs are preserved.',
        experiment_seconds='recorded CV core/preprocessing/I-O and diagnostic curve time; standalone QA, coding, Git and Owner reporting are separate; some initial graph/QA durations were not separately captured',
        standalone_timing_audit_seconds=perf_counter()-start,total_validation_inference_seconds=f.validation_inference_seconds.sum(),
        verification_fits=0,measurement_caution='single-run microsecond differences are not reliable cost differences'))
    print('Validation-only inference audit PASS',len(f),flush=True)

if __name__=='__main__':audit()
