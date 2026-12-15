"""保存済みモデルとOOFを独立検証する。追加のモデル学習は行わない。"""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import optimization_runner as r

def verify():
    train,y,_=r.er.data();checks=[]
    for entry in r.registry().values():
        c=entry['config'];seed=entry['cv_seed'];splits=StratifiedKFold(n_splits=5,shuffle=True,random_state=seed).split(train,y)
        for fold,(ti,vi) in enumerate(splits,1):
            path=entry['paths'][str(fold)];payload=r.load(path);model=payload['model']
            a,b,info=r.prepare(train.iloc[ti],train.iloc[vi],c['variant'])
            assert payload['signature']['preprocessing']==info
            assert payload['params']==model.get_params()==r.parameters(c,info['cat_features'])
            assert payload['resolved_params']==model.get_all_params()
            np.testing.assert_array_equal(model.predict_proba(a,thread_count=1)[:,1],payload['train_proba'])
            np.testing.assert_array_equal(model.predict_proba(b,thread_count=1)[:,1],payload['valid_proba'])
            np.testing.assert_array_equal(model.predict(b,thread_count=1).ravel(),payload['valid_proba']>.5)
            native=json.loads(r.Path(path).with_suffix('.json').read_text(encoding='utf-8'))
            assert len(native['oblivious_trees'])==payload['tree_count']
            for expected,t in zip(payload['trees'],native['oblivious_trees']):
                assert expected['leaves']==len(t['leaf_values']) and expected['depth']==len(t.get('splits') or [])
                assert expected['nodes']==2*len(t['leaf_values'])-1
                assert expected['sha256']==r.hashlib.sha256(r.key(t).encode()).hexdigest()
            np.testing.assert_array_equal(model.get_leaf_values(),np.concatenate([t['leaf_values'] for t in native['oblivious_trees']]))
            native_model=r.CatBoostClassifier();native_model.load_model(str(r.Path(path).with_suffix('.json')),format='json')
            np.testing.assert_allclose(native_model.predict_proba(b,thread_count=1)[:,1],payload['valid_proba'],atol=1e-14,rtol=1e-14)
            checks.append(dict(condition=entry['condition'],cv_seed=seed,fold=fold,path=path,status='PASS'))
    # 完了済みc008等ではなく、今回の全保存モデルを重複排除して数え直す。
    unique={x['path'] for x in checks};s=r.state();assert len(unique)+s.get('discarded_fits',0)==s['fits']
    assert s['fits']<=950
    # 学習済みのネイティブカテゴリモデルに未知値を渡す。追加fitは不要。
    cat_entry=next((e for e in r.registry().values() if e['config']['variant'] not in ['A','I']),None)
    if cat_entry:
        payload=r.load(cat_entry['paths']['1']);ti,vi=next(StratifiedKFold(n_splits=5,shuffle=True,random_state=cat_entry['cv_seed']).split(train,y))
        _,b,info=r.prepare(train.iloc[ti],train.iloc[vi],cat_entry['config']['variant'])
        for col in info['cat_features']:b.loc[b.index[0],col]='NeverObservedCategory'
        probability=payload['model'].predict_proba(b,thread_count=1)[:,1]
        assert np.isfinite(probability).all() and ((probability>=0)&(probability<=1)).all()
    r.er.write_json(r.OUT/'exp046_independent_verification.json',dict(status='PASS',checks=checks,unique_models=len(unique),discarded=s.get('discarded_fits',0),additional_verification_fits=0))
    print('Independent verification PASS',len(unique),flush=True)

if __name__=='__main__':verify()
