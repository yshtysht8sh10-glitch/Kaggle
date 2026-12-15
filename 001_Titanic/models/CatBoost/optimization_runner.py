"""Exp040〜046：CatBoostの指定条件を、既存と同じFoldで明示的に比較する。

探索の評価と診断を分ける。検証ラベルをfitへ渡さず、段階別の最高点から
木数を選び直さない。保存モデルを再利用するときも入力・設定・予測を照合する。
"""
from pathlib import Path
from itertools import product
from time import perf_counter
import sys, json, pickle, hashlib, math, warnings, csv, io, subprocess
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ensemble_runner as er
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

OUT=er.OUTPUT
SEARCH={40:{'iterations':[50,100,200,300,500,1000],'learning_rate':[.01,.03,.05,.1,.2]},
41:{'depth':[2,3,4,5,6,7,8,10]},42:{'l2_leaf_reg':[0,.1,.5,1,3,5,10,20,50]},
43:{'random_strength':[0,.1,.5,1,2,5,10]}}
FILES={40:'learning_rate_iterations',41:'depth',42:'l2_leaf_reg',43:'random_strength',44:'bootstrap_sampling',45:'categorical_features',46:'grid_search'}
ADDITIONS={'A':[],'B':[],'C':[],'D':['Embarked'],'E':['Title'],'F':['CabinDeck'],'G':['TicketPrefix'],
           'H':['Embarked','Title','CabinDeck','TicketPrefix'],'I':['Embarked','Title','CabinDeck','TicketPrefix']}
STATE=OUT/'exp046_batch_state.json'

def prefix(n): return f'exp{n:03d}_catboost'
def load(p):
    with Path(p).open('rb') as f:return pickle.load(f)
def read(p):return pd.read_csv(OUT/p,float_precision='round_trip')
def key(c):return json.dumps(er.clean(c),sort_keys=True,separators=(',',':'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def state():return json.loads(STATE.read_text(encoding='utf-8')) if STATE.exists() else dict(fits=0,trees=0,seconds=0,events=[])
def save_state(s):er.write_json(STATE,s)

def original():return load(OUT/'exp019_catboost/models/tuned_C_outer_fold1.pkl')
def baseline():
    # 暗黙値を勝手に明示化すると自動学習率などが変わるため、保存済み指定をそのまま継承する。
    return dict(params=original()['params'],variant='A')

def prepare(a,b,variant='A'):
    """中央値・Rare辞書・OHEは学習側だけでfit。HとIの元情報を揃える。"""
    aa,bb,info=er.prepare(a,b,'A')
    cats=[] if variant=='A' else ['Sex'] if variant=='B' else ['Sex','Pclass']
    additions=ADDITIONS[variant]
    if additions:
        prep=er.FEATURES.FoldPreprocessor(additions).fit(a.drop(columns='Survived',errors='ignore'))
        for f,raw in [(aa,a),(bb,b)]:
            values=prep._categorical(er.FEATURES.create_row_features(raw))
            for name in additions:f[name]=values[name].fillna('Unknown').astype(str)
        info['category_fit']=prep.metadata()
    cats+=additions
    for name in cats:
        if name in er.BASE:
            for f,raw in [(aa,a),(bb,b)]:f[name]=raw[name].astype('string').fillna('Unknown').astype(str)
    info['variant']=variant;info['source_categories']=cats.copy()
    info['category_counts']={c:aa[c].value_counts().to_dict() for c in cats}
    if variant=='I':
        # PclassもSexもHと同じ文字列カテゴリをOHEする。順序付き数値を追加しない。
        enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
        enc.fit(aa[cats]);numeric=[c for c in aa if c not in cats]
        cols=enc.get_feature_names_out(cats).tolist()
        aa=pd.concat([aa[numeric],pd.DataFrame(enc.transform(aa[cats]),index=a.index,columns=cols)],axis=1)
        bb=pd.concat([bb[numeric],pd.DataFrame(enc.transform(bb[cats]),index=b.index,columns=cols)],axis=1)
        info['one_hot_categories']={c:v.tolist() for c,v in zip(cats,enc.categories_)};cats=[]
    info['cat_features']=cats;info['columns']=aa.columns.tolist()
    assert aa.columns.equals(bb.columns) and aa.index.equals(a.index) and bb.index.equals(b.index)
    assert not aa.isna().any().any() and not bb.isna().any().any()
    return aa,bb,er.clean(info)

def parameters(c,cats):
    # configは特徴量構成を含む実験テンプレート。実際のcat_featuresは変換後の列から確定し、
    # get_params/parameters.jsonへ全指定値として保存する。OHE条件Iでは空になる。
    p=dict(c['params']);p['cat_features']=cats
    assert p['thread_count']==1 and p['task_type']=='CPU' and p['random_seed']==42
    assert not p.get('use_best_model',False) and not p.get('early_stopping_rounds')
    boot=p.get('bootstrap_type')
    if boot=='Bayesian':assert 'subsample' not in p
    if boot in ['Bernoulli','MVS','No']:assert 'bagging_temperature' not in p
    if boot=='No':assert 'subsample' not in p
    return p

def rank(frame):
    return frame.sort_values(['mean_validation_accuracy','total_nodes','std_validation_accuracy','total_actual_trees','order'],ascending=[False,True,True,True,True],kind='stable').reset_index(drop=True)

def configs(n,base):
    result=[]
    if n in SEARCH:
        for values in product(*SEARCH[n].values()):result.append(dict(params=dict(base['params'],**dict(zip(SEARCH[n],values))),variant='A'))
    elif n==44:
        for boot,values in [('Bayesian',[0,.5,1,2,5]),('Bernoulli',[.5,.7,.8,.9,1]),('MVS',[.5,.7,.8,.9,1]),('No',[None])]:
            for value in values:
                p={k:v for k,v in base['params'].items() if k not in ['subsample','bagging_temperature','bootstrap_type']};p['bootstrap_type']=boot
                if boot=='Bayesian':p['bagging_temperature']=value
                elif boot!='No':p['subsample']=value
                result.append(dict(params=p,variant='A'))
    elif n==45:
        result=[dict(params=dict(base['params']),variant=v) for v in ADDITIONS]
    return result

def tree_data(model,path):
    model.save_model(str(path),format='json')
    native=json.loads(path.read_text(encoding='utf-8'));trees=native['oblivious_trees'];rows=[];leaves=[]
    for i,t in enumerate(trees):
        count=len(t['leaf_values']);depth=len(t.get('splits') or [])
        assert count==2**depth
        rows.append(dict(tree=i,depth=depth,leaves=count,nodes=2*count-1,sha256=hashlib.sha256(key(t).encode()).hexdigest()))
        leaves.extend(dict(tree=i,leaf=j,output=x,weight=t.get('leaf_weights',[None]*count)[j]) for j,x in enumerate(t['leaf_values']))
    return rows,leaves,native

def registry():
    entries={}
    for p in sorted(OUT.glob('exp04[0-6]_catboost/checkpoints.json')):
        for item in json.loads(p.read_text(encoding='utf-8')):entries.setdefault(item['key'],item)
    return entries

def fit_fold(c,fold,seed,a,b,ya,yb,info,folder,cid):
    """1fitごとに時間・回数を確定。キャッシュ不一致は上書きせず停止する。"""
    path=folder/f'{cid}_seed{seed}_fold{fold}.pkl';p=parameters(c,info['cat_features'])
    signature=dict(params=er.clean(p),preprocessing=info,target_sha256=hashlib.sha256(np.asarray(ya).tobytes()).hexdigest())
    if path.exists():
        payload=load(path);assert payload['signature']==signature
        return payload,str(path),False
    s=state()
    if s['fits']>=950 or s['seconds']>=1800:raise TimeoutError('新規fit停止：950fit/実測1800秒の上限')
    started=perf_counter();model=CatBoostClassifier(**p);caught=[]
    stderr=io.StringIO();stdout=io.StringIO()
    with threadpool_limits(limits=1),warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter('always');t=perf_counter();model.fit(a,ya,log_cout=stdout,log_cerr=stderr);fit_seconds=perf_counter()-t
        t=perf_counter();pa=model.predict_proba(a,thread_count=1)[:,1];pb=model.predict_proba(b,thread_count=1)[:,1];pred_seconds=perf_counter()-t
        caught=[str(w.message) for w in ws]+stderr.getvalue().splitlines()
    s['fits']+=1;s['trees']+=model.tree_count_;s['seconds']+=perf_counter()-started
    s['events'].append(dict(condition=cid,fold=fold,seed=seed,fit_seconds=fit_seconds));save_state(s)
    assert model.classes_.tolist()==[0,1] and model.tree_count_==p.get('iterations',1000)
    assert model.get_params()==p
    resolved=model.get_all_params();assert resolved['use_best_model']==False and resolved['task_type']=='CPU'
    for name in ['iterations','depth','l2_leaf_reg','random_strength','learning_rate','bootstrap_type','boosting_type','one_hot_max_size','subsample','bagging_temperature']:
        if name in p:
            # CatBoostは一部の設定をfloat32精度で保存する。指定値の完全一致はget_paramsで上に確認。
            # これは設定表示だけの比較であり、予測の許容幅(1e-14)は変更しない。
            if isinstance(p[name],(float,int)):
                expected=float(np.float32(p[name])) if isinstance(p[name],float) else p[name]
                np.testing.assert_allclose(resolved[name],expected,atol=1e-14,rtol=1e-14)
            else:assert resolved[name]==p[name]
    t=perf_counter();trees,leaf,native=tree_data(model,path.with_suffix('.json'));structure_seconds=perf_counter()-t
    pd.DataFrame(leaf).to_csv(path.with_suffix('.leaves.csv'),index=False)
    raw=pickle.dumps(model,protocol=5)
    payload=dict(model=model,signature=signature,params=p,resolved_params=resolved,train_proba=pa,valid_proba=pb,
                 fit_seconds=fit_seconds,predict_seconds=pred_seconds,model_bytes=len(raw),tree_count=model.tree_count_,trees=trees,
                 warnings=caught,structure_seconds=structure_seconds,leaf_abs_mean=float(np.mean(np.abs(model.get_leaf_values()))),
                 zero_leaf_fraction=float(np.mean(model.get_leaf_values()==0)),leaf_abs_max=float(np.max(np.abs(model.get_leaf_values()))))
    with path.open('xb') as f:pickle.dump(payload,f,protocol=5)
    # 保存モデルを独立にロードして再予測。カテゴリモデルも同じ列・同じ順序で検証する。
    saved=load(path)['model'];native_model=CatBoostClassifier();native_model.load_model(str(path.with_suffix('.json')),format='json')
    np.testing.assert_array_equal(saved.predict_proba(b,thread_count=1)[:,1],pb)
    np.testing.assert_allclose(native_model.predict_proba(b,thread_count=1)[:,1],pb,atol=1e-14,rtol=1e-14)
    np.testing.assert_array_equal(saved.predict(b,thread_count=1).ravel(),pb>.5)
    assert np.isfinite(pb).all() and ((pb>=0)&(pb<=1)).all()
    return payload,str(path),True

def evaluate(n,conditions,phase='main',seed=42):
    started=perf_counter();folder=OUT/prefix(n);folder.mkdir(exist_ok=True);models=folder/'models';models.mkdir(exist_ok=True)
    request=folder/f'{phase}_request.json'
    if request.exists():assert json.loads(request.read_text(encoding='utf-8'))==er.clean(conditions)
    else:er.write_json(request,conditions)
    train,y,_=er.data();splits=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=seed).split(train,y))
    entries=registry();checkpoints=[];details=[];oof=[];importance=[];structure=[];settings={};repro=[];curves=[];newfits=0;already_counted=0
    existing=folder/'checkpoints.json'
    if existing.exists():checkpoints=json.loads(existing.read_text(encoding='utf-8'))
    accounting_start=perf_counter();accounting_counted=0
    for order,c in enumerate(conditions):
        cid=f'{phase}{order:03d}';signature=key(dict(config=c,cv_seed=seed));cached=entries.get(signature);paths={}
        for fold,(ti,vi) in enumerate(splits,1):
            a,b,info=prepare(train.iloc[ti],train.iloc[vi],c['variant'])
            if cached:
                path=cached['paths'][str(fold)];payload=load(path)
                assert payload['signature']==dict(params=er.clean(parameters(c,info['cat_features'])),preprocessing=info,target_sha256=hashlib.sha256(np.asarray(y.iloc[ti]).tobytes()).hexdigest())
                new=False
            else:
                before=state()['seconds'];payload,path,new=fit_fold(c,fold,seed,a,b,y.iloc[ti],y.iloc[vi],info,models,cid)
                already_counted+=state()['seconds']-before
            newfits+=new;paths[str(fold)]=path;model=payload['model'];pa,pb=payload['train_proba'],payload['valid_proba']
            # 再利用時も保存予測と現在の前処理を照合。統計量は各Fold内に限定。
            np.testing.assert_array_equal(model.predict_proba(b,thread_count=1)[:,1],pb)
            trees=payload['trees'];settings[f'{cid}_{fold}']=dict(specified=payload['params'],effective=payload['resolved_params'],preprocessing=info)
            row=dict(experiment=f'{n:03d}',model='CatBoost',condition=cid,role=phase,fold=fold,cv_seed=seed,variant=c['variant'],config_key=key(c),order=order,
                train_count=len(ti),validation_count=len(vi),train_accuracy=er.metrics(y.iloc[ti],pa)['accuracy'],validation_accuracy=er.metrics(y.iloc[vi],pb)['accuracy'],
                fit_seconds=payload['fit_seconds'],predict_seconds=payload['predict_seconds'],model_bytes=payload['model_bytes'],tree_count=payload['tree_count'],
                total_nodes=sum(t['nodes'] for t in trees),total_leaves=sum(t['leaves'] for t in trees),mean_depth=np.mean([t['depth'] for t in trees]),
                feature_count=len(a.columns),leaf_abs_mean=payload['leaf_abs_mean'],zero_leaf_fraction=payload['zero_leaf_fraction'],leaf_abs_max=payload['leaf_abs_max'],warnings=len(payload['warnings']))
            details.append(row)
            oof.extend(dict(condition=cid,PassengerId=int(train.iloc[i].PassengerId),fold=fold,actual=int(y.iloc[i]),prediction=int(prob>.5),probability=prob) for i,prob in zip(vi,pb))
            importance.extend(dict(condition=cid,fold=fold,feature=feature,importance=float(value)) for feature,value in zip(a.columns,model.feature_importances_))
            structure.extend(dict(condition=cid,fold=fold,**t) for t in trees)
            if n>40 and seed==42:
                previous=json.loads((OUT/f'{prefix(n-1)}_selection.json').read_text(encoding='utf-8'))
                prev_config=previous['best_config']
                old_entry=next((x for x in registry().values() if x['config']==prev_config and x['cv_seed']==42),None)
                if old_entry and c['variant']==prev_config['variant']:
                    old_payload=load(old_entry['paths'][str(fold)])
                    # 未指定だった既定値を今回初めて探索する場合も、学習後の実効値で基準を識別する。
                    if old_payload['resolved_params']==payload['resolved_params']:
                        np.testing.assert_array_equal(old_payload['train_proba'],pa);np.testing.assert_array_equal(old_payload['valid_proba'],pb)
                        assert old_payload['trees']==trees
                        repro.append(dict(condition=cid,fold=fold,previous=f'Exp{n-1}',status='PASS'))
            # Exp019の明示学習率3条件は完全に独立した旧モデルと照合する。
            old_id={(100,.1):'tuned_A',(300,.05):'tuned_B',(500,.03):'tuned_C'}.get((c['params']['iterations'],c['params']['learning_rate'])) if n==40 else None
            if old_id:
                old=load(OUT/f'exp019_catboost/models/{old_id}_outer_fold{fold}.pkl')
                assert old['params']==payload['params']
                assert all(info[k]==er.clean(v) for k,v in old['signature']['preprocessing'].items())
                assert old['resolved_params']==payload['resolved_params']
                np.testing.assert_array_equal(old['train_proba'],pa);np.testing.assert_array_equal(old['valid_proba'],pb)
                np.testing.assert_array_equal(old['model'].get_leaf_values(),model.get_leaf_values())
                np.testing.assert_array_equal(old['model'].get_tree_leaf_counts(),model.get_tree_leaf_counts())
                old_trees,_,_=tree_data(old['model'],models/f'{cid}_reference_fold{fold}.json')
                assert old_trees==trees
                repro.append(dict(condition=cid,fold=fold,previous=old_id,status='PASS'))
        item=dict(key=signature,config=c,condition=cid,paths=paths,cv_seed=seed)
        if not any(x['key']==signature for x in checkpoints):checkpoints.append(item)
        entries.setdefault(signature,item);er.write_json(existing,checkpoints)
        measured=perf_counter()-accounting_start;s0=state();s0['seconds']+=max(0,measured-(already_counted-accounting_counted));save_state(s0)
        accounting_start=perf_counter();accounting_counted=already_counted
        print(f'Exp{n} {cid} done; fits={state()["fits"]}, measured={state()["seconds"]:.1f}s',flush=True)
    d=pd.DataFrame(details);p=pd.DataFrame(oof);s=er.summary(d,p)
    for cid,f in d.groupby('condition',sort=False):
        mask=s.condition==cid;c=json.loads(f.config_key.iloc[0]);s.loc[mask,'config_key']=key(c)
        for column in ['order','total_nodes','total_leaves','tree_count','mean_depth','feature_count','leaf_abs_mean','zero_leaf_fraction','leaf_abs_max','warnings']:
            target='total_actual_trees' if column=='tree_count' else column
            s.loc[mask,target]=f[column].sum() if column in ['total_nodes','total_leaves','tree_count','warnings'] else f[column].mean()
        s.loc[mask,'variant']=c['variant']
        for name,value in c['params'].items():
            if isinstance(value,(str,int,float,bool)):s.loc[mask,name]=value
    s=rank(s)
    stem=f'{prefix(n)}' if phase=='main' else f'{prefix(n)}_{phase}'
    for suffix,frame in [('details',d),('oof',p),('summary',s),('importance',pd.DataFrame(importance)),('structure',pd.DataFrame(structure)),('reproduction',pd.DataFrame(repro))]:frame.to_csv(OUT/f'{stem}_{suffix}.csv',index=False)
    env=er.environment();env['timing']='fit only; original predict_seconds is train+validation predict_proba combined. validation-only remeasurement is in exp046_validation_inference_timings.csv; loading/preprocessing excluded.'
    er.write_json(OUT/f'{stem}_parameters.json',dict(environment=env,by_fold=settings))
    best=s.iloc[0];near=s[s.mean_validation_accuracy>=best.mean_validation_accuracy-.002].sort_values('total_nodes',kind='stable').iloc[0]
    er.write_json(OUT/f'{stem}_selection.json',dict(best=best.to_dict(),best_config=json.loads(best.config_key),simple=near.to_dict()))
    elapsed=perf_counter()-started
    # fit予測以外の診断・I/Oも実測累計に含める（再利用した旧fit時間は加算しない）。
    s0=state();s0['seconds']+=max(0,perf_counter()-accounting_start);save_state(s0)
    er.write_json(OUT/f'{stem}_timing.json',dict(wall_seconds=elapsed,new_fits=newfits,batch=state(),note='CV execution wall time; existing fits reused without adding historical cost'))
    quality_begin=perf_counter()
    verify(n,stem,conditions,phase,seed)
    plots(n,stem,d,s,p,pd.DataFrame(importance))
    s0=state();s0['seconds']+=perf_counter()-quality_begin;save_state(s0)
    if phase=='main':diagnostics(n,stem,s,checkpoints)
    return s

def diagnostics(n,stem,summary,checkpoints):
    """保存済み最良モデルの各段階を診断する。追加fitや事後の最良反復採用はしない。"""
    started=perf_counter();best=summary.iloc[0];entry=next(x for x in checkpoints if key(x['config'])==best.config_key and x['cv_seed']==42)
    train,y,splits=er.data();rows=[]
    for fold,(ti,vi) in enumerate(splits,1):
        payload=load(entry['paths'][str(fold)]);a,b,info=prepare(train.iloc[ti],train.iloc[vi],entry['config']['variant'])
        for item in er.stage_curves(payload['model'],'CatBoost',a,b,y.iloc[ti],y.iloc[vi]):rows.append(dict(condition=best.condition,fold=fold,**item))
    f=pd.DataFrame(rows);f.to_csv(OUT/f'{stem}_learning_curves.csv',index=False)
    mean=f.groupby('iteration').mean(numeric_only=True)
    for suffix,columns in [('accuracy',['train_accuracy','validation_accuracy']),('log_loss',['train_log_loss','validation_log_loss'])]:
        fig,ax=plt.subplots()
        for col in columns:ax.plot(mean.index,mean[col],label=col)
        ax.set(xlabel='Boosting iteration (diagnostic only)',ylabel=suffix,title=f'Exp{n} best {best.condition}');ax.legend();fig.tight_layout();fig.savefig(OUT/f'{stem}_learning_{suffix}.png');plt.close(fig)
    s=state();s['seconds']+=perf_counter()-started;save_state(s)

def record(n,extra=''):
    """実装SHAを固定した後に台帳へ追記。過去の行は文字列・内容とも保持する。"""
    selected=json.loads((OUT/f'{prefix(n)}_selection.json').read_text(encoding='utf-8'));best=selected['best']
    summary=read(f'{prefix(n)}_summary.csv');sha_code=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    path=er.ROOT/'experiments.csv';old=path.read_text(encoding='utf-8');rows=list(csv.DictReader(io.StringIO(old)));fields=list(rows[0])
    assert not any(x['experiment_id'] in [f'Exp{n:03d}',f'{n:03d}'] for x in rows)
    limitation='同じ891件・固定CV反復探索による選択バイアスが残る。未知性能・統計的有意差を保証しない。採用Exp012/Public0.77751を維持。'
    notes=f"全{len(summary)}条件; SD={best['std_validation_accuracy']:.12f}; gap={best['accuracy_gap']:.12f}; OOF LogLoss={best['oof_log_loss']:.12f}; 全指定値/実効値/モデルJSON/OOF/前処理をローカル保存。{extra} {limitation}"
    status='completed'
    if n==46:
        plan=json.loads((OUT/'exp046_time_plan.json').read_text(encoding='utf-8'))
        if plan['skipped']:status='partially_completed';notes+=' 時間確保のため省略条件あり。exp046_time_plan.jsonを参照。指定全探索の完了とは扱わない。'
    row=dict.fromkeys(fields,'');row.update(experiment_id=f'Exp{n:03d}',date='2026-12-15',experiment_name=f'CatBoost {FILES[n]}',model='CatBoostClassifier',parameters=best['config_key'],features='既存6特徴量; variant='+best['variant'],train_accuracy=f"{best['mean_train_accuracy']:.12f}",validation_accuracy=f"{best['mean_validation_accuracy']:.12f}",parent_experiment='Exp019' if n==40 else f'Exp{n-1:03d}',status=status,notes=notes,git_commit=sha_code)
    buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=fields,lineterminator='\n');writer.writerow(row)
    with path.open('a',encoding='utf-8',newline='') as f:f.write(('' if old.endswith('\n') else '\n')+buf.getvalue())
    assert list(csv.DictReader(io.StringIO(path.read_text(encoding='utf-8'))))[:-1]==rows
    columns=['condition','variant','iterations','learning_rate','mean_train_accuracy','mean_validation_accuracy','std_validation_accuracy','accuracy_gap','total_nodes','oof_log_loss']
    table='|'+ '|'.join(columns)+'|\n|'+'|'.join(['---']*len(columns))+'|\n'
    table+='\n'.join('|'+ '|'.join(str(row.get(c,'')) for c in columns)+'|' for row in summary.to_dict('records'))
    text=f"\n\n## Exp{n:03d} CatBoost {FILES[n]}（2026-12-15）\n\n目的：指定パラメータ・カテゴリ処理の効果と、精度・過学習・構造・計算量を比較する。\n\n実行：`.venv/Scripts/python.exe models/CatBoost/experiment_{FILES[n]}.py`。891件、同じStratified5Fold/seed42、Fold学習側中央値、CPU/thread1、EarlyStoppingなし。\n\n最良設定：`{best['config_key']}`。CV {best['mean_validation_accuracy']*100:.4f}%、学習 {best['mean_train_accuracy']*100:.4f}%、Fold SD {best['std_validation_accuracy']*100:.4f}ポイント。実装SHA `{sha_code}`。\n\n{extra}\n\n{table}\n\n成果物：`analysis/{prefix(n)}_*` と保存モデル・モデルJSON・葉出力・木構造・Fold前処理（Git除外）。モデルサイズはpickle protocol5無圧縮のモデル単体。重要度はPredictionValuesChange。\n\nSymmetricTreeは同じ深さで同じ分岐を使う。ノード数はJSONの葉数から完全二分木の2L−1として確認し、葉出力は確率そのものではない。\n\n{limitation}\n"
    with (er.ROOT/'README.md').open('a',encoding='utf-8',newline='') as f:f.write(text)
    (OUT/f'{prefix(n)}_report.txt').write_text(text,encoding='utf-8')
    print('Recorded',n,sha_code)

def verify(n,stem,conditions,phase,seed):
    """CSVを別読込し、OOFから再集計。丸め前の確率をround_tripで復元する。"""
    d=read(f'{stem}_details.csv');p=read(f'{stem}_oof.csv');s=read(f'{stem}_summary.csv');checks=[]
    for row in s.itertuples():
        f=d[d.condition==row.condition];o=p[p.condition==row.condition]
        assert len(o)==891 and not o.PassengerId.duplicated().any() and len(f)==5
        np.testing.assert_allclose(f.validation_accuracy.mean(),row.mean_validation_accuracy,atol=1e-14,rtol=1e-14)
        np.testing.assert_allclose(f.validation_accuracy.std(ddof=0),row.std_validation_accuracy,atol=1e-14,rtol=1e-14)
        for name,value in er.metrics(o.actual,o.probability).items():np.testing.assert_allclose(getattr(row,'oof_'+name),value,atol=1e-14,rtol=1e-14)
        np.testing.assert_array_equal(o.prediction,o.probability>.5)
        checks.append(dict(condition=row.condition,status='PASS'))
    er.write_json(OUT/f'{stem}_verification.json',dict(status='PASS',checks=checks,extra_fits=0,csv_atol=1e-14,csv_rtol=1e-14))

def plots(n,stem,d,s,p,importance):
    """すべて同じ縦軸で比較。文字ラベルでカテゴリ条件と既存基準を識別する。"""
    ordered=s.sort_values('order');x=np.arange(len(ordered));labels=ordered.condition.tolist()
    axis={41:'depth',42:'l2_leaf_reg',43:'random_strength'}.get(n,'Predefined condition')
    if n in [41,42,43]:labels=[str(json.loads(k)['params'][axis]) for k in ordered.config_key]
    if n==44:
        labels=[]
        for k in ordered.config_key:
            p0=json.loads(k)['params'];labels.append(p0['bootstrap_type']+':'+str(p0.get('subsample',p0.get('bagging_temperature','none'))))
        axis='Bootstrap type and active sampling parameter'
    if n==45:
        labels=[]
        for k in ordered.config_key:
            c=json.loads(k);p0=c['params'];labels.append(c['variant']+':'+str(p0.get('boosting_type','default'))+'/'+str(p0.get('one_hot_max_size','default')))
        axis='Feature set: Boosting / one_hot_max_size'
    for suffix,cols in [('accuracy',['mean_train_accuracy','mean_validation_accuracy']),('sd',['std_validation_accuracy']),('gap',['accuracy_gap'])]:
        fig,ax=plt.subplots(figsize=(max(8,len(s)*.18),4))
        for col in cols:ax.plot(x,ordered[col],marker='.',label=col)
        if suffix=='accuracy':ax.axhline(.848465,color='gray',ls='--',label='RF Exp012');ax.set_ylim(.5,1)
        ax.set_xticks(x,labels,rotation=90,fontsize=6);ax.set(xlabel=axis,ylabel='Accuracy / fraction',title=f'Exp{n} {suffix}');ax.legend();fig.tight_layout();fig.savefig(OUT/f'{stem}_{suffix}.png',dpi=140);plt.close(fig)
    for suffix,col in [('complexity','total_nodes'),('size','mean_model_bytes'),('cost','mean_fit_seconds')]:
        fig,ax=plt.subplots();ax.scatter(s[col],s.mean_validation_accuracy);ax.set(xlabel=col,ylabel='CV Accuracy',title=f'Exp{n} {suffix}');fig.tight_layout();fig.savefig(OUT/f'{stem}_{suffix}.png');plt.close(fig)
    top=s.iloc[0].condition;imp=importance[importance.condition==top].groupby('feature').importance.agg(['mean','std'])
    fig,ax=plt.subplots(figsize=(8,max(4,len(imp)*.22)));ax.barh(imp.index,imp['mean'],xerr=imp['std'].fillna(0));ax.set(xlabel='PredictionValuesChange importance',title=f'Exp{n} best {top}');fig.tight_layout();fig.savefig(OUT/f'{stem}_importance.png');plt.close(fig)
    if n==40:
        for metric in ['mean_validation_accuracy','accuracy_gap','std_validation_accuracy']:
            pivot=s.pivot(index='learning_rate',columns='iterations',values=metric);fig,ax=plt.subplots(figsize=(8,4));im=ax.imshow(pivot,aspect='auto');fig.colorbar(im,ax=ax)
            ax.set_xticks(range(len(pivot.columns)),pivot.columns.astype(int));ax.set_yticks(range(len(pivot)),pivot.index);ax.set(xlabel='iterations',ylabel='learning_rate',title=metric)
            for i in range(len(pivot)):
                for j in range(len(pivot.columns)):ax.text(j,i,f'{pivot.iloc[i,j]:.4f}',ha='center',va='center',fontsize=8)
            fig.tight_layout();fig.savefig(OUT/f'{stem}_{metric}_heatmap.png');plt.close(fig)

def run(n):
    base=baseline() if n==40 else json.loads((OUT/f'{prefix(n-1)}_selection.json').read_text(encoding='utf-8'))['best_config']
    return evaluate(n,configs(n,base))

def combine(n,phases):
    """段階ごとの元成果物を保持したまま、実験全体の集計を新規保存する。"""
    combined=pd.concat([f for phase,f in phases],ignore_index=True).drop_duplicates('config_key',keep='first')
    combined['order']=np.arange(len(combined));combined=rank(combined)
    combined.to_csv(OUT/f'{prefix(n)}_summary.csv',index=False)
    for suffix in ['details','oof','importance','structure','reproduction']:
        frames=[]
        for phase,_ in phases:
            path=OUT/f'{prefix(n)}_{phase}_{suffix}.csv'
            if path.exists() and path.stat().st_size>2:
                try:frames.append(pd.read_csv(path,float_precision='round_trip'))
                except pd.errors.EmptyDataError:pass
        if frames:pd.concat(frames,ignore_index=True).to_csv(OUT/f'{prefix(n)}_{suffix}.csv',index=False)
    best=combined.iloc[0];near=combined[combined.mean_validation_accuracy>=best.mean_validation_accuracy-.002].sort_values('total_nodes',kind='stable').iloc[0]
    er.write_json(OUT/f'{prefix(n)}_selection.json',dict(best=best.to_dict(),best_config=json.loads(best.config_key),simple=near.to_dict()))
    # 基本比較と補助比較の重複条件は集計順位から除外する。
    er.write_json(OUT/f'{prefix(n)}_verification.json',dict(status='PASS',phase_verifications=[json.loads((OUT/f'{prefix(n)}_{phase}_verification.json').read_text()) for phase,_ in phases],deduplicated_conditions=len(combined)))
    return combined

if __name__=='__main__':run(int(sys.argv[1]))
