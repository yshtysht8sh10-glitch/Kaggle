"""Exp046：事前順位による直積と局所探索。時間不足時の縮小順も固定する。"""
from itertools import product
import math,json
import optimization_runner as r

def top(n,names,count):
    rows=r.rank(r.read(f'{r.prefix(n)}_summary.csv'));values=[]
    for row in rows.itertuples():
        p=json.loads(row.config_key)['params'];choice={name:p[name] for name in names}
        if choice not in values:values.append(choice)
        if len(values)==count:break
    return values

def numeric_conditions(base):
    groups=[top(40,['iterations','learning_rate'],3),top(41,['depth'],2),top(42,['l2_leaf_reg'],2),top(43,['random_strength'],2)]
    sampling=[]
    for row in r.rank(r.read(f'{r.prefix(44)}_summary.csv')).head(2).itertuples():
        p=json.loads(row.config_key)['params'];sampling.append({k:p[k] for k in ['bootstrap_type','subsample','bagging_temperature'] if k in p})
    groups.append(sampling);conditions=[]
    for choices in product(*groups):
        p={k:v for k,v in base['params'].items() if k not in ['bootstrap_type','subsample','bagging_temperature']}
        for choice in choices:p.update(choice)
        conditions.append(dict(params=p,variant='A'))
    assert len(conditions)<=48
    return conditions

def categorical_conditions(base):
    rows=r.rank(r.read('exp045_catboost_features_summary.csv'));variants=rows[~rows.variant.isin(['A','I'])].head(2).variant.tolist()
    modes=r.rank(r.read('exp045_catboost_category_modes_summary.csv'));config=json.loads(modes.iloc[0].config_key)
    entry=next(x for x in r.registry().values() if x['config']==config and x['cv_seed']==42)
    actual=r.load(entry['paths']['1'])['resolved_params']
    conditions=[]
    for variant,pair,depth,l2 in product(variants,top(40,['iterations','learning_rate'],2),top(41,['depth'],2),top(42,['l2_leaf_reg'],2)):
        p=dict(base['params']);p.update(pair);p.update(depth);p.update(l2)
        p.update(boosting_type=actual['boosting_type'],one_hot_max_size=actual['one_hot_max_size'])
        conditions.append(dict(params=p,variant=variant))
    assert len(conditions)<=16
    return conditions

def local_conditions(base):
    conditions=[]
    for multiplier,rate in product([.5,.75,1,1.25,1.5],[.5,1,1.5]):
        p=dict(base['params']);p['iterations']=max(1,math.floor(p['iterations']*multiplier+.5));p['learning_rate']*=rate
        c=dict(params=p,variant=base['variant'])
        if c not in conditions:conditions.append(c)
    return conditions

def run():
    base=json.loads((r.OUT/'exp044_catboost_selection.json').read_text(encoding='utf-8'))['best_config']
    numeric=numeric_conditions(base);categorical=categorical_conditions(base)
    # 実測Fold全処理時間を用い、追加CV最大100fitの時間を先に確保する。
    depths=top(41,['depth'],2);depth_values=[x['depth'] for x in depths]
    measured=r.read('exp041_catboost_summary.csv');measured=measured[measured.depth.isin(depth_values)]
    longest=max(c['params']['iterations'] for c in numeric)
    numeric_cost=max(measured.mean_fit_seconds/measured.iterations)*longest*1.3+.12
    feature_cost=r.read('exp045_catboost_features_details.csv').groupby('variant').fit_seconds.mean().to_dict()
    # 候補に含まれない深さ10や他構成の最大時間を、全残存条件へ一律適用しない。
    category_costs={r.key(c):feature_cost[c['variant']]*c['params']['iterations']/base['params']['iterations']*1.3+.12 for c in categorical}
    # 追加CVは候補重複を再利用する。現時点のA〜Eに相当する候補の実測コストを
    # 合計し、全100fitへ一律に最遅条件を当てる過度な見積りを避ける。
    pool=r.pd.concat([r.read(f'{r.prefix(n)}_summary.csv') for n in range(40,46)],ignore_index=True)
    pool['order']=range(len(pool));pool=r.rank(pool);best=pool.iloc[0];near=pool[pool.mean_validation_accuracy>=best.mean_validation_accuracy-.002]
    provisional=[best,near.sort_values('total_nodes',kind='stable').iloc[0],near.sort_values('std_validation_accuracy',kind='stable').iloc[0],pool.sort_values('oof_log_loss',kind='stable').iloc[0],pool[~pool.variant.isin(['A','I'])].iloc[0]]
    costs={x.config_key:max(.05,x.mean_fit_seconds)*1.3+.08 for x in provisional}
    # 旧Exp019のLogLoss候補も残る場合を含める（明示学習率と自動学習率を混同しない）。
    old=r.read('exp019_catboost_summary.csv');old_best=old.sort_values('oof_log_loss').iloc[0]
    if old_best.oof_log_loss<min(x.oof_log_loss for x in provisional):costs['Exp019_LogLoss']=old_best.mean_fit_seconds*1.3+.08
    remaining=1800-r.state()['seconds'];reserve=20*sum(costs.values())
    def forecast(include_local=True):
        local_cost=max([numeric_cost]+[category_costs[r.key(c)] for c in categorical])*1.5
        return len(numeric)*5*numeric_cost+sum(5*category_costs[r.key(c)] for c in categorical)+(75*local_cost if include_local else 0)+reserve
    skip=[];removed=[]
    while categorical and forecast()>remaining:removed.append(categorical.pop())
    if removed:skip.append(dict(phase='categorical_grid',conditions=list(reversed(removed)),reason='追加CV時間確保：事前順位の末尾からカテゴリ組み合わせを先に縮小'))
    do_local=True
    if forecast()>remaining:
        skip.append(dict(phase='local',reason='追加CV時間確保：局所探索を次に縮小',maximum_conditions=15));do_local=False
    if forecast(do_local)>remaining:
        # 最後に数値直積を固定順で縮小。実行した条件数を隠さず部分完了として記録する。
        allowed=max(0,int((remaining-reserve)/(5*numeric_cost)))
        skip.append(dict(phase='numeric_grid',conditions=numeric[allowed:],reason='追加CV時間確保：数値直積を最後に縮小'));numeric=numeric[:allowed]
    r.er.write_json(r.OUT/'exp046_time_plan.json',dict(numeric_fold_seconds=numeric_cost,category_fold_seconds_by_config=category_costs,provisional_candidate_fold_costs=costs,reserved_cv_seconds=reserve,remaining_seconds=remaining,estimated_remaining_seconds=forecast(do_local),skipped=skip))
    phases=[]
    if numeric:phases.append(('numeric_grid',r.evaluate(46,numeric,phase='numeric_grid')))
    if categorical:phases.append(('categorical_grid',r.evaluate(46,categorical,phase='categorical_grid')))
    if do_local and phases:
        best=r.rank(r.pd.concat([f for _,f in phases],ignore_index=True)).iloc[0]
        phases.append(('local',r.evaluate(46,local_conditions(json.loads(best.config_key)),phase='local')))
    if phases:return r.combine(46,phases)
    raise TimeoutError('Exp046未実行。追加CVを優先するため停止')

def resume_deferred():
    """直積の実測で時間見積りを更新し、保留した指定条件だけを再開する。"""
    path=r.OUT/'exp046_time_plan.json';plan=json.loads(path.read_text(encoding='utf-8'))
    assert not plan.get('reassessed_after_numeric')
    base=json.loads((r.OUT/'exp044_catboost_selection.json').read_text(encoding='utf-8'))['best_config']
    proposed=categorical_conditions(base);numeric=r.read('exp046_catboost_numeric_grid_summary.csv')
    available=1800-r.state()['seconds'];reserve=plan['reserved_cv_seconds']
    numeric_cost=plan['numeric_fold_seconds'];costs=plan['category_fold_seconds_by_config']
    # 先に局所探索の上限時間を確保し、その後にカテゴリ構成の事前順位順で復帰する。
    selected=[];spent=0
    for c in proposed:
        cost=costs[r.key(c)];local_cost=75*max([numeric_cost,cost]+[costs[r.key(x)] for x in selected])*1.5
        if spent+cost*5+local_cost+reserve<=available:selected.append(c);spent+=cost*5
        else:break
    phases=[('numeric_grid',numeric)]
    if selected:phases.append(('categorical_grid',r.evaluate(46,selected,phase='categorical_grid')))
    best=r.rank(r.pd.concat([f for _,f in phases],ignore_index=True)).iloc[0]
    local=local_conditions(json.loads(best.config_key))
    local_forecast=len(local)*5*max(.1,best.mean_fit_seconds)*1.5+10
    execute_local=r.state()['seconds']+local_forecast+reserve<=1800
    if execute_local:phases.append(('local',r.evaluate(46,local,phase='local')))
    # 先に生成した数値探索だけの集計はアーカイブし、元の段階成果物は変更しない。
    archive=r.OUT/'exp046_numeric_checkpoint';archive.mkdir(exist_ok=False)
    import shutil
    for suffix in ['summary','details','oof','importance','structure','reproduction','selection','verification']:
        extension='json' if suffix in ['selection','verification'] else 'csv';source=r.OUT/f'{r.prefix(46)}_{suffix}.{extension}'
        if source.exists():shutil.copy2(source,archive/source.name)
    plan['initial_skipped']=plan['skipped'];plan['reassessed_after_numeric']=True;plan['seconds_at_reassessment']=1800-available
    plan['restored_categorical_conditions']=len(selected);plan['local_executed']=execute_local
    plan['skipped']=[]
    if len(selected)<len(proposed):plan['skipped'].append(dict(phase='categorical_grid',conditions=proposed[len(selected):],reason='数値探索の実測で再見積り。追加CVを確保し、カテゴリ事前順位の末尾を省略'))
    if not execute_local:plan['skipped'].append(dict(phase='local',conditions=local,reason='追加CV時間確保のため局所探索を保留'))
    r.er.write_json(path,plan)
    return r.combine(46,phases)

if __name__=='__main__':run()
