"""候補を先に固定し、その後の別分割評価と他モデルとの補完性を記録する。"""
import json,hashlib,subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optimization_runner as r
OUT=r.OUT

def all_conditions():
    frames=[]
    for n in range(40,47):
        if not (OUT/f'{r.prefix(n)}_summary.csv').exists():continue
        f=r.read(f'{r.prefix(n)}_summary.csv');f['experiment_number']=n
        f['implementation_sha']=subprocess.check_output(['git','log','-1','--format=%H','--',f'001_Titanic/models/CatBoost/experiment_{r.FILES[n]}.py'],text=True).strip() or 'pending_current_implementation'
        frames.append(f)
    old=r.read('exp019_catboost_summary.csv');folder=OUT/'exp046_references';folder.mkdir(exist_ok=True)
    for row in old.to_dict('records'):
        payloads=[r.load(OUT/f'exp019_catboost/models/{row["condition"]}_outer_fold{fold}.pkl') for fold in range(1,6)]
        trees=[]
        for fold,p in enumerate(payloads,1):trees.extend(r.tree_data(p['model'],folder/f'{row["condition"]}_{fold}.json')[0])
        variant={'categorical_B':'C','extended_C':'H'}.get(row['condition'],'A')
        config=dict(params=payloads[0]['params'],variant=variant)
        row.update(config_key=r.key(config),variant=variant,experiment_number=19,total_nodes=sum(t['nodes'] for t in trees),total_leaves=sum(t['leaves'] for t in trees),total_actual_trees=len(trees),implementation_sha=subprocess.check_output(['git','log','-1','--format=%H','--','001_Titanic/models/CatBoost/experiment_baseline.py'],text=True).strip())
        frames.append(pd.DataFrame([row]))
    f=pd.concat(frames,ignore_index=True);f['order']=np.arange(len(f));f=r.rank(f).drop_duplicates('config_key')
    f.to_csv(OUT/'exp046_all_catboost_conditions.csv',index=False);return f

def find_oof(row):
    f=r.read(f'exp{int(row.experiment_number):03d}_catboost_oof.csv')
    return f[f.condition==row.condition].sort_values('PassengerId').reset_index(drop=True)

def select():
    f=all_conditions();best=f.iloc[0];near=f[f.mean_validation_accuracy>=best.mean_validation_accuracy-.002]
    native=f[~f.variant.isin(['A','I'])]
    choices=dict(A=best,B=near.sort_values('total_nodes',kind='stable').iloc[0],C=near.sort_values('std_validation_accuracy',kind='stable').iloc[0],D=f.sort_values('oof_log_loss',kind='stable').iloc[0],E=native.iloc[0])
    candidates={};oofs=[];aliases={};seen={}
    for label,row in choices.items():
        config=json.loads(row.config_key)
        if row.experiment_number==19:
            ps={str(fold):r.load(OUT/f'exp019_catboost/models/{row.condition}_outer_fold{fold}.pkl') for fold in range(1,6)}
        else:
            entry=next(x for x in r.registry().values() if x['config']==config and x['cv_seed']==42)
            ps={fold:r.load(path) for fold,path in entry['paths'].items()}
        candidates[label]=dict(config=config,metrics=row.to_dict(),specified_by_fold={fold:p['params'] for fold,p in ps.items()},effective_by_fold={fold:p['resolved_params'] for fold,p in ps.items()})
        if row.config_key in seen:aliases[label]=seen[row.config_key]
        else:seen[row.config_key]=label
        p=find_oof(row);p['candidate']=label;oofs.append(p)
    path=OUT/'exp046_final_candidates.json';assert not path.exists()
    r.er.write_json(path,dict(candidates=candidates,aliases=aliases,selected_before_additional_cv=True))
    pd.concat(oofs,ignore_index=True).to_csv(OUT/'exp046_final_candidates_oof.csv',index=False)
    return candidates,aliases

def stability(candidates,aliases):
    rows=[];oofs=[]
    for label,c in candidates.items():
        if label in aliases:continue
        for seed in [42,43,44,45,46]:
            if seed==42:
                p=find_oof(pd.Series(c['metrics']));folds=[r.er.metrics(f.actual,f.probability)['accuracy'] for _,f in p.groupby('fold')]
            else:
                phase=f'stability_{label}_{seed}';s=r.evaluate(46,[c['config']],phase=phase,seed=seed)
                p=r.read(f'exp046_catboost_{phase}_oof.csv');d=r.read(f'exp046_catboost_{phase}_details.csv');folds=d.validation_accuracy.tolist()
            rows.append(dict(model=f'CB_{label}',cv_seed=seed,mean_cv_accuracy=np.mean(folds),fold_sd=np.std(folds,ddof=0),oof_log_loss=r.er.metrics(p.actual,p.probability)['log_loss']))
            oofs.append(p.assign(model=f'CB_{label}',cv_seed=seed))
            print(f'Candidate {label} split seed{seed}: {np.mean(folds):.9f}',flush=True)
    seeds=pd.DataFrame(rows);p=pd.concat(oofs,ignore_index=True)
    for label,source in aliases.items():
        seeds=pd.concat([seeds,seeds[seeds.model==f'CB_{source}'].assign(model=f'CB_{label}')],ignore_index=True)
        p=pd.concat([p,p[p.model==f'CB_{source}'].assign(model=f'CB_{label}')],ignore_index=True)
    summary=[]
    for model,f in seeds.groupby('model',sort=False):
        base=f[f.cv_seed==42].mean_cv_accuracy.iloc[0];other=f[f.cv_seed!=42].mean_cv_accuracy.mean()
        allfold=[r.er.metrics(o.actual,o.probability)['accuracy'] for _,o in p[p.model==model].groupby(['cv_seed','fold'])]
        summary.append(dict(model=model,all_seed_mean_cv=f.mean_cv_accuracy.mean(),between_seed_sd=f.mean_cv_accuracy.std(ddof=0),all_25_fold_sd=np.std(allfold,ddof=0),min_seed_cv=f.mean_cv_accuracy.min(),max_seed_cv=f.mean_cv_accuracy.max(),seed42_cv=base,other4_seed_mean=other,seed42_minus_other4=base-other,mean_oof_log_loss=f.oof_log_loss.mean()))
    seeds['rank_within_seed']=seeds.groupby('cv_seed').mean_cv_accuracy.rank(method='min',ascending=False)
    summary=pd.DataFrame(summary)
    refs=r.read('exp039_seed_stability_comparison_summary.csv');refseeds=r.read('exp039_seed_stability_comparison_by_seed.csv')
    full=pd.concat([summary,refs],ignore_index=True);fullseeds=pd.concat([seeds,refseeds],ignore_index=True)
    for suffix,f in [('by_seed',seeds),('summary',summary),('oof',p),('comparison_summary',full),('comparison_by_seed',fullseeds)]:f.to_csv(OUT/f'exp046_seed_stability_{suffix}.csv',index=False)
    fig,ax=plt.subplots(figsize=(12,6))
    for model,f in fullseeds.groupby('model'):ax.plot(f.cv_seed,f.mean_cv_accuracy,'o-',label=model)
    ax.set(xlabel='CV split seed (estimator seed42 fixed)',ylabel='Mean CV Accuracy',title='Same891 rows; repeated evaluation, not independent test');ax.legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/'exp046_seed_stability_accuracy.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,5));x=np.arange(len(full));ax.bar(x,full.all_seed_mean_cv,yerr=full.between_seed_sd);ax.scatter(x,full.seed42_cv,c='red',label='seed42');ax.set_xticks(x,full.model,rotation=60);ax.legend();ax.set_ylabel('Mean CV Accuracy +/- between-seed SD');fig.tight_layout();fig.savefig(OUT/'exp046_seed_stability_comparison.png');plt.close(fig)

def references():
    refs={};f=r.read('exp016_references_oof.csv')
    for label,cid in [('DT_Exp006','DT'),('RF_Exp012','RF')]:refs[label]=f[f.condition==cid]
    gb=json.loads((OUT/'exp026_final_candidates.json').read_text(encoding='utf-8'));f=r.read('exp026_gradientboosting_oof.csv')
    for label in ['A','B']:refs[f'GB_{label}']=f[f.condition==gb[label]['metrics']['condition']]
    for name,exp in [('XGB',32),('LGB',39)]:
        f=r.read(f'exp{exp:03d}_final_candidates_oof.csv')
        for label in 'ABCD':refs[f'{name}_{label}']=f[f.candidate==label]
    return refs

def complementarity(candidates):
    rows=[]
    for label,c in candidates.items():
        x=find_oof(pd.Series(c['metrics']))
        for reference,raw in references().items():
            other=raw.sort_values('PassengerId').reset_index(drop=True)
            for column in ['PassengerId','fold','actual']:np.testing.assert_array_equal(x[column],other[column])
            cx=x.prediction==x.actual;co=other.prediction==other.actual
            rows.append(dict(candidate=label,reference=reference,disagreement=(x.prediction!=other.prediction).mean(),reference_wrong_cb_correct=int((~co&cx).sum()),reference_correct_cb_wrong=int((co&~cx).sum()),both_wrong=int((~co&~cx).sum()),both_correct=int((co&cx).sum()),probability_correlation=np.corrcoef(x.probability,other.probability)[0,1],error_correlation=np.corrcoef(~cx,~co)[0,1]))
    f=pd.DataFrame(rows);f.to_csv(OUT/'exp046_complementarity.csv',index=False)
    for metric in ['disagreement','probability_correlation','error_correlation']:
        pivot=f.pivot(index='candidate',columns='reference',values=metric);fig,ax=plt.subplots(figsize=(12,4));im=ax.imshow(pivot,aspect='auto');fig.colorbar(im,ax=ax);ax.set_xticks(range(len(pivot.columns)),pivot.columns,rotation=45);ax.set_yticks(range(len(pivot)),pivot.index);ax.set_title(metric)
        for i in range(len(pivot)):
            for j in range(len(pivot.columns)):ax.text(j,i,f'{pivot.iloc[i,j]:.3f}',ha='center',va='center',fontsize=7)
        fig.tight_layout();fig.savefig(OUT/f'exp046_complementarity_{metric}.png');plt.close(fig)

def final_plots(candidates):
    f=r.read('exp046_all_catboost_conditions.csv');fig,ax=plt.subplots();best=f.groupby('experiment_number').mean_validation_accuracy.max();ax.plot(best.index,best,'o-',label='CatBoost best')
    for label,v in [('RF',.848465256418304),('GB',.8529470843010483),('LGB',.8529596384407758),('SoftVoting',.8507061703596761)]:ax.axhline(v,ls='--',label=label)
    ax.set(xlabel='Experiment',ylabel='CV Accuracy',title='Repeated fixed-CV selection');ax.legend();fig.tight_layout();fig.savefig(OUT/'exp046_accuracy_progression.png');plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(15,5))
    for ax,metric in zip(axs,['mean_validation_accuracy','std_validation_accuracy','total_nodes']):ax.bar(list(candidates),[v['metrics'][metric] for v in candidates.values()]);ax.set_ylabel(metric)
    fig.tight_layout();fig.savefig(OUT/'exp046_candidates.png');plt.close(fig)

def finalize():
    candidates,aliases=select();digest=r.sha(OUT/'exp046_final_candidates.json')
    stability(candidates,aliases);assert digest==r.sha(OUT/'exp046_final_candidates.json')
    complementarity(candidates);final_plots(candidates)
    r.er.write_json(OUT/'exp046_final_quality_checks.json',dict(status='PASS',candidate_selection_unchanged=True,reference_ids_folds_labels='exact',unknown_performance='not established',fits=r.state(),reference_model_fits=0))

if __name__=='__main__':finalize()
