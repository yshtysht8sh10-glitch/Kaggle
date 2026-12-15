"""保存した集計だけから、パラメータ名が読める比較図を作る（追加fitなし）。"""
import json
import numpy as np
import matplotlib.pyplot as plt
import optimization_runner as r

def save(fig,name):fig.tight_layout();fig.savefig(r.OUT/f'exp046_{name}.png',dpi=150);plt.close(fig)
def run():
    effects=[]
    for n,param in [(41,'depth'),(42,'l2_leaf_reg'),(43,'random_strength')]:
        f=r.read(f'{r.prefix(n)}_summary.csv').sort_values(param)
        fig,axs=plt.subplots(1,2,figsize=(12,4))
        axs[0].plot(f[param],f.mean_train_accuracy,'o-',label='Train');axs[0].errorbar(f[param],f.mean_validation_accuracy,yerr=f.std_validation_accuracy,fmt='o-',label='CV +/- Fold SD')
        axs[0].axhline(.8484652564,ls='--',c='gray',label='RF Exp012');axs[0].set(xlabel=param,ylabel='Accuracy',ylim=(.65,1));axs[0].legend(fontsize=8)
        axs[1].plot(f[param],f.accuracy_gap,'o-',label='Train-CV gap');axs[1].set(xlabel=param,ylabel='Accuracy gap');axs[1].legend();save(fig,f'exp{n}_{param}')
        effects.append(dict(experiment=n,parameter=param,minimum_parameter=f[param].min(),maximum_parameter=f[param].max(),CV_at_minimum=f.iloc[0].mean_validation_accuracy,CV_at_maximum=f.iloc[-1].mean_validation_accuracy,best_CV=f.mean_validation_accuracy.max()))
    f=r.read('exp042_catboost_summary.csv').sort_values('l2_leaf_reg');fig,axs=plt.subplots(1,3,figsize=(14,4))
    for ax,col in zip(axs,['leaf_abs_mean','leaf_abs_max','zero_leaf_fraction']):ax.plot(f.l2_leaf_reg,f[col],'o-');ax.set(xlabel='l2_leaf_reg',ylabel=col)
    save(fig,'l2_leaf_outputs')
    imp=r.read('exp043_catboost_importance.csv').groupby(['condition','feature']).importance.mean().unstack();fig,ax=plt.subplots(figsize=(10,5));im=ax.imshow(imp,aspect='auto');fig.colorbar(im,ax=ax,label='PredictionValuesChange')
    source=r.read('exp043_catboost_summary.csv').set_index('condition');ax.set_yticks(range(len(imp)),[str(source.loc[c,'random_strength']) for c in imp.index]);ax.set_xticks(range(len(imp.columns)),imp.columns);ax.set_ylabel('random_strength');save(fig,'random_strength_importance')
    f=r.read('exp045_catboost_features_summary.csv').sort_values('variant');fig,ax=plt.subplots(figsize=(10,5));colors=['orange' if v=='I' else 'green' if v=='H' else 'steelblue' for v in f.variant]
    ax.bar(f.variant,f.mean_validation_accuracy,yerr=f.std_validation_accuracy,color=colors,label='CV +/- Fold SD');ax.axhline(.8462117883,ls='--',c='red',label='Numeric A baseline');ax.set(xlabel='Predefined feature set (H native, I same information OHE)',ylabel='CV Accuracy',ylim=(.7,.9));ax.legend();save(fig,'native_vs_ohe')
    f=r.read('exp045_catboost_category_modes_summary.csv');settings=json.loads((r.OUT/'exp045_catboost_category_modes_parameters.json').read_text(encoding='utf-8'))['by_fold'];labels=[]
    for row in f.itertuples():
        p=settings[f'{row.condition}_1']['effective'];labels.append(f"{p['boosting_type']}\nOneHot max={p['one_hot_max_size']}")
    fig,axs=plt.subplots(1,2,figsize=(12,5));x=np.arange(len(f));axs[0].bar(x,f.mean_validation_accuracy,yerr=f.std_validation_accuracy);axs[1].bar(x,f.mean_fit_seconds)
    for ax in axs:ax.set_xticks(x,labels)
    axs[0].set(ylabel='CV Accuracy +/- Fold SD',ylim=(.7,.9));axs[1].set_ylabel('Mean fit seconds / Fold');save(fig,'plain_vs_ordered')
    r.er.write_json(r.OUT/'exp046_parameter_effects.json',effects)

if __name__=='__main__':run()
