"""Exp011：深さ7のまま葉の最小人数だけを10条件比較する。提出は行わない。"""

from pathlib import Path
from time import perf_counter
import json
import subprocess
import sys

from forest_runner import run_sweep
from experiment_baseline import MODELS
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone


VALUES = [1, 2, 3, 4, 5, 7, 10, 15, 20, 30]
PREFIX = "exp011_randomforest_min_samples_leaf"


def save(fig, output, name):
    fig.tight_layout(); fig.savefig(output / f"{name}.png", dpi=160); plt.close(fig)


def main():
    started = perf_counter()
    root = Path(__file__).resolve().parents[2]; output = root / "analysis"; output.mkdir(exist_ok=True)
    previous_meta = json.loads((output / "exp010_randomforest_max_depth_parameters.json").read_text())
    template = clone(MODELS["RandomForest"]).set_params(max_depth=7)
    assert template.get_params() == previous_meta["parameters_by_max_depth"]["7"]
    details, summary, trees, leaves, checks, diversity, parameters = run_sweep(template, "min_samples_leaf", VALUES)
    fit_finished = perf_counter()
    # 保存済みの丸め前の値を優先して、Exp010の深さ7の各Fold・内部木を照合する。
    kw = {"keep_default_na": False, "dtype": {"max_depth": str}}
    old = pd.read_csv(output / "exp010_randomforest_max_depth_details.csv", **kw)
    old = old[old.max_depth == "7"]
    current = details[details.min_samples_leaf == 1]
    for col in ["train_accuracy", "validation_accuracy", "mean_actual_depth", "max_actual_depth", "mean_node_count", "mean_leaf_count", "mean_tree_accuracy"]:
        np.testing.assert_allclose(current[col], old[col], atol=1e-14, rtol=0)
    old_trees = pd.read_csv(output / "exp010_randomforest_max_depth_tree_details.csv", **kw)
    old_trees = old_trees[old_trees.max_depth == "7"]
    t = trees[trees.min_samples_leaf == 1]
    for col in ["actual_depth", "node_count", "leaf_count", "validation_accuracy", "random_state"]:
        np.testing.assert_allclose(t[col], old_trees[col], atol=1e-14, rtol=0)
    assert t.root_feature.tolist() == old_trees.root_feature.tolist()
    old_checks = pd.read_csv(output / "exp010_randomforest_max_depth_sampling_checks.csv", **kw)
    old_checks = old_checks[old_checks.max_depth == "7"]
    assert checks[checks.min_samples_leaf == 1].bootstrap_sha256.tolist() == old_checks.bootstrap_sha256.tolist()
    baseline = summary[summary.min_samples_leaf == 1].iloc[0]
    np.testing.assert_allclose([baseline.mean_train_accuracy, baseline.mean_validation_accuracy, baseline.std_validation_accuracy,
                               baseline.mean_node_count, baseline.mean_leaf_count, baseline.mean_tree_accuracy],
                              [.898708, .838365, .014130, 95.584, 48.292, .787169], atol=.0000005, rtol=0)
    references = pd.read_csv(output / "exp009_randomforest_baseline_summary.csv")
    ref009 = references.loc[references.model == "RandomForest", "mean_validation_accuracy"].iloc[0]
    ref006 = references.loc[references.model == "DecisionTree", "mean_validation_accuracy"].iloc[0]
    for label, value in [("exp009", ref009), ("exp010", baseline.mean_validation_accuracy), ("exp006", ref006)]:
        summary[f"improvement_vs_{label}"] = summary.mean_validation_accuracy - value
    base_folds = current.set_index("fold").validation_accuracy
    details["difference_vs_exp010"] = details.validation_accuracy - details.fold.map(base_folds)
    best = summary.sort_values(["mean_validation_accuracy", "mean_node_count", "std_validation_accuracy", "min_samples_leaf"],
                               ascending=[False, True, True, False], kind="stable").iloc[0]
    for table, suffix in [(details,"details"),(summary,"summary"),(trees,"tree_details"),(leaves,"leaf_details"),
                           (checks,"sampling_checks"),(diversity,"diversity")]:
        table.to_csv(output / f"{PREFIX}_{suffix}.csv", index=False)
    (output / f"{PREFIX}_parameters.json").write_text(json.dumps({"sklearn_version": sklearn.__version__,
        "parameters_by_min_samples_leaf": parameters, "features": ["Pclass","Sex","Age","SibSp","Parch","Fare"],
        "cv": {"n_splits":5,"shuffle":True,"random_state":42}, "non_leaf_parameters_match_exp010":True,
        "all_seeds_and_bootstrap_samples_match":True, "best_min_samples_leaf":int(best.min_samples_leaf),
        "leaf_count_semantics":"n_node_samples=distinct nonzero-weight rows; weighted_n_node_samples includes bootstrap multiplicity"}, indent=2), encoding="utf-8")
    dt_path = output / "exp004_leaf_summary.csv"; extra_dt_fits = 0
    if not dt_path.exists():
        subprocess.run([sys.executable, str(root / "models/DecisionTree/experiment_min_samples_leaf.py")], check=True)
        extra_dt_fits = 50
    dt = pd.read_csv(dt_path).set_index("min_samples_leaf")
    comparison = summary[["min_samples_leaf","mean_train_accuracy","mean_validation_accuracy","accuracy_gap"]].rename(
        columns={"mean_train_accuracy":"rf_train","mean_validation_accuracy":"rf_validation","accuracy_gap":"rf_gap"})
    for old_col,new_col in [("mean_train_accuracy","dt_train"),("mean_validation_accuracy","dt_validation"),("mean_accuracy_gap","dt_gap")]:
        comparison[new_col] = comparison.min_samples_leaf.map(dt[old_col])
    assert comparison.notna().all().all()
    comparison.to_csv(output / "exp011_dt_rf_leaf_comparison.csv", index=False)
    draw(summary,details,leaves,diversity,comparison,best,baseline,ref006,output)
    total = perf_counter()-started
    (output / f"{PREFIX}_timing.txt").write_text(f"conditions=10\nforest_fits={len(details)}\ninternal_trees={len(trees)}\n"
        f"training_and_diagnostics_seconds={fit_finished-started:.6f}\ntotal_seconds={total:.6f}\nadditional_dt_fits={extra_dt_fits}\n"
        "fit=fit call only; inference=one validation predict call; diagnostics/preprocessing excluded\n",encoding="utf-8")
    print(summary.to_string(index=False))
    print('Best:',int(best.min_samples_leaf),'total seconds:',total)
    print(details[details.min_samples_leaf == best.min_samples_leaf][["fold","validation_accuracy","difference_vs_exp010"]].to_string(index=False))
    print('Exp010 reproduced including 500 trees and sampling. Leaf constraints verified. Adoption/submission pending.')


def draw(s,d,leaves,diversity,c,best,baseline,ref006,output):
    x=np.arange(len(s)); labels=s.min_samples_leaf.astype(str).tolist()
    def finish(ax,title,ylabel):
        ax.set_xticks(x,labels);ax.set(xlabel="min_samples_leaf (categorical)",ylabel=ylabel,title=title)
        ax.grid(alpha=.3)
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8)
    fig,ax=plt.subplots(figsize=(12,7))
    ax.plot(x,s.mean_train_accuracy,'o-',label='Mean training');ax.plot(x,s.mean_validation_accuracy,'o-',label='Mean validation')
    ax.fill_between(x,s.mean_validation_accuracy-s.std_validation_accuracy,s.mean_validation_accuracy+s.std_validation_accuracy,alpha=.2,label='+/- fold SD (not CI)')
    ax.axhline(baseline.mean_validation_accuracy,color='gray',linestyle='--',label='Exp010 RF')
    ax.axhline(ref006,color='black',linestyle=':',label='Exp006 optimized DT')
    index=s.index[s.min_samples_leaf==best.min_samples_leaf][0]
    ax.scatter(index,best.mean_validation_accuracy,marker='*',s=180,color='red',zorder=5)
    ax.annotate(f'Best leaf={int(best.min_samples_leaf)}, {best.mean_validation_accuracy:.2%}',(index,best.mean_validation_accuracy),xytext=(10,-35),textcoords='offset points')
    finish(ax,'Exp011: Leaf Constraint and Accuracy','Accuracy');save(fig,output,f'{PREFIX}_accuracy')
    fig,ax=plt.subplots(figsize=(12,6));ax.plot(x,s.accuracy_gap,'o-',label='Training - validation')
    finish(ax,'Exp011: Overfitting Gap','Accuracy difference');save(fig,output,f'{PREFIX}_gap')
    for column,suffix,title in [('validation_accuracy','folds','Validation Folds'),('difference_vs_exp010','fold_differences','Paired Differences vs Exp010')]:
        fig,ax=plt.subplots(figsize=(12,6))
        for fold in range(1,6):ax.plot(x,d[d.fold==fold][column],'o-',label=f'Fold {fold}')
        if suffix=='fold_differences':ax.axhline(0,color='black')
        finish(ax,f'Exp011: {title}',column);save(fig,output,f'{PREFIX}_{suffix}')
    fig,ax=plt.subplots(figsize=(12,6))
    arrays=[d[d.min_samples_leaf==v].validation_accuracy for v in VALUES]
    ax.boxplot(arrays,positions=x,showfliers=False)
    for pos,vals in zip(x,arrays):ax.scatter(pos+np.linspace(-.15,.15,5),vals,color='tab:blue',s=16,label='Five folds' if pos==0 else None)
    finish(ax,'Exp011: Fold Distributions','Validation accuracy');save(fig,output,f'{PREFIX}_boxplot')
    fig,axes=plt.subplots(1,3,figsize=(22,6))
    for ax,columns in zip(axes,[['mean_actual_depth','max_actual_depth'],['mean_node_count'],['mean_leaf_count']]):
        for col in columns:ax.plot(x,s[col],'o-',label=col)
        finish(ax,'Exp011: Tree Structure','Count')
    save(fig,output,f'{PREFIX}_tree_structure')
    fig,axes=plt.subplots(1,2,figsize=(20,7))
    for ax,col in zip(axes,['n_node_samples','weighted_n_node_samples']):
        arrays=[leaves[leaves.min_samples_leaf==v][col].to_numpy() for v in VALUES]
        ax.boxplot(arrays,positions=x,showfliers=False)
        ax.plot(x,VALUES,'r--',label='Requested min_samples_leaf (unweighted constraint)')
        finish(ax,col,'Samples per leaf')
    save(fig,output,f'{PREFIX}_leaf_distribution')
    fig,ax=plt.subplots(figsize=(12,6));ax.plot(x,s.mean_tree_accuracy,'o-',label='Individual-tree mean')
    ax.fill_between(x,s.mean_tree_accuracy-s.std_tree_accuracy,s.mean_tree_accuracy+s.std_tree_accuracy,alpha=.2,label='Individual-tree SD (includes folds)')
    ax.plot(x,s.mean_validation_accuracy,'o-',label='Forest mean');finish(ax,'Exp011: Individual Trees vs Forest','Validation accuracy')
    save(fig,output,f'{PREFIX}_tree_accuracy')
    for column,suffix,title in [('ensemble_gain','ensemble_gain','Forest - individual-tree mean')]:
        fig,ax=plt.subplots(figsize=(12,6));ax.plot(x,s[column],'o-',label=title)
        finish(ax,'Exp011: Ensemble Gain','Accuracy difference');save(fig,output,f'{PREFIX}_{suffix}')
    fig,ax=plt.subplots(figsize=(12,6));ax.plot(x,diversity.mean_disagreement,'o-',label='Fold 1: 4,950 pairs')
    finish(ax,'Exp011: Prediction Diversity','Disagreement fraction');save(fig,output,f'{PREFIX}_diversity')
    fig,ax=plt.subplots(figsize=(12,7))
    for col in ['dt_train','dt_validation','rf_train','rf_validation']:ax.plot(x,c[col],'o-',label=col)
    ax.axhline(ref006,color='black',linestyle=':',label='Exp006 optimized DT')
    finish(ax,'Exp004 DT vs Exp011 RF (max_depth=7)','Accuracy');save(fig,output,'exp011_dt_rf_leaf_comparison')
    fig,ax=plt.subplots(figsize=(12,6))
    for col in ['dt_gap','rf_gap']:ax.plot(x,c[col],'o-',label=col)
    finish(ax,'Exp011: Overfitting Comparison','Training - validation');save(fig,output,'exp011_dt_rf_overfitting_comparison')
    fig,axes=plt.subplots(1,2,figsize=(20,6))
    for ax,col in zip(axes,['mean_fit_seconds','mean_validation_predict_seconds']):
        ax.plot(x,s[col],'o-',label=col);finish(ax,'Exp011: Single-call Timings','Seconds')
    save(fig,output,f'{PREFIX}_computational_cost')


if __name__=='__main__':
    main()
