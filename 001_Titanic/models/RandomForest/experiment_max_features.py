"""Exp012：候補特徴量数の全整数値と、木の能力・多様性の関係を比較する。"""

from pathlib import Path
from time import perf_counter
import json

from forest_runner import run_sweep
from experiment_baseline import MODELS
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import accuracy_score
from sklearn.tree import plot_tree


VALUES = [1, 2, 3, 4, 5, 6]
PREFIX = "exp012_randomforest_max_features"


def save(fig, output, name):
    fig.tight_layout()
    fig.savefig(output / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    started = perf_counter()
    root = Path(__file__).resolve().parents[2]
    output = root / "analysis"
    output.mkdir(exist_ok=True)
    previous = json.loads((output / "exp011_randomforest_min_samples_leaf_parameters.json").read_text())
    template = clone(MODELS["RandomForest"]).set_params(max_depth=7, min_samples_leaf=1)
    assert template.get_params() == previous["parameters_by_min_samples_leaf"]["1"]
    tree_imps, model_imps, tree_attributes, diagnostics, pair_rows, plots = [], [], [], [], [], []

    def diagnose(value, fold, forest, features, truth, predictions, forest_pred):
        # max_features_は設定から計算した有効候補数であり、各ノードで実際に
        # 評価した特徴量数の計測値ではない。有効分岐探しで超過する場合がある。
        for number, tree in enumerate(forest.estimators_):
            assert tree.max_features_ == value
            tree_attributes.append({"max_features": value, "fold": fold, "tree_number": number,
                                    "max_features_": tree.max_features_})
            for feature, importance in zip(features, tree.feature_importances_):
                tree_imps.append({"max_features": value, "fold": fold, "tree_number": number,
                                  "feature": feature, "importance": importance})
            if fold == 1 and value in [1, 2, 6] and number in [0, 1, 2]:
                plots.append((value, number, tree, features))
        for feature, importance in zip(features, forest.feature_importances_):
            model_imps.append({"max_features": value, "fold": fold, "feature": feature, "importance": importance})
        if fold == 1:
            # 同じ179人の予測を再利用し、個別木の誤分類0/1のPearson相関を調べる。
            # 分散0の木を含むペアは未定義。0へ置換せずNaNと件数で記録する。
            errors = (predictions != truth).astype(float)
            nonconstant = errors.std(axis=1) > 0
            correlation = np.full((len(errors), len(errors)), np.nan)
            valid_indices = np.flatnonzero(nonconstant)
            if len(valid_indices) >= 2:
                correlation[np.ix_(valid_indices, valid_indices)] = np.corrcoef(errors[valid_indices])
            pairs = correlation[np.triu_indices(len(errors), k=1)]
            defined = pairs[np.isfinite(pairs)]
            for i in range(len(errors)):
                for j in range(i + 1, len(errors)):
                    pair_rows.append({"max_features": value, "tree_i": i, "tree_j": j,
                                      "error_correlation": correlation[i, j]})
            individual = (predictions == truth).mean(axis=1)
            forest_accuracy = accuracy_score(truth, forest_pred)
            diagnostics.append({"max_features": value, "fold": 1,
                                "mean_error_correlation": defined.mean() if len(defined) else np.nan,
                                "std_error_correlation": defined.std(ddof=0) if len(defined) else np.nan,
                                "min_error_correlation": defined.min() if len(defined) else np.nan,
                                "max_error_correlation": defined.max() if len(defined) else np.nan,
                                "defined_correlation_pairs": len(defined),
                                "undefined_correlation_pairs": int((~np.isfinite(pairs)).sum()),
                                "constant_error_trees": int((~nonconstant).sum()),
                                "fold1_mean_tree_accuracy": individual.mean(),
                                "fold1_forest_accuracy": forest_accuracy,
                                "fold1_ensemble_gain": forest_accuracy - individual.mean()})

    details, summary, trees, leaves, checks, diversity, parameters = run_sweep(
        template, "max_features", VALUES, diagnostic_callback=diagnose)
    fit_finished = perf_counter()
    old_d = pd.read_csv(output / "exp011_randomforest_min_samples_leaf_details.csv").query("min_samples_leaf == 1")
    old_s = pd.read_csv(output / "exp011_randomforest_min_samples_leaf_summary.csv").query("min_samples_leaf == 1").iloc[0]
    current = details[details.max_features == 2]
    # sqrt(6)の整数切捨ては2。表記以外の設定と、結果を丸め前の値で照合する。
    for col in ["train_accuracy", "validation_accuracy", "mean_actual_depth", "max_actual_depth",
                "mean_node_count", "mean_leaf_count", "mean_tree_accuracy"]:
        np.testing.assert_allclose(current[col], old_d[col], atol=1e-14, rtol=0)
    old_t = pd.read_csv(output / "exp011_randomforest_min_samples_leaf_tree_details.csv").query("min_samples_leaf == 1")
    current_t = trees[trees.max_features == 2]
    for col in ["validation_accuracy", "actual_depth", "node_count", "leaf_count", "random_state"]:
        np.testing.assert_allclose(current_t[col], old_t[col], atol=1e-14, rtol=0)
    assert current_t.root_feature.tolist() == old_t.root_feature.tolist()
    old_c = pd.read_csv(output / "exp011_randomforest_min_samples_leaf_sampling_checks.csv").query("min_samples_leaf == 1")
    assert checks[checks.max_features == 2].bootstrap_sha256.tolist() == old_c.bootstrap_sha256.tolist()
    old_v = pd.read_csv(output / "exp011_randomforest_min_samples_leaf_diversity.csv").query("min_samples_leaf == 1").iloc[0]
    np.testing.assert_allclose(diversity.loc[diversity.max_features == 2, "mean_disagreement"], old_v.mean_disagreement, atol=1e-14, rtol=0)
    baseline = summary[summary.max_features == 2].iloc[0]
    for col in ["mean_train_accuracy", "mean_validation_accuracy", "std_validation_accuracy", "mean_node_count", "mean_leaf_count", "mean_tree_accuracy"]:
        np.testing.assert_allclose(baseline[col], old_s[col], atol=1e-14, rtol=0)
    ref = pd.read_csv(output / "exp009_randomforest_baseline_summary.csv")
    for label, value in [("exp009", ref.loc[ref.model == "RandomForest", "mean_validation_accuracy"].iloc[0]),
                         ("exp010", old_s.mean_validation_accuracy), ("exp011", old_s.mean_validation_accuracy),
                         ("exp006", ref.loc[ref.model == "DecisionTree", "mean_validation_accuracy"].iloc[0])]:
        summary[f"improvement_vs_{label}"] = summary.mean_validation_accuracy - value
    base_folds = current.set_index("fold").validation_accuracy
    details["difference_vs_exp011"] = details.validation_accuracy - details.fold.map(base_folds)
    # 主指標・ノード数・SD・既存2・昇順の優先順位を丸め前の値へ適用する。
    ranked = summary.assign(existing=summary.max_features.eq(2)).sort_values(
        ["mean_validation_accuracy", "mean_node_count", "std_validation_accuracy", "existing", "max_features"],
        ascending=[False, True, True, False, True], kind="stable")
    best = ranked.iloc[0]
    trees = trees.merge(pd.DataFrame(tree_attributes), on=["max_features", "fold", "tree_number"], validate="one_to_one")
    trees = trees.merge(checks[["max_features", "fold", "tree_number", "bootstrap_sha256"]],
                        on=["max_features", "fold", "tree_number"], validate="one_to_one")
    tree_imp = pd.DataFrame(tree_imps)
    # 個別木の重要度を別の長形式CSVに加えて、木詳細にも6列で記録する。
    wide = tree_imp.pivot(index=["max_features", "fold", "tree_number"], columns="feature", values="importance").add_prefix("importance_").reset_index()
    trees = trees.merge(wide, on=["max_features", "fold", "tree_number"], validate="one_to_one")
    model_imp = pd.DataFrame(model_imps)
    importance = model_imp.groupby(["max_features", "feature"], as_index=False).agg(
        mean_importance=("importance", "mean"), fold_std_importance=("importance", lambda x: x.std(ddof=0)))
    tree_stats = tree_imp.groupby(["max_features", "feature"], as_index=False).agg(
        mean_tree_importance=("importance", "mean"), std_tree_importance=("importance", lambda x: x.std(ddof=0)))
    importance = importance.merge(tree_stats, on=["max_features", "feature"])
    importance["rank"] = importance.groupby("max_features").mean_importance.rank(ascending=False, method="min").astype(int)
    roots = trees.groupby(["max_features", "root_feature"]).size().rename("tree_count").reset_index()
    index = pd.MultiIndex.from_product([VALUES, previous["features"]], names=["max_features", "root_feature"])
    roots = roots.set_index(["max_features", "root_feature"]).reindex(index, fill_value=0).reset_index()
    roots["fraction"] = roots.tree_count / 500
    diversity = diversity.merge(pd.DataFrame(diagnostics), on=["max_features", "fold"], validate="one_to_one")
    for table, suffix in [(details,"details"),(summary,"summary"),(trees,"tree_details"),(checks,"sampling_checks"),
                           (diversity,"diversity"),(roots,"root_features"),(importance,"importance"),
                           (tree_imp,"tree_importance"),(model_imp,"model_importance"),(leaves,"leaf_details"),
                           (pd.DataFrame(pair_rows),"error_correlation_pairs")]:
        table.to_csv(output / f"{PREFIX}_{suffix}.csv", index=False)
    (output / f"{PREFIX}_parameters.json").write_text(json.dumps({"sklearn_version":sklearn.__version__,
        "parameters_by_max_features":parameters,"features":previous["features"],"cv":previous["cv"],
        "best_max_features":int(best.max_features),"baseline_integer_2_reproduces_sqrt":True,
        "all_effective_max_features_attributes_match":True,"all_seeds_and_bootstrap_samples_match":True,
        "note":"max_features_ is the configured effective count, not observed per-node evaluated candidates"},indent=2),encoding="utf-8")
    draw(summary,details,diversity,roots,importance,plots,best,baseline,ref,output)
    total = perf_counter()-started
    (output / f"{PREFIX}_timing.txt").write_text(f"conditions=6\nforest_fits={len(details)}\ninternal_trees={len(trees)}\n"
        f"training_and_diagnostics_seconds={fit_finished-started:.6f}\ntotal_seconds={total:.6f}\nadditional_fits_in_script=0\n"
        "fit=fit only; inference=one validation predict call; preprocessing/diagnostics excluded\n",encoding="utf-8")
    print(summary.to_string(index=False));print(diversity.to_string(index=False))
    print('Best:',int(best.max_features),'total seconds:',total)
    print(details[details.max_features==best.max_features][["fold","validation_accuracy","difference_vs_exp011"]].to_string(index=False))
    print('Integer 2 reproduces sqrt, all attributes/seeds/bootstrap checks passed. Adoption pending.')


def draw(s,d,v,roots,importance,plots,best,baseline,ref,output):
    x=np.arange(len(s));labels=s.max_features.astype(str).tolist()
    def finish(ax,title,ylabel):
        ax.set_xticks(x,labels);ax.set(xlabel="max_features (configured)",ylabel=ylabel,title=title);ax.grid(alpha=.3)
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8)
    fig,ax=plt.subplots(figsize=(11,6))
    ax.plot(x,s.mean_train_accuracy,'o-',label='Training');ax.plot(x,s.mean_validation_accuracy,'o-',label='Validation')
    ax.fill_between(x,s.mean_validation_accuracy-s.std_validation_accuracy,s.mean_validation_accuracy+s.std_validation_accuracy,alpha=.2,label='Validation +/- SD (not CI)')
    ax.axhline(baseline.mean_validation_accuracy,color='gray',linestyle='--',label='Exp011 RF')
    ax.axhline(ref.loc[ref.model=='DecisionTree','mean_validation_accuracy'].iloc[0],color='black',linestyle=':',label='Exp006 DT')
    index=s.index[s.max_features==best.max_features][0]
    ax.scatter(index,best.mean_validation_accuracy,marker='*',s=180,color='red',zorder=5)
    ax.annotate(f'Best: {int(best.max_features)}, {best.mean_validation_accuracy:.2%}',(index,best.mean_validation_accuracy),xytext=(10,-30),textcoords='offset points')
    finish(ax,'Exp012: Accuracy','Accuracy');save(fig,output,f'{PREFIX}_accuracy')
    fig,ax=plt.subplots(figsize=(11,6));ax.plot(x,s.accuracy_gap,'o-',label='Training - validation')
    finish(ax,'Exp012: Accuracy Gap','Accuracy difference');save(fig,output,f'{PREFIX}_gap')
    for col,suffix,title in [('validation_accuracy','folds','Validation Folds'),('difference_vs_exp011','fold_differences','Paired Difference vs Exp011')]:
        fig,ax=plt.subplots(figsize=(11,6))
        for fold in range(1,6):ax.plot(x,d[d.fold==fold][col],'o-',label=f'Fold {fold}')
        if suffix=='fold_differences':ax.axhline(0,color='black')
        finish(ax,f'Exp012: {title}',col);save(fig,output,f'{PREFIX}_{suffix}')
    fig,ax=plt.subplots(figsize=(11,6));arrays=[d[d.max_features==value].validation_accuracy for value in VALUES]
    ax.boxplot(arrays,positions=x,showfliers=False)
    for pos,vals in zip(x,arrays):ax.scatter(pos+np.linspace(-.15,.15,5),vals,color='tab:blue',s=18,label='Five folds' if pos==0 else None)
    finish(ax,'Exp012: Fold Distributions','Validation accuracy');save(fig,output,f'{PREFIX}_boxplot')
    fig,axes=plt.subplots(1,3,figsize=(21,6))
    for ax,cols in zip(axes,[['mean_actual_depth','max_actual_depth'],['mean_node_count'],['mean_leaf_count']]):
        for col in cols:ax.plot(x,s[col],'o-',label=col)
        finish(ax,'Exp012: Tree Structure','Count')
    save(fig,output,f'{PREFIX}_tree_structure')
    fig,ax=plt.subplots(figsize=(11,6));ax.plot(x,s.mean_tree_accuracy,'o-',label='Mean of 500 individual trees (all folds)')
    ax.fill_between(x,s.mean_tree_accuracy-s.std_tree_accuracy,s.mean_tree_accuracy+s.std_tree_accuracy,alpha=.2,label='Individual-tree SD (includes folds)')
    ax.plot(x,s.mean_validation_accuracy,'o-',label='Forest mean (all folds)');finish(ax,'Exp012: Tree Strength','Validation accuracy')
    save(fig,output,f'{PREFIX}_tree_accuracy')
    fig,ax=plt.subplots(figsize=(11,6));ax.plot(x,s.ensemble_gain,'o-',label='Forest - individual-tree mean (all folds)')
    finish(ax,'Exp012: Ensemble Gain','Accuracy difference');save(fig,output,f'{PREFIX}_ensemble_gain')
    fig,axes=plt.subplots(1,2,figsize=(18,6))
    axes[0].plot(x,v.mean_disagreement,'o-',label='Fold 1, 4,950 pairs')
    axes[1].plot(x,v.mean_error_correlation,'o-',label='Fold 1, defined pairs only')
    finish(axes[0],'Exp012: Prediction Diversity','Disagreement fraction');finish(axes[1],'Exp012: Error Correlation','Pearson r')
    save(fig,output,f'{PREFIX}_diversity')
    fig,ax=plt.subplots(figsize=(11,7))
    points=ax.scatter(v.mean_disagreement,v.fold1_mean_tree_accuracy,c=v.fold1_forest_accuracy,s=140,cmap='viridis')
    for _,row in v.iterrows():ax.annotate(f'm={int(row.max_features)}',(row.mean_disagreement,row.fold1_mean_tree_accuracy),xytext=(6,6),textcoords='offset points')
    fig.colorbar(points,ax=ax,label='Fold 1 forest accuracy')
    ax.set(xlabel='Fold 1 prediction disagreement',ylabel='Fold 1 individual-tree mean accuracy',title='Exp012: Strength / Diversity (same Fold 1 scope)')
    save(fig,output,f'{PREFIX}_strength_diversity')
    fig,ax=plt.subplots(figsize=(11,6));matrix=roots.pivot(index='max_features',columns='root_feature',values='fraction')
    matrix.plot.bar(stacked=True,ax=ax);ax.set(xlabel='max_features',ylabel='Fraction of 500 roots',ylim=(0,1),title='Exp012: Selected Root Features (not candidate sets)')
    ax.legend(title='Selected feature');save(fig,output,f'{PREFIX}_root_features')
    fig,ax=plt.subplots(figsize=(11,7));matrix=importance.pivot(index='feature',columns='max_features',values='mean_importance')
    im=ax.imshow(matrix,vmin=0,vmax=1,cmap='viridis',aspect='auto');fig.colorbar(im,ax=ax,label='Mean impurity importance (not causal)')
    ax.set_xticks(range(6),VALUES);ax.set_yticks(range(len(matrix)),matrix.index);ax.set(xlabel='max_features',title='Exp012: Forest Importance (mean of 5 folds)')
    for i in range(len(matrix)):
        for j in range(6):ax.text(j,i,f'{matrix.iloc[i,j]:.3f}',ha='center',va='center',color='white',fontsize=9)
    save(fig,output,f'{PREFIX}_importance')
    fig,axes=plt.subplots(1,2,figsize=(18,6))
    for ax,col in zip(axes,['mean_fit_seconds','mean_validation_predict_seconds']):
        ax.plot(x,s[col],'o-',label=col);finish(ax,'Exp012: Single-call Timings','Seconds')
    save(fig,output,f'{PREFIX}_computational_cost')
    for value,number,tree,features in plots:
        fig,ax=plt.subplots(figsize=(25,13))
        plot_tree(tree,max_depth=3,feature_names=features,class_names=['Died (0)','Survived (1)'],filled=True,node_ids=True,fontsize=8,ax=ax)
        ax.set_title(f'Exp012: Fold 1, max_features={value}, tree={number}, Top 4 Levels (root=level 1)')
        save(fig,output,f'{PREFIX}_tree_m{value}_{number:03d}')


if __name__=='__main__':
    main()
