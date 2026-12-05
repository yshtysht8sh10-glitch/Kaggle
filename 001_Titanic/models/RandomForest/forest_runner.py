"""RFの単一パラメータ比較：Fold内補完・学習・内部木/葉の計測を共有する。"""

from time import perf_counter
import hashlib

from experiment_baseline import load_cv_data, prepare_numeric_fold
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score


def run_sweep(template, parameter, candidates, *, diagnostic_callback=None):
    """既存の分割・前処理を再利用。候補以外の設定はテンプレートのまま。"""
    train, X, y, splits = load_cv_data()
    prepared = []
    for ti, vi in splits:
        a, b = prepare_numeric_fold(X.iloc[ti].copy(), X.iloc[vi].copy())
        prepared.append((a, b, y.iloc[ti], y.iloc[vi]))
    records, tree_records, leaf_records, sampling, diversity = [], [], [], [], []
    reference = {}
    parameters = {}
    for value in candidates:
        params = clone(template).set_params(**{parameter: value}).get_params()
        assert all(params[k] == v for k, v in template.get_params().items() if k != parameter)
        parameters[str(value)] = params
        for fold, (a, b, ya, yb) in enumerate(prepared, start=1):
            model = clone(template).set_params(**{parameter: value})
            # 時間計測はfitとpredictそれぞれ1回のみ。前処理・診断時間は含めない。
            begin = perf_counter(); model.fit(a, ya); fit_seconds = perf_counter() - begin
            begin = perf_counter(); train_pred = model.predict(a); train_seconds = perf_counter() - begin
            begin = perf_counter(); valid_pred = model.predict(b); predict_seconds = perf_counter() - begin
            valid_accuracy = accuracy_score(yb, valid_pred)
            # 公開APIで復元抽出配列を得る。前の候補と木番号ごとにシード/配列を照合。
            draws = model.estimators_samples_
            signatures = [(tree.random_state, hashlib.sha256(draw.tobytes()).hexdigest())
                          for tree, draw in zip(model.estimators_, draws)]
            if fold not in reference:
                reference[fold] = signatures
            assert signatures == reference[fold]
            individual = []
            predictions = []
            per_fold_trees = []
            for number, (tree, draw) in enumerate(zip(model.estimators_, draws)):
                proba = tree.predict_proba(b.to_numpy())
                pred = model.classes_[proba.argmax(axis=1)]
                accuracy = accuracy_score(yb, pred)
                predictions.append(pred); individual.append(accuracy)
                leaf_nodes = np.flatnonzero(tree.tree_.children_left == -1)
                unique = tree.tree_.n_node_samples[leaf_nodes]
                weighted = tree.tree_.weighted_n_node_samples[leaf_nodes]
                # Bootstrapの重複は重みに反映される。非重み付き数は異なる行の数。
                # 今回の整数min_samples_leaf制約は、非重み付き数で全葉を確認する。
                assert (unique >= params["min_samples_leaf"]).all()
                assert (weighted >= unique).all()
                assert unique.sum() == len(np.unique(draw))
                np.testing.assert_allclose(weighted.sum(), len(draw))
                for node, count, weight in zip(leaf_nodes, unique, weighted):
                    leaf_records.append({parameter: value, "fold": fold, "tree_number": number,
                                         "leaf_node": node, "n_node_samples": int(count),
                                         "weighted_n_node_samples": float(weight)})
                row = {parameter: value, "fold": fold, "tree_number": number,
                       "actual_depth": tree.get_depth(), "node_count": tree.tree_.node_count,
                       "leaf_count": tree.get_n_leaves(), "validation_accuracy": accuracy,
                       "random_state": tree.random_state,
                       "root_feature": X.columns[tree.tree_.feature[0]] if tree.tree_.feature[0] >= 0 else "Leaf",
                       "min_leaf_samples": unique.min(), "mean_leaf_samples": unique.mean(),
                       "min_weighted_leaf_samples": weighted.min(), "mean_weighted_leaf_samples": weighted.mean(),
                       "root_unique_samples": tree.tree_.n_node_samples[0],
                       "root_weighted_samples": tree.tree_.weighted_n_node_samples[0]}
                tree_records.append(row); per_fold_trees.append(row)
                sampling.append({parameter: value, "fold": fold, "tree_number": number,
                                 "random_state": tree.random_state, "bootstrap_sha256": signatures[number][1],
                                 "matches_reference": signatures[number] == reference[fold][number]})
            internal = pd.DataFrame(per_fold_trees)
            accuracies = np.asarray(individual)
            records.append({parameter: value, "fold": fold, "train_count": len(a), "validation_count": len(b),
                            "feature_count": a.shape[1], "train_accuracy": accuracy_score(ya, train_pred),
                            "validation_accuracy": valid_accuracy, "fit_seconds": fit_seconds,
                            "train_predict_seconds": train_seconds, "validation_predict_seconds": predict_seconds,
                            "mean_actual_depth": internal.actual_depth.mean(), "max_actual_depth": internal.actual_depth.max(),
                            "mean_node_count": internal.node_count.mean(), "mean_leaf_count": internal.leaf_count.mean(),
                            "mean_tree_accuracy": accuracies.mean(), "std_tree_accuracy": accuracies.std(ddof=0),
                            "min_tree_accuracy": accuracies.min(), "max_tree_accuracy": accuracies.max(),
                            "ensemble_gain": valid_accuracy - accuracies.mean(),
                            "trees_beaten_by_ensemble": int((accuracies < valid_accuracy).sum())})
            if fold == 1:
                predictions = np.asarray(predictions)
                matrix = (predictions[:, None, :] != predictions[None, :, :]).mean(axis=2)
                pairs = matrix[np.triu_indices(len(predictions), k=1)]
                diversity.append({parameter: value, "fold": 1, "pair_count": len(pairs),
                                  "mean_disagreement": pairs.mean(), "std_disagreement": pairs.std(ddof=0),
                                  "min_disagreement": pairs.min(), "max_disagreement": pairs.max()})
            # 追加分析へ学習済みモデルと既に計算した予測を渡す。追加fitは不要。
            # 省略時はExp011までの呼び出し・戻り値・計測範囲を変えない。
            if diagnostic_callback is not None:
                diagnostic_callback(value, fold, model, X.columns.tolist(), yb.to_numpy(),
                                    np.asarray(predictions), valid_pred)
        print(f"Completed {parameter}={value}", flush=True)
    details, trees = pd.DataFrame(records), pd.DataFrame(tree_records)
    summary = []
    for value in candidates:
        f = details[details[parameter] == value]; t = trees[trees[parameter] == value]
        summary.append({parameter: value,
                        "mean_train_accuracy": f.train_accuracy.mean(), "mean_validation_accuracy": f.validation_accuracy.mean(),
                        "std_validation_accuracy": f.validation_accuracy.std(ddof=0),
                        "min_validation_accuracy": f.validation_accuracy.min(), "max_validation_accuracy": f.validation_accuracy.max(),
                        "accuracy_gap": f.train_accuracy.mean() - f.validation_accuracy.mean(),
                        "mean_fit_seconds": f.fit_seconds.mean(), "total_fit_seconds": f.fit_seconds.sum(),
                        "mean_validation_predict_seconds": f.validation_predict_seconds.mean(),
                        "mean_actual_depth": t.actual_depth.mean(), "max_actual_depth": t.actual_depth.max(),
                        "mean_node_count": t.node_count.mean(), "mean_leaf_count": t.leaf_count.mean(),
                        "mean_tree_accuracy": t.validation_accuracy.mean(), "std_tree_accuracy": t.validation_accuracy.std(ddof=0),
                        "min_tree_accuracy": t.validation_accuracy.min(), "max_tree_accuracy": t.validation_accuracy.max(),
                        "ensemble_gain": f.validation_accuracy.mean() - t.validation_accuracy.mean(),
                        "trees_beaten_by_ensemble": f.trees_beaten_by_ensemble.sum(),
                        "min_observed_leaf_samples": t.min_leaf_samples.min(),
                        "mean_per_tree_leaf_samples": t.mean_leaf_samples.mean(),
                        "min_observed_weighted_leaf_samples": t.min_weighted_leaf_samples.min()})
    return details, pd.DataFrame(summary), trees, pd.DataFrame(leaf_records), pd.DataFrame(sampling), pd.DataFrame(diversity), parameters
