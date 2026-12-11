# Exp016 Gradient Boosting

標準設定はscikit-learn 1.6.1の`GradientBoostingClassifier(random_state=42)`。
100本/0.1は標準と同じなので再学習せず、追加は300本/0.05と500本/0.03だけです。
モデルは前の段階の誤差を補う方向へ木を順次追加します。独立に木を学習して
確率を平均するRandomForestとは学習の依存関係が異なります。

## 全コンストラクタ設定の意味

| パラメータ | 標準値 | 意味 |
|---|---|---|
| loss | log_loss | 最適化する分類損失 |
| learning_rate | 0.1 | 各木の補正量の縮小率 |
| n_estimators | 100 | 逐次追加する木の数 |
| subsample | 1.0 | 各段階で使う学習行の割合 |
| criterion | friedman_mse | 木の分岐の改善評価 |
| min_samples_split | 2 | 分岐に必要な最小行数 |
| min_samples_leaf | 1 | 葉に残す最小行数 |
| min_weight_fraction_leaf | 0.0 | 葉の最小学習重み割合 |
| max_depth | 3 | 1本の木の最大深さ |
| min_impurity_decrease | 0.0 | 分岐に必要な改善量 |
| init | None | 最初の予測の初期化方法 |
| random_state | 42 | 再現用乱数シード |
| max_features | None | 分岐候補の特徴量範囲 |
| verbose | 0 | 学習ログの出力量 |
| max_leaf_nodes | None | 葉数の上限 |
| warm_start | False | 前回学習の木を引き継ぐか |
| validation_fraction | 0.1 | 早期停止時の内部検証比率。今回は未使用 |
| n_iter_no_change | None | 早期停止の待ち段階数。今回は停止機構なし |
| tol | 0.0001 | 早期停止時の改善許容幅。今回は未使用 |
| ccp_alpha | 0.0 | 木の剪定ペナルティ |

`staged_predict_proba`で追加fitなしに各段階の学習/検証AccuracyとLog Lossを
記録します。検証曲線の最良段階でモデルを切り詰めたり条件を追加したりしません。
結果はTitanicのREADMEとanalysisの`exp016_gradientboosting_*`を参照してください。

参照：[scikit-learn 1.6.1公式API](https://scikit-learn.org/1.6/modules/generated/sklearn.ensemble.GradientBoostingClassifier.html)
