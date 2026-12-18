# Titanic 総括

2026-12-18に本人がExp049とExp050を手動提出し、両方のKaggle Completeを確認した。**最終採用は9提出中でPublic Scoreが最高のExp012 RandomForest（0.77751）**。採用設定は100本、深さ7、葉最小1、分岐候補6、random_state=42。入力はPclass、Sex、Age、SibSp、Parch、Fare。実装の再現元は既存タグ `titanic-exp012`。

## 全提出スコア

| 実験 | モデル | Public Score | Exp012との差 |
|---|---|---:|---:|
| Exp001 | DecisionTree 初期 | 0.72488 | −0.05263 |
| Exp003 | DecisionTree 深さ制限 | 0.75837 | −0.01914 |
| Exp004 | DecisionTree 葉制限 | 0.76794 | −0.00957 |
| Exp006 | DecisionTree 同時探索 | 0.76794 | −0.00957 |
| **Exp012** | **RandomForest** | **0.77751** | 0 |
| Exp020 | 5モデル等重み | 0.77033 | −0.00718 |
| Exp026 | Gradient Boosting 候補A | 0.76555 | −0.01196 |
| Exp049 | 6モデル整数重み最良 | 0.76794 | −0.00957 |
| Exp050 | 3モデルLogLoss最小 | 0.76315 | −0.01436 |

Exp001からExp012までのPublic Score差は+0.05263。Exp052で固定したExp049・050を共通モデル込み7 fitで学習し、418件ずつを出力。両者の予測は10件異なった。Exp050の提出スコアはLogLoss最小構成に対応する。台帳にはAccuracy最良構成の探索値を維持し、提出構成を注記した。

## 実験数と計算量

- **52件**を記録。51件が完了または提出済み、Exp046はカテゴリ8条件省略のため部分完了。
- 保存記録から **少なくとも8,069 fit**。保存済みの再利用と投票確率の計算を除く。Exp020のメタ10 fit、記録済みの回帰・再試行を含む。Exp001や初期の可視化・提出準備などを一貫して捕捉したログがなく、全期間の確定値は不明。
- **記録済み工程時間の合計は5,778.29秒（約96.3分）**。CV、診断、I/O、統合探索を含む項目の合算。全作業の経過時間は未確認。
- **fit単体計測の部分計は1440.64秒**。Exp014主探索 117.13秒、Exp020 CV 39.05秒、Exp021〜026 132.66秒、Exp051 1151.16秒、Exp052 0.63秒。全52件の純学習時間は未確認。

Exp033・039は当該実験内の中断前と再開後を含む件数を採用。Exp039の破棄1 fitと、CatBoost系列総括の中断1 fitを含む。工程別の出所は末尾に掲載。

## モデル別の固定5-Fold CV最良値

共通seed42での最良条件。単一分割、複数シード平均、Nested CVは別の評価とした。

| 系列 | 最良CV | 主な探索結果 |
|---|---:|---|
| DecisionTree Exp006 | 84.0613% | 深さ・葉最小数・criterionを比較。同時探索で深さ8、葉最小7、gini |
| RandomForest Exp012 | 84.8465% | 深さ7、葉最小1、候補特徴量6、100本。木数・同時探索・特徴量追加で上積みなし |
| Gradient Boosting Exp026 A | 85.2947% | 200本、学習率0.05、深さ3、葉最小5、subsample 0.7、候補特徴量6 |
| XGBoost Exp030〜032 | 84.8465% | 50本、学習率0.1、深さ5、L1 0.01、L2 0.1、gamma 0.1。Exp017最良比+0.3377ポイント |
| LightGBM Exp039 A | 85.2960% | Exp034は葉数・深さの制約で85.1836%。最良は50本、学習率0.1、深さ5、葉上限31、min_split_gain 0.01 |
| CatBoost Exp019・040〜046 | 84.6212% | 木数・学習率、深さ、L2、分割スコアのランダム性、抽出、カテゴリ処理を比較。候補Aは200本、学習率0.1、深さ5、L2 3、random_strength 0.5、Bernoulli 0.7 |
| Soft Voting Exp048 | 85.9689% | 構成探索で選択されたseed42値。元5シード平均84.4208% |

## 特徴量エンジニアリングとアンサンブル

- Exp007でFamilySize、IsAlone、Title、FarePerPersonを比較。IsAlone単独は基準84.0613%と同点、全追加は82.0375%。Exp008の家族人数の区分で最も高い追加条件は83.8378%。EDAでは2〜4人家族の生存率が高かったが、分類精度の上積みは観測されなかった。
- Exp015のCabin、Ticket、Embarked、Name由来の22条件では、基準超過0、同点2（追加なしの2設定）、低下20。CatBoostでもネイティブカテゴリ処理を検証し、Exp046候補Eは84.5088%、同系列の数値6特徴量の最良は84.6212%。
- Exp020は固定CV85.0706%、Public 0.77033。Exp047で57構成、Exp048で1,583構成（うち57再利用）、Exp049で比例重複除外後145,182重み条件、Exp050で連続重みの60初期化を評価。Exp049は2:3:4:1:3:2を正規化。Exp050の提出対象はGB_B、LGB_A、CB_Aを0.6069805635543702、0.14178629051209335、0.2512331459335364で統合した。

## Exp051 追加分割とNested CV

| 対象 | 元5シード固定Accuracy | 追加5シード固定Accuracy | 外側Accuracy | 外側OOF LogLoss |
|---|---:|---:|---:|---:|
| Exp012 | 83.7699% | 82.6926% | 84.8465% | 0.493068 |
| Exp020 | 84.3537% | **83.7475%** | **85.0706%** | 0.402469 |
| Exp048系 | 84.4208% | 83.3659% | 84.3983% | 0.395604 |
| Exp049系 | 84.6227% | 83.6352% | 84.8465% | **0.390922** |
| Exp050系（LogLoss最小） | 84.0399% | 83.7022% | 84.0594% | 0.393414 |

追加5シードは47〜51。外側ではExp048〜050の構成・重みを各Foldの内側だけで再選択し、探索方式を採点した。固定seed42での探索時から外側Accuracyへの差は、等重み −1.5705ポイント、整数重み −0.5605ポイント、LogLoss最小方式 −0.4494ポイント。個別モデル候補の選択には同じ891件を使用済みで、選択バイアスが残る。個別探索も隔離する評価Cは未実施。

## 観測事実と解釈

**観測事実。** Exp020・026はExp012より固定CVが高く、Public Scoreは低かった。Exp049・050のPublic ScoreもExp012を下回った。整数重み方式の外側評価はExp012と同じAccuracyでLogLossは低かった。確率品質と閾値0.5で作る提出ラベルの正解率は別指標。Exp050は3モデル・400本・407,011 bytes、Exp012は1モデル・100本・781,882 bytes。モデル数、木数、サイズ、Public Scoreの順位は一致しなかった。

**考えられる要因。** 固定分割やOOFの反復利用によるモデル選択バイアスは、追加分割・外側評価で一部のスコアが下がったことと整合する。学習・検証差は過学習の手がかりになる。一方、分割の難しさやPublic評価のサンプル変動もあり、各要因の寄与は特定できない。「単純なモデルほど未知データで高性能」は未検証の仮説。最終採用は今回の提出モデルのPublic Scoreの観測値に基づく。

## 次のコンペへの方針

1. ベースラインと評価設計を初期に固定し、探索用と採否判定用を確保する。グループや時系列の構造があれば運用条件に合わせて分割する。
2. 同じFold上の小さな差は、別分割での安定性や誤分類差を併記する。精度・確率品質・計算費用を計測し、採否の基準は事前に決める。
3. 学習側で前処理・特徴量選択をfitする。多数の構成・重みを試すときは個別候補選択まで含む評価の予算を先に見積もる。
4. Public Scoreは最終確認に使う。実行ID、実fit数、純学習秒、全工程秒、再利用・失敗、提出日時、コード・設定SHAを初回から同じ定義で記録する。

## ブランチ整理の提案

Exp052を完了記録のレビュー元とし、既存実験ブランチとタグは履歴確認に残す。専用ブランチで台帳・README・総括とExp012の実行に必要なコード・依存関係を選んで移し、クリーンなチェックアウトで再現手順とGit除外を検証してからmainへの統合を判断する。元データ、提出CSV、保存モデル、分析成果物は従来どおりローカル管理。

## 全52実験の履歴

検証値は台帳の値。Exp001〜002は単一分割、Exp047〜050は探索時の元5シード平均。Exp051の結果は上表、Exp052は全件学習。

| 実験 | 日付 | 内容 | 台帳検証値 | 状態 |
|---|---|---|---:|---|
| Exp001 | 2026-11-26 | DecisionTree_baseline | 75.9800% | submitted |
| Exp002 | 2026-11-28 | DecisionTree_max_depth | 80.4500% | completed |
| Exp003 | 2026-11-28 | DecisionTree_cross_validation | 82.7148% | submitted |
| Exp004 | 2026-11-28 | DecisionTree_min_samples_leaf | 83.6125% | submitted |
| Exp005 | 2026-11-29 | DecisionTree_criterion | 83.6125% | completed |
| Exp006 | 2026-11-30 | DecisionTree_grid_search | 84.0613% | submitted |
| Exp007 | 2026-12-02 | DecisionTree_feature_engineering | 84.0613% | completed |
| Exp008 | 2026-12-03 | DecisionTree_family_binning | 84.0613% | completed |
| Exp009 | 2026-12-04 | RandomForest_baseline | 82.6025% | completed |
| Exp010 | 2026-12-04 | RandomForest_max_depth | 83.8365% | completed |
| Exp011 | 2026-12-05 | RandomForest_min_samples_leaf | 83.8365% | completed |
| Exp012 | 2026-12-05 | RandomForest_max_features | 84.8465% | submitted |
| Exp013 | 2026-12-06 | RandomForest_n_estimators | 84.8465% | completed |
| Exp014 | 2026-12-06 | RandomForest_grid_search | 84.8465% | completed |
| Exp015 | 2026-12-07 | RandomForest_unused_features | 84.8465% | completed |
| Exp016 | 2026-12-11 | GradientBoosting_baseline_comparison | 84.7335% | completed |
| Exp017 | 2026-12-11 | XGBoost_baseline_comparison | 84.5088% | completed |
| Exp018 | 2026-12-11 | LightGBM_baseline_comparison | 83.1624% | completed |
| Exp019 | 2026-12-11 | CatBoost_baseline_comparison | 84.6212% | completed |
| Exp020 | 2026-12-11 | Stacking_baseline_comparison | 85.0706% | submitted |
| Exp021 | 2026-12-12 | Gradient Boosting learning_rate × n_estimators | 84.7335% | completed |
| Exp022 | 2026-12-12 | Gradient Boosting max_depth | 84.7335% | completed |
| Exp023 | 2026-12-12 | Gradient Boosting min_samples_leaf | 85.0700% | completed |
| Exp024 | 2026-12-12 | Gradient Boosting subsample | 85.0700% | completed |
| Exp025 | 2026-12-12 | Gradient Boosting max_features | 85.0700% | completed |
| Exp026 | 2026-12-12 | Gradient Boosting grid_search | 85.2947% | submitted |
| Exp027 | 2026-12-13 | XGBoost learning_rate × n_estimators | 84.7329% | completed |
| Exp028 | 2026-12-13 | XGBoost max_depth × min_child_weight | 84.7329% | completed |
| Exp029 | 2026-12-13 | XGBoost subsample × colsample_bytree | 84.7329% | completed |
| Exp030 | 2026-12-13 | XGBoost reg_alpha × reg_lambda | 84.8465% | completed |
| Exp031 | 2026-12-13 | XGBoost gamma | 84.8465% | completed |
| Exp032 | 2026-12-13 | XGBoost combined grid and local search | 84.8465% | completed |
| Exp033 | 2026-12-14 | LightGBM learning_rate × n_estimators | 83.9483% | completed |
| Exp034 | 2026-12-14 | LightGBM num_leaves × max_depth | 85.1836% | completed |
| Exp035 | 2026-12-14 | LightGBM min_child_samples × min_child_weight | 85.1836% | completed |
| Exp036 | 2026-12-14 | LightGBM subsample × colsample_bytree | 85.1836% | completed |
| Exp037 | 2026-12-14 | LightGBM reg_alpha × reg_lambda | 85.1836% | completed |
| Exp038 | 2026-12-14 | LightGBM min_split_gain | 85.1836% | completed |
| Exp039 | 2026-12-14 | LightGBM combined grid and local search | 85.2960% | completed |
| Exp040 | 2026-12-15 | CatBoost learning_rate_iterations | 84.6212% | completed |
| Exp041 | 2026-12-15 | CatBoost depth | 84.6212% | completed |
| Exp042 | 2026-12-15 | CatBoost l2_leaf_reg | 84.6212% | completed |
| Exp043 | 2026-12-15 | CatBoost random_strength | 84.6212% | completed |
| Exp044 | 2026-12-15 | CatBoost bootstrap_sampling | 84.6212% | completed |
| Exp045 | 2026-12-15 | CatBoost categorical_features | 84.6212% | completed |
| Exp046 | 2026-12-15 | CatBoost grid_search | 84.6212% | partially_completed |
| Exp047 | 2026-12-18 | Soft Voting Exp047 | 84.3311% | completed |
| Exp048 | 2026-12-18 | Soft Voting Exp048 | 84.4208% | completed |
| Exp049 | 2026-12-18 | Soft Voting Exp049 | 84.6227% | submitted |
| Exp050 | 2026-12-18 | Soft Voting Exp050 | 84.2641% | submitted |
| Exp051 | 2026-12-18 | Fixed and nested soft voting evaluation | — | completed |
| Exp052 | 2026-12-18 | Final fixed Soft Voting submissions | — | submitted |

## 計算量の集計根拠

保存記録の出所は `analysis/` 内または既存README。

| 工程 | fit | 記録秒 | 出所 |
|---|---:|---:|---|
| Exp002 | 14 | 未計測 | `exp002_max_depth_results.csv` |
| Exp003 | 70 | 未計測 | `exp003_cv_details.csv` |
| Exp004 | 50 | 未計測 | `exp004_leaf_details.csv` |
| Exp005 | 20 | 未計測 | `exp005_criterion_details.csv / exp005_regression_exp004_details.csv` |
| Exp006 | 360 | 5.046 | `exp006_grid_search_timing.txt` |
| Exp007 | 30 | 1.154 | `exp007_feature_engineering_timing.txt` |
| Exp008 | 25 | 3.236 | `exp008_family_binning_timing.txt` |
| Exp009 | 10 | 4.688 | `exp009_randomforest_baseline_timing.txt` |
| Exp010 | 70 | 9.949 | `exp010_randomforest_max_depth_timing.txt` |
| Exp011 | 50 | 14.968 | `exp011_randomforest_min_samples_leaf_timing.txt` |
| Exp012 | 30 | 9.494 | `exp012_randomforest_max_features_timing.txt` |
| Exp013 | 160 | 50.453 | `exp013_randomforest_n_estimators_timing.txt` |
| Exp014 | 1960 | 285.413 | `exp014_randomforest_grid_search_timing.txt` |
| Exp015 | 200 | 71.553 | `exp015_randomforest_unused_features_timing.txt` |
| Exp016 | 15 | 4.740 | `exp016_gradientboosting_timing.json` |
| Exp016 | 10 | 2.661 | `exp016_references_timing.json` |
| Exp017 | 20 | 3.316 | `exp017_xgboost_timing.json` |
| Exp018 | 15 | 9.809 | `exp018_lightgbm_timing.json` |
| Exp019 | 30 | 497.030 | `exp019_catboost_timing.json` |
| Exp020 | 160 | 46.803 | `exp020_stacking_timing.json` |
| Exp021 | 150 | 93.212 | `exp021_gradientboosting_timing.json` |
| Exp022 | 45 | 49.825 | `exp022_gradientboosting_timing.json` |
| Exp023 | 50 | 40.649 | `exp023_gradientboosting_timing.json` |
| Exp024 | 35 | 28.729 | `exp024_gradientboosting_timing.json` |
| Exp025 | 35 | 27.638 | `exp025_gradientboosting_timing.json` |
| Exp026 | 310 | 128.961 | `exp026_gradientboosting_timing.json` |
| Exp027 | 150 | 52.635 | `exp027_xgboost_timing.json` |
| Exp028 | 170 | 13.313 | `exp028_xgboost_timing.json` |
| Exp029 | 95 | 8.654 | `exp029_xgboost_timing.json` |
| Exp030 | 175 | 14.405 | `exp030_xgboost_timing.json` |
| Exp031 | 45 | 4.982 | `exp031_xgboost_timing.json` |
| Exp032 | 140 | 13.170 | `exp032_seed_stability_timing.json` |
| Exp032 | 295 | 103.365 | `exp032_xgboost_timing.json` |
| Exp033 | 150 | 306.674 | `exp033_lightgbm_timing.json` |
| Exp034 | 150 | 175.149 | `exp034_lightgbm_timing.json` |
| Exp035 | 170 | 149.683 | `exp035_lightgbm_timing.json` |
| Exp036 | 95 | 88.034 | `exp036_lightgbm_timing.json` |
| Exp037 | 175 | 144.628 | `exp037_lightgbm_timing.json` |
| Exp038 | 45 | 35.652 | `exp038_lightgbm_timing.json` |
| Exp039 | 521 | 442.064 | `exp039_lightgbm_timing.json` |
| Exp039 | 60 | 8.786 | `exp039_seed_stability_timing.json` |
| Exp040〜046 | 826 | 1471.489 | `既存README系列総括のfit数 / exp04[0–6]*_timing.jsonの計測秒` |
| Exp047 OOF | 40 | 6.005 | `exp047_voting_sources.json` |
| Exp047 統合 | 0 | 1.165 | `exp047_voting_timing.json` |
| Exp048 統合 | 0 | 3.602 | `exp048_voting_timing.json` |
| Exp049 統合 | 0 | 119.269 | `exp049_voting_timing.json` |
| Exp050 統合 | 0 | 3.262 | `exp050_voting_timing.json` |
| Exp050 旧モデル再評価 | 80 | 43.783 | `exp050_voting_reference_timing.json` |
| Exp051 | 756 | 1171.504 | `exp051_nested_cv/timing.json` |
| Exp052 | 7 | 7.691 | `exp052_final_submission/validation.json` |
