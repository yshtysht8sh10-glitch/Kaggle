# Titanic：決定木ベースライン

## Exp001の決定木を分析する

既存の仮想環境にrequirements.txtの依存ライブラリをインストールし、次を実行します。

```powershell
cd D:\working\kaggle\001_Titanic
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe models/DecisionTree/visualize_tree.py
```

main.pyと同じ分割・前処理・モデル設定で、学習用712件から検証評価時点の木を再現します。訓練データ全体での再学習は行いません。深さ・ノード数・葉数・特徴量重要度・学習と検証の正解率を表示し、analysisフォルダーに以下を保存します。

- exp001_tree_top3.png：根を1階層目とする上位3階層（深さ0〜2）。描画範囲のみ制限し、モデルの深さは変更しません。
- exp001_tree_full.png：木全体。ラベルは画像を拡大して確認します。
- exp001_feature_importance.png：不純度の減少に基づく特徴量重要度。

木の条件が真なら左、偽なら右へ進みます。giniは分類の混ざり具合（0なら同一分類のみ）、samplesはそのノードの学習件数、valueは[死亡数, 生存数]、classは予測結果です。Sexの0は男性、1は女性です。重要度は因果関係を表すものではありません。分析画像はGit管理対象外で、再実行時は更新されます。main.py・実験台帳・提出CSVは変更しません。

## 目的・モデル

乗客情報から生存（1）・死亡（0）を予測します。読みやすさを優先した初回実験001です。

- モデル：`DecisionTreeClassifier(random_state=42)`。その他はデフォルト。
- 特徴量：Pclass、Sex、Age、SibSp、Parch、Fare。
- 目的変数：Survived。
- 前処理：Sexをmale=0、female=1へ変換し、欠損値を各列の中央値で補完。
- 検証：80%・20%に分割（random_state=42）。中央値は学習用データのみから計算し、検証用にも適用。
- 提出用予測：訓練データ全体で中央値を再計算し、全体で再学習。test.csvには訓練データ全体の中央値を適用。

特徴量エンジニアリング、パラメータ最適化、アンサンブルは行いません。

## 環境構築・実行

Python 3.12.10、pandas 2.2.3、scikit-learn 1.6.1で動作確認しています。GitHubにはデータと仮想環境が含まれないため、初回はTitanicコンペからtrain.csv、test.csv、gender_submission.csvを取得してdataフォルダーへ置きます。

```powershell
cd D:\working\kaggle\001_Titanic
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe models/DecisionTree/main.py
```

既存の.venvを使用する場合は環境作成を省略できます。仮想環境の有効化は不要です。入力・出力パスはmain.pyの位置から解決するため、カレントディレクトリに依存しません。

VSCodeではkaggleフォルダーを開き、Python拡張機能の「Python: Select Interpreter」で`001_Titanic\.venv\Scripts\python.exe`を選びます。`001_Titanic/models/DecisionTree/main.py`を開いて「Run Python File in Terminal」を実行します。

現在のmain.pyはExp003提出準備用です。max_depth=7を採用し、全891件で再学習した予測を`submissions/exp003.csv`へ新規作成します。既存ファイルがある場合はエラーで停止し、上書きしません。exp001.csvなどの過去のCSVも保持します。

## 初回実験の結果

| 項目 | 結果 |
|---|---:|
| 実験日 | 2026-11-26 |
| 学習用データ | 712行 |
| 検証用データ | 179行 |
| 学習正解率 | 0.9789（97.89%） |
| 検証正解率 | 0.7598（75.98%） |
| Kaggle公開スコア | 0.72488 |
| 提出CSV | 418行、PassengerIdとSurvivedの2列 |
| 状態 | submitted |
| タグ | titanic-exp001 |

Kaggleスコアは提出済みの結果としてユーザーから提供された値です。学習用と検証用の正解率に21.91ポイントの差があり、過学習の傾向が見られます。

構成変更後も正解率を再現し、生成予測とexp001.csvが一致すること、元データ3ファイルが変更されていないことを確認しています。モデル処理と日本語コメントを維持し、入出力パスのみ変更しました。

## 提出方法

KaggleのTitanicコンペ画面の「Submit Predictions」からCSVをアップロードします。提出CSVはPassengerId、Survivedの2列で、test.csvと同じ順序の418人です。今回の環境整備では再提出しません。

今後は作業用submission.csvを確認してから、新しい実験IDの名前（例：submissions/exp002.csv）でコピーして保管します。既存のexp001.csvなどは上書きしません。提出後は公開スコアと状態をexperiments.csvへ記録します。

## 実験記録

experiments.csvは1実験1行、UTF-8です。既存の12項目にgit_commit（モデルのコミットSHA）とgit_tagを追加しています。IDは文字列として扱い、先頭のゼロを維持します。parent_experimentは初回では空欄、改良時は元のIDを記録します。

モデルを先にコミットし、そのSHAを台帳へ記録して別コミットにするため、git_commitは台帳更新コミットではなくモデル本体のコミットを指します。初回のタグはtitanic-exp001です。モデル・実行結果・台帳は同じタグを基準に対応付けます。タグ時点のgit_commit欄は未記入で、後続の台帳更新コミットで確定します。

今後は実験別フォルダーを作らず、ブランチ上でmain.pyを変更します。具体的な命名規則と手順は[ルートREADME](../README.md)を参照してください。過去のモデルはコミット・タグで保存し、提出結果はローカルのsubmissionsに保管します。data、.venv、submissionsはGit管理対象外です。

## モデル別の構成

異なるモデルはmodels配下のフォルダーで分け、同一モデルの改善は仮説単位のGitブランチで管理します。

```text
001_Titanic/
├── data/
├── .venv/
├── submissions/
├── analysis/
├── models/
│   └── DecisionTree/
│       ├── main.py
│       └── visualize_tree.py
├── experiments.csv
├── requirements.txt
└── README.md
```

DecisionTreeの入出力はコンペルートを基準に解決します。VSCodeでは既存の001_Titanic/.venvを選択します。

## Exp002：最大深さによる過学習抑制

```powershell
cd D:\working\kaggle\001_Titanic
.\.venv\Scripts\python.exe models/DecisionTree/experiment_max_depth.py
```

max_depthを1〜10、12、15、20、Noneで比較します。その他の条件はExp001と同一です。実際の深さ・ノード数・葉数・両正解率・差をコンソールとanalysis/exp002_max_depth_results.csvへ出力します。正解率、正解率の差、複雑さ、最良モデルの木をexp002_accuracy.png、exp002_accuracy_gap.png、exp002_complexity.png、exp002_best_tree.pngとして同じanalysisに保存します。出力はGit管理対象外です。

2026-11-28の結果ではmax_depth=5が最良で、学習正解率85.81%、検証正解率80.45%、差5.37ポイントでした。実際の深さ5、47ノード、24葉です。Exp001の97.89%・75.98%と比較して、検証正解率は4.47ポイント改善しました。制限なしの条件はExp001の結果を再現しています。

この分割では深さ制限による過学習抑制の仮説を支持します。ただし、同じ179件の検証データを使って14条件から選んだ結果で、選択による楽観的な評価の可能性があります。独立したテストや交差検証なしに汎化性能の改善を断言しません。Kaggle未提出で、main.pyへの自動適用も行いません。同率の場合は浅い設定を選びます。

実験の仮説・最良max_depth・要約はexperiments.csvのparametersおよびnotesへ記録し、git_commitは実装と結果説明のコミットを指します。既存のExp001行は保持します。


## Exp003：Stratified 5-Fold CVによる深さの選択

```powershell
cd D:\working\kaggle\001_Titanic
.\.venv\Scripts\python.exe models/DecisionTree/experiment_cross_validation.py
```

親実験は002です。全891件をStratifiedKFold(n_splits=5, shuffle=True, random_state=42)で分割し、生存・死亡の割合を各Foldで可能な限りそろえます。分割を一度だけ作成し、Exp002と同じ14種類のmax_depthで共有します。各Foldでは新しいモデルを生成し、学習用だけの中央値で欠損値を補完します。全員が検証用に1回ずつ登場します。処理はforループで明示しています。

analysisにexp003_cv_details.csv（70行）、exp003_cv_summary.csv（14行）、exp003_cv_accuracy.png、exp003_cv_folds.png、exp003_cv_boxplot.png、exp003_comparison.pngを出力します。標準偏差はddof=0、平均は5個のFold正解率の単純平均です。同率なら浅い設定を選びます。Exp002の結果CSVがなければ既存のexperiment_max_depth.pyを実行して再現します。生成ファイルはGit管理対象外です。

2026-11-28の最良はmax_depth=7、平均学習88.24%、平均検証82.71%、検証の標準偏差1.36ポイントでした。max_depth=5は平均検証81.82%、標準偏差1.60ポイント、Noneは79.35%、標準偏差3.72ポイントです。5はNoneより平均検証で2.47ポイント高く、ばらつきも小さくなりました。3〜9付近の深さ制限は比較的良い結果ですが、5が常に最良という仮説までは支持しません。

Exp002のmax_depth=5は単一分割で80.45%、今回の同条件は81.82%です。分割方法が異なるため、この差をモデル改善とは解釈しません。今回の最良条件も同じCV結果から選んでいるため、独立した未知データでの確定的な性能ではありません。帯は平均±標準偏差で、信頼区間ではありません。Kaggle提出、main.pyへの適用、mainへのマージは行いません。

## Exp003の提出準備

CVで選んだDecisionTreeClassifier(max_depth=7, random_state=42)をmain.pyへ適用しました。特徴量・性別変換・欠損値補完・その他のパラメータは維持しています。提出時はtrain.csv全891件の中央値で補完し、全891件で再学習してtest.csvの418件を予測します。

submissions/exp003.csvはPassengerId、Survivedの2列です。418行、欠損なし、乗客IDの順序一致、予測が0/1のみであることを検証済みです。生存予測143人、死亡予測275人でした。提出CSVはGit管理対象外です。Kaggleへのアップロードはユーザーが手動で行います。

状態はready_to_submit、公開スコアは未記入です。CV平均学習88.2433%、平均検証82.7148%と標準偏差は従来のまま保持します。main.pyの単一分割評価（学習88.48%、検証76.54%）はCV評価と異なるため、台帳のCV結果へ上書きしません。タグtitanic-exp003は提出用モデルのコミットを指し、そのSHAは後続の台帳更新コミットで記録します。冒頭のベースライン説明と結果はExp001の履歴です。


## Exp005：実験処理の共通化とcriterion比較

experiment_runner.pyのrun_experiment(fixed_parameters, search_parameters, output_prefix)が、データ準備、探索値の直積、同じStratified 5-Fold、Fold学習側だけの中央値補完、新規モデルの学習、集計、CSV・画像保存を担当します。experiment_criterion.pyはExp005の設定のみを指定します。探索値の先頭を同率時に優先するため、giniを最初に配置します。既存実験のコードは移行・変更していません。

```powershell
cd D:\working\kaggle\001_Titanic
.\.venv\Scripts\python.exe models/DecisionTree/experiment_criterion.py
```

2026-11-29に固定max_depth=7、min_samples_leaf=7、random_state=42で、criterionのgini、entropy、log_lossを比較しました。全891件、5分割、標準偏差ddof=0、計15回の学習です。

| criterion | 平均学習 | 平均検証 | 検証標準偏差 | 平均ノード数 | 平均葉数 |
|---|---:|---:|---:|---:|---:|
| gini | 0.859144 | 0.836125 | 0.027463 | 71.4 | 36.2 |
| entropy | 0.851851 | 0.813671 | 0.019766 | 67.0 | 34.0 |
| log_loss | 0.851851 | 0.813671 | 0.019766 | 67.0 | 34.0 |

共通処理の回帰検証ではginiの1条件をexp005_regression_exp004という別の出力接頭辞で実行し、Exp004の上記3指標を再現、既存詳細CSVのFold単位の正解率・木の複雑さも一致しました。元のExp004成果物は上書きしていません。再現する場合はDecisionTreeフォルダーから次のように呼び出せます。

```python
from experiment_runner import run_experiment
run_experiment(
    {"max_depth": 7, "min_samples_leaf": 7, "random_state": 42},
    {"criterion": ["gini"]},
    "exp005_regression_exp004",
)
```

analysisにexp005_criterion_details.csv（15行）、exp005_criterion_summary.csv（3行）、exp005_criterion_accuracy.png、exp005_criterion_folds.png、exp005_criterion_boxplot.pngを保存します。すべてGit管理対象外です。正解率グラフには平均±標準偏差の帯を示しますが、これは信頼区間ではありません。

最良条件はginiで、Exp004と同じ結果です。entropyとlog_lossは各Foldでも同じ結果で、giniより平均検証正解率が約2.25ポイント低く、criterion変更による改善は確認できませんでした。標準偏差は小さくなりましたが、それだけで良い条件とは判断できません。同じCVを繰り返し条件選択に用いており、未知データへの汎化性能は未確定です。最良設定の採用判断は保留し、main.pyは変更せず、提出CSV生成・Kaggle提出・mainへのマージは行いません。


## Exp006：max_depthとmin_samples_leafの同時探索

目的は個別探索では見落とす可能性のあるパラメータ間の相互作用を確認することです。Exp005から分岐し、既存runnerを再利用しています。

```powershell
cd D:\working\kaggle\001_Titanic
.\.venv\Scripts\python.exe models/DecisionTree/experiment_grid_search.py
```

criterion=gini、random_state=42を固定し、max_depth=[3,4,5,6,7,8,9,10,12]とmin_samples_leaf=[1,2,3,5,7,10,15,20]の72条件・360回の学習を比較します。全891件、6特徴量、StratifiedKFold(5, shuffle=True, random_state=42)、各Fold学習側の中央値補完、標準偏差ddof=0を維持しています。

主指標は丸め前の平均検証正解率。同率なら既存の(7,7)、次に平均ノード数の少ない条件を優先します。runnerへmake_plotsとpreferred_parametersをキーワード専用オプションとして追加しました。省略時は従来の挙動を維持し、Exp005の3引数呼び出し・15回の学習・CSV値・画像生成の互換性を別出力名で確認しました。

2026-11-30の最良はmax_depth=8、min_samples_leaf=7です。平均学習0.865881、平均検証0.840613、標準偏差0.021600、平均ノード83.8、平均葉42.4でした。深さ9・10も検証正解率は同率ですが、木が最小の8を採用候補として選びます。既存(7,7)は平均学習0.859144、平均検証0.836125、標準偏差0.027463を再現しました。改善幅は+0.4488ポイントです。実行内計測はCV・CSV保存3.309秒、画像を含む全処理5.046秒でした（互換性検証の追加15回は別計測）。

ヒートマップでは葉の最小人数7・深さ8〜10で高い値が続き、葉の最小人数15〜20では低下しています。葉の最小人数1〜2で深い木にすると学習・検証差が拡大します。パラメータを同時に見る有用性がうかがえますが、同じCVを繰り返し使う多数条件の探索には選択バイアスがあり、未知データでの改善は断定しません。main.pyへの適用、提出CSV生成、Kaggle提出、mainへのマージは行いません。

analysis/exp006_grid_search_接頭辞でdetails.csv、summary.csv、top10.csv、accuracy_heatmap.png、std_heatmap.png、gap_heatmap.png、timing.txtを保存します。ヒートマップは横軸がmax_depth、縦軸がmin_samples_leaf、赤枠が最良、黒破線がExp004条件です。各セルは割合を表示します。72条件の折れ線等は省略し、生成物はGit管理対象外です。

上位10条件（精度・差は割合）:

| 深さ | 葉最小人数 | 平均学習 | 平均検証 | 標準偏差 | 差 | ノード | 葉 | Exp004比 |
|---|---|---|---|---|---|---|---|---|
| 8 | 7 | 0.865881 | 0.840613 | 0.021600 | 0.025269 | 83.8 | 42.4 | +0.004488 |
| 9 | 7 | 0.867565 | 0.840613 | 0.021600 | 0.026952 | 92.6 | 46.8 | +0.004488 |
| 10 | 7 | 0.867565 | 0.840613 | 0.021600 | 0.026952 | 99.4 | 50.2 | +0.004488 |
| 8 | 5 | 0.872332 | 0.837267 | 0.015009 | 0.035065 | 95.8 | 48.4 | +0.001142 |
| 7 | 7 | 0.859144 | 0.836125 | 0.027463 | 0.023020 | 71.4 | 36.2 | +0.000000 |
| 9 | 3 | 0.885240 | 0.836118 | 0.011165 | 0.049121 | 132.2 | 66.6 | -0.000006 |
| 7 | 5 | 0.860828 | 0.832779 | 0.016361 | 0.028049 | 78.6 | 39.8 | -0.003346 |
| 8 | 3 | 0.879910 | 0.832760 | 0.007696 | 0.047150 | 110.6 | 55.8 | -0.003365 |
| 12 | 7 | 0.868126 | 0.832747 | 0.028637 | 0.035378 | 110.2 | 55.6 | -0.003377 |
| 9 | 5 | 0.875138 | 0.831668 | 0.017210 | 0.043470 | 108.2 | 54.6 | -0.004457 |

## Exp006の提出準備

現在のmodels/DecisionTree/main.pyはDecisionTreeClassifier(max_depth=8, min_samples_leaf=7, criterion="gini", random_state=42)を使用します。特徴量・前処理はExp004と同一で、提出予測ではtrain.csv全891件の中央値で補完し、全891件で再学習します。

出力はsubmissions/exp006.csvです。新規作成専用のmode="x"を維持し、既存CSVは上書きしません。418行・PassengerIdとSurvivedの2列・欠損なし・test.csvとID順序一致・予測0/1のみを検証しました。生存143人、死亡275人。Exp004から14件変更（死亡→生存4件、生存→死亡10件）です。

台帳の状態はready_to_submit、Kaggleスコアは空欄です。CV平均学習0.865881・平均検証0.840613・標準偏差0.021600は維持します。main.pyの単一分割評価（学習86.52%、検証78.21%）とは区別します。titanic-exp006は提出用モデルのコミットを指します。CSVはGit管理対象外、Kaggleアップロードはユーザーが手動で行います。mainへはマージしません。
