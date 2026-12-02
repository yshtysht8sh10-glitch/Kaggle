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


## Exp007：特徴量エンジニアリングとEDA（2026-12-02）

### 目的と事前固定条件

Exp006のmax_depth=8、min_samples_leaf=7、criterion=gini、random_state=42を固定し、既存6特徴量を残して新しい表現の効果を切り分けます。EDAを見てから条件を追加・変更していません。A=追加なし、B=FamilySize、C=IsAlone、D=Title、E=FarePerPerson、F=全4種類です。6条件×同一Stratified 5-Fold（shuffle=True、random_state=42）=30学習。ハイパーパラメータ再探索は行いません。

```powershell
cd D:\working\kaggle\001_Titanic
.\.venv\Scripts\python.exe models/DecisionTree/analyze_features.py
.\.venv\Scripts\python.exe models/DecisionTree/experiment_feature_engineering.py
```

### 実装・リーク防止

feature_engineering.pyに目的変数を参照しない行単位の特徴量生成とFold前処理を分離しました。FamilySize=SibSp+Parch+1、IsAlone=(FamilySize==1)、FarePerPerson=Fare/FamilySizeです。内部計算したFamilySizeはB/F以外のモデル入力へ混ぜません。欠損・0以下の家族人数を使った割り算は欠損とし、欠損補完の中央値は各Foldの学習側のみから算出します。特徴量を先に生成し、その特徴量ごとの中央値で補完します。実データのSibSp/Parchに欠損はありません。

TitleはNameの「姓, 敬称. 名前」から抽出し、失敗・欠損はUnknownです。敬称は統合せず、OneHotEncoder(handle_unknown="ignore", sparse_output=False)を各Foldの学習側のみでfitします。未知カテゴリは全0。学習・検証の列を同じencoderで一致させ、カテゴリへ順序は持たせません。実データでは抽出失敗0件でした。Dの変換後列数はFoldにより20〜22、Fは23〜25です。

experiment_runner.pyに省略可能なfeature_setsを追加し、同じCV・学習・集計・基本描画を再利用します。特徴量比較時のハイパーパラメータ候補は1条件に制限します。既存の呼び出しでは従来経路を使います。A優先、次に追加種類数、平均ノード数という同率選択ルールを適用します。Titleの追加種類数は1として数え、OHE列数とは区別します。

検証側に未知敬称・欠損Name・極端な年齢を置いた確認で、学習側中央値だけの適用、未知カテゴリ全0、同じ列構成を確認しました。Survivedを書き換えても生成特徴量が変化しないこと、指定外の新特徴量が入力に混ざらないことを確認済みです。Exp005の全15Fold結果、Exp006の全360Fold結果と集計値を別名出力で照合し一致しました。回帰確認用の375学習は本実験30学習と別です。main.py・元データ・提出CSV・既存成果物は変更していません。

### EDAの集計方法と出力

train.csvの891人だけを使用し、モデル学習前にEDAを実行しました。test.csvや正解由来の生存率を特徴量生成に使っていません。全データのEDAは探索的な関連性の観察で、独立した性能評価でも因果推論でもありません。

Ageの区間境界は0,10,20,30,40,50,60,80,∞、Fare/FarePerPersonは0,10,20,40,80,160,∞です。左閉右開[a,b)で、欠損はMissingという独立群です。Ageの欠損177人（19.87%）も集計に含め、各特徴量のグループ件数合計が891になることを検証しました。Pearson相関は数値列だけを使い、Sexは女性1・男性0とし、欠損はペア単位で除外します。基本統計の標準偏差はddof=1、CVと重要度の標準偏差はddof=0です。カテゴリ件数はstatistics.csv内のJSON列にも記録します。

analysis内のexp007_eda_接頭辞:

- statistics.csv：型、総数、有効数、欠損数・率、ユニーク数、平均・中央値・標準偏差・最小最大、値別件数。
- survival_rates.csv：グループ別の総数・生存・死亡・生存率、20人未満の小群フラグ。
- original_features.png、engineered_features.png：既存・新規特徴量の生存率と人数。
- family_comparison.png、fare_comparison.png、title_comparison.png：加工前後の比較。
- correlation_heatmap.png、correlations.csv：数値相関。
- timing.txt：EDA時間。execution.txtは実行ログ。

生存率グラフは同じ0〜1の目盛りを使い、各棒にn=人数を表示します。少数群の率だけを強調しないよう件数を確認してください。

### EDAからの観察

- 女性74.20%（314人）、男性18.89%（577人）。Pclass=1/2/3は62.96%/47.28%/24.24%。10歳未満61.29%（62人）、20代35.00%（220人）。SibSp=1は53.59%、Parch=1は55.08%で、0人より高い率ですが単調増加ではありません。運賃0〜10未満は19.94%、80〜160未満は79.63%でした。
- 家族人数1/2/3/4は30.35%/55.28%/57.84%/72.41%。5人以上で低下する非線形の形を、SibSpとParchをまとめると観察しやすくなります。ただし4人は29例、5人は15例、8人は6例、11人は7例で、極端な率には注意が必要です。
- 単独乗船30.35%（537人）、家族同伴50.56%（354人）。IsAloneはFamilySizeから完全に導出でき、追加の元情報はありません。両者のPearson相関は-0.691です。
- Mr15.67%（517人）、Mrs79.20%（125人）、Miss69.78%（182人）、Master57.50%（40人）。Titleは性別・年齢との重複が大きく、稀少敬称は1〜7人程度で0%/100%になりやすいため一般化できません。
- FarePerPersonは0〜10未満27.01%、10〜20未満43.51%、20〜40未満54.41%、40〜80未満62.30%、80〜160未満90.48%で、加工前より区間別の上昇傾向を見やすくなりました。ただし最上位群は8人、運賃が家族全体の金額とは限らないため近似です。
- Survivedとの相関はSex +0.543、Pclass -0.338、Age -0.077、SibSp -0.035、Parch +0.082、Fare +0.257、FamilySize +0.017、IsAlone -0.203、FarePerPerson +0.222。家族人数は低い相関でも非線形な規則性があり、相関だけで不採用と判断できません。FareとFarePerPersonの相関は+0.841と高く、情報重複があります。

次回候補の仮説：家族人数の小・中・大への事前定義グループ化、性別や客室クラスごとの家族効果、敬称の稀少カテゴリをFold内でまとめる方法、Ticket単位の人数を用いた運賃近似の妥当性。今回はこれらを実装・探索していません。

### CV結果

以下は割合、標準偏差ddof=0。変換後列数はFold間の最小〜最大です。

| 条件 | 追加 | 列数 | 平均学習 | 平均検証 | SD | 最小検証 | 最大検証 | 差 | ノード | 葉 | 深さ | A比 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | なし | 6–6 | 0.865881 | 0.840613 | 0.021600 | 0.814607 | 0.865169 | 0.025269 | 83.8 | 42.4 | 8.0 | +0.000000 |
| B | FamilySize | 7–7 | 0.864758 | 0.827136 | 0.015883 | 0.808989 | 0.849162 | 0.037622 | 81.8 | 41.4 | 8.0 | -0.013477 |
| C | IsAlone | 7–7 | 0.865881 | 0.840613 | 0.021600 | 0.814607 | 0.865169 | 0.025269 | 83.8 | 42.4 | 8.0 | +0.000000 |
| D | Title | 20–22 | 0.868124 | 0.831630 | 0.021747 | 0.808989 | 0.865169 | 0.036494 | 89.8 | 45.4 | 8.0 | -0.008982 |
| E | FarePerPerson | 7–7 | 0.870650 | 0.831636 | 0.018573 | 0.808989 | 0.848315 | 0.039013 | 84.2 | 42.6 | 8.0 | -0.008976 |
| F | 全4種類 | 23–25 | 0.873177 | 0.820375 | 0.024380 | 0.792135 | 0.865922 | 0.052802 | 89.4 | 45.2 | 8.0 | -0.020237 |

AはExp006の平均学習0.865881、平均検証0.840613、標準偏差0.021600だけでなく、全5Foldの精度・深さ・ノード・葉数も一致しました。最良はA（Cと同率、既存を優先）。Bは4Fold低下・1同率、Cは全5Fold同率、Dは1改善・2同率・2低下、Eは全Fold低下、Fは1改善・2同率・2低下でした。FはFold2で約7.30ポイント低下しました。

Aの学習・検証差は2.53ポイント、Fは5.28ポイント。Fは平均学習精度が上がる一方で平均検証が2.02ポイント下がり、過学習傾向が強まりました。Fの平均ノード89.4・葉45.2はAの83.8・42.4より増え、全条件で実深さは8でした。Bはノードが減っても精度は低下し、単に小さい木なら良いとは限りません。新特徴量の寄与による改善は確認できず、採用は保留します。

### 重要度と注意点

AではSex0.5059、Pclass0.1577、Fare0.1536、Age0.1225が上位です。BのFamilySize0.0853ではSibSpの重要度が0.0561→0.0068へ移り、情報の重複が示唆されます。C/FのIsAloneは全Foldで重要度0でした。DのTitle合計は0.3210（SD0.2415）、特にTitle_Mr0.2993に集中し、Sexは0.5059→0.2266となりました。FのTitle合計0.3164、FarePerPerson0.1259、FamilySize0.0527でも精度改善はありません。EのFarePerPerson0.1372に対しFareは0.1536→0.0769で、重要度が分散しています。

OHE列はFoldごとに出現カテゴリが違うため、未出現列は重要度0として5回で集計します。Title合計のSDは、Foldごとの合計から計算し、個別SDを足していません。重要度は不純度減少に基づく関連性の指標であり、因果的な寄与でも、独立した追加情報の量でもありません。

同一CVによる複数条件比較には選択バイアスがあります。全trainを観察したEDAも独立評価ではありません。最良CVスコアが未知データへの改善を保証しません。本人・Ownerの確認後に採用と提出可否を判断します。main.py変更、提出CSV生成、Kaggle提出、mainマージは行いません。

### 実験成果物・時間

analysis内のexp007_feature_engineering_接頭辞:

- details.csv：30学習の精度・特徴量数・木の構造・Aとの差。
- summary.csv：6条件の列数範囲・精度平均/SD/最小最大・差・構造・A比・条件別学習時間。
- accuracy.png、folds.png、boxplot.png、fold_differences.png：精度・分割ごとの違い。
- importance.csv：平均・SD・Aとの差、個別Title列と合計。
- importance_details.csv：各条件・Foldの個別列重要度。
- importance.png、importance_std.png：全条件とA/最良の比較、個別重要度とSD。
- fold_differences.csv、timing.txt、execution.txt：差分値・時間・実行ログ。

実測時間：EDA約3.20秒、実験・描画全体約1.15秒（CVと共通図約0.58秒）。条件別の学習・評価時間は約0.04〜0.06秒で、summary.csvに記録しています。実行時間は環境負荷で変動します。生成物はすべて既存方針でGit管理対象外です。
