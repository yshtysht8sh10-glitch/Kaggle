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


## Exp008：FamilySize Binning

実験は2026-12-03に実施し、2026-12-04に記録と公開を完了しました。Exp007の家族人数に関する非線形な関連を、固定区分で表現する実験です。Exp007の最新コミットから分岐し、max_depth=8、min_samples_leaf=7、criterion=gini、random_state=42を固定しました。

```powershell
cd D:\working\kaggle\001_Titanic
.\.venv\Scripts\python.exe models/DecisionTree/experiment_family_binning.py
```

### 事前定義と前処理

A=追加なし、B=FamilySize、C=IsSmallFamily（2〜4人なら1）、D=FamilyGroup、E=FamilySize+FamilyGroupの5条件です。既存6特徴量は全条件で維持し、FamilySizeを入力するのはB/Eだけです。FamilyGroupはAlone=1人、SmallFamily=2〜4人、LargeFamily=5人以上の固定3列でOne-Hot表現します。CとFamilyGroup_SmallFamilyは同じ情報で、Dは加えてAlone/LargeFamilyを区別できます。境界探索やパラメータ再探索は行いません。

共通feature_engineering.pyへ固定区分生成を追加し、runnerのCV・集計・基本描画を再利用しました。固定カテゴリを直接0/1に変換するためOHEのfitは不要で、学習側に一部カテゴリがなくても列構成は同じです。中央値はFold学習側だけで算出します。家族人数の欠損・異常値はUnknownとして3列すべて0、IsSmallFamilyは欠損としてFold中央値で補完します（実データには該当なし）。Survived・生存率は特徴量生成へ渡していません。

全891件、StratifiedKFold(n_splits=5, shuffle=True, random_state=42)の同じ分割で25回学習します。runnerへ省略可能なfold_callbackを追加して評価に使った木をメモリ内で保持し、重要度・分岐分析・可視化のための追加学習は行いません。根の深さは0、上位4階層の描画上限は深さ3です。モデル自体の深さは制限8のままです。

### EDAの再確認

Exp007の生存率CSVと家族比較画像を確認し、人数別件数・生存/死亡・率が元CSVと一致することを照合しました。区分の率は人数で重み付けした生存者合計÷人数合計で、人数別の率の単純平均ではありません。

| 家族人数 | サンプル | 生存 | 死亡 | 生存率 |
|---|---:|---:|---:|---:|
| 1 | 537 | 163 | 374 | 30.353818% |
| 2 | 161 | 89 | 72 | 55.279503% |
| 3 | 102 | 59 | 43 | 57.843137% |
| 4 | 29 | 21 | 8 | 72.413793% |
| 5 | 15 | 3 | 12 | 20.000000% |
| 6 | 22 | 3 | 19 | 13.636364% |
| 7 | 12 | 4 | 8 | 33.333333% |
| 8 | 6 | 0 | 6 | 0.000000% |
| 11 | 7 | 0 | 7 | 0.000000% |

| 区分 | サンプル | 生存 | 死亡 | 生存率 |
|---|---:|---:|---:|---:|
| Alone | 537 | 163 | 374 | 30.353818% |
| SmallFamily | 292 | 169 | 123 | 57.876712% |
| LargeFamily | 62 | 10 | 52 | 16.129032% |

SmallFamilyは292人中169人（57.8767%）、LargeFamilyは62人中10人（16.1290%）でした。区分により小家族が高い非線形の形を簡潔に観察できますが、FamilySize=4は29例、5は15例、7は12例、8は6例、11は7例と小さく、0%等を確定的に解釈できません。家族人数以外の性別・客室クラス等との交絡があり、因果関係の証明ではありません。全trainのEDAに基づく区分設計のためCVにも選択バイアスが残ります。

### CV結果

以下は割合、標準偏差ddof=0。追加特徴量数は概念上の種類数で、変換後列数は別記です。同率ならA、追加種類数、平均ノード数の順で優先します。

| 条件 | 追加 | 列数 | 平均学習 | 平均検証 | SD | 検証最小 | 検証最大 | 学習−検証 | ノード | 葉 | 深さ | A比 | B比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | なし | 6 | 0.865881 | 0.840613 | 0.021600 | 0.814607 | 0.865169 | 0.025269 | 83.8 | 42.4 | 8.0 | +0.000000 | +0.013477 |
| B | FamilySize | 7 | 0.864758 | 0.827136 | 0.015883 | 0.808989 | 0.849162 | 0.037622 | 81.8 | 41.4 | 8.0 | -0.013477 | +0.000000 |
| C | IsSmallFamily | 7 | 0.866442 | 0.838378 | 0.020576 | 0.814607 | 0.865169 | 0.028064 | 83.4 | 42.2 | 8.0 | -0.002235 | +0.011242 |
| D | FamilyGroup | 9 | 0.865319 | 0.829383 | 0.018504 | 0.808989 | 0.853933 | 0.035936 | 82.2 | 41.6 | 8.0 | -0.011230 | +0.002247 |
| E | FamilySize+FamilyGroup | 10 | 0.865319 | 0.828259 | 0.017096 | 0.808989 | 0.849162 | 0.037060 | 81.0 | 41.0 | 8.0 | -0.012353 | +0.001124 |

条件AはExp006の平均学習0.865881、平均検証0.840613、SD0.021600を再現しました。条件BもExp007の0.864758、0.827136、0.015883を再現し、A/Bの各Fold精度・深さ・ノード・葉数まで一致しました。最良はAです。追加条件中ではCが最良でA比−0.2235ポイント、B比+1.1242ポイントでした。

Fold別にA比ではBは4低下/1同率、Cは1低下/4同率、Dは3低下/2同率、Eは4低下/1同率で、Aを上回ったFoldはありません。B比ではCは3改善/1同率/1低下、D/Eは1改善/4同率です。CのB比改善はFold2の+4.4944ポイントの影響が大きく、分割横断で一律に良くなるわけではありません。

Aの学習・検証差2.5269ポイントに対し、B3.7622、C2.8064、D3.5936、E3.7060ポイントでした。CはBより差が縮むもののAより大きく、全条件で実深さ8。ノード数もC83.4はA83.8よりわずかに少ないだけで、B81.8より多くなりました。Eは81.0で最小ですが精度改善にはつながりません。

### 重要度・実際の分岐

| 条件・特徴量 | 平均重要度 | SD | 5Fold合計分岐数 | 未使用Fold数 | 初出深さ範囲 |
|---|---:|---:|---:|---:|---|
| B FamilySize | 0.085304 | 0.015905 | 19 | 0 | 2 |
| C IsSmallFamily | 0.053662 | 0.014095 | 7 | 0 | 2 |
| D FamilyGroup全体 | 0.080299 | 0.018524 | 10 | 0 | 2 |
| D Alone | 0.000419 | 0.000837 | 1 | 4 | 6 |
| D SmallFamily | 0.027163 | 0.033529 | 2 | 3 | 2 |
| D LargeFamily | 0.052717 | 0.031173 | 7 | 1 | 2 |
| E FamilySize | 0.019131 | 0.021967 | 11 | 0 | 2〜3 |
| E FamilyGroup全体 | 0.043672 | 0.041770 | 4 | 2 | 2 |
| E Alone | 0 | 0 | 0 | 5 | 未使用 |
| E SmallFamily | 0.027233 | 0.033629 | 2 | 3 | 2 |
| E LargeFamily | 0.016439 | 0.020270 | 2 | 3 | 2 |

FamilyGroup合計のSDはFoldごとの合計重要度から計算しています。合計と個別列は重複するため足し合わせません。重要度は因果的寄与ではなく、関連する特徴量間で分散します。

Fold1では、BのFamilySize<=4.5が、DのFamilyGroup_LargeFamily<=0.5に置き換わる分岐が見られます。数値でも「5人以上」の判定は1回で可能で、これ自体は短縮例ではありません。CはIsSmallFamily<=0.5を深さ2で使用し、2〜4人を1回で判定できますが、Bの複数分岐が同じ対象集団でそのまま1回に短縮されたという対応例はFold1では確認できませんでした。Bで同一路上に家族人数を再度判定するのはFold2/4のLargeFamily内での6.5/5.5の分岐で、区分化はこの細分化を表せない点もあります。

EのFold1ではFamilyGroupを一度も使っておらず、FamilySizeのみが使われました。EのFamilyGroup_Aloneは全Foldで未使用です。全体の家族関連分岐数はB19、C7、D10、E15ですが、異なる木・集団の合計回数なので、これだけで同じルールが単純化されたと断定できません。各ノードの閾値・深さ・到達経路も追加CSVへ保存しています。

### H1〜H4の評価

- H1（意味のある区分で性能向上）：B比ではC/Dに改善があるが、追加なしAを超えず、ベースラインからの改善は支持されない。
- H2（2〜4人の二値化で性能向上）：CはB比+1.1242ポイントだがA比−0.2235ポイント。数値表現より良いが、追加による改善とはいえない。
- H3（複雑さ・過学習抑制）：局所的な分岐数は減少。Cの差はBより縮小したがAより大きく、木全体の深さは不変。全面的には支持されない。
- H4（数値とカテゴリ併用の利点）：EはB比+0.1124ポイントだがD比−0.1124ポイント、A比−1.2353ポイント。併用の優位性は支持されない。

区分化は既存情報の表現変更であり、新しい元情報を増やしません。冗長な列を加えると同等分岐の選択にも影響し得る点に留意します。今回のCVは同一データのEDA由来の設計で独立した評価ではありません。未知データの改善は未証明です。本人・Ownerによる採用とKaggle提出可否の判断待ちとし、追加作業は開始しません。

### 検証・実行時間・成果物

境界1/2/4/5、CとFamilyGroup_SmallFamilyの一致、学習側にカテゴリがない場合も固定3列になること、Fold学習側中央値、Survivedを変えても生成値が変わらないこと、B/E以外へFamilySizeが入らないことを検証しました。全25木の分岐数とノード数の整合、重要度の合計、FamilyGroup合計の平均/SD、重み付きEDA集計も確認しました。

後方互換性の回帰検証はExp005=15、Exp006=360、Exp007=30の合計405学習で、保存済み詳細・集計値と一致しました。本実験25学習、開発中の初回実行25学習、回帰405学習でセッション全体455学習（本実験以外430）です。木構造分析のためだけの追加学習は0です。最終実行はEDA約0.144秒、CV/共通描画約0.549秒、全体約3.236秒。条件別時間はsummary.csvに保存しています。

analysis内に以下を保存します（すべてGit管理対象外）。

- exp008_eda_family_size.csv、exp008_eda_family_group.csv、exp008_eda_family_binning.png
- exp008_family_binning_details.csv、exp008_family_binning_summary.csv
- exp008_family_binning_accuracy.png、exp008_family_binning_folds.png、exp008_family_binning_boxplot.png、exp008_family_binning_fold_differences.png
- exp008_family_binning_importance.csv、exp008_family_binning_importance.png、exp008_family_binning_importance_details.csv
- exp008_family_binning_split_analysis.csv（各Foldの未使用も含む回数・初出深さ）、exp008_family_binning_split_summary.csv、exp008_family_binning_split_nodes.csv（実ノードと到達経路）
- exp008_family_binning_tree_A.png〜tree_E.png（Fold1上位4階層、新規特徴量の分岐は紫枠）、exp008_family_binning_subtree_B.png〜subtree_E.png（Fold1の最初の新規分岐から3階層）
- exp008_family_binning_timing.txt、exp008_family_binning_execution.txt、exp008_regression_verification.txt、exp008_regression_exp005/006/007_*（回帰検証用の別出力）

既存実験のコード（拡張した共通処理を除く）・元データ・成果物・提出CSV・タグを保持し、main.py変更、提出CSV生成、Kaggle提出、mainマージ、パラメータや境界の再探索、RandomForest実装は行いません。


## Exp009：RandomForest Baseline（2026-12-04）

### 目的・本人の判断・構成

Exp007/008の追加特徴量は本人の判断で不採用・提出見送りとし、履歴は保持します。Exp008から分岐し、新設models/RandomForestにmain.py（基本学習・単一分割評価）とexperiment_baseline.py（同一5分割での比較・内部分析）を配置しました。性能比較基準は親実験Exp008ではなくExp006の最良DecisionTreeです。元のDecisionTree/main.pyは変更しません。

```powershell
cd D:\working\kaggle\001_Titanic
.\.venv\Scripts\python.exe models/RandomForest/main.py
.\.venv\Scripts\python.exe models/RandomForest/experiment_baseline.py
```

main.pyは学習の流れを順番に読める構成で、同じ6列・性別数値化・学習側中央値・80/20分割を使います。学習0.978933、検証0.804469を確認しましたが、この単一分割評価と下のCV平均を混同しません。どちらもtest.csvを読み込まず、提出CSVは生成しません。

既存runnerからモデル非依存の読み込み・同じFold生成をload_cv_data()、学習側中央値補完をprepare_numeric_fold()へ小さく切り出し、RFと旧実験で再利用します。旧runnerの出力先参照抜けを互換性検証で検出し修正後、Exp005〜008の全結果を再照合しました。特徴量はPclass、Sex、Age、SibSp、Parch、Fareのみで、Survivedを入力や特徴量生成に使いません。

### 設定・評価方法

DecisionTreeClassifier(max_depth=8, min_samples_leaf=7, criterion="gini", random_state=42)とRandomForestClassifier(random_state=42)を比較します。RFはrandom_state以外を指定しません。scikit-learn 1.6.1、Python 3.12.10を使用し、全get_params()をanalysis/exp009_randomforest_baseline_parameters.jsonへ保存しました。想定デフォルトとの相違は0件です。

RFの主設定：n_estimators=100、criterion=gini、max_depth=None、min_samples_split=2、min_samples_leaf=1、max_features=sqrt、bootstrap=True、max_samples=None、oob_score=False、n_jobs=None。その他の設定もJSONに保存しています。パラメータ探索・OOB追加学習はしていません。

全891件、StratifiedKFold(n_splits=5, shuffle=True, random_state=42)、既存と同じ5分割です。同一Fold内で同じ補完済みデータを両モデルに渡し、各Foldで新規モデルをcloneしてfitします。中央値は当該Foldの学習側のみから算出します。モデルfitはDecisionTree5回+RF5回=10回、RF内部の木は500本です。確率平均検証や可視化は学習済みモデルを再利用します。

### CV比較

数値は割合、SDはddof=0。時間は1Fold平均の秒です。

| モデル | 平均学習 | 平均検証 | SD | 検証最小 | 検証最大 | 学習−検証 | DT比 | fit秒 | 検証predict秒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DecisionTree | 0.865881 | 0.840613 | 0.021600 | 0.814607 | 0.865169 | 0.025269 | +0.000000 | 0.001591 | 0.000369 |
| RandomForest | 0.981200 | 0.826025 | 0.018913 | 0.803371 | 0.848315 | 0.155176 | -0.014588 | 0.082557 | 0.004101 |

| Fold | DecisionTree | RandomForest | RF−DT（ポイント） |
|---|---:|---:|---:|
| 1 | 85.474860% | 83.798883% | -1.6760 |
| 2 | 86.516854% | 83.707865% | -2.8090 |
| 3 | 81.460674% | 80.337079% | -1.1236 |
| 4 | 81.460674% | 80.337079% | -1.1236 |
| 5 | 85.393258% | 84.831461% | -0.5618 |

DecisionTreeの平均学習0.865881、平均検証0.840613、SD0.021600、平均ノード83.8、葉42.4を再現し、各Foldの精度と木構造もExp006保存値と一致しました。RFは平均検証82.6025%でDT比−1.4588ポイント、全5Foldで低下しました。SDは2.1600→1.8913ポイントに減少しましたが、学習精度98.1200%に対して検証精度82.6025%、差15.5176ポイントで、DTの差2.5269ポイントより大きい結果です。

学習時間はfitだけを計測し、CSV読込・前処理・内部分析・図生成を除外します。検証推論は各Foldの178/179件に対するpredict1回のみで、同じFold人数を比較します。RFのpredict内部の確率計算は含みますが、後続の診断用predict_probaや個別木評価は除外します。1回の計測でウォームアップ・反復ベンチマークではないため、特に数ミリ秒の値は環境負荷等に左右されます。RFは平均fit約0.0826秒、DT約0.0016秒、推論はRF約0.0041秒、DT約0.00037秒でした。小規模データで絶対時間は短いものの、今回は精度向上を伴わず、計算コスト増を正当化する改善とは判断できません。

### 森の内部の木とアンサンブル

| Fold | 個別木平均 | 個別木SD | 個別木最小 | 個別木最大 | 森全体 | 森が上回った木の本数 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.782514 | 0.025883 | 0.720670 | 0.849162 | 0.837989 | 99 / 100 |
| 2 | 0.770618 | 0.028547 | 0.691011 | 0.831461 | 0.837079 | 100 / 100 |
| 3 | 0.747416 | 0.026517 | 0.668539 | 0.814607 | 0.803371 | 99 / 100 |
| 4 | 0.756629 | 0.027395 | 0.691011 | 0.814607 | 0.803371 | 99 / 100 |
| 5 | 0.781348 | 0.026869 | 0.713483 | 0.853933 | 0.848315 | 98 / 100 |

全500本の個別精度平均は76.7705%、最小66.8539%、最大85.3933%。森の精度は全Foldで個別木の平均を上回りますが、すべての木を上回るとは限りません。例えばFold1では99本を上回り、最良の個別木1本には届きません。個別木の深さは平均17.842（12〜27）、ノード282.308（227〜353）、葉141.654（114〜177）で、制限された参照木より複雑です。

全Foldで、100本のpredict_probaの単純平均がRF全体のpredict_probaとatol/rtol=1e-12内で一致し、実測最大誤差は0でした。その平均からargmaxした予測もRF.predictと一致します。内部木の硬いクラスラベルによる多数決とは区別し、Fold4では多数決と確率平均の最終ラベルが1件異なりました（他Foldは0件）。これはOOB評価ではなく、CVの検証集合に対する評価です。

### 多様性・Bootstrap

Fold1のルート特徴量はSex32本、Fare25本、Pclass22本、Parch9本、Age7本、SibSp5本で、異なる木が異なる規則を学んでいます。事前固定した内部木番号0〜4とDT参照木について上位4階層（根の深さ0、表示上限3）を描きました。結果を見て可視化対象を選んでいません。

Fold1の100本の全4,950ペアで検証予測の不一致率を計算し、平均20.1389%、最小9.4972%、最大32.9609%でした。多様性はありますが、それだけで既存DTを上回るとはいえません。

公開APIのestimators_samples_から500本の復元抽出インデックスを取得できました。各回の抽出数は学習人数と同じ712/713、ユニーク人数平均449.86、重複抽出数平均262.94。ユニーク割合は平均63.1117%（60.1124〜65.3576%）で、理論の1−(1−1/n)^n、漸近値1−exp(−1)≒63.2121%と整合的です。Fold1の木同士でユニークサンプル集合のJaccard係数は平均0.4612で、抽出対象も異なります。未抽出サンプルを用いた追加学習やOOB Score有効化は行っていません。Bootstrapは内部で重みとして扱われるため、木図のsamples（ユニークな到達人数）とvalue（復元抽出の重みを反映した分類内訳）は意味が異なる場合があります。

### 重要度と仮説の評価

RFの重要度順位はFare0.2995、Sex0.2668、Age0.2595、Pclass0.0844、SibSp0.0510、Parch0.0388。DTではSex0.5059、Pclass0.1577、Fare0.1536、Age0.1225、SibSp0.0561、Parch0.0043でした。モデルごとのFold間SDと順位、RF内部の木ごとの重要度、Foldごとの木間SDも保存しています。不純度重要度は連続値・候補分割数の多さに影響され得て、因果関係や特徴量追加の改善効果を直接表しません。

- H1：デフォルトRFは最適化済みDTより低く、今回の比較では支持されない。
- H2：Fold間SDは小さくなったという記述的結果は支持。ただし5Foldだけで統計的に安定性が証明されたとはいえない。
- H3：全Foldでアンサンブルは内部木の平均精度を上回り、支持。ただし各Foldの最良の木を常に上回るわけではない。
- H4：学習・推論は遅くなったが絶対時間は小さい。ただし精度改善を伴わず、性能向上との有利なトレードオフは確認できない。

今回の比較は最適化済みDTとデフォルトRFで、深さ・葉の最小人数・抽出法・特徴量候補等も異なります。差をアンサンブルの有無だけの因果効果とは扱えません。次回の候補はmax_depth、min_samples_leaf、max_featuresによる複雑さ・木間相関の調整、n_estimatorsによる安定性と計算量の確認ですが、今回は探索もExp010実装もしていません。同一CVの反復利用には選択バイアスがあり、未知データへの性能を保証しません。

### 検証と出力ファイル

同じFold・同じ補完済み入力を両モデルへ使い、検証側に欠損/極端値を置く確認で学習側中央値だけが適用されることを検証しました。既存Exp005/006/007/008の回帰は15+360+30+25=430学習で、詳細/集計値が過去CSVと一致しました。互換性検証中の修正前実行15学習、基本main.py実行1RF（内部100本）を別記し、セッション計456モデルfit（本実験10、その他446）。本実験の内部木は500本、基本動作確認の100本は別です。全体の分析・図生成は約4.688秒でした。個別の時間はtiming.txtと詳細/集計CSVに記録します。

analysis内の成果物はすべてGit管理対象外です。

- exp009_randomforest_baseline_details.csv / summary.csv / accuracy.png / folds.png / boxplot.png / fold_differences.png / parameters.json / timing.txt
- exp009_randomforest_tree_details.csv（500本の構造・精度・ルート）、tree_summary.csv（Foldごとの単体精度分布と森）、tree_accuracy.png / tree_depth_distribution.png / tree_node_distribution.png / tree_leaf_distribution.png
- exp009_randomforest_root_features.png / root_features.csv、prediction_disagreement.png / disagreement_matrix.csv / disagreement_pairs.csv
- exp009_randomforest_tree_000.png〜tree_004.png、exp009_decisiontree_reference.png
- exp009_randomforest_bootstrap_details.csv / bootstrap_distribution.png / bootstrap_jaccard.csv
- exp009_randomforest_importance.csv / importance.png / model_importance_details.csv、tree_importance.csv（500本×6特徴量）/ tree_importance_summary.csv
- exp009_execution.txt、exp009_main_execution.txt、exp009_verification.txt、exp009_regression_*（回帰の別名出力）

親実験008、性能基準006、status=completed、Kaggleスコア空欄で台帳へ追記します。既存DTモデル・データ・提出CSV・過去成果物・タグは保持しています。採用やKaggle提出の判断は本人・Ownerへ委ね、追加作業は開始しません。mainへのマージ、提出CSV生成、Kaggle提出、OOB実験、パラメータ探索、特徴量エンジニアリングは行いません。
