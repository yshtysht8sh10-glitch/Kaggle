"""RandomForestの学習と評価を順番に読むための基本スクリプト（提出なし）。"""

from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


# 特徴量は予測の入力、Survivedは予測したい正解（死亡0、生存1）。
# 入力はExp006と同じ6列で、追加特徴量は使わない。
root = Path(__file__).resolve().parents[2]
train = pd.read_csv(root / "data/train.csv")
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]
X = train[features].copy()
y = train["Survived"]
# scikit-learnが数値で扱えるよう、固定の対応表で性別を変換する。
X["Sex"] = X["Sex"].map({"male": 0, "female": 1})

# 学習に使わない20%を取り分け、未知の乗客への予測を模した評価を行う。
# この単一分割の表示値は、experiment_baseline.pyの5分割平均とは区別する。
X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=.2, random_state=42)
# 検証側の情報を学習へ混ぜないため、中央値は学習側だけで計算する。
medians = X_train.median()
X_train = X_train.fillna(medians)
X_valid = X_valid.fillna(medians)

# 複数の木を異なる復元抽出データ・ランダムな特徴量候補で学習し、
# 推論時は木のクラス確率を平均する。random_state以外はデフォルト。
model = RandomForestClassifier(random_state=42)
# fitは分類ルールを学ぶ処理。predictは学んだルールで分類を返す処理。
model.fit(X_train, y_train)
train_predictions = model.predict(X_train)
valid_predictions = model.predict(X_valid)
# 正解率＝正しく予測した人数÷全人数。学習用だけ高くても良いモデルとは限らない。
print(f"学習用: {len(X_train)}件、検証用: {len(X_valid)}件")
print(f"学習正解率: {accuracy_score(y_train, train_predictions):.6f}")
print(f"検証正解率: {accuracy_score(y_valid, valid_predictions):.6f}")
print("提出CSVの生成・test.csvの読み込みは行いません。")
