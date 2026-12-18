"""承認済みExp012の全件再学習・提出CSV生成・過去予測との比較。"""

from pathlib import Path
import json

import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier


# 1. 実行場所に依存しないパスを用意し、提出済みファイルを保護する。
root = Path(__file__).resolve().parents[2]
submission_dir = root / "submissions"
analysis_dir = root / "analysis"
submission_dir.mkdir(exist_ok=True)
analysis_dir.mkdir(exist_ok=True)
submission_path = submission_dir / "exp012.csv"
if submission_path.exists():
    raise FileExistsError(f"既存CSVを上書きしません: {submission_path}")

# 2. 特徴量は予測に使う入力、Survivedは学習時に与える正解（死亡0、生存1）。
# 予測対象のtest.csvには正解がなく、結果の良し悪しはここでは評価できない。
train = pd.read_csv(root / "data/train.csv")
test = pd.read_csv(root / "data/test.csv")
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]
X = train[features].copy()
y = train["Survived"]
X_test = test[features].copy()
# 文字列をモデルが扱える数値へ変換する。訓練・予測で同じ固定表を使う。
sex_mapping = {"male": 0, "female": 1}
X["Sex"] = X["Sex"].map(sex_mapping)
X_test["Sex"] = X_test["Sex"].map(sex_mapping)

# 提出予測では評価をやり直さず、全891件で学習する。
# 中央値はtrain.csvからのみ算出し、test.csvからは統計量を学習しない。
# CVの評価値は台帳に維持し、今回の全件学習の精度で上書きしない。
medians = X.median()
X = X.fillna(medians)
X_test = X_test.fillna(medians)

# 3. 本人・Owner承認済みの最良条件を明示する。他の設定も保存値と照合。
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=7,
    min_samples_leaf=1,
    max_features=6,
    criterion="gini",
    min_samples_split=2,
    bootstrap=True,
    max_samples=None,
    random_state=42,
    n_jobs=None,
    oob_score=False,
)
# 探索・提出記録で一致を確認した設定だけを同梱し、ローカルの分析生成物に依存しない。
saved = json.loads(Path(__file__).with_name("exp012_parameters.json").read_text(encoding="utf-8"))
expected_parameters = saved["model_parameters"]
assert model.get_params() == expected_parameters, "探索時の全パラメータと一致しません。"
assert len(train) == 891 and len(test) == 418
# fitは正解からルールを学ぶ処理。ここでのfitは全件で1回だけ行う。
model.fit(X, y)
# predictは分類、predict_probaは生存/死亡の推定確率を返す。
predictions = model.predict(X_test)
survival_probability = model.predict_proba(X_test)[:, model.classes_.tolist().index(1)]

# 4. Kaggle形式はPassengerId,Survivedの2列、test.csvと同じ順序・人数。
# index=Falseで不要な行番号列を除外し、mode="x"で再実行時も上書きを拒否。
submission = pd.DataFrame({"PassengerId": test["PassengerId"], "Survived": predictions})
assert submission.columns.tolist() == ["PassengerId", "Survived"]
assert len(submission) == 418 and not submission.isna().any().any()
assert submission.PassengerId.equals(test.PassengerId) and submission.PassengerId.is_unique
assert submission.Survived.isin([0, 1]).all()
submission.to_csv(submission_path, index=False, mode="x")
# 実際に保存されたCSVも読み戻し、列・値・行順を確認する。
pd.testing.assert_frame_equal(pd.read_csv(submission_path), submission)

# 確率と実際の全パラメータは分析用に保存する。提出CSVには確率列を入れない。
probabilities = submission.assign(SurvivalProbability=survival_probability)
probabilities.to_csv(analysis_dir / "exp012_submission_predictions.csv", index=False)
(analysis_dir / "exp012_submission_parameters.json").write_text(json.dumps({
    "sklearn_version": sklearn.__version__, "model_parameters": model.get_params(),
    "matches_search_parameters": True, "train_count": len(train), "prediction_count": len(test),
    "features": features, "train_medians": medians.to_dict(),
}, indent=2), encoding="utf-8")

# 5. 過去CSVは読み取りだけで使用し、再学習しない。順序を仮定せずIDで対応付ける。
comparisons = []
for experiment in ["001", "003", "004", "006"]:
    old_path = submission_dir / f"exp{experiment}.csv"
    if not old_path.exists():
        comparisons.append({"experiment_id": experiment, "status": "missing"})
        continue
    old = pd.read_csv(old_path).rename(columns={"Survived": "PreviousSurvived"})
    assert old.PassengerId.is_unique and old.PreviousSurvived.isin([0, 1]).all()
    compared = probabilities.merge(old, on="PassengerId", how="outer", validate="one_to_one", indicator=True)
    assert len(compared) == 418 and compared["_merge"].eq("both").all()
    different = compared.Survived != compared.PreviousSurvived
    comparisons.append({"experiment_id": experiment, "status": "compared", "passenger_count": len(compared),
                        "matching_count": int((~different).sum()), "different_count": int(different.sum()),
                        "matching_rate": (~different).mean(),
                        "death_to_survival": int(((compared.PreviousSurvived == 0) & (compared.Survived == 1)).sum()),
                        "survival_to_death": int(((compared.PreviousSurvived == 1) & (compared.Survived == 0)).sum())})
    if experiment == "006":
        # 特徴量は元のtest.csvの値（Sexは文字、欠損Ageもそのまま）を一覧にする。
        # 生存確率は採用RFの推定値であり、正解や確信度の保証ではない。
        changed = compared.loc[different, ["PassengerId", "PreviousSurvived", "Survived", "SurvivalProbability"]]
        changed = changed.rename(columns={"PreviousSurvived": "Exp006Survived", "Survived": "Exp012Survived",
                                          "SurvivalProbability": "Exp012SurvivalProbability"})
        changed = test[["PassengerId"] + features].merge(changed, on="PassengerId", how="inner", validate="one_to_one")
        changed.to_csv(analysis_dir / "exp012_prediction_differences_vs_exp006.csv", index=False)
comparison = pd.DataFrame(comparisons)
comparison.to_csv(analysis_dir / "exp012_submission_comparison.csv", index=False)
print(f"学習件数: {len(train)}、予測件数: {len(submission)}")
print(f"生存予測: {int((predictions == 1).sum())}、死亡予測: {int((predictions == 0).sum())}")
print(f"提出CSV: {submission_path}")
print("全get_params一致・CSV検証完了。過去モデルとの比較:")
print(comparison.to_string(index=False))
print("予測変更が正しいかはtest.csvに正解がないため判断できません。Kaggleへは手動で提出してください。")
