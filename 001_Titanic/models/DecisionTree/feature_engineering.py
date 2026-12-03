"""目的変数を参照しない特徴量生成と、Fold学習側での前処理。"""

import pandas as pd
from sklearn.preprocessing import OneHotEncoder


BASE_FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]
# EDAの観察結果に応じて変更しない、事前に固定した6条件。
FEATURE_SETS = {
    "A": [], "B": ["FamilySize"], "C": ["IsAlone"],
    "D": ["Title"], "E": ["FarePerPerson"],
    "F": ["FamilySize", "IsAlone", "Title", "FarePerPerson"],
}

# Exp008の境界は全Fold共通の事前定義。CVスコアを見て調整しない。
FAMILY_GROUPS = ["Alone", "SmallFamily", "LargeFamily"]


def create_family_bins(data):
    """家族人数だけから固定区分を作る。正解や生存率は使用しない。"""
    size = data["SibSp"] + data["Parch"] + 1
    group = pd.Series("Unknown", index=data.index, dtype="string")
    group.loc[size == 1] = "Alone"
    group.loc[size.between(2, 4)] = "SmallFamily"
    group.loc[size >= 5] = "LargeFamily"
    small = size.between(2, 4).astype(float)
    # 不明な家族人数を「小家族ではない」と決めつけず、Fold中央値で補完する。
    small.loc[size.isna() | (size < 1)] = float("nan")
    return pd.DataFrame({"FamilySize": size, "IsSmallFamily": small, "FamilyGroup": group})


def create_features(data):
    """行ごとの情報のみから作る。Survivedや生存率は参照しない。"""
    features = data[BASE_FEATURES].copy()
    features["Sex"] = features["Sex"].map({"male": 0, "female": 1})
    features["FamilySize"] = data["SibSp"] + data["Parch"] + 1
    # 家族人数が欠損の場合は単独かどうかも不明として、後でFold内補完する。
    features["IsAlone"] = (features["FamilySize"] == 1).astype(float)
    features.loc[features["FamilySize"].isna(), "IsAlone"] = float("nan")
    # 「姓, 敬称. 名前」の形式から抽出。抽出失敗・Name欠損はUnknown。
    # 稀少敬称の統合や既存敬称への置換はせず、そのままカテゴリとして扱う。
    features["Title"] = data["Name"].astype("string").str.extract(
        r",\s*([^.,]+)\.", expand=False
    ).str.strip().fillna("Unknown").replace("", "Unknown")
    # Fareは家族全体の料金とは限らず、一人当たり運賃の近似にすぎない。
    # 異常な0以下の家族人数は分母に使わず欠損とする。
    features["FarePerPerson"] = features["Fare"] / features["FamilySize"].where(
        features["FamilySize"] > 0
    )
    return features


def prepare_fold(train_data, valid_data, additions):
    """学習側だけで中央値とOHEカテゴリをfitし、検証側へ適用する。"""
    train = create_features(train_data)
    valid = create_features(valid_data)
    if "IsSmallFamily" in additions or "FamilyGroup" in additions:
        # Exp007までの生成処理と列順は変えず、新しい条件でのみ区分を作る。
        for frame, raw in [(train, train_data), (valid, valid_data)]:
            binned = create_family_bins(raw)
            frame["IsSmallFamily"] = binned["IsSmallFamily"]
            frame["FamilyGroup"] = binned["FamilyGroup"]
    numeric = BASE_FEATURES + [name for name in additions if name not in ["Title", "FamilyGroup"]]
    # 内部計算したFamilySize等を、指定されていない条件の入力に混ぜない。
    medians = train[numeric].median()
    X_train = train[numeric].fillna(medians)
    X_valid = valid[numeric].fillna(medians)
    if "FamilyGroup" in additions:
        # 固定3カテゴリのOne-Hot表現なのでfit自体が不要。順序の大小を与えず、
        # 学習側にカテゴリが出現しなくても同じ3列を必ず作る。
        # 欠損・異常な家族人数のUnknownは3列とも0（実データには該当なし）。
        for group in FAMILY_GROUPS:
            X_train[f"FamilyGroup_{group}"] = train["FamilyGroup"].eq(group).astype(float)
            X_valid[f"FamilyGroup_{group}"] = valid["FamilyGroup"].eq(group).astype(float)
    if "Title" in additions:
        # 順序のないカテゴリを0/1の列に変換する。検証側の未知カテゴリは全0。
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoded_train = encoder.fit_transform(train[["Title"]])
        encoded_valid = encoder.transform(valid[["Title"]])
        columns = encoder.get_feature_names_out(["Title"])
        X_train = pd.concat([X_train, pd.DataFrame(encoded_train, index=train.index, columns=columns)], axis=1)
        X_valid = pd.concat([X_valid, pd.DataFrame(encoded_valid, index=valid.index, columns=columns)], axis=1)
    return X_train, X_valid
