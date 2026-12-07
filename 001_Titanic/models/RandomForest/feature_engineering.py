"""Exp015の事前定義特徴量。目的変数を使わず、Fold学習側でだけ統計量をfitする。"""

from pathlib import Path
import importlib.util
import re

import pandas as pd
from sklearn.preprocessing import OneHotEncoder


# 同名モジュールの取り違えを避け、Exp007の既存関数をパスから読み込む。
# create_featuresの返すTitleだけを使い、FamilySize等はモデルに追加しない。
spec = importlib.util.spec_from_file_location(
    "exp007_feature_definitions", Path(__file__).resolve().parents[1] / "DecisionTree/feature_engineering.py")
exp007 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp007)
BASE_FEATURES = exp007.BASE_FEATURES
ADDITIONS = ["HasCabin", "CabinDeck", "CabinCount", "TicketGroupSize", "TicketPrefix", "Embarked", "Title"]
FEATURE_SETS = {
    "A": [], "B": ["HasCabin"], "C": ["CabinDeck"], "D": ["CabinCount"],
    "E": ["TicketGroupSize"], "F": ["TicketPrefix"], "G": ["Embarked"], "H": ["Title"],
    "I": ["HasCabin", "CabinDeck", "CabinCount"], "J": ["TicketGroupSize", "TicketPrefix"],
    "K": ADDITIONS.copy(),
}
CATEGORICAL = ["CabinDeck", "TicketPrefix", "Embarked", "Title"]
ORIGIN = {**{x: x for x in BASE_FEATURES}, "HasCabin": "Cabin", "CabinDeck": "Cabin",
          "CabinCount": "Cabin", "TicketGroupSize": "Ticket", "TicketPrefix": "Ticket",
          "Embarked": "Embarked", "Title": "Name"}
DEFINITIONS = {
    "HasCabin": "Cabin欠損/空文字/空白のみは0、それ以外1。",
    "CabinDeck": "空白区切りの先頭客室トークンの先頭英字を大文字で抽出。複数客室でも先頭だけ。欠損/解析不能Unknown。",
    "CabinCount": "空白区切りトークン数。欠損/空白のみ0。",
    "TicketNormalization": "大文字化後、英字A-Zと数字0-9以外の空白・区切り記号を除去。同じ正規化文字列を同一Ticketとする。先頭ゼロは保持。空なら欠損キー(None)。正規化による衝突の可能性はある。",
    "TicketGroupSize": "Fold学習キーのみで件数辞書をfit。学習は自身込み件数、検証は学習一致件数+自身1。未知/欠損は1、欠損同士は集計しない。検証乗客間の集計なし。",
    "TicketPrefix": "大文字化・連続空白圧縮後、末尾の連続数字を番号として除去し、残りの英数字以外を除去。A/5→A5、STON/O2.→STONO2。英字のない数字TicketはNumeric、欠損はUnknown。学習頻度10未満はRare（Unknownは保持）。未知接頭辞もRare。",
    "Embarked": "大文字・前後空白除去、S/C/QとUnknown（欠損・解析不能）。4カテゴリは事前固定。",
    "Title": "Exp007 create_featuresのTitleを再利用。姓, 敬称. 名前から抽出、欠損/失敗Unknown。敬称の置換・希少統合なし、学習側の生カテゴリをOHE、未知カテゴリは全0。",
    "OneHotEncoding": "学習側だけfit、handle_unknown=ignore。Unknown列は明示確保、TicketPrefixはRare列も確保。Embarkedは固定4カテゴリ。学習と検証の列順を一致。",
}


def normalize_ticket(value):
    """行単位の固定規則。目的変数や他の乗客は参照しない。"""
    if pd.isna(value): return None
    key = re.sub(r"[^A-Z0-9]", "", str(value).upper())
    return key or None


def ticket_prefix(value):
    if pd.isna(value) or not str(value).strip(): return "Unknown"
    text = re.sub(r"\s+", " ", str(value).upper().strip())
    key = normalize_ticket(text)
    if key is None: return "Unknown"
    if key.isdigit(): return "Numeric"
    prefix = re.sub(r"\d+\s*$", "", text)
    return re.sub(r"[^A-Z0-9]", "", prefix) or "Unknown"


def create_row_features(data):
    """客室・敬称等は1行だけから生成。Survivedは入力列に含めない。"""
    frame = data[BASE_FEATURES].copy()
    frame["Sex"] = frame.Sex.map({"male": 0, "female": 1})
    cabin = data.Cabin.astype("string").fillna("").str.strip()
    frame["HasCabin"] = cabin.ne("").astype(int)
    first = cabin.str.split().str[0].fillna("")
    frame["CabinDeck"] = first.str.extract(r"^([A-Za-z])", expand=False).str.upper().fillna("Unknown")
    frame["CabinCount"] = cabin.str.split().str.len().astype(int)
    frame["TicketKey"] = data.Ticket.map(normalize_ticket)
    frame["TicketPrefix"] = data.Ticket.map(ticket_prefix)
    embarked = data.Embarked.astype("string").fillna("").str.strip().str.upper()
    frame["Embarked"] = embarked.where(embarked.isin(["S", "C", "Q"]), "Unknown")
    frame["Title"] = exp007.create_features(data)["Title"]
    return frame


class FoldPreprocessor:
    """学習側でfitした辞書/中央値/OHEを保持する、小さなFold専用変換器。"""

    def __init__(self, additions):
        self.additions = list(additions)

    def fit(self, data):
        f = create_row_features(data)
        self.medians = f[BASE_FEATURES].median()
        # 空キーはvalue_countsから除く。欠損Ticket同士を同行者にしない。
        self.ticket_counts = f.TicketKey.dropna().value_counts().to_dict()
        self.prefix_counts = f.TicketPrefix.value_counts().to_dict()
        self.numeric = BASE_FEATURES + [x for x in self.additions if x not in CATEGORICAL]
        self.categorical = [x for x in self.additions if x in CATEGORICAL]
        self.encoder = None
        if self.categorical:
            cats = self._categorical(f)
            categories = []
            for name in self.categorical:
                if name == "Embarked": values = ["S", "C", "Q", "Unknown"]
                else:
                    values = sorted(set(cats[name]) | {"Unknown"} | ({"Rare"} if name == "TicketPrefix" else set()))
                categories.append(values)
            self.encoder = OneHotEncoder(categories=categories, handle_unknown="ignore", sparse_output=False)
            self.encoder.fit(cats)
        self.columns = self.numeric.copy()
        self.column_origins = {name: ORIGIN[name] for name in self.numeric}
        if self.encoder is not None:
            for name, categories in zip(self.categorical, self.encoder.categories_):
                for category in categories:
                    column = f"{name}_{category}"
                    self.columns.append(column)
                    self.column_origins[column] = ORIGIN[name]
        return self

    def _categorical(self, frame):
        cats = frame[self.categorical].copy()
        if "TicketPrefix" in cats:
            cats["TicketPrefix"] = cats.TicketPrefix.map(
                lambda x: x if x == "Unknown" or self.prefix_counts.get(x, 0) >= 10 else "Rare")
        return cats

    def transform(self, data, *, training=False):
        f = create_row_features(data)
        # 同じ辞書でも、学習側は自分自身をすでに数え、検証側は数えていない。
        f["TicketGroupSize"] = f.TicketKey.map(
            lambda key: 1 if key is None else self.ticket_counts.get(key, 0) + (0 if training else 1))
        # training=Trueはfitに使った行に限定。未知キーでも0にならないよう明示する。
        assert f.TicketGroupSize.ge(1).all()
        result = f[self.numeric].fillna(self.medians)
        if self.encoder is not None:
            values = self.encoder.transform(self._categorical(f))
            encoded = pd.DataFrame(values, index=data.index, columns=self.encoder.get_feature_names_out(self.categorical))
            result = pd.concat([result, encoded], axis=1)
        assert result.columns.tolist() == self.columns and not result.isna().any().any()
        return result

    def fit_transform(self, data):
        return self.fit(data).transform(data, training=True)

    def metadata(self):
        """辞書はローカル分析用。全データEDAの統計量は一切流用しない。"""
        return {"additions": self.additions, "numeric_medians": self.medians.to_dict(),
                "ticket_counts": self.ticket_counts, "prefix_counts": self.prefix_counts,
                "categories": {} if self.encoder is None else {name: values.tolist() for name, values in zip(self.categorical, self.encoder.categories_)},
                "columns": self.columns, "column_origins": self.column_origins}
