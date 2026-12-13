"""Exp029：行の抽出割合と木単位の特徴量抽出割合を比較する。

colsample_bytreeは木ごとの制限で、GBのノードごとのmax_featuresと区別する。
"""
from optimization_runner import run

if __name__ == "__main__":
    run(29)
