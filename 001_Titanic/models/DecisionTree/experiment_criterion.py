"""Exp005：分岐評価基準の違いが、同じ5分割の正解率へ及ぼす影響を比較する。"""

from experiment_runner import run_experiment


# 設定だけをこのファイルに置き、Fold単位の処理は共通関数で明示する。
# giniは分類の混ざり具合、entropyとlog_lossはエントロピーを使って
# 分岐を評価する。entropyとlog_lossは同じ結果となる可能性がある。
fixed_parameters = {"max_depth": 7, "min_samples_leaf": 7, "random_state": 42}
# 同率なら最初の候補を選ぶ共通ルールにより、既存のginiを優先する。
search_parameters = {"criterion": ["gini", "entropy", "log_loss"]}

if __name__ == "__main__":
    # 3条件×5Fold＝15回だけ学習する。提出予測やmain.pyへの適用はしない。
    details, summary, best = run_experiment(
        fixed_parameters, search_parameters, output_prefix="exp005_criterion"
    )
