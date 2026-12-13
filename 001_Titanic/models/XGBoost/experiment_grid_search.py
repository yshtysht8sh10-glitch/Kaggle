"""Exp032：事前規則の上位パラメータ対の直積と、承認済み局所探索。

候補A〜Dの固定と追加CV分割の評価はfinalize_optimization.pyで別途実行する。
"""
from optimization_runner import run
from diagnostics import draw_nodes

if __name__ == "__main__":
    run(32)
    draw_nodes(32)
