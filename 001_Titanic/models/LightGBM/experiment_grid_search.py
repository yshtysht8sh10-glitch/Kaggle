"""Exp039：事前順位から生成した96組と局所15指定を比較する。

同一条件はキャッシュを再利用し、段階別の最高点は正式候補にしない。
追加CVはfinalize_optimization.pyで候補固定後に別途実施する。
"""
from optimization_runner import run
from diagnostics import draw_nodes

if __name__=="__main__":
    run(39)
    draw_nodes(39)
