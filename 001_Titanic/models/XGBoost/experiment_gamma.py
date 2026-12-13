"""Exp031：分岐に必要な損失改善量を変え、精度と複雑さを比較する。

シンプルな木の未知性能が高いかどうかは、この固定CVだけでは証明できない。
"""
from optimization_runner import run
from diagnostics import draw_nodes

if __name__ == "__main__":
    run(31)
    draw_nodes(31)
