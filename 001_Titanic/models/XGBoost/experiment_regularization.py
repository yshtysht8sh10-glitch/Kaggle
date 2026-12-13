"""Exp030：L1/L2正則化の36組を比較。葉出力の縮小と木構造を別々に観察する。"""
from optimization_runner import run
from diagnostics import draw_nodes

if __name__ == "__main__":
    run(30)
    draw_nodes(30)
