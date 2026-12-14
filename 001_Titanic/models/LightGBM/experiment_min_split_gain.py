"""Exp38：事前指定のmin_split_gainを同じ5分割で比較し、指定値と実効値を確認する。"""
from optimization_runner import run
from diagnostics import draw_nodes

if __name__ == '__main__':
    run(38)
    draw_nodes(38)
