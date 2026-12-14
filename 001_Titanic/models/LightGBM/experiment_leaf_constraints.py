"""Exp35：事前指定のleaf_constraintsを同じ5分割で比較し、指定値と実効値を確認する。"""
from optimization_runner import run
from diagnostics import draw_nodes

if __name__ == '__main__':
    run(35)
    draw_nodes(35)
