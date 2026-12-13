"""Exp028：木の深さとHessian合計の下限制約を35組で比較する。

min_child_weightは葉の最小人数ではないため、min_samples_leafと区別する。
"""
from optimization_runner import run

if __name__ == "__main__":
    run(28)
