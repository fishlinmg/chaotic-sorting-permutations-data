"""P6：定点预热对恢复成功率的影响（精确枚举，w=16）。

成功定义：去镜像后候选数为 1。与 WP1 的等价类计数同口径。
用法：python p6_preheat.py
"""
from __future__ import annotations

import numpy as np

from challenger import observe, sort_permutation, successors
from run_w1 import _class_ids

W = 16
R = 3.99


def cell(n: int, burn: int) -> dict:
    succ = successors(W, "logistic", R)
    states = np.arange(1 << W, dtype=np.int64)
    perms = sort_permutation(observe(succ, states, n, burn))
    cls = _class_ids(perms)
    cnt = np.bincount(cls)
    merged = (cnt // 2)[cls]          # 每个种子：去镜像后的候选数
    return {
        "n": n, "burn": burn,
        "success": float(np.mean(merged == 1)),
        "median": float(np.median(merged)),
        "classes": int(cls.max() + 1),
    }


def main() -> None:
    print("| w | r | n | burn | 候选数为 1 的种子比例 | 候选中位数 | 置换类数 |")
    print("|---|---|---:|---:|---:|---:|---:|")
    rows = []
    for n in (16, 32):
        for burn in (0, 1000):
            c = cell(n, burn)
            rows.append(c)
            print(f"| {W} | {R} | {n} | {burn} | {c['success']:.4f} | "
                  f"{c['median']:.0f} | {c['classes']:,} |")
    for n in (16, 32):
        a = next(r for r in rows if r["n"] == n and r["burn"] == 0)
        b = next(r for r in rows if r["n"] == n and r["burn"] == 1000)
        print(f"n={n}: 成功率下降 {(a['success'] - b['success']) * 100:.1f} 个百分点")


if __name__ == "__main__":
    main()
