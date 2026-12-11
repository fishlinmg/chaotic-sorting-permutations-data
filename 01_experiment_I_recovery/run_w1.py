"""W1：把 WP1 的置换层等价类表按 WP3 的口径复算，用于对表。

口径与 WP1 的 E2 一致（`wp1/fxperm.py` 的 cell + mirror_report）：
  logistic, r = 3.99, burn = 0, 稳定 argsort
  C_perm      置换等价类数
  去镜像损失  w − log2(C_perm) − 1
  候选中位数  每对镜像算一个候选后的按键加权中位数
  候选 90%    同口径的 90% 分位
  最大类      最大类的大小（以镜像对计）

用法：python run_w1.py 12 16 --n 2-64
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from challenger import observe, sort_permutation, successors

R0 = 3.99
CHUNK = 8192


def cell(w: int, n: int, r: float = R0) -> dict:
    M = 1 << w
    succ = successors(w, "logistic", r)
    states = np.arange(M, dtype=np.int64)
    if M <= CHUNK:
        perms = sort_permutation(observe(succ, states, n, 0))
    else:
        parts = [sort_permutation(observe(succ, states[i:i + CHUNK], n, 0))
                 for i in range(0, M, CHUNK)]
        perms = np.concatenate(parts)

    cls = _class_ids(perms)
    cnt = np.bincount(cls)
    classes = int(cnt.size)
    # 镜像对：每对算一个候选，类大小减半
    cand = cnt // 2
    return {
        "w": w,
        "n": n,
        "C_perm": classes,
        "loss_mod_mirror": w - np.log2(classes) - 1,
        "seed_median": _weighted_quantile(cand, 0.5),
        "seed_p90": _weighted_quantile(cand, 0.9),
        "max_class": float(cand.max()),
    }


def _class_ids(perms: np.ndarray) -> np.ndarray:
    """把每行置换映射到类编号（保持行顺序）。"""
    rows = np.ascontiguousarray(perms)
    if rows.dtype != np.uint8 and rows.max() < 256:
        rows = rows.astype(np.uint8)
    view = rows.view(np.dtype((np.void, rows.dtype.itemsize * rows.shape[1]))).ravel()
    _, inv = np.unique(view, return_inverse=True)
    return inv.astype(np.int64)


def _weighted_quantile(values: np.ndarray, q: float) -> float:
    """与 WP1 的 _hist_quantile 相同：每个类按自身大小重复后取线性插值分位。"""
    v, m = np.unique(values, return_counts=True)
    wts = (v * m).astype(np.int64)
    c = np.cumsum(wts)
    N = int(c[-1])
    pos = q * (N - 1)
    i = int(np.floor(pos))
    frac = pos - i
    at = lambda j: float(v[np.searchsorted(c, j, side="right")])
    lo = at(i)
    return lo if frac == 0 else lo + frac * (at(min(i + 1, N - 1)) - lo)


def parse_expected(path: str) -> dict[tuple[int, int], tuple]:
    """只解析 WP1 表格的 E2 段落，返回 {(w, n): (C_perm, loss, median, p90, max)}。

    其它章节（如 E3 的短置换表）列数不同、数值带千分位，不能混入。
    """
    out = {}
    in_e2 = False
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("## "):
                in_e2 = s.startswith("## E2")
                continue
            if not in_e2:
                continue
            cells = [c.strip() for c in s.strip("|").split("|")]
            if len(cells) != 7:
                continue
            try:
                w = int(cells[0].replace(",", ""))
                n = int(cells[1].replace(",", ""))
                num = lambda t: int(t.replace(",", ""))
                out[(w, n)] = (num(cells[2]), float(cells[3]), num(cells[4]),
                               num(cells[5]), num(cells[6]))
            except ValueError:
                continue
    return out


def compare(expect_path: str, ws: list[int], lo: int, hi: int) -> int:
    """逐格比对；请求的每一格都必须有参考值，缺格即失败。"""
    expected = parse_expected(expect_path)
    bad = 0
    checked = 0
    missing = []
    for w in ws:
        for n in range(lo, hi + 1):
            if (w, n) not in expected:
                missing.append((w, n))
                continue
            c = cell(w, n)
            got = (c["C_perm"], round(c["loss_mod_mirror"], 2),
                   c["seed_median"], c["seed_p90"], c["max_class"])
            exp = expected[(w, n)]
            checked += 1
            if (got[0] != exp[0] or abs(got[1] - exp[1]) > 0.005
                    or got[2] != exp[2] or got[3] != exp[3] or got[4] != exp[4]):
                bad += 1
                print(f"MISMATCH w={w} n={n}: got {got} expected {exp}")
    if missing:
        shown = ", ".join(f"({w},{n})" for w, n in missing[:8])
        print(f"MISSING {len(missing)} cells without reference: {shown}"
              + (" …" if len(missing) > 8 else ""))
    print(f"checked {checked} cells, {bad} mismatches, {len(missing)} missing")
    return 0 if bad == 0 and not missing else 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ws", nargs="+", type=int)
    ap.add_argument("--n", default="2-64")
    ap.add_argument("--expect", help="WP1 E2 表格文件；给出时只做比对")
    args = ap.parse_args(argv)

    lo, hi = (int(x) for x in args.n.split("-"))
    if args.expect:
        return compare(args.expect, args.ws, lo, hi)
    print("| w | n | C_perm | 去镜像损失 | 候选中位数 | 候选 90% | 最大类 |")
    print("|---|---|---|---|---|---|---|")
    for w in args.ws:
        for n in range(lo, hi + 1):
            c = cell(w, n)
            print(f"| {w} | {n} | {c['C_perm']:,} | {c['loss_mod_mirror']:.2f} | "
                  f"{c['seed_median']:.0f} | {c['seed_p90']:.0f} | {c['max_class']:.0f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
