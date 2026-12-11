"""核对 wp2lib 中 F7 的 5 个近年映射与 A01 归档 code/maps_all.py 是否逐位一致（2026-11-13）。

用法：python wp2/check_new_maps_vs_a01.py
结果写在 wp2/近年映射公式核对.md。只做核对，不进入正式表格。
"""
import importlib.util
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wp2lib as W  # noqa: E402

A01 = (HERE.parent / "C方向_文献/论文/A01_Alfarajat2026_FiniteStateAudit/zenodo_v3/"
       "paper2-finite-state-audit/code/maps_all.py")
spec = importlib.util.spec_from_file_location("a01maps", A01)
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)

PAIRS = [(W.ece_logistic, A.step_ece_lg, 1), (W.ece_sine, A.step_ece_sn, 1), (W.lpwlcm, A.step_lpwlcm, 1),
         (W.ccc_2d, A.step_ccc_2d, 2), (W.logistic_3d, A.step_logistic_3d, 3)]


def mismatches(a, b):
    return sum(int((np.asarray(x) != np.asarray(y)).sum()) for x, y in zip(a, b))


def main():
    rng = np.random.default_rng(1)
    N = 1 << 20
    ok = True
    for f, g, d in PAIRS:
        s = [rng.random(N) for _ in range(d)]
        one = mismatches(f(s), g(s))
        s1 = [x[:4096].copy() for x in s]
        s2 = [x[:4096].copy() for x in s]
        for _ in range(50):
            s1, s2 = f(s1), g(s2)
        orb = mismatches(s1, s2)
        ok &= one == 0 and orb == 0
        print(f"{f.__name__:14s} 单步 2^20 点不一致 {one}；50 步轨道 4096 条不一致 {orb}")

    # A01 附录 app:defs 给出的核对值：w=16、截断量化（中点解码）
    M = 1 << 16
    s = np.array([0, 1, 32768, 65535])
    x = (s + 0.5) / M
    ece = np.floor(W.ece_logistic([x])[0] * M).astype(int).tolist()
    base = np.floor(3.99 * x * (1 - x) * M).astype(int).tolist()
    print("增强 Logistic 后继", ece, "应为 [24373, 3172, 694, 24373]")
    print("基线 Logistic 后继", base, "应为 [1, 5, 65372, 1]")
    ok &= ece == [24373, 3172, 694, 24373] and base == [1, 5, 65372, 1]
    print("全部一致" if ok else "存在不一致")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
