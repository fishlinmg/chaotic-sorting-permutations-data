"""G0 第 7 项：用同步来的 WP3 代码重算 W2 Logistic r=3.99 的前若干条，与正式记录逐条比较。

用法：python g0_wp3_check.py [--n 64] [--count 50]
WP3 目录：同目录下的 wp3/（ThinkPad 布局）或 ../wp3/（VPS 布局）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WP3 = next(p for p in (os.path.join(HERE, "wp3"), os.path.join(HERE, "..", "wp3"))
           if os.path.exists(os.path.join(p, "recover.py")))
sys.path.insert(0, WP3)
import run_w2  # noqa: E402

FIELDS = ("seed", "m1", "m2", "exact", "flips", "value", "interval_bits", "k_perm")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--count", type=int, default=50)
    a = ap.parse_args()
    path = os.path.join(WP3, "records_w2", f"logistic_3.99_n{a.n}.jsonl")
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(l) for l in fh if l.strip()]
    want = [r for r in rows if "i" in r][: a.count]
    run_w2._worker_init("logistic", 3.99)
    bad = []
    for w in want:
        got = run_w2._worker_task((a.n, w["i"]))
        diff = [f for f in FIELDS if got[f] != w[f]]
        if diff:
            bad.append({"i": w["i"], "fields": diff})
    out = {"check": "G0.7", "n": a.n, "count": len(want), "mismatches": bad,
           "code_fingerprint": run_w2.code_fingerprint(), "pass": not bad}
    print(json.dumps(out, ensure_ascii=False))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
