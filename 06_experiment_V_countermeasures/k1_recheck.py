"""K1 复查（预登记_WP5.md §5）：K1 在某个 n 失败时，用全新种子 20261599 的 10,000 个 CFY 置换，
在 WP2 F0 阈值下重估各区分器的超阈值比例。用法：python k1_recheck.py --n 4096
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

import wp5lib as L
import wp5run as W
import run_g1
from wp5lib import wp2lib

SEED, K = 20261599, 10_000


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    a = ap.parse_args(argv)
    cal = run_g1.thresholds()[a.n]
    t0 = time.time()
    dec = {k: [] for k in ("D1", "D2", "D3", "Dstar")}
    for lo in range(0, K, 250):
        R = wp2lib.ranks_from_perm(L.cfy_perms(SEED, a.n, min(250, K - lo), start=lo))
        d = run_g1.stats_and_decisions(R, cal)["dec"]
        for k in dec:
            dec[k].append(d[k])
    res = {}
    for k in dec:
        v = np.concatenate(dec[k])
        c = int(v.sum())
        lo, hi = wp2lib.wilson(c, K)
        res[k] = {"count": c, "N": K, "fpr": c / K, "wilson": [lo, hi], "contains_0.01": lo <= 0.01 <= hi}
    code = W.fingerprint([os.path.join(W.HERE, f) for f in ("wp5lib.py", "run_g1.py", "k1_recheck.py")])
    out = W.header("K1-recheck", {"n": a.n, "seed": SEED, "K": K, "prefix": "WP5"}, code)
    out.update({"result": res, "seconds": round(time.time() - t0, 1)})
    os.makedirs(os.path.join(W.HERE, "records"), exist_ok=True)
    with open(os.path.join(W.HERE, "records", f"K1_recheck_n{a.n}.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
