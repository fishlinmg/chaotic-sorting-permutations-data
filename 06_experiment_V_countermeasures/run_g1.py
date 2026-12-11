"""G1 置换统计（预登记_WP5.md §3 G1）。

每个 (组, n) 一个文件 records/G1/<n>_<组号>.jsonl：记录头 + 一行结果，结果里含逐样本的
D1/D2/D3/D* 统计量、四个判决和并列值标记。组号 −1 为 CFY 测试集（种子 20261503）。
阈值直接读 WP2 F0 记录，不重新标定。表格与判定只由 make_tables.py 生成。

用法：python run_g1.py [--jobs 3] [--ns 64 256] [--groups 0 1] [--K 2000] [--out records/G1]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

import wp5lib as L
import wp5run as W
from wp5lib import wp2lib

NS = (64, 256, 1024, 4096, 65_536)
K_DEFAULT = 2000
CFY_TEST_SEED = 20261503
CODE_FILES = ["wp5lib.py", "wp5run.py", "run_g1.py"]


def code() -> dict:
    return W.fingerprint([os.path.join(W.HERE, f) for f in CODE_FILES] + [W.locate("wp2", "wp2lib.py")])


def thresholds() -> dict:
    with open(W.locate("wp2", "records", "F0.jsonl")) as fh:
        return {r["config"]["n"]: r["result"] for r in map(json.loads, fh)}


def chunk_size(n: int) -> int:
    return 100 if n >= 65_536 else 250


def stats_and_decisions(R: np.ndarray, cal: dict) -> dict:
    """与 wp2lib.decide 相同的判决，同时保留统计量数值。"""
    s = wp2lib.statistics(R, np.array(cal["d3_expected"]))
    tau = cal["tau"]
    Dstar = np.max(np.stack([s[k] / tau[k] for k in ("D1", "D2", "D3")]), axis=0)
    vals = {"D1": s["D1"], "D2": s["D2"], "D3": s["D3"], "Dstar": Dstar}
    dec = {k: vals[k] > tau[k] for k in vals}
    return {"vals": vals, "dec": dec}


def run_cell(task) -> str:
    group, n, K, out = task
    cal = thresholds()[n]
    cfg = {"group": group, "n": n, "K": K, "chunk": chunk_size(n),
           "thresholds": "WP2 F0 (seed 20261201)"}
    if group < 0:
        cfg.update({"name": "CFY test", "seed": CFY_TEST_SEED, "prefix": "WP5"})
    else:
        gi, name, kind, param = L.GROUPS[group]
        cfg.update({"name": name, "kind": kind, "param": param, "burn_default": wp2lib.BURN,
                    "seeds": {"x0_r": [20261501, n], "extra": [20261502, group, n]}})
    head = W.header("G1", cfg, code())
    path = os.path.join(out, f"{n}_{group}.jsonl")
    old_head, rows = W.load_jsonl(path)
    if old_head and old_head["config_hash"] == head["config_hash"] and rows:
        return f"skip {path}"

    t0 = time.time()
    vals = {k: [] for k in ("D1", "D2", "D3", "Dstar")}
    dec = {k: [] for k in vals}
    ties = []
    cs = chunk_size(n)
    if group < 0:
        for lo in range(0, K, cs):
            P = L.cfy_perms(CFY_TEST_SEED, n, min(cs, K - lo), start=lo)
            R = wp2lib.ranks_from_perm(P)
            sd = stats_and_decisions(R, cal)
            for k in vals:
                vals[k].append(sd["vals"][k]); dec[k].append(sd["dec"][k])
            ties.append(np.zeros(P.shape[0], dtype=bool))
    else:
        _, _, kind, param = L.GROUPS[group]
        x0, r, z0, K32 = L.g1_inputs(n, K, group)
        for lo in range(0, K, cs):
            sl = slice(lo, min(lo + cs, K))
            Y = L.sort_values(kind, param, x0[sl], r[sl], n, z0=z0[sl], K32=K32[sl])
            ties.append(L.has_ties(Y))
            R = wp2lib.ranks_from_values(Y)
            del Y
            sd = stats_and_decisions(R, cal)
            for k in vals:
                vals[k].append(sd["vals"][k]); dec[k].append(sd["dec"][k])
    res = {
        "kind": "cell",
        "vals": {k: [round(float(v), 6) for v in np.concatenate(vals[k])] for k in vals},
        "dec": {k: "".join("1" if b else "0" for b in np.concatenate(dec[k])) for k in dec},
        "ties": "".join("1" if b else "0" for b in np.concatenate(ties)),
        "seconds": round(time.time() - t0, 2), "maxrss_mb": round(W.maxrss_mb(), 1),
    }
    os.makedirs(out, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(head, ensure_ascii=False) + "\n")
        fh.write(json.dumps(res) + "\n")
    os.replace(tmp, path)
    return f"done {path} {res['seconds']}s rss={res['maxrss_mb']}MB"


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--ns", nargs="*", type=int, default=list(NS))
    ap.add_argument("--groups", nargs="*", type=int, default=[-1] + [g[0] for g in L.GROUPS])
    ap.add_argument("--K", type=int, default=K_DEFAULT)
    ap.add_argument("--out", default=os.path.join(W.HERE, "records", "G1"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    # 大 n 先跑，便于尽早看到内存峰值
    tasks = [(g, n, a.K, a.out) for n in sorted(a.ns, reverse=True) for g in a.groups]
    with mp.Pool(a.jobs, maxtasksperchild=1) as pool:
        for msg in pool.imap_unordered(run_cell, tasks):
            print(time.strftime("%H:%M:%S"), msg, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
