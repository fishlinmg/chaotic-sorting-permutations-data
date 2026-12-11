"""WP2 正式运行（预登记_WP2.md）。

用法：python run_wp2.py F12|F3|F4|ALL [--quick]
F12 依次处理每个 n：标定阈值（记录 F0）→ 对照集（F2）→ 23 组混沌样本（F1）。
已有相同配置哈希的格子跳过，可中断续跑。--quick 写到 records_quick/，只用来检查脚本。
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time

import numpy as np

import wp2lib as w

HERE = os.path.dirname(os.path.abspath(__file__))
QUICK = "--quick" in sys.argv
REC = os.path.join(HERE, "records_quick" if QUICK else "records")
PREREG = os.path.join(HERE, "预登记_WP2.md")
CODE_FILES = ("wp2lib.py", "run_wp2.py", "../wp1/fxperm.py")
NS = (8, 32, 128) if QUICK else w.NS
K_CAL = 2000 if QUICK else 10_000
K_TEST = 500 if QUICK else 2000


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def code_sha() -> str:
    h = hashlib.sha256()
    for f in CODE_FILES:
        h.update(f.encode() + b"\0" + open(os.path.join(HERE, f), "rb").read() + b"\0")
    return h.hexdigest()[:16]


def env():
    q = dict(cwd=HERE, text=True, stderr=subprocess.DEVNULL)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], **q).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", ".", "../wp1/fxperm.py",
                                              ":!records", ":!records_quick"], **q).strip())
    except Exception:
        commit, dirty = None, None
    am2 = os.path.join(HERE, "预登记_WP2_修订2.md")
    return {"prereg_sha256": sha(open(PREREG, "rb").read())[:16],
            "amend2_sha256": sha(open(am2, "rb").read())[:16] if os.path.exists(am2) else None,
            "amend4_sha256": (sha(open(os.path.join(HERE, "预登记_WP2_修订4.md"), "rb").read())[:16]
                              if os.path.exists(os.path.join(HERE, "预登记_WP2_修订4.md")) else None),
            "git_commit": commit, "git_dirty": dirty,
            "code_sha256": code_sha(), "numpy": np.__version__, "python": platform.python_version()}


ENV = env()


def cfg_hash(cfg) -> str:
    return sha(json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode())[:16]


def done(exp):
    p = os.path.join(REC, f"{exp}.jsonl")
    return {json.loads(l)["config_hash"] for l in open(p, encoding="utf-8") if l.strip()} if os.path.exists(p) else set()


def write(exp, cfg, result, t0):
    os.makedirs(REC, exist_ok=True)
    row = {"experiment": exp, "config": cfg, "config_hash": cfg_hash(cfg), **ENV,
           "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)), "seconds": round(time.time() - t0, 2),
           "maxrss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1), "result": result}
    with open(os.path.join(REC, f"{exp}.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[{exp}] {json.dumps(cfg, ensure_ascii=False)}  {row['seconds']}s", flush=True)


def load(exp):
    p = os.path.join(REC, f"{exp}.jsonl")
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []

# ---------------------------------------------------------------- F0 / F1 / F2


def f12():
    d0, d1, d2 = done("F0"), done("F1"), done("F2")
    G = w.groups()
    for n in NS:
        c0 = {"n": n, "K": K_CAL, "seed": 20261201}
        cal = next((r["result"] for r in load("F0") if r["config"] == c0), None)
        if cal is None:
            t0 = time.time()
            cal = w.calibrate(n, K=K_CAL, seed=20261201)
            write("F0", c0, cal, t0)
        need2 = cfg_hash({"n": n, "K": K_TEST, "seed": 20261203}) not in d2
        need1 = [g for g in range(len(G)) if cfg_hash({"group": G[g][0], "n": n, "K": K_TEST}) not in d1]
        if not (need2 or need1):
            continue
        neg = w.decide(w.ranks_from_perm(w.chacha_perms(20261202, n, K_TEST)), cal)
        if need2:
            t0 = time.time()
            pos = w.decide(w.ranks_from_perm(w.chacha_perms(20261203, n, K_TEST)), cal)
            write("F2", {"n": n, "K": K_TEST, "seed": 20261203}, {k: w.score(pos[k], neg[k]) for k in pos}, t0)
        for g in need1:
            t0 = time.time()
            X = w.chaotic_values(g, n, K=K_TEST)
            deg = w.has_ties(X)
            pos = w.decide(w.ranks_from_values(X), cal)
            res = {k: w.score(pos[k], neg[k]) for k in pos}
            res["degenerate_fraction"] = float(deg.mean())
            res["Dstar_nondegenerate"] = w.score(pos["Dstar"][~deg], neg["Dstar"]) if (~deg).any() else None
            write("F1", {"group": G[g][0], "n": n, "K": K_TEST}, res, t0)

# ---------------------------------------------------------------- F3


def f3():
    dn = done("F3")
    T = 5000 if QUICK else 100_000
    K = 50 if QUICK else 2000
    x0 = np.random.default_rng(20261205).random(K)
    jobs = [("sawtooth", 5.0, w.sawtooth, (6, 7))] + \
           [("chebyshev", float(N), w.chebyshev, tuple(range(3, 9))) for N in (2, 3, 4, 5, 6, 8)]
    for name, p, f, ns in jobs:
        cfg = {"map": name, "param": p, "orbits": K, "T": T, "burn": 1000, "seed": 20261205, "ns": list(ns)}
        if cfg_hash(cfg) in dn:
            continue
        t0 = time.time()
        sets = w.fxperm.f64_pattern_sets(f, p, x0, T, ns=ns)
        res = {}
        for n in ns:
            miss = np.setdiff1d(w.fxperm.all_codes(n), sets[n])
            res[str(n)] = {"N": int(sets[n].size), "missing_count": int(miss.size),
                           "missing_codes": [int(c) for c in miss[:2000]]}
        write("F3", cfg, res, t0)

# ---------------------------------------------------------------- F4


def f4():
    dn = done("F4")
    ref_dir = os.path.join(HERE, "..", "wp1", "records", "E3_sets")
    for r in (3.99, 4.0):
        for wb in ((8, 10) if QUICK else (8, 10, 12, 16)):
            cfg = {"map": "logistic", "r": r, "w": wb, "burn": 0, "obs": 64, "L": [3, 4, 5, 6]}
            if cfg_hash(cfg) in dn:
                continue
            t0 = time.time()
            succ = w.fxperm.successor(wb, r)
            X = w.fxperm.trajectories(succ, 64).astype(np.float64)
            res = {}
            for L in (3, 4, 5, 6):
                ref = np.unique(np.concatenate([np.load(os.path.join(ref_dir, f"logistic_{r}_{s}.npz"))[str(L)]
                                                for s in (20261112, 20261113)]))
                C = w.fxperm.window_codes(X, L).reshape(X.shape[0], -1)
                Wv = np.lib.stride_tricks.sliding_window_view(X, L, axis=1)
                S = np.sort(Wv, axis=2)
                tie = (S[..., 1:] == S[..., :-1]).any(axis=2)
                fixed = np.unique(C)
                extra_tie = np.setdiff1d(np.unique(C[tie]), ref)
                extra_notie = np.setdiff1d(np.unique(C[~tie]), ref)
                res[str(L)] = {"fixed_patterns": int(fixed.size), "ref_patterns": int(ref.size),
                               "tie_window_fraction": float(tie.mean()),
                               "extra_in_tie_windows": int(extra_tie.size),
                               "extra_in_notie_windows": int(extra_notie.size),
                               "extra_codes_tie": [int(c) for c in extra_tie[:200]],
                               "extra_codes_notie": [int(c) for c in extra_notie[:200]],
                               "missing_vs_ref": int(np.setdiff1d(ref, fixed).size)}
            write("F4", cfg, res, t0)


# ---------------------------------------------------------------- 修订 2：F5 / F6

F5_NS = (2048,) if QUICK else (2048, 4096, 8192, 16384, 32768, 65536)
F5_GROUPS = ["lsem a=1.5", "lsem a=2", "lsem a=3", "lsem a=4", "lsem a=6", "lsem a=8", "lsem a=12",
             "sawtooth N=7", "sawtooth N=9", "sawtooth N=11", "chebyshev N=5", "chebyshev N=6", "chebyshev N=8"]


def f5():
    d2, d5 = done("F2"), done("F5")
    G = [g[0] for g in w.groups()]
    gidx = [G.index(g) for g in (F5_GROUPS[:2] + F5_GROUPS[7:8] if QUICK else F5_GROUPS)]
    for n in F5_NS:
        c0 = {"n": n, "K": K_CAL, "seed": 20261201}
        cal = next((r["result"] for r in load("F0") if r["config"] == c0), None)
        if cal is None:
            t0 = time.time()
            cal = w.calibrate_chunked(n, K=K_CAL, seed=20261201)
            write("F0", c0, cal, t0)
        need2 = cfg_hash({"n": n, "K": K_TEST, "seed": 20261203}) not in d2
        need5 = [g for g in gidx if cfg_hash({"group": G[g], "n": n, "K": K_TEST}) not in d5]
        if not (need2 or need5):
            continue
        neg = w.decide_chunks(w.perm_rank_chunks(20261202, n, K_TEST), cal)
        if need2:
            t0 = time.time()
            pos = w.decide_chunks(w.perm_rank_chunks(20261203, n, K_TEST), cal)
            write("F2", {"n": n, "K": K_TEST, "seed": 20261203}, {k: w.score(pos[k], neg[k]) for k in pos}, t0)
        for g in need5:
            t0 = time.time()
            parts, degs = [], []
            for X in w.chaotic_value_chunks(g, n, K=K_TEST):
                degs.append(w.has_ties(X))
                parts.append(w.decide(w.ranks_from_values(X), cal))
            pos = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            deg = np.concatenate(degs)
            res = {k: w.score(pos[k], neg[k]) for k in pos}
            res["degenerate_fraction"] = float(deg.mean())
            res["Dstar_nondegenerate"] = w.score(pos["Dstar"][~deg], neg["Dstar"]) if (~deg).any() else None
            write("F5", {"group": G[g], "n": n, "K": K_TEST}, res, t0)


def f6():
    d6 = done("F6")
    for name, f, spec in w.groups():
        cfg = {"group": name, "grid": 1 << (16 if QUICK else 24)}
        if cfg_hash(cfg) in d6:
            continue
        t0 = time.time()
        fam = name.split()[0]
        if fam in ("logistic", "skewtent"):
            res = {"branches": 2, "method": "按定义"}
        else:
            res = {"branches": w.branch_count(fam, spec[1], grid=cfg["grid"]), "method": "取模前 g 的单调段计数"}
        write("F6", cfg, res, t0)


# ---------------------------------------------------------------- 修订 4：F7 近年论文的映射


def f7():
    d7 = done("F7")
    F0r = {r["config"]["n"]: r["result"] for r in load("F0") if r["config"]["K"] == K_CAL}
    ns = (8, 128, 2048) if QUICK else tuple(w.NS) + F5_NS
    for n in ns:
        need = [j for j in range(len(w.NEW_GROUPS)) if cfg_hash({"group": w.NEW_GROUPS[j][0], "n": n, "K": K_TEST}) not in d7]
        if not need:
            continue
        cal = F0r.get(n)
        if cal is None:                       # 只在 --quick 时会发生
            cal = w.calibrate_chunked(n, K=K_CAL, seed=20261201)
        neg = w.decide_chunks(w.perm_rank_chunks(20261202, n, K_TEST), cal)
        for j in need:
            t0 = time.time()
            parts, degs = [], []
            for X in w.new_value_chunks(j, n, K=K_TEST):
                degs.append(w.has_ties(X))
                parts.append(w.decide(w.ranks_from_values(X), cal))
            pos = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            deg = np.concatenate(degs)
            res = {k: w.score(pos[k], neg[k]) for k in pos}
            res["degenerate_fraction"] = float(deg.mean())
            res["Dstar_nondegenerate"] = w.score(pos["Dstar"][~deg], neg["Dstar"]) if (~deg).any() else None
            write("F7", {"group": w.NEW_GROUPS[j][0], "n": n, "K": K_TEST}, res, t0)


if __name__ == "__main__":
    steps = {"F12": f12, "F3": f3, "F4": f4, "F5": f5, "F6": f6, "F7": f7}
    names = ["F12", "F3", "F4"] if sys.argv[1] == "ALL" else (["F5", "F6"] if sys.argv[1] == "AMEND2" else [sys.argv[1]])
    print("env", json.dumps(ENV), flush=True)
    for nm in names:
        print(f"==== {nm} start {time.strftime('%H:%M:%S')}", flush=True)
        steps[nm]()
