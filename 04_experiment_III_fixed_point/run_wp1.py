"""WP1 正式运行（预登记_WP1.md）。

用法：python run_wp1.py E0|E1|E2|E3|E4|E5|E6compare [--quick]
每格一行写入 records/E*.jsonl；已有相同配置哈希的格子跳过，可中断续跑。
--quick 只跑极小配置，写到 records_quick/，用于检查脚本本身，不是正式结果。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from math import factorial

import numpy as np

import fxperm as fp
import kneading

HERE = os.path.dirname(os.path.abspath(__file__))
QUICK = "--quick" in sys.argv
REC = os.path.join(HERE, "records_quick" if QUICK else "records")
PREREG = os.path.join(HERE, "预登记_WP1.md")
VERIFY_SEED = 20261114
F64_SEEDS = (20261112, 20261113)

R0 = 3.99
WS = (12, 16) if QUICK else (12, 16, 20, 24)
NS = (8, 16) if QUICK else (8, 16, 32, 64, 256)
BURNS = (0, 1, 2, 100) if QUICK else (0, 1, 2, 4, 8, 16, 32, 100, 500, 1000)

# ---------------------------------------------------------------- 记录


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


CODE_FILES = ("fxperm.py", "kneading.py", "run_wp1.py", "e6_compare.py", "js/independent.js", "js/lsem_succ.js")


def code_sha() -> str:
    """实验代码的指纹（没有 git 的环境，如 Colab，靠它追溯版本）。"""
    h = hashlib.sha256()
    for f in CODE_FILES:
        p = os.path.join(HERE, f)
        h.update(f.encode() + b"\0" + (open(p, "rb").read() if os.path.exists(p) else b"") + b"\0")
    return h.hexdigest()[:16]


def env():
    try:
        q = dict(cwd=HERE, text=True, stderr=subprocess.DEVNULL)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], **q).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", ".", ":!records", ":!records_quick"], **q).strip())
    except Exception:
        commit, dirty = None, None
    return {"prereg_sha256": sha(open(PREREG, "rb").read())[:16], "git_commit": commit, "git_dirty": dirty,
            "code_sha256": code_sha(),
            "numpy": np.__version__, "python": platform.python_version(), "machine": platform.machine()}


ENV = env()


def cfg_hash(cfg) -> str:
    return sha(json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode())[:16]


def done_hashes(exp):
    p = os.path.join(REC, f"{exp}.jsonl")
    if not os.path.exists(p):
        return set()
    return {json.loads(l)["config_hash"] for l in open(p, encoding="utf-8") if l.strip()}


def write(exp, cfg, result, t0):
    os.makedirs(REC, exist_ok=True)
    row = {"experiment": exp, "config": cfg, "config_hash": cfg_hash(cfg), **ENV,
           "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)),
           "seconds": round(time.time() - t0, 2),
           "maxrss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
           "result": result}
    with open(os.path.join(REC, f"{exp}.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[{exp}] {json.dumps(cfg, ensure_ascii=False)}  {row['seconds']}s", flush=True)


def vrng(cfg):
    return np.random.default_rng([VERIFY_SEED, int(cfg_hash(cfg), 16) % (2 ** 32)])

# ---------------------------------------------------------------- E0


def e0():
    done = done_hashes("E0")

    def one(cfg, fn):
        if cfg_hash(cfg) in done:
            return
        t0 = time.time()
        write("E0", cfg, fn(), t0)

    def logi(w, r):
        a = fp.successor(w, r)
        e = fp.successor_exact(w, r)
        return {"mismatch_vs_exact": int((a != e).sum()), "symmetric": bool(np.array_equal(a, a[::-1])),
                "image": int(np.unique(a).size)}

    for w in WS:
        for r in (3.99, 4.0):
            one({"map": "logistic", "w": w, "r": r}, lambda w=w, r=r: logi(w, r))
    grids = [(12, 4 if QUICK else 12), (16, 4 if QUICK else 10)]
    for w, k in grids:
        def g(w=w, k=k):
            bad, asym, tot = [], [], 0
            for i in fp.grid_indices(k):
                r = float(fp.r_grid(i))
                d = logi(w, r)
                tot += d["mismatch_vs_exact"]
                if d["mismatch_vs_exact"]:
                    bad.append(int(i))
                if not d["symmetric"]:
                    asym.append(int(i))
            return {"r_count": len(fp.grid_indices(k)), "r_with_mismatch": bad, "mismatch_states_total": tot,
                    "r_asymmetric": asym}
        one({"map": "logistic", "w": w, "grid": k}, g)
    for w in WS:
        one({"map": "sawtooth3", "w": w}, lambda w=w: {
            "mismatch_vs_exact": int((fp.successor(w, None, "sawtooth3") != fp.sawtooth3_exact(w)).sum()),
            "image": int(np.unique(fp.successor(w, None, "sawtooth3")).size)})
        one({"map": "lsem", "alpha": 2.0, "w": w}, lambda w=w: {
            "in_range": True, "image": int(np.unique(fp.successor(w, 2.0, "lsem")).size)})
    for w in WS[:3]:
        one({"map": "logistic", "w": w, "r": R0, "quantizer": "rint"}, lambda w=w: {
            "symmetric": bool(np.array_equal(*(lambda a: (a, a[::-1]))(fp.successor(w, R0, quantizer="rint")))),
            "image": int(np.unique(fp.successor(w, R0, quantizer="rint")).size)})

    def lsem_node():
        out = subprocess.check_output(["node", os.path.join(HERE, "js", "lsem_succ.js"), "12", "2"], text=True)
        js = np.array(json.loads(out), dtype=np.int64)
        py = fp.successor(12, 2.0, "lsem").astype(np.int64)
        return {"mismatch_node_vs_numpy": int((js != py).sum()), "states": int(py.size)}
    one({"map": "lsem", "alpha": 2.0, "w": 12, "check": "node_vs_numpy"}, lsem_node)

# ---------------------------------------------------------------- E1 / E2 / E5


def burn_iter(succ, burns):
    s = np.arange(succ.size, dtype=np.int64)
    at = 0
    for b in sorted(burns):
        for _ in range(b - at):
            s = succ[s]
        at = b
        yield b, succ[s]


def e1():
    done = done_hashes("E1")
    for w in WS:
        succ = fp.successor(w, R0)
        for burn, fs in burn_iter(succ, BURNS):
            for n in NS:
                cfg = {"map": "logistic", "r": R0, "w": w, "burn": burn, "n": n}
                if cfg_hash(cfg) in done:
                    continue
                t0 = time.time()
                write("E1", cfg, fp.cell(succ, w, n, fs, verify_rng=vrng(cfg)), t0)
    # 两种去重方法的交叉核对（预登记第 5 节）
    w, n = (16, 16) if QUICK else (20, 32)
    cfg = {"map": "logistic", "r": R0, "w": w, "burn": 0, "n": n, "method": "fp"}
    if cfg_hash(cfg) not in done:
        succ = fp.successor(w, R0)
        t0 = time.time()
        write("E1", cfg, fp.cell(succ, w, n, succ, layers=("byte", "perm"), method="fp", verify_rng=vrng(cfg)), t0)


def e2():
    done = done_hashes("E2")
    for w in (WS[:2] if QUICK else (12, 16, 20)):
        succ = fp.successor(w, R0)
        for n in range(2, (12 if QUICK else 64) + 1):
            cfg = {"map": "logistic", "r": R0, "w": w, "burn": 0, "n": n}
            if cfg_hash(cfg) in done:
                continue
            t0 = time.time()
            write("E2", cfg, fp.cell(succ, w, n, succ, layers=("perm",), verify_rng=vrng(cfg)), t0)


def e5():
    done = done_hashes("E5")
    for w in (WS[:2] if QUICK else (12, 16, 20)):
        succ_f = fp.successor(w, R0)
        succ_r = fp.successor(w, R0, quantizer="rint")
        for n in (8, 32):
            cfg = {"map": "logistic", "r": R0, "w": w, "burn": 0, "n": n, "factor": "quantizer", "value": "rint"}
            if cfg_hash(cfg) not in done:
                t0 = time.time()
                write("E5", cfg, fp.cell(succ_r, w, n, succ_r, verify_rng=vrng(cfg)), t0)
            cfg = {"map": "logistic", "r": R0, "w": w, "burn": 0, "n": n, "factor": "sort", "value": "quicksort"}
            if cfg_hash(cfg) not in done:
                t0 = time.time()
                write("E5", cfg, fp.cell(succ_f, w, n, succ_f, layers=("perm",), sort_kind="quicksort",
                                         verify_rng=vrng(cfg), extra_tie_stats=True), t0)

# ---------------------------------------------------------------- E3


E3_MAPS = [("logistic", 3.99), ("logistic", 4.0), ("sawtooth3", None), ("lsem", 2.0)]


def codes_summary(codes: np.ndarray, n: int) -> dict:
    d = {"N": int(codes.size)}
    if n <= 6:
        d["codes"] = [int(c) for c in codes]
    if n <= 8:
        miss = np.setdiff1d(fp.all_codes(n), codes)
        d["missing_count"] = int(miss.size)
        if miss.size <= 500:
            d["missing_codes"] = [int(c) for c in miss]
    return d


def e3():
    done = done_hashes("E3")
    nmax = 8 if QUICK else 12
    for name, p in E3_MAPS:
        for w in WS:
            cfg = {"part": "fixed", "map": name, "param": p, "w": w}
            if cfg_hash(cfg) in done:
                continue
            t0 = time.time()
            succ = fp.successor(w, p, name)
            u = np.unique(succ)
            res = {"image": int(u.size)}
            for n in range(3, nmax + 1):
                res[str(n)] = codes_summary(np.unique(fp.pattern_code(fp.obs_rows(succ, u, n))), n)
            write("E3", cfg, res, t0)
    T = 5000 if QUICK else 100_000
    K = 50 if QUICK else 2000
    for name, p in E3_MAPS:
        top = min(nmax, 10) if name == "lsem" else nmax
        for seed in F64_SEEDS:
            cfg = {"part": "binary64", "map": name, "param": p, "seed": seed, "orbits": K, "T": T, "burn": 1000,
                   "n_max": top}
            if cfg_hash(cfg) in done:
                continue
            t0 = time.time()
            x0 = np.random.default_rng(seed).random(K)
            sets = fp.f64_pattern_sets(name, p, x0, T, ns=range(3, top + 1))
            os.makedirs(os.path.join(REC, "E3_sets"), exist_ok=True)
            np.savez_compressed(os.path.join(REC, "E3_sets", f"{name}_{p}_{seed}.npz"),
                                **{str(n): s for n, s in sets.items()})
            write("E3", cfg, {str(n): codes_summary(s, n) for n, s in sets.items()}, t0)
    for r in (3.99, 4.0):
        cfg = {"part": "htop", "map": "logistic", "param": r, "method": "kneading determinant", "K": 200,
               "digits": 400}
        if cfg_hash(cfg) not in done:
            t0 = time.time()
            h = kneading.htop(r)
            write("E3", cfg, {"htop": h, "htop_over_ln2": h / math.log(2)}, t0)

# ---------------------------------------------------------------- E4


def e4():
    done = done_hashes("E4")
    plan = [(12, (4, 5)), (16, (4,))] if QUICK else [(12, (8, 10, 12)), (16, (8, 10))]
    for w, ks in plan:
        for k in ks:
            rs = [float(r) for r in fp.r_grid(fp.grid_indices(k))]
            for n in ((8, 16) if QUICK else (8, 16, 32, 64)):
                for layer in ("state", "byte", "perm"):
                    if layer == "state" and n != 8:
                        continue            # state 层与 n 无关
                    cfg = {"map": "logistic", "w": w, "grid": k, "n": n, "layer": layer, "burn": 0}
                    if cfg_hash(cfg) in done:
                        continue
                    t0 = time.time()
                    write("E4", cfg, fp.joint_cell(w, rs, n, layer, verify_rng=vrng(cfg), tmpdir=REC), t0)


if __name__ == "__main__":
    STEPS = {"E0": e0, "E1": e1, "E2": e2, "E3": e3, "E4": e4, "E5": e5}
    names = list(STEPS) if sys.argv[1] == "ALL" else [sys.argv[1]]
    print("env", json.dumps(ENV), flush=True)
    for nm in names:
        print(f"==== {nm} start {time.strftime('%H:%M:%S')}", flush=True)
        STEPS[nm]()
