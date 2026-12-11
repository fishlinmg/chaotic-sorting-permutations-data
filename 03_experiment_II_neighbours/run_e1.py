"""E1 正式运行（预登记_E1.md 定稿 v1）。单进程。

输出 records/float_<映射编号>_p<p>.jsonl 与 records/fixed_<映射编号>_w<w>.jsonl，
首行为记录头（代码 SHA-256、预登记摘要、环境），其后每个真值一行。已完成的文件跳过。
用法：python run_e1.py [--truths 200] [--out records]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from fractions import Fraction as F

import numpy as np

import e1lib as E

HERE = os.path.dirname(os.path.abspath(__file__))


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def header(kind, extra):
    return {"kind": "header", "experiment": "E1", "type": kind, **extra,
            "prereg_sha256": sha(os.path.join(HERE, "预登记_E1.md")),
            "code": {f: sha(os.path.join(HERE, f)) for f in ("e1lib.py", "run_e1.py")},
            "python": sys.version.split()[0], "numpy": np.__version__,
            "host": platform.node(), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}


def hexv(v) -> str:
    return float(v).hex()


def run_float(map_id, name, param, p, n_truth, path):
    A = E.Arith(name, param, p)
    with open(path + ".tmp", "w") as fh:
        fh.write(json.dumps(header("float", {"map": name, "param": param, "p": p, "n_truth": n_truth})) + "\n")
        for i in range(n_truth):
            x0, u = E.truth_x0(map_id, i)
            x1 = A.step(A.coerce(x0))
            truth = E.orbit(A.step, x1, E.T_MAX)
            for v in truth:
                if v != 0:
                    assert (v if A.native else F(v)) > 0
            nbs = []
            # 可表示步数控制
            for k in E.K_LEVELS:
                for sign in (+1, -1):
                    m = E.move_k(F(x1), k, sign, p)
                    rec = {"control": "k", "level": k, "sign": sign}
                    if m is None:
                        rec["skipped"] = True
                    else:
                        v1 = float(m) if A.native else m
                        nb, j = E.neighbour_orbit(A.step, v1, truth)
                        rec.update({"start": hexv(v1), **E.measure(truth, nb, j, A)})
                    nbs.append(rec)
            # 绝对距离控制
            for li, e in enumerate(E.DELTA_EXP):
                for q in range(8):
                    sign = +1 if q < 4 else -1
                    d = F(1, 1 << e) * (1 + F(float(u[li * 8 + q])))
                    target = F(x1) + sign * d
                    rec = {"control": "delta", "level": e, "sign": sign, "u_index": li * 8 + q}
                    if not (0 < target < 1):
                        rec["skipped"] = True
                        nbs.append(rec)
                        continue
                    v1q = E.round_p(target, p)
                    v1 = float(v1q) if A.native else v1q
                    if v1 == x1:
                        rec["start_equal"] = True
                    else:
                        nb, j = E.neighbour_orbit(A.step, v1, truth)
                        rec.update({"start": hexv(v1), "start_equal": False, **E.measure(truth, nb, j, A)})
                    nbs.append(rec)
            fh.write(json.dumps({"i": i, "x0": x0.hex(), "x1": hexv(x1),
                                 "truth_absorb": any(v in (0, 1) for v in truth),
                                 "truth_repeat": len(set(truth)) < len(truth),
                                 "neighbours": nbs}) + "\n")
            fh.flush()
    os.replace(path + ".tmp", path)


def run_fixed(map_id, name, param, w, n_truth, path):
    X = E.Fixed(name, param, w)
    M = X.M
    with open(path + ".tmp", "w") as fh:
        fh.write(json.dumps(header("fixed", {"map": name, "param": param, "w": w, "n_truth": n_truth})) + "\n")
        for i in range(n_truth):
            x0, _ = E.truth_x0(map_id, i)
            s0 = min(int(x0 * M), M - 1)
            s1 = X.step(s0)
            truth = E.orbit(X.step, s1, E.T_MAX)
            nbs = []
            for k in E.K_LEVELS:
                for sign in (+1, -1):
                    t = s1 + sign * k
                    rec = {"control": "k", "level": k, "sign": sign}
                    if not (0 <= t < M):
                        rec["skipped"] = True
                    else:
                        nb, j = E.neighbour_orbit(X.step, t, truth)
                        m = E.measure(truth, nb, j, X)
                        m["absorb"] = any(v in (0, M - 1) for v in truth) or any(v in (0, M - 1) for v in nb)
                        rec.update({"start": t, **m})
                    nbs.append(rec)
            fh.write(json.dumps({"i": i, "x0": x0.hex(), "s1": s1,
                                 "truth_repeat": len(set(truth)) < len(truth), "neighbours": nbs}) + "\n")
            fh.flush()
    os.replace(path + ".tmp", path)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--truths", type=int, default=E.N_TRUTH)
    ap.add_argument("--out", default=os.path.join(HERE, "records"))
    ap.add_argument("--only", default=None, help="float 或 fixed，只用于冒烟检查")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    for map_id, (name, param) in enumerate(E.MAPS):
        if a.only in (None, "fixed"):
            for w in E.FIXED_W:
                path = os.path.join(a.out, f"fixed_{map_id}_w{w}.jsonl")
                if not os.path.exists(path):
                    run_fixed(map_id, name, param, w, a.truths, path)
                    print(time.strftime("%H:%M:%S"), "done", path, round(time.time() - t0, 1), flush=True)
        if a.only in (None, "float"):
            for p in E.PRECISIONS:
                path = os.path.join(a.out, f"float_{map_id}_p{p}.jsonl")
                if not os.path.exists(path):
                    run_float(map_id, name, param, p, a.truths, path)
                    print(time.strftime("%H:%M:%S"), "done", path, round(time.time() - t0, 1), flush=True)
    print("ALL DONE", round(time.time() - t0, 1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
