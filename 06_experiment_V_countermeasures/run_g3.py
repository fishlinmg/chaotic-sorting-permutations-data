"""G3 代价（预登记_WP5.md §2.3、§3 G3）。

计时：每个 (对象, n) 21 次，第 1 次为冷启动；对象轮转交错执行。五个阶段：
  init   密钥派生/ChaCha20 实例化，或混沌预热
  gen    生成混沌值序列，或密钥流字节
  order  排序（稳定 argsort），或 Fisher–Yates 洗牌
  apply  对 n 字节 uint8 数组做 a[P]
  inv    求 P⁻¹ 并应用
混沌轨道与 Fisher–Yates 都用纯 Python 标量循环；逐元素变换（取低位、量化、异或）用 NumPy。
内存：--mem 模式下每个 (对象, n) 启动两个子进程，分别记录 ru_maxrss 与 tracemalloc 峰值。

用法：python run_g3.py [--reps 21] [--ns 4096] [--out records/G3]
     python run_g3.py --mem
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

import wp5lib as L  # noqa: E402
import wp5run as W  # noqa: E402

NS = (4096, 65_536, 262_144)
OBJECTS = ("B0", "H1_b10000", "H2_k8", "H3a", "H3b", "H4a", "H4b", "CFY", "CFY_rej")
SEED = 20261506
R_PARAM = 3.99
P_TENT = L.TENT_P
CODE_FILES = ["wp5lib.py", "wp5run.py", "run_g3.py"]
SPARE_WORDS = 64        # 拒绝采样版额外读取的 64 位字数


def inputs(n: int) -> dict:
    rng = np.random.default_rng([SEED, n])
    return {"x0": float(rng.random()), "z0": float(rng.random()),
            "K": int(rng.integers(0, 2 ** 32)), "img": rng.integers(0, 256, n, dtype=np.uint8)}


def _orbit(x: float, n: int, compose: bool) -> list[float]:
    r, p = R_PARAM, P_TENT
    out = [0.0] * n
    if compose:
        for i in range(n):
            x = r * x * (1.0 - x)
            x = x / p if x < p else (1.0 - x) / (1.0 - p)
            out[i] = x
    else:
        for i in range(n):
            x = r * x * (1.0 - x)
            out[i] = x
    return out


def _tent_orbit(z: float, n: int) -> list[float]:
    p = P_TENT
    out = [0.0] * n
    for i in range(n):
        z = z / p if z < p else (1.0 - z) / (1.0 - p)
        out[i] = z
    return out


def _burn(x: float, steps: int, compose: bool) -> float:
    r, p = R_PARAM, P_TENT
    for _ in range(steps):
        x = r * x * (1.0 - x)
        if compose:
            x = x / p if x < p else (1.0 - x) / (1.0 - p)
    return x


def run_once(obj: str, n: int, inp: dict) -> tuple[dict, np.ndarray]:
    """执行一次完整流程，返回各阶段耗时（纳秒）与置换（用于事后核对）。"""
    t = time.perf_counter_ns
    ts = {}
    if obj.startswith("CFY"):
        a = t()
        key = L.cfy_key(SEED, n)
        from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
        enc = Cipher(algorithms.ChaCha20(key, bytes(16)), mode=None).encryptor()
        b = t(); ts["init"] = b - a
        nwords = (n - 1) + (SPARE_WORDS if obj == "CFY_rej" else 0)
        ks = enc.update(bytes(8 * nwords))
        c = t(); ts["gen"] = c - b
        words = np.frombuffer(ks, dtype="<u8").tolist()
        P = L.fy_scalar(words, n) if obj == "CFY" else L.fy_scalar_rejection(words, n)
        P = np.asarray(P, dtype=np.int64)
        d = t(); ts["order"] = d - c
    else:
        compose = obj == "H3a"
        burn = 10_000 if obj == "H1_b10000" else 1000
        a = t()
        x = _burn(inp["x0"], burn, compose)
        z = _burn_tent(inp["z0"], burn) if obj in ("H3b", "H4b") else None
        b = t(); ts["init"] = b - a
        X = np.array(_orbit(x, n, compose))
        if obj == "H2_k8":
            Y = L.lowdec(X, 8)
        elif obj == "H3b":
            Y = np.fmod(X + np.array(_tent_orbit(z, n)), 1.0)
        elif obj == "H4a":
            Y = L.quant32(X) ^ np.uint64(inp["K"])
        elif obj == "H4b":
            Y = L.quant32(X) ^ L.quant32(np.array(_tent_orbit(z, n)))
        else:
            Y = X
        c = t(); ts["gen"] = c - b
        P = np.argsort(Y, kind="stable")
        d = t(); ts["order"] = d - c
    img = inp["img"]
    e = t()
    out = img[P]
    f = t(); ts["apply"] = f - e
    inv = np.empty_like(P)
    inv[P] = np.arange(n)
    back = out[inv]
    g = t(); ts["inv"] = g - f
    if not np.array_equal(back, img):
        raise RuntimeError(f"{obj} n={n}: 逆置换未还原")
    return ts, P


def _burn_tent(z: float, steps: int) -> float:
    p = P_TENT
    for _ in range(steps):
        z = z / p if z < p else (1.0 - z) / (1.0 - p)
    return z


def code() -> dict:
    return W.fingerprint([os.path.join(W.HERE, f) for f in CODE_FILES] + [W.locate("wp2", "wp2lib.py")])


def timing(ns, reps: int, out: str) -> None:
    os.makedirs(out, exist_ok=True)
    cfg = {"objects": list(OBJECTS), "ns": list(ns), "reps": reps, "seed": SEED,
           "order": "每轮按轮次号轮转对象顺序", "threads": os.environ.get("OMP_NUM_THREADS")}
    head = W.header("G3-time", cfg, code())
    path = os.path.join(out, "G3_time.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(head, ensure_ascii=False) + "\n")
        for n in ns:
            inp = inputs(n)
            perm_digest = {}
            for rep in range(reps):
                k = rep % len(OBJECTS)
                for obj in OBJECTS[k:] + OBJECTS[:k]:
                    ts, P = run_once(obj, n, inp)
                    dg = hashlib.sha256(P.tobytes()).hexdigest()[:16]
                    if perm_digest.setdefault(obj, dg) != dg:
                        raise RuntimeError(f"{obj} n={n}: 重复运行置换不同")
                    fh.write(json.dumps({"obj": obj, "n": n, "rep": rep, "cold": rep == 0,
                                         "ns": ts, "perm_sha16": dg}) + "\n")
                fh.flush()
            print(time.strftime("%H:%M:%S"), f"n={n} done", flush=True)


def mem_child(obj: str, n: int, mode: str) -> None:
    inp = inputs(n)
    if mode == "tracemalloc":
        import tracemalloc
        tracemalloc.start()
        run_once(obj, n, inp)
        print(json.dumps({"tracemalloc_peak_mb": tracemalloc.get_traced_memory()[1] / 2 ** 20}))
    else:
        before = W.maxrss_mb()
        run_once(obj, n, inp)
        print(json.dumps({"maxrss_before_mb": before, "maxrss_after_mb": W.maxrss_mb()}))


def memory(ns, out: str) -> None:
    os.makedirs(out, exist_ok=True)
    head = W.header("G3-mem", {"objects": list(OBJECTS), "ns": list(ns), "seed": SEED}, code())
    path = os.path.join(out, "G3_mem.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(head, ensure_ascii=False) + "\n")
        for n in ns:
            for obj in OBJECTS:
                rec = {"obj": obj, "n": n}
                for mode in ("maxrss", "tracemalloc"):
                    p = subprocess.run([sys.executable, "-B", __file__, "--child", obj, str(n), mode],
                                       capture_output=True, text=True, check=True)
                    rec.update(json.loads(p.stdout.strip().splitlines()[-1]))
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
        print(time.strftime("%H:%M:%S"), "mem done", flush=True)


def main(argv) -> int:
    if argv and argv[0] == "--child":
        mem_child(argv[1], int(argv[2]), argv[3])
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=21)
    ap.add_argument("--ns", nargs="*", type=int, default=list(NS))
    ap.add_argument("--mem", action="store_true")
    ap.add_argument("--out", default=os.path.join(W.HERE, "records", "G3"))
    a = ap.parse_args(argv)
    if a.mem:
        memory(a.ns, a.out)
    else:
        timing(a.ns, a.reps, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
