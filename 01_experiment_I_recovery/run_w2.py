"""W2 正式运行：按 W2_运行配置.md 固定配置跑批，逐样本写记录。

用法：
  python run_w2.py --samples 500
  python run_w2.py --samples 20 --maps logistic --ns 64     # 冒烟检查

每格一个 JSONL：首行配置头，其后每行一个样本。已完成的格子自动跳过。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np

import challenger as C
import recover as R
import score as S

BASE_SEED = 20261113
MAX_UNCERTAIN = 12
MAX_FLIPS = 6
MATRIX = [("logistic", 3.99), ("logistic", 4.0), ("tent", 0.4), ("sawtooth3", None)]
NS = [16, 32, 48, 64, 96, 128]

HERE = pathlib.Path(__file__).resolve().parent
RECORDS = HERE / "records_w2"

_W: dict = {}


def _worker_init(map_name: str, param) -> None:
    """每个进程准备一次：全局配置与不变分布样本（只依赖映射与参数）。"""
    cfg = C.Config(map=map_name, n=64, param=param)
    pub = cfg.public()
    q = (np.zeros(1) if map_name == "sawtooth3"
         else R.invariant_quantiles(pub))
    _W.update({"map": map_name, "param": param, "q": q, "cells": {}})


def _worker_task(task) -> dict:
    n, i = task
    cells = _W["cells"]
    if n not in cells:
        cfg = C.Config(map=_W["map"], n=n, param=_W["param"])
        cells[n] = (cfg, cfg.public())
    cfg, pub = cells[n]
    seed = sample_seed(_W["map"], _W["param"], n, i)
    chal, sealed = C.generate(seed, cfg)
    t0 = time.time()
    r = R.recover_full(chal.perm, pub, _W["q"], MAX_UNCERTAIN, MAX_FLIPS)
    iv = r["interval"]
    m1 = bool(iv is not None and iv[0] <= float(sealed.first_obs) <= iv[1])
    exact = bool(r["perm_match"] and r["value"] == float(sealed.first_obs))
    k_perm = (S.downstream_steps(r["value"], pub, sealed, "perm")
              if r["perm_match"] else 0)
    bits = None if iv is None else float(-np.log2(max(iv[1] - iv[0], 1e-323)))
    return {
        "i": i, "seed": seed, "m1": m1, "m2": bool(r["perm_match"]),
        "exact": exact, "flips": int(r["flips"]),
        "value": float(r["value"]) if math.isfinite(r["value"]) else None,
        "interval_bits": None if bits is None else round(bits, 2),
        "k_perm": int(k_perm), "elapsed": round(time.time() - t0, 3),
    }


def sample_seed(map_name: str, param, n: int, i: int) -> int:
    key = f"WP3/W2/{map_name}/{param}/{n}/{i}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % (2**63)


def code_fingerprint() -> str:
    h = hashlib.sha256()
    for name in ("challenger.py", "recover.py", "score.py"):
        h.update((HERE / name).read_bytes())
    return h.hexdigest()


def prereg_digest() -> tuple[str, list[str]]:
    main = hashlib.sha256((HERE / "预登记_WP3.md").read_bytes()).hexdigest()
    amd = []
    for p in ("预登记_WP3_修订1.md", "预登记_WP3_修订2.md"):
        if (HERE / p).exists():
            amd.append(hashlib.sha256((HERE / p).read_bytes()).hexdigest())
    return main, amd


def config_hash(map_name: str, param, n: int, samples: int, fingerprint: str) -> str:
    cfg = {"map": map_name, "param": param, "n": n, "samples": samples,
           "max_uncertain": MAX_UNCERTAIN, "max_flips": MAX_FLIPS,
           "code_fingerprint": fingerprint}
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def cell_path(map_name: str, param, n: int) -> pathlib.Path:
    tag = "none" if param is None else str(param)
    return RECORDS / f"{map_name}_{tag}_n{n}.jsonl"


def _load(path: pathlib.Path) -> tuple[dict | None, int]:
    """读出配置头与已完成样本数；末尾半行忽略。"""
    header, count = None, 0
    if not path.exists():
        return None, 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                break
            if rec.get("kind") == "header":
                header = rec
            elif "i" in rec:
                count += 1
    return header, count


def run_cell(map_name: str, param, n: int, samples: int, fp: str,
             prereg: str, amd: list[str], pool) -> int:
    path = cell_path(map_name, param, n)
    want = config_hash(map_name, param, n, samples, fp)
    header, done = _load(path)
    if header and header.get("config_hash") == want and done >= samples:
        print(f"skip {path.name} ({done}/{samples})", flush=True)
        return done

    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if header and header.get("config_hash") == want else "w"
    with path.open(mode, encoding="utf-8") as fh:
        if mode == "w":
            fh.write(json.dumps({
                "kind": "header", "map": map_name, "param": param, "n": n,
                "samples": samples, "seed_base": BASE_SEED, "prereg_sha": prereg,
                "amendments": amd, "code_fingerprint": fp,
                "max_uncertain": MAX_UNCERTAIN, "max_flips": MAX_FLIPS,
                "config_hash": want,
            }, ensure_ascii=False) + "\n")
            done = 0
        tasks = [(n, i) for i in range(done, samples)]
        for rec in pool.imap(_worker_task, tasks, chunksize=1):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
    print(f"done {path.name}: {samples}", flush=True)
    return samples


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=500)
    ap.add_argument("--maps", nargs="*", default=None,
                    help="限定的映射名，如 logistic tent sawtooth3")
    ap.add_argument("--ns", nargs="*", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args(argv)

    fp = code_fingerprint()
    prereg, amd = prereg_digest()
    maps = [m for m in MATRIX if args.maps is None or m[0] in args.maps]
    ns = args.ns or NS

    for map_name, param in maps:
        with mp.Pool(processes=args.jobs, initializer=_worker_init,
                     initargs=(map_name, param)) as pool:
            for n in ns:
                run_cell(map_name, param, n, args.samples, fp, prereg, amd, pool)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
