"""W3 / P4：参数未知时的恢复（r 从 10 点网格中抽取，攻击者搜索全网格）。

用法：python run_w3.py --samples 100 --jobs 12
记录：records_w3/<n>.jsonl，逐样本一行；配置头同上。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np

import challenger as C
import recover as R

BASE_SEED = 20261113
GRID = [round(3.90 + 0.01 * i, 2) for i in range(10)]   # 3.90 … 3.99
NS = [32, 64, 96, 128]
MAX_UNCERTAIN = 12
MAX_FLIPS = 6

HERE = pathlib.Path(__file__).resolve().parent
RECORDS = HERE / "records_w3"
_W: dict = {}


def sample_seed(n: int, i: int) -> int:
    key = f"WP3/W3/{n}/{i}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % (2**63)


def code_fingerprint() -> str:
    h = hashlib.sha256()
    for name in ("challenger.py", "recover.py", "score.py", "run_w3.py"):
        h.update((HERE / name).read_bytes())
    return h.hexdigest()


def _init() -> None:
    _W["q"] = {}


def _task(task) -> dict:
    n, i = task
    seed = sample_seed(n, i)
    rng = np.random.default_rng(seed)
    r_true = GRID[int(rng.integers(len(GRID)))]
    cfg = C.Config(map="logistic", n=n, param=r_true)
    chal, sealed = C.generate(seed, cfg)

    t0 = time.time()
    found, m1, flips = None, False, -1
    for r in GRID:
        if r not in _W["q"]:
            _W["q"][r] = R.invariant_quantiles(
                C.Config(map="logistic", n=64, param=r).public(), m=200_000)
        pub_r = C.Config(map="logistic", n=n, param=r).public()
        res = R.recover_full(chal.perm, pub_r, _W["q"][r], MAX_UNCERTAIN, MAX_FLIPS)
        if res["perm_match"]:
            found = r
            iv = res["interval"]
            m1 = bool(iv is not None and iv[0] <= float(sealed.first_obs) <= iv[1])
            flips = int(res["flips"])
            break
    return {
        "i": i, "seed": seed, "n": n, "r_true": r_true,
        "r_found": found, "m1": m1 and found == r_true,
        "m2": found is not None, "flips": flips,
        "elapsed": round(time.time() - t0, 3),
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--ns", nargs="*", type=int, default=None)
    args = ap.parse_args(argv)

    fp = code_fingerprint()
    ns = args.ns or NS
    RECORDS.mkdir(exist_ok=True)
    with mp.Pool(args.jobs, initializer=_init) as pool:
        for n in ns:
            path = RECORDS / f"n{n}.jsonl"
            path.write_text(json.dumps({
                "kind": "header", "map": "logistic", "n": n, "grid": GRID,
                "samples": args.samples, "seed_base": BASE_SEED,
                "code_fingerprint": fp, "max_uncertain": MAX_UNCERTAIN,
                "max_flips": MAX_FLIPS,
            }, ensure_ascii=False) + "\n", encoding="utf-8")
            tasks = [(n, i) for i in range(args.samples)]
            with path.open("a", encoding="utf-8") as fh:
                for rec in pool.imap(_task, tasks, chunksize=1):
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
            rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()[1:]]
            ok = sum(1 for r in rows if r["m1"])
            print(f"n={n}: M1 {ok}/{len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
