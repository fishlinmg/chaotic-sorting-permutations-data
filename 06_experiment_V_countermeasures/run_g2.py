"""G2 已有恢复方法的表现（预登记_WP5.md §3 G2）。

挑战者（本文件 challenge）生成第一段置换与真实的下一段置换；攻击者只调用 WP3 的
recover.recover_full(perm, 公开配置)；评分调用 WP3 的 score.downstream_steps，真值只在评分时读取。
WP3 文件只读导入，不修改。

每个 (组, n) 一个 JSONL：records/G2/<组名>_n<n>.jsonl，首行记录头，其后每行一个样本，可断点续跑。

用法：python run_g2.py [--jobs 3] [--groups B0 CFY] [--ns 32] [--limit 10] [--out records/G2]
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

import wp5lib as L
import wp5run as W

sys.path.insert(0, os.path.dirname(W.locate("wp3", "recover.py")))
import challenger as C  # noqa: E402  (WP3)
import recover as R  # noqa: E402  (WP3)
import score as S  # noqa: E402  (WP3)

NS = (32, 64, 128)
R_PARAM = 3.99
MAX_UNCERTAIN, MAX_FLIPS = 12, 6
# 组名 → (种类, 参数, 预热, 每格样本数, M1 是否适用)
GROUPS = {
    "B0":      ("base", None, 0, 500, True),
    "H1_b100": ("burn", 100, 0, 500, True),
    "H1_b1000": ("burn", 1000, 0, 500, True),
    "CFY":     ("cfy", None, 0, 250, False),
    "H2_k1":   ("lowdec", 1, 0, 250, False),
    "H2_k4":   ("lowdec", 4, 0, 250, False),
    "H3a":     ("compose", None, 0, 250, False),
    "H4a":     ("xorconst", None, 0, 250, False),
}
GROUP_INDEX = {g: i for i, g in enumerate(GROUPS)}
CODE_FILES = ["wp5lib.py", "wp5run.py", "run_g2.py"]


def code() -> dict:
    fp = W.fingerprint([os.path.join(W.HERE, f) for f in CODE_FILES] + [W.locate("wp2", "wp2lib.py")])
    fp.update({f"wp3/{f}": W.sha256_file(W.locate("wp3", f))
               for f in ("challenger.py", "recover.py", "score.py")})
    return fp


# ---------------------------------------------------------------- 挑战者


def sample_inputs(group: str, n: int, count: int):
    """B0/H1 与修补组共用同一批 x0（种子 20261504，配对）；额外随机量用 20261505。"""
    x0 = np.random.default_rng([20261504, n]).random(500)[:count]
    K32 = np.random.default_rng([20261505, GROUP_INDEX[group], n]).integers(0, 2 ** 32, count,
                                                                             dtype=np.uint64)
    return x0, K32


def challenge(group: str, n: int, i: int):
    """返回 (perm, sealed)；sealed 只交给评分。"""
    kind, param, burn, count, _ = GROUPS[group]
    if kind == "cfy":
        P = L.cfy_perms(20261505, n, 1, start=i, prefix=f"WP5/G2/n{n}", segments=2)
        first, nxt = P[0][0], P[1][0]
        sealed = C.Sealed(state=float("nan"), first_obs=float("nan"), map="logistic", param=R_PARAM,
                          next_perm=nxt, next_bytes=None)
        return first, sealed, False
    x0, K32 = sample_inputs(group, n, count)
    Y = L.sort_values(kind, param, x0[i:i + 1], np.array([R_PARAM]), 2 * n, burn=burn,
                      K32=K32[i:i + 1])[0]
    first, second = Y[:n], Y[n:]
    sealed = C.Sealed(state=float(x0[i]),
                      first_obs=float(Y[0]) if kind in ("base", "burn") else float("nan"),
                      map="logistic", param=R_PARAM,
                      next_perm=C.sort_permutation(second), next_bytes=None)
    ties = bool(len(np.unique(first)) < n or len(np.unique(second)) < n)
    return C.sort_permutation(first), sealed, ties


# ---------------------------------------------------------------- 攻击者与评分

_W: dict = {}


def _init() -> None:
    pub = C.Config(map="logistic", n=64, param=R_PARAM).public()
    _W["q"] = R.invariant_quantiles(pub)


def run_sample(task) -> dict:
    group, n, i = task
    _, _, _, _, m1_ok = GROUPS[group]
    perm, sealed, ties = challenge(group, n, i)
    pub = C.Config(map="logistic", n=n, param=R_PARAM).public()   # 攻击者所见：只有置换与公开配置
    t0 = time.time()
    r = R.recover_full(perm, pub, _W["q"], MAX_UNCERTAIN, MAX_FLIPS)
    elapsed = time.time() - t0
    iv = r["interval"]
    k_perm = S.downstream_steps(r["value"], pub, sealed, "perm") if r["perm_match"] else 0
    rec = {"i": i, "m2": bool(r["perm_match"]), "flips": int(r["flips"]),
           "value": float(r["value"]) if math.isfinite(r["value"]) else None,
           "interval_bits": None if iv is None else round(float(-np.log2(max(iv[1] - iv[0], 1e-323))), 2),
           "k_perm": int(k_perm), "ties": ties, "elapsed": round(elapsed, 3)}
    if m1_ok:
        rec["m1"] = bool(iv is not None and iv[0] <= sealed.first_obs <= iv[1])
        rec["exact"] = bool(r["perm_match"] and r["value"] == sealed.first_obs)
    else:
        rec["m1"] = None   # N/A：没有可评分的混沌初值，或攻击模型与生成器不符
        rec["exact"] = None
    return rec


def run_cell(group: str, n: int, out: str, pool, limit: int | None) -> None:
    kind, param, burn, count, m1_ok = GROUPS[group]
    count = min(count, limit) if limit else count
    cfg = {"group": group, "kind": kind, "param": param, "burn": burn, "n": n, "samples": count,
           "attacker": {"map": "logistic", "r": R_PARAM, "max_uncertain": MAX_UNCERTAIN,
                        "max_flips": MAX_FLIPS, "quantiles": "invariant_quantiles(m=400000, seed=0)"},
           "m1_applicable": m1_ok,
           "seeds": {"x0": [20261504, n], "extra": [20261505, GROUP_INDEX[group], n],
                     "cfy": {"seed": 20261505, "prefix": f"WP5/G2/n{n}"}}}
    head = W.header("G2", cfg, code())
    path = os.path.join(out, f"{group}_n{n}.jsonl")
    old, rows = W.load_jsonl(path)
    if old and old["config_hash"] == head["config_hash"]:
        done = {r["i"] for r in rows}
        mode = "a"
    else:
        done, mode = set(), "w"
    todo = [(group, n, i) for i in range(count) if i not in done]
    if not todo:
        print(f"skip {path}", flush=True)
        return
    with open(path, mode, encoding="utf-8") as fh:
        if mode == "w":
            fh.write(json.dumps(head, ensure_ascii=False) + "\n")
        for rec in pool.imap_unordered(run_sample, todo, chunksize=1):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
    print(time.strftime("%H:%M:%S"), f"done {path} ({count})", flush=True)


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--groups", nargs="*", default=list(GROUPS))
    ap.add_argument("--ns", nargs="*", type=int, default=list(NS))
    ap.add_argument("--limit", type=int, default=None, help="只用于冒烟检查")
    ap.add_argument("--out", default=os.path.join(W.HERE, "records", "G2"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    with mp.Pool(a.jobs, initializer=_init) as pool:
        for g in a.groups:
            for n in a.ns:
                run_cell(g, n, a.out, pool, a.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
