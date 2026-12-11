"""WP3 恢复—预测差异诊断（事后分析，2026-11-15）。

只读 WP3 正式记录与代码，不重跑恢复（--intervals 模式除外，见下）。对每个样本：
  1. 由记录中的 seed 用 WP3 challenger.generate 重建真值（x₀、观测起点 x₁、下一段置换），
     并核对重建的下一段置换与 score._next_segment 的口径一致；
  2. 从真值 x₁ 与恢复值 v 各迭代 L = (1 + S)·n 步，比较：
       ulp0      v 与 x₁ 的 ulp 距离（两者都在 (0,1) 内，按 int64 位模式相减）
       merge_t   两条轨道首次逐位相等的步号（之后必然永远相等）；未合并为 None
       seg_ok    第 1…S 段（每段 n 个值）的排序置换是否完全相同
       k_seg1    第 1 段的连续一致步数（应与记录 k_perm 相同，作为口径核对）
       maxdiff   各段内 |V − T| 的最大值
  3. 真值轨道在前 L 步内是否出现重复值（周期/退化）。
--intervals：对指定格重跑 WP3 recover_full（参数与正式运行相同），取回区间端点，
  计算 x₁ 到区间的 ulp 距离，检验“M2 成功而 M1 失败是舍入边界造成”这一假说。

用法：python diag_wp3.py --out out/            # 全部 24 格
      python diag_wp3.py --intervals logistic 3.99 64 --out out/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WP3 = os.path.normpath(os.path.join(HERE, "..", "..", "..", "wp3"))
sys.path.insert(0, WP3)
import challenger as C  # noqa: E402
import recover as R  # noqa: E402
import run_w2  # noqa: E402

S_SEGMENTS = 8


def bits(x: float) -> int:
    return int(np.array([x], dtype=np.float64).view(np.int64)[0])


def ulp_dist(a: float, b: float) -> int:
    return abs(bits(a) - bits(b))


def orbit_from(x: float, L: int, map_name: str, param) -> np.ndarray:
    """out[0] = x，out[t] = f^t(x)，与 WP3 binary64 迭代逐位一致。"""
    out = np.empty(L)
    v = float(x)
    for t in range(L):
        out[t] = v
        v = float(C.step_binary64(v, map_name, param))
    return out


def consec(a: np.ndarray, b: np.ndarray) -> int:
    k = 0
    for u, w in zip(a, b):
        if u != w:
            break
        k += 1
    return k


def cell_files():
    for p in sorted(os.listdir(os.path.join(WP3, "records_w2"))):
        if p.endswith(".jsonl"):
            yield os.path.join(WP3, "records_w2", p)


def load(path):
    with open(path) as fh:
        rows = [json.loads(l) for l in fh if l.strip()]
    return rows[0], rows[1:]


def diag_cell(path: str, out_dir: str) -> dict:
    head, rows = load(path)
    m, p, n = head["map"], head["param"], head["n"]
    cfg = C.Config(map=m, n=n, param=p)
    L = (1 + S_SEGMENTS) * n
    recs = []
    for r in rows:
        chal, sealed = C.generate(r["seed"], cfg)
        x1 = float(sealed.first_obs)
        T = orbit_from(x1, L, m, p)
        # 口径核对：真值第 1 段排序 = sealed.next_perm
        assert np.array_equal(C.sort_permutation(T[n:2 * n]), sealed.next_perm)
        assert np.array_equal(C.sort_permutation(T[:n]), chal.perm)
        rec = {"i": r["i"], "seed": r["seed"], "exact": r["exact"], "m1": r["m1"], "m2": r["m2"],
               "k_perm": r["k_perm"], "m3_16": r["k_perm"] >= 16, "x1": x1,
               "periodic_L": bool(len(np.unique(T)) < L)}
        v = r["value"]
        if v is None:
            rec.update({"value": None})
            recs.append(rec)
            continue
        V = orbit_from(v, L, m, p)
        eq = np.nonzero(V == T)[0]
        merge_t = int(eq[0]) if eq.size else None
        if merge_t is not None:
            assert np.array_equal(V[merge_t:], T[merge_t:])
        seg_ok, maxdiff = [], []
        for s in range(1, S_SEGMENTS + 1):
            a, b = V[s * n:(s + 1) * n], T[s * n:(s + 1) * n]
            seg_ok.append(bool(np.array_equal(C.sort_permutation(a), C.sort_permutation(b))))
            maxdiff.append(float(np.max(np.abs(a - b))))
        k_seg1 = consec(C.sort_permutation(V[n:2 * n]), C.sort_permutation(T[n:2 * n]))
        obs_ok = bool(np.array_equal(C.sort_permutation(V[:n]), chal.perm))
        # 口径核对：记录的 k_perm 只在 M2 成功时计算，否则记 0
        assert r["k_perm"] == (k_seg1 if r["m2"] else 0), (path, r["i"], r["k_perm"], k_seg1)
        assert obs_ok == r["m2"]
        lead = 0
        for ok in seg_ok:
            if not ok:
                break
            lead += 1
        rec.update({"value": v, "ulp0": ulp_dist(v, x1), "merge_t": merge_t, "k_seg1": k_seg1,
                    "seg_ok": seg_ok, "lead_segments": lead, "maxdiff": maxdiff,
                    "diff_obs_max": float(np.max(np.abs(V[:n] - T[:n])))})
        recs.append(rec)
    name = os.path.basename(path).replace(".jsonl", "")
    with open(os.path.join(out_dir, f"{name}.jsonl"), "w") as fh:
        for rec in recs:
            fh.write(json.dumps(rec) + "\n")
    return {"cell": name, "map": m, "param": p, "n": n, "samples": len(recs)}


def interval_check(map_name: str, param, n: int, out_dir: str) -> None:
    """重跑 recover_full（同参数），取区间端点，检验舍入边界假说。"""
    tag = "none" if param is None else str(param)
    head, rows = load(os.path.join(WP3, "records_w2", f"{map_name}_{tag}_n{n}.jsonl"))
    cfg = C.Config(map=map_name, n=n, param=param)
    pub = cfg.public()
    q = np.zeros(1) if map_name == "sawtooth3" else R.invariant_quantiles(C.Config(map=map_name, n=64, param=param).public())
    out = []
    for r in rows:
        chal, sealed = C.generate(r["seed"], cfg)
        res = R.recover_full(chal.perm, pub, q, run_w2.MAX_UNCERTAIN, run_w2.MAX_FLIPS)
        v = res["value"]
        same = (v is None and r["value"] is None) or (np.isnan(v) and r["value"] is None) or (v == r["value"])
        iv = res["interval"]
        x1 = float(sealed.first_obs)
        rec = {"i": r["i"], "m1": r["m1"], "m2": r["m2"], "exact": r["exact"], "reproduced": bool(same)}
        if iv is not None:
            lo, hi = float(iv[0]), float(iv[1])
            inside = lo <= x1 <= hi
            d = 0 if inside else (ulp_dist(x1, lo) if x1 < lo else ulp_dist(x1, hi))
            rec.update({"lo": lo, "hi": hi, "x1": x1, "inside": inside, "ulp_outside": d,
                        "width_ulp": ulp_dist(lo, hi),
                        "v_inside": (None if not np.isfinite(v) else bool(lo <= v <= hi)),
                        "v_ulp_from_x1": (None if not np.isfinite(v) else ulp_dist(v, x1))})
        out.append(rec)
    with open(os.path.join(out_dir, f"intervals_{map_name}_{tag}_n{n}.jsonl"), "w") as fh:
        for rec in out:
            fh.write(json.dumps(rec) + "\n")


def code_hashes() -> dict:
    files = [os.path.join(WP3, f) for f in ("challenger.py", "recover.py", "score.py", "run_w2.py")]
    files.append(os.path.abspath(__file__))
    return {os.path.basename(f): hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files}


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    ap.add_argument("--intervals", nargs=3, default=None)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    meta = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "code": code_hashes(),
            "segments": S_SEGMENTS, "note": "事后诊断；只读 WP3 正式记录，不改变预登记性质"}
    if a.intervals:
        m, p, n = a.intervals
        p = None if p == "none" else float(p)
        interval_check(m, p, int(n), a.out)
        meta["intervals"] = a.intervals
    else:
        meta["cells"] = [diag_cell(f, a.out) for f in cell_files()]
    meta["seconds"] = round(time.time() - t0, 1)
    tag = "intervals_" + "_".join(a.intervals) if a.intervals else "cells"
    with open(os.path.join(a.out, f"meta_{tag}.json"), "w") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    print(json.dumps({"seconds": meta["seconds"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
