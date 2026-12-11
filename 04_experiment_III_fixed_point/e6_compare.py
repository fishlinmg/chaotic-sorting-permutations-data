"""E6：比对 JavaScript 独立实现（records/E6_js.jsonl）与 Python 记录，结果写入 records/E6.jsonl。

用法：先 node --max-old-space-size=1500 js/independent.js > records/E6_js.jsonl，再 python e6_compare.py
整数与分位数要求完全相等；对数损失允许 1e-12 的浮点误差。
"""
import json
import os
import sys
import time

import fxperm as fp
import run_wp1 as rw

FIELDS = ["keys", "classes", "seed_median", "seed_p90", "class_median", "class_p90", "max_size"]


def norm(cfg):
    """配置键：数字统一转成浮点（JS 会把 4.0 输出成 4）。"""
    return json.dumps({k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
                       for k, v in cfg.items()}, sort_keys=True)


def load(name):
    p = os.path.join(rw.REC, name)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def cmp_stats(py, js, where, diffs):
    for f in FIELDS:
        if py[f] != js[f]:
            diffs.append(f"{where}.{f}: py={py[f]} js={js[f]}")
    if abs(py["log2_loss"] - js["log2_loss"]) > 1e-12:
        diffs.append(f"{where}.log2_loss: py={py['log2_loss']} js={js['log2_loss']}")


def main():
    js = load("E6_js.jsonl")
    py = {}
    for e in ("E1", "E3", "E4"):
        for r in load(f"{e}.jsonl"):
            py[(e, norm(r["config"]))] = r["result"]
    done = rw.done_hashes("E6")
    n_ok = n_bad = 0
    for row in js:
        part, cfg = row["part"], row["config"]
        key = (part, norm(cfg))
        ecfg = {"compares": part, **cfg}
        if rw.cfg_hash(ecfg) in done:
            continue
        t0 = time.time()
        diffs = []
        if key not in py:
            diffs.append("python 记录缺这一格")
        elif part == "E1":
            for L in ("state", "byte", "perm"):
                p, j = py[key][L], row["result"][L]
                cmp_stats(p, j, L, diffs)
                for f in ("shared_fraction", "split_pairs"):
                    if p["mirror"][f] != j["mirror"][f]:
                        diffs.append(f"{L}.mirror.{f}: py={p['mirror'][f]} js={j['mirror'][f]}")
                cmp_stats(p["mirror"]["stats_mod_mirror"], j["mirror"]["stats_mod_mirror"], f"{L}.mirror", diffs)
        elif part == "E4":
            p, j = py[key], row["result"]
            cmp_stats(p, j, cfg["layer"], diffs)
            cmp_stats(p["stats_mod_mirror"], j["mirror"]["stats_mod_mirror"], cfg["layer"] + ".mirror", diffs)
            if j["mirror"]["shared_fraction"] != 1.0:
                diffs.append(f"js 镜像同类比例 {j['mirror']['shared_fraction']} ≠ 1（Python 依赖对称性）")
            if cfg["layer"] != "state" and p["multi_r_classes"] != j["multi_r_classes"]:
                diffs.append(f"multi_r_classes: py={p['multi_r_classes']} js={j['multi_r_classes']}")
        elif part == "E3":
            for n in range(3, 13):
                if str(n) not in py[key]:
                    diffs.append(f"python 记录缺 n={n}")
                    continue
                p, j = py[key][str(n)], row["result"][str(n)]
                if p["N"] != j["N"]:
                    diffs.append(f"N_{n}: py={p['N']} js={j['N']}")
                if n <= 6:
                    pp = sorted(fp.decode_pattern(c, n) for c in p["codes"])
                    if pp != sorted(j["patterns"]):
                        diffs.append(f"n={n} 模式集合不同")
        ok = not diffs
        n_ok += ok
        n_bad += not ok
        rw.write("E6", ecfg, {"match": ok, "diffs": diffs[:50]}, t0)
    print(f"E6: {n_ok} 格一致，{n_bad} 格不一致")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
