"""E1 事后稳健性分析（2026-11-16，依据 复审_20261116/最新进展_复审意见.md）。

不生成新轨道，只读 records/。不改动预登记输出（tables/E1_表格.md、tables/判定.json）。
输出 tables/事后_簇区间.md 与 tables/事后_簇区间.json。

1. 以真值 i 为簇的 percentile bootstrap 区间（比例 = 重抽样簇内合并数之和 / 邻点数之和），
   覆盖浮点约定 A 的全部 映射 × 精度 × 控制 × 级别 × n 格（B = 2000）。
2. 跨精度配对差：同一组重抽样的真值 i 同时用于各精度（B = 10000，种子 20261116 + 映射编号，
   与复审脚本一致），k = 1、4，n = 64。
3. δ 控制分解：起点量化相同率、不同起点的条件合并率、无条件事件率。
4. 去重：按（配置、真值、邻点起点）去重后的试验数。
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

import e1lib as E

HERE = os.path.dirname(os.path.abspath(__file__))
REC, OUT = os.path.join(HERE, "records"), os.path.join(HERE, "tables")
MAPNAME = {0: "Logistic 3.99", 1: "Logistic 4", 2: "Tent 0.4", 3: "锯齿 3x"}


def load():
    d = {}
    for f in sorted(glob.glob(os.path.join(REC, "float_*.jsonl"))):
        _, mid, p = os.path.basename(f)[:-6].split("_")
        with open(f) as fh:
            d[(int(mid), int(p[1:]))] = [json.loads(l) for l in fh][1:]
    return d


def per_truth(rows, ctrl, lv, n):
    """每个真值 i：（合并数，邻点数）。未跳过的邻点都计入；起点相同计入分母、不算合并（与预登记表一致）。"""
    m = np.zeros(len(rows)); t = np.zeros(len(rows))
    for j, r in enumerate(rows):
        for nb in r["neighbours"]:
            if nb.get("skipped") or nb["control"] != ctrl or nb["level"] != lv:
                continue
            t[j] += 1
            m[j] += nb.get("merge_t") is not None and nb["merge_t"] <= n
    return m, t


def boot_ratio(m, t, idx):
    mm, tt = m[idx].sum(axis=1), t[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return mm / tt


def main():
    d = load()
    os.makedirs(OUT, exist_ok=True)
    res = {"note": "事后稳健性分析；不改变预登记判定", "cells": [], "paired": [], "delta_decomp": [], "dedup": {}}
    lines = ["# E1 事后稳健性分析（勿与预登记表混用）", "",
             "以真值为簇的 percentile bootstrap；只读现有记录，不生成新轨道。依据：`../../复审_20261116/最新进展_复审意见.md`。", ""]

    # 1. 簇区间（n = 64，主表口径）
    rng = np.random.default_rng(20261116)
    nT = E.N_TRUTH
    idx = rng.integers(0, nT, size=(2000, nT))
    lines += ["## 1. 以真值为簇的 95% 区间（n = 64，B = 2000）", "",
              "| 映射 | 控制 | 级别 | " + " | ".join(f"p = {p}" for p in E.PRECISIONS) + " |",
              "|---|---|---|" + "---|" * len(E.PRECISIONS)]
    for mid in range(4):
        for ctrl, levels in (("k", E.K_LEVELS), ("delta", E.DELTA_EXP)):
            for lv in levels:
                cells = []
                for p in E.PRECISIONS:
                    for n in E.N_WINDOWS:
                        m, t = per_truth(d[(mid, p)], ctrl, lv, n)
                        b = boot_ratio(m, t, idx)
                        lo, hi = (np.nanpercentile(b, [2.5, 97.5]) if t.sum() else (np.nan, np.nan))
                        res["cells"].append({"map": mid, "p": p, "control": ctrl, "level": lv, "n": n,
                                             "merged": int(m.sum()), "trials": int(t.sum()), "ci": [float(lo), float(hi)]})
                        if n == 64:
                            cells.append(f"{int(m.sum())}/{int(t.sum())} [{100*lo:.1f}, {100*hi:.1f}]" if t.sum() else "—")
                lab = f"k = {lv}" if ctrl == "k" else f"δ = 2^-{lv}"
                lines.append(f"| {MAPNAME[mid]} | {ctrl} | {lab} | " + " | ".join(cells) + " |")
    lines.append("")

    # 2. 跨精度配对差
    lines += ["## 2. 跨精度配对差（n = 64，同一组重抽样真值，B = 10000，种子 20261116 + 映射编号）", "",
              "| 映射 | k | 比较 | 差（百分点） | 95% 区间 |", "|---|---:|---|---:|---|"]
    for mid in range(4):
        r2 = np.random.default_rng(20261116 + mid)
        idx2 = r2.integers(0, nT, size=(10000, nT))
        for k in (1, 4):
            base = {p: per_truth(d[(mid, p)], "k", k, 64) for p in E.PRECISIONS}
            for p in (32, 40, 53):
                diff_point = base[p][0].sum() / base[p][1].sum() - base[24][0].sum() / base[24][1].sum()
                b = boot_ratio(*base[p], idx2) - boot_ratio(*base[24], idx2)
                lo, hi = np.nanpercentile(b, [2.5, 97.5])
                res["paired"].append({"map": mid, "k": k, "p": p, "minus": 24, "diff": float(diff_point), "ci": [float(lo), float(hi)]})
                lines.append(f"| {MAPNAME[mid]} | {k} | p{p} − p24 | {100*diff_point:+.2f} | [{100*lo:+.2f}, {100*hi:+.2f}] |")
    lines += ["", "未作多重比较校正；区间跨 0 不表示等效。", ""]

    # 3. δ 控制分解（n = 64）
    lines += ["## 3. δ 控制分解（n = 64）", "",
              "| 映射 | δ | p | 起点量化相同 | 不同起点中合并 | 无条件（原规则） |", "|---|---|---:|---|---|---|"]
    for mid in range(4):
        for e in E.DELTA_EXP:
            for p in E.PRECISIONS:
                nbs = [nb for r in d[(mid, p)] for nb in r["neighbours"]
                       if nb["control"] == "delta" and nb["level"] == e and not nb.get("skipped")]
                se = sum(bool(nb.get("start_equal")) for nb in nbs)
                ds = [nb for nb in nbs if not nb.get("start_equal")]
                mg = sum(nb.get("merge_t") is not None and nb["merge_t"] <= 64 for nb in ds)
                res["delta_decomp"].append({"map": mid, "delta_exp": e, "p": p, "trials": len(nbs),
                                            "start_equal": se, "distinct": len(ds), "merged": mg})
                cond = f"{mg}/{len(ds)}" if ds else "0/0（无法估计）"
                lines.append(f"| {MAPNAME[mid]} | 2^-{e} | {p} | {se}/{len(nbs)} | {cond} | {mg}/{len(nbs)} |")
    lines.append("")

    # 4. 去重
    keys, trials = set(), 0
    for (mid, p), rows in d.items():
        for r in rows:
            for nb in r["neighbours"]:
                if nb.get("skipped") or nb.get("start_equal"):
                    continue
                trials += 1
                keys.add((mid, p, r["i"], nb["start"]))
    res["dedup"] = {"trials_distinct_start": trials, "unique_pairs": len(keys)}
    lines += ["## 4. 重复邻点", "", f"未跳过且起点不同的邻点试验 {trials} 条，按（配置、真值、邻点起点）去重后 {len(keys)} 对。"
              "主表比例按预设抽样分布（含重复）计算；去重会改变加权对象，不替换主结果。", ""]

    with open(os.path.join(OUT, "事后_簇区间.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    with open(os.path.join(OUT, "事后_簇区间.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print("ok")


if __name__ == "__main__":
    main()
