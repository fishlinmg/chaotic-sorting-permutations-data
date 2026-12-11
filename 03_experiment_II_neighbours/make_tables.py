"""由 records/ 生成 tables/E1_表格.md 与 tables/判定.json（预登记_E1.md §5、§6）。不手改表格。

口径说明（写于运行完成之前、看结果之前）：
- 合并率的分母为该格全部未跳过的邻点；δ 控制下“量化后起点相同”的邻点不算合并，但计入分母，另列其比例。
  同时给出排除起点相同后的合并率，供参考。
- “合并（≤ n）”指 merge_t ≤ n。
- E1-P2 预登记未写明按映射还是合并判定：本脚本按映射分别判定，另给合并判定；任一口径被推翻都照实列出。
- E1-P4 按全部浮点精度与映射合并判定，另列分层结果。
"""
from __future__ import annotations

import glob
import json
import math
import os
import statistics as st
from collections import defaultdict

import e1lib as E

HERE = os.path.dirname(os.path.abspath(__file__))
REC = os.path.join(HERE, "records")
OUT = os.path.join(HERE, "tables")
MAPNAME = {0: "Logistic 3.99", 1: "Logistic 4", 2: "Tent 0.4", 3: "锯齿 3x"}


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fmt(k, n):
    if n == 0:
        return "—"
    lo, hi = wilson(k, n)
    return f"{k}/{n}（{100*k/n:.1f}%，[{100*lo:.1f}, {100*hi:.1f}]）"


def load(kind):
    data = {}
    for f in sorted(glob.glob(os.path.join(REC, f"{kind}_*.jsonl"))):
        base = os.path.basename(f)[:-6]
        _, mid, prec = base.split("_")
        with open(f) as fh:
            rows = [json.loads(l) for l in fh if l.strip()]
        data[(int(mid), int(prec[1:]))] = (rows[0], rows[1:])
    return data


def neighbours(rows):
    for r in rows:
        for nb in r["neighbours"]:
            if not nb.get("skipped"):
                yield nb


def merged(nb, n):
    return nb.get("merge_t") is not None and nb["merge_t"] <= n


def main():
    os.makedirs(OUT, exist_ok=True)
    fl, fx = load("float"), load("fixed")
    lines = ["# E1 表格（由 make_tables.py 从 records/ 生成，勿手改）", ""]
    verdict = {}

    # ---------- 1. 合并率 ----------
    lines += ["## 1. 浮点约定 A：合并率 P(merge_t ≤ n)", "",
              "分母为未跳过的全部邻点；δ 控制下“起点相同”计入分母、不算合并，其比例另列。", ""]
    for n in E.N_WINDOWS:
        lines += [f"### n = {n}", "", "| 映射 | 控制 | 级别 | " + " | ".join(f"p = {p}" for p in E.PRECISIONS) + " |",
                  "|---|---|---|" + "---|" * len(E.PRECISIONS)]
        for mid in range(len(E.MAPS)):
            for ctrl, levels in (("k", E.K_LEVELS), ("delta", E.DELTA_EXP)):
                for lv in levels:
                    cells = []
                    for p in E.PRECISIONS:
                        nbs = [x for x in neighbours(fl[(mid, p)][1]) if x["control"] == ctrl and x["level"] == lv]
                        k = sum(merged(x, n) for x in nbs)
                        se = sum(bool(x.get("start_equal")) for x in nbs)
                        s = fmt(k, len(nbs)) + (f"；起点相同 {se}" if ctrl == "delta" else "")
                        cells.append(s)
                    lab = f"k = {lv}" if ctrl == "k" else f"δ = 2^-{lv}"
                    lines.append(f"| {MAPNAME[mid]} | {ctrl} | {lab} | " + " | ".join(cells) + " |")
        lines.append("")

    # ---------- 2. 定点 ----------
    lines += ["## 2. 定点约定 B：合并率 P(merge_t ≤ n)（与 A 不可直接比较）", "",
              "| 映射 | k | n | " + " | ".join(f"w = {w}" for w in E.FIXED_W) + " |", "|---|---|---|" + "---|" * len(E.FIXED_W)]
    for mid in range(len(E.MAPS)):
        for k in E.K_LEVELS:
            for n in E.N_WINDOWS:
                cells = []
                for w in E.FIXED_W:
                    nbs = [x for x in neighbours(fx[(mid, w)][1]) if x["level"] == k]
                    cells.append(fmt(sum(merged(x, n) for x in nbs), len(nbs)))
                lines.append(f"| {MAPNAME[mid]} | {k} | {n} | " + " | ".join(cells) + " |")
    lines.append("")

    # ---------- 3. merge_t 分布与合并前分组 ----------
    lines += ["## 3. 合并步 merge_t 与合并前分组（浮点 A，全部合并样本，T_max = 256）", "",
              "| 映射 | p | 合并数 | merge_t 中位数 | 90% 分位 | 同分支 | 跨分支 | 理想一步像相同 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for mid in range(len(E.MAPS)):
        for p in E.PRECISIONS:
            ms = [x for x in neighbours(fl[(mid, p)][1]) if x.get("merge_t") is not None]
            if not ms:
                lines.append(f"| {MAPNAME[mid]} | {p} | 0 | — | — | — | — | — |")
                continue
            ts = sorted(x["merge_t"] for x in ms)
            q90 = ts[min(len(ts) - 1, int(0.9 * len(ts)))]
            same = sum(x["pre_same_branch"] for x in ms)
            ideal = sum(x["pre_ideal_equal"] for x in ms)
            lines.append(f"| {MAPNAME[mid]} | {p} | {len(ms)} | {st.median(ts):g} | {q90} | {same} | {len(ms)-same} | {ideal} |")
    lines.append("")

    # ---------- 4. 与排序观测的关系（Q2） ----------
    lines += ["## 4. 合并与排序观测（浮点 A，全部控制与级别合并）", "",
              "| 映射 | p | n | 观测相容的邻点中合并的比例 | 合并（≤ n）邻点中下一段全匹配 | 观测相容但未合并：下一段前 16 个元素匹配 |",
              "|---|---:|---:|---|---|---|"]
    p4 = defaultdict(lambda: [0, 0])
    p3_bad = 0
    for mid in range(len(E.MAPS)):
        for p in E.PRECISIONS:
            nbs = [x for x in neighbours(fl[(mid, p)][1]) if not x.get("start_equal")]
            for n in E.N_WINDOWS:
                comp = [x for x in nbs if x[f"obs{n}"]]
                cm = sum(merged(x, n) for x in comp)
                mg = [x for x in nbs if merged(x, n)]
                mn = sum(x[f"next{n}"] for x in mg)
                p3_bad += len(mg) - mn
                cu = [x for x in comp if not merged(x, n)]
                cu16 = sum(x[f"next16_{n}"] for x in cu)
                if n == 64:
                    p4["all"][0] += cu16; p4["all"][1] += len(cu)
                    p4[(mid, p)] = [cu16, len(cu)]
                lines.append(f"| {MAPNAME[mid]} | {p} | {n} | {fmt(cm, len(comp))} | {fmt(mn, len(mg))} | {fmt(cu16, len(cu))} |")
    lines.append("")

    # ---------- 5. 预期判定 ----------
    # E1-P1
    p1 = {}
    for mid in range(len(E.MAPS)):
        for p in E.PRECISIONS:
            nbs = [x for x in neighbours(fl[(mid, p)][1]) if x["control"] == "k" and x["level"] == 1]
            p1[f"{MAPNAME[mid]} p={p}"] = (sum(merged(x, 64) for x in nbs), len(nbs))
    verdict["E1-P1"] = "推翻" if any(k == 0 for k, _ in p1.values()) else "支持"
    # E1-P2
    def rate(mid, p, excl=False):
        nbs = [x for x in neighbours(fl[(mid, p)][1]) if x["control"] == "delta" and x["level"] == 40]
        if excl:
            nbs = [x for x in nbs if not x.get("start_equal")]
        k = sum(merged(x, 64) for x in nbs)
        return k, len(nbs)
    p2 = {}
    for mid in range(len(E.MAPS)):
        a, b = rate(mid, 24), rate(mid, 53)
        ra = a[0] / a[1] if a[1] else float("nan")
        rb = b[0] / b[1] if b[1] else float("nan")
        p2[MAPNAME[mid]] = {"p24": a, "p53": b, "verdict": "推翻" if not (ra > rb) else "支持",
                           "p24_excl_start_equal": rate(mid, 24, True)}
    pooled24 = [sum(rate(m, 24)[i] for m in range(len(E.MAPS))) for i in (0, 1)]
    pooled53 = [sum(rate(m, 53)[i] for m in range(len(E.MAPS))) for i in (0, 1)]
    verdict["E1-P2"] = {"按映射": {k: v["verdict"] for k, v in p2.items()},
                        "合并": "推翻" if not (pooled24[0] / pooled24[1] > pooled53[0] / pooled53[1]) else "支持"}
    verdict["E1-P3"] = "支持" if p3_bad == 0 else f"推翻（{p3_bad} 例不匹配，按预登记停止排查）"
    k, n = p4["all"]
    r = k / n if n else float("nan")
    verdict["E1-P4"] = "支持" if r < 0.05 else ("推翻" if r >= 0.20 else "未定（5%–20%）")

    lines += ["## 5. 预期判定", "",
              f"- **E1-P1**（k = 1、n = 64，每种精度每个映射至少一个合并）：{verdict['E1-P1']}。" +
              "；".join(f"{a} {b[0]}/{b[1]}" for a, b in p1.items()),
              f"- **E1-P2**（δ = 2⁻⁴⁰、n = 64，p = 24 合并率 > p = 53）：按映射 {verdict['E1-P2']['按映射']}；合并判定 {verdict['E1-P2']['合并']}"
              f"（p = 24：{pooled24[0]}/{pooled24[1]}，p = 53：{pooled53[0]}/{pooled53[1]}）。" +
              "；".join(f"{m}：p24 {v['p24'][0]}/{v['p24'][1]}（排除起点相同 {v['p24_excl_start_equal'][0]}/{v['p24_excl_start_equal'][1]}），p53 {v['p53'][0]}/{v['p53'][1]}" for m, v in p2.items()),
              f"- **E1-P3**（合并 ≤ n 的邻点下一段全部匹配）：{verdict['E1-P3']}。",
              f"- **E1-P4**（n = 64，观测相容但未合并，下一段前 16 个元素匹配率 < 5%）：{verdict['E1-P4']}（{fmt(k, n)}）。", ""]

    # ---------- 6. 其他记录 ----------
    absorb = sum(sum(x.get("absorb", False) for x in neighbours(rows)) for _, rows in fl.values())
    trep = sum(sum(r["truth_repeat"] for r in rows) for _, rows in fl.values())
    skipped = sum(sum(bool(nb.get("skipped")) for r in rows for nb in r["neighbours"]) for _, rows in fl.values())
    lines += ["## 6. 其他计数", "", f"- 浮点 A：边界吸收的邻点 {absorb}；真值轨道在 256 步内出现重复的 {trep} 条；跳过的邻点 {skipped}。", ""]
    verdict["P2_detail"] = p2
    verdict["P1_detail"] = p1
    with open(os.path.join(OUT, "E1_表格.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    with open(os.path.join(OUT, "判定.json"), "w", encoding="utf-8") as fh:
        json.dump(verdict, fh, ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: v for k, v in verdict.items() if not k.endswith("detail")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
