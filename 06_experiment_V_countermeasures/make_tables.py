"""由 records/ 生成 tables/WP5_表格.md 与 tables/判定.json（预登记_WP5.md §2、§4、§5）。

表格与判定只由本脚本生成；不手改。
"""
from __future__ import annotations

import glob
import json
import math
import os
import statistics as st
import sys
from statistics import NormalDist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wp5run as W  # noqa: E402

REC = os.environ.get("WP5_RECORDS", os.path.join(HERE, "records"))   # 只为冒烟检查可改
OUT = os.environ.get("WP5_TABLES", os.path.join(HERE, "tables"))
Z95 = NormalDist().inv_cdf(0.975)
N_PRIMARY = 12
ZB = NormalDist().inv_cdf(1 - 0.05 / N_PRIMARY / 2)
DISTS = ("D1", "D2", "D3", "Dstar")


def wilson(k: int, N: int, z: float = Z95) -> tuple[float, float]:
    if N == 0:
        return (float("nan"), float("nan"))
    p = k / N
    d = 1 + z * z / N
    c = (p + z * z / (2 * N)) / d
    h = z * math.sqrt(p * (1 - p) / N + z * z / (4 * N * N)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def acc_ci(kT, nT, kF, nF, z):
    tpr, fpr = kT / nT, kF / nF
    acc = (tpr + 1 - fpr) / 2
    se = math.sqrt((tpr * (1 - tpr) / nT + fpr * (1 - fpr) / nF) / 4)
    return acc, (acc - z * se, acc + z * se)


def f3(x):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def pct(k, N):
    return f"{k}/{N}（{100 * k / N:.1f}%）"


# ================================================================ G1


def load_g1():
    cells = {}
    for p in glob.glob(os.path.join(REC, "G1", "*.jsonl")):
        head, rows = W.load_jsonl(p)
        if head and rows:
            cells[(head["config"]["group"], head["config"]["n"])] = (head, rows[0])
    return cells


def g1(cells, verdicts, lines):
    if not cells:
        return
    ns = sorted({n for _, n in cells})
    groups = sorted({g for g, _ in cells if g >= 0})
    name = {g: cells[(g, ns[0])][0]["config"]["name"] for g in groups if (g, ns[0]) in cells}
    res = {}
    lines += ["## G1 置换统计", "",
              "阈值直接迁移 WP2 F0 记录。FPR 由同长度的 CFY 测试集（种子 20261503，2,000 个）估计。",
              f"“检出”= D\\* 正确率 95% 区间下界 > 0.5；n = 65,536 的主判定用 Bonferroni 区间（12 组，z = {ZB:.3f}）。", ""]
    # K1
    lines += ["### K1 区分器有效性（CFY 测试集 FPR）", "", "| n | " + " | ".join(DISTS) + " | 全部包含 0.01 |", "|---|" + "---|" * 5]
    k1 = {}
    for n in ns:
        if (-1, n) not in cells:
            continue
        dec = cells[(-1, n)][1]["dec"]
        row, ok = [], True
        for d in DISTS:
            k, N = dec[d].count("1"), len(dec[d])
            lo, hi = wilson(k, N)
            row.append(f"{k}/{N} [{lo:.4f}, {hi:.4f}]")
            ok &= lo <= 0.01 <= hi
        k1[n] = ok
        lines.append(f"| {n} | " + " | ".join(row) + f" | {'是' if ok else '**否**'} |")
    verdicts["K1"] = k1
    lines.append("")
    # 主表
    lines += ["### D\\* 结果", "",
              "| 组 | n | TPR | 正确率 | 优势 | 95% 区间 | 检出 | 含并列值样本 |", "|---|---:|---:|---:|---:|---|---|---:|"]
    for g in groups:
        for n in ns:
            if (g, n) not in cells or (-1, n) not in cells:
                continue
            pos = cells[(g, n)][1]["dec"]["Dstar"]
            neg = cells[(-1, n)][1]["dec"]["Dstar"]
            kT, nT, kF, nF = pos.count("1"), len(pos), neg.count("1"), len(neg)
            acc, ci = acc_ci(kT, nT, kF, nF, Z95)
            _, cib = acc_ci(kT, nT, kF, nF, ZB)
            det = ci[0] > 0.5
            detb = cib[0] > 0.5
            ties = cells[(g, n)][1]["ties"].count("1")
            res[(g, n)] = {"acc": acc, "ci": ci, "ci_bonf": cib, "detected": det, "detected_bonf": detb}
            mark = ("是" if det else "否") + (f"（Bonf：{'是' if detb else '否'}）" if n == 65_536 else "")
            lines.append(f"| {name.get(g, g)} | {n} | {kT / nT:.3f} | {acc:.4f} | {acc - 0.5:+.4f} | "
                         f"[{ci[0]:.4f}, {ci[1]:.4f}] | {mark} | {ties} |")
    lines.append("")
    # 描述：D1–D3
    lines += ["### D1–D3 正确率（描述）", "", "| 组 | n | D1 | D2 | D3 |", "|---|---:|---:|---:|---:|"]
    for g in groups:
        for n in ns:
            if (g, n) not in cells or (-1, n) not in cells:
                continue
            r = []
            for d in ("D1", "D2", "D3"):
                pos, neg = cells[(g, n)][1]["dec"][d], cells[(-1, n)][1]["dec"][d]
                acc, _ = acc_ci(pos.count("1"), len(pos), neg.count("1"), len(neg), Z95)
                r.append(f"{acc:.4f}")
            lines.append(f"| {name.get(g, g)} | {n} | " + " | ".join(r) + " |")
    lines.append("")
    # 事后描述：按 B0 同一样本是否含并列值（周期窗口导致的退化轨道）分开
    lines += ["### 事后描述：按退化样本分开的 D\\* TPR（不参与判定）", "",
              "本节写于看过上表之后，未经预登记。G1 各组配对（同一 n 下第 i 个样本共用 (x₀, r)），"
              "把 B0 中含并列值的样本（r 落入周期窗口，轨道周期性重复）记为“退化”，同一编号的样本在各组都按退化处理。"
              "FPR 仍取 CFY 测试集。", "",
              "| 组 | n | 退化样本 | 退化样本 TPR | 非退化样本 TPR | 非退化正确率 | 非退化 95% 区间 |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for g in groups:
        for n in ns:
            if (g, n) not in cells or (0, n) not in cells or (-1, n) not in cells:
                continue
            deg = cells[(0, n)][1]["ties"]
            pos = cells[(g, n)][1]["dec"]["Dstar"]
            neg = cells[(-1, n)][1]["dec"]["Dstar"]
            pd = [p for p, t in zip(pos, deg) if t == "1"]
            pn = [p for p, t in zip(pos, deg) if t == "0"]
            kT = pn.count("1")
            acc, ci = acc_ci(kT, len(pn), neg.count("1"), len(neg), Z95)
            tdeg = f"{pd.count('1') / len(pd):.3f}" if pd else "—"
            lines.append(f"| {name.get(g, g)} | {n} | {len(pd)} | {tdeg} | {kT / len(pn):.3f} | {acc:.4f} | "
                         f"[{ci[0]:.4f}, {ci[1]:.4f}] |")
    lines.append("")
    # K1 复查
    for p in sorted(glob.glob(os.path.join(REC, "K1_recheck_n*.json"))):
        with open(p, encoding="utf-8") as fh:
            rc = json.load(fh)
        n = rc["config"]["n"]
        ok = all(v["contains_0.01"] for v in rc["result"].values())
        lines += [f"K1 复查（n = {n}，种子 20261599，10,000 个 CFY 置换）：" + "；".join(
            f"{k} {v['count']}/{v['N']} [{v['wilson'][0]:.4f}, {v['wilson'][1]:.4f}]" for k, v in rc["result"].items())
            + f"。全部包含 0.01：{'是' if ok else '否'}。", ""]
        verdicts.setdefault("K1_recheck", {})[n] = ok
    # Q2–Q5
    def get(g, n):
        return res.get((g, n))
    q = {}
    a0, a1 = get(1, 1024), get(2, 1024)
    if a0 and a1:
        accs = [a0["acc"], a1["acc"]]
        q["Q2"] = "推翻" if min(accs) < 0.95 else ("支持" if min(accs) >= 0.99 else "未定")
    k1c, k1f = get(3, 1024), get(3, 65_536)
    if k1c and k1f:
        q["Q3"] = "推翻" if not k1f["detected_bonf"] else ("支持" if k1c["detected"] else "未定")
    k8 = get(6, 65_536)
    if k8:
        q["Q4"] = "推翻" if k8["detected_bonf"] else "支持"
    c3, c3f = get(8, 1024), get(8, 65_536)
    if c3 and c3f:
        q["Q5"] = "推翻" if not c3f["detected_bonf"] else ("支持" if c3["detected"] else "未定")
    verdicts.update(q)
    verdicts["G1_primary"] = {name.get(g, g): res[(g, 65_536)]["detected_bonf"]
                              for g in groups if (g, 65_536) in res}


# ================================================================ G2


def load_g2():
    cells = {}
    for p in glob.glob(os.path.join(REC, "G2", "*.jsonl")):
        head, rows = W.load_jsonl(p)
        if head:
            cells[(head["config"]["group"], head["config"]["n"])] = (head, sorted(rows, key=lambda r: r["i"]))
    return cells


def mcnemar_exact(b, c):
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m
    return min(1.0, 2 * tail)


def newcombe10(a, b, c, d):
    """配对比例差 p1 − p2 的 Newcombe 方法 10 区间；p1 = (a+b)/n，p2 = (a+c)/n。"""
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n)
    l2, u2 = wilson(a + c, n)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    phi = (a * d - b * c) / math.sqrt(den) if den else 0.0
    dlt = p1 - p2
    L = dlt - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    U = dlt + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return dlt, (L, U)


def g2(cells, verdicts, lines):
    if not cells:
        return
    order = ["B0", "H1_b100", "H1_b1000", "CFY", "H2_k1", "H2_k4", "H3a", "H4a"]
    lines += ["## G2 已有恢复方法（WP3 W2 方法直接迁移）", "",
              "攻击者假设 Logistic r = 3.99。M1 只对 B0/H1 适用；其他组记 N/A，不计入分母。"
              "M3 按 WP3 口径只在 M1 成功样本内取中位数；M3₁₆ 为全样本中下游步数 ≥ 16 的比例。", "",
              "| 组 | n | 样本 | M1 | M2 | 逐位相同 | M3 中位数（M1 成功内） | M3₁₆ | M3₁₆ 95% 区间 | 含并列值 | 耗时中位数（秒） |",
              "|---|---:|---:|---|---|---:|---:|---|---|---:|---:|"]
    m2_upper = {}
    for g in order:
        for n in sorted({n for gg, n in cells if gg == g}):
            head, rows = cells[(g, n)]
            N = len(rows)
            want = head["config"]["samples"]
            m1 = [r["m1"] for r in rows]
            m2 = sum(r["m2"] for r in rows)
            m3s = sum(r["k_perm"] >= 16 for r in rows)
            lo, hi = wilson(m3s, N)
            if g == "CFY":
                m2_upper[n] = wilson(m2, N)[1]
            if m1 and m1[0] is not None:
                k1 = sum(m1)
                m1s = pct(k1, N)
                ex = sum(r["exact"] for r in rows)
                ks = [r["k_perm"] for r in rows if r["m1"]]
                m3 = f"{st.median(ks):g}（{len(ks)} 条）" if ks else "—"
            else:
                m1s, ex, m3 = "N/A", "N/A", "N/A"
            done = "" if N == want else f"（{N}/{want}）"
            lines.append(f"| {g} | {n} | {N}{done} | {m1s} | {pct(m2, N)} | {ex} | {m3} | {pct(m3s, N)} | "
                         f"[{lo:.3f}, {hi:.3f}] | {sum(r['ties'] for r in rows)} | "
                         f"{st.median(r['elapsed'] for r in rows):.2f} |")
    lines.append("")
    # 配对比较
    lines += ["### H1 与 B0 的配对比较（M3₁₆）", "",
              "| 比较 | n | 两者都成功 | 仅 H1 | 仅 B0 | 都失败 | 差（H1 − B0） | 95% 区间（Newcombe 10） | 精确 McNemar p |",
              "|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    pair = {}
    for g in ("H1_b100", "H1_b1000"):
        for n in sorted({n for gg, n in cells if gg == g}):
            if ("B0", n) not in cells:
                continue
            A = {r["i"]: r["k_perm"] >= 16 for r in cells[(g, n)][1]}
            B = {r["i"]: r["k_perm"] >= 16 for r in cells[("B0", n)][1]}
            ids = sorted(set(A) & set(B))
            a = sum(A[i] and B[i] for i in ids); b = sum(A[i] and not B[i] for i in ids)
            c = sum(B[i] and not A[i] for i in ids); d = len(ids) - a - b - c
            dlt, (L, U) = newcombe10(a, b, c, d)
            pair[(g, n)] = (dlt, L, U)
            lines.append(f"| {g} vs B0 | {n} | {a} | {b} | {c} | {d} | {dlt:+.3f} | [{L:+.3f}, {U:+.3f}] | "
                         f"{mcnemar_exact(b, c):.3g} |")
    lines.append("")
    if ("H1_b1000", 64) in pair:
        dlt, L, U = pair[("H1_b1000", 64)]
        verdicts["Q1"] = "推翻" if U < -0.10 else ("支持" if abs(dlt) <= 0.10 else "未定")
    if m2_upper:
        verdicts["Q6"] = "支持" if all(u < 0.02 for u in m2_upper.values()) else "推翻"
        verdicts["Q6_upper"] = m2_upper


# ================================================================ G3


def g3(lines):
    head, rows = W.load_jsonl(os.path.join(REC, "G3", "G3_time.jsonl"))
    if not rows:
        return
    env = head["env"]
    lines += ["## G3 代价", "",
              f"机器：{env['host']}，{env['cpu']}，Python {env['python']}，NumPy {env['numpy']}，"
              f"cryptography {env['cryptography']}；开始时负载 {env['loadavg']}。"
              "纯 Python 标量循环实现，计时只代表本实现。", "",
              "稳态 = 第 2–21 次的中位数（四分位距）；单位毫秒。端到端 = init + gen + order + apply + inv；应用层 = apply + inv。", "",
              "| 对象 | n | init | gen | order | 端到端 | 应用层 | 端到端每元素（ns） | 冷启动端到端 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    objs = head["config"]["objects"]
    for n in head["config"]["ns"]:
        for o in objs:
            rs = [r for r in rows if r["obj"] == o and r["n"] == n]
            warm = [r["ns"] for r in rs if not r["cold"]]
            cold = [r["ns"] for r in rs if r["cold"]]
            if not warm:
                continue

            def q(vals):
                vals = sorted(v / 1e6 for v in vals)
                qs = st.quantiles(vals, n=4) if len(vals) > 1 else [vals[0]] * 3
                return f"{qs[1]:.2f}（{qs[2] - qs[0]:.2f}）", qs[1]
            e2e = [sum(t.values()) for t in warm]
            app = [t["apply"] + t["inv"] for t in warm]
            cells = [q([t[k] for t in warm])[0] for k in ("init", "gen", "order")]
            e2s, e2m = q(e2e)
            lines.append(f"| {o} | {n} | " + " | ".join(cells) + f" | {e2s} | {q(app)[0]} | "
                         f"{e2m * 1e6 / n:.0f} | {sum(cold[0].values()) / 1e6:.2f} |")
    lines.append("")
    mh, mrows = W.load_jsonl(os.path.join(REC, "G3", "G3_mem.jsonl"))
    if mrows:
        lines += ["### 峰值内存（MB；每项单独子进程运行一次）", "",
                  "| 对象 | n | ru_maxrss 运行前 | ru_maxrss 运行后 | 增量 | tracemalloc 峰值 |", "|---|---:|---:|---:|---:|---:|"]
        for r in mrows:
            lines.append(f"| {r['obj']} | {r['n']} | {r['maxrss_before_mb']:.1f} | {r['maxrss_after_mb']:.1f} | "
                         f"{r['maxrss_after_mb'] - r['maxrss_before_mb']:.1f} | {r['tracemalloc_peak_mb']:.1f} |")
        lines.append("")


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    verdicts: dict = {}
    lines = ["# WP5 表格（由 make_tables.py 从 records/ 生成，勿手改）", "",
             f"预登记摘要：`{W.prereg_sha()}`", ""]
    g1(load_g1(), verdicts, lines)
    g2(load_g2(), verdicts, lines)
    g3(lines)
    lines += ["## 预期判定", "", "| 项 | 判定 |", "|---|---|"]
    for k in ("K1", "K1_recheck", "Q1", "Q2", "Q3", "Q4", "Q5", "Q6"):
        if k in verdicts:
            v = verdicts[k]
            if isinstance(v, dict):
                v = "；".join(f"{a}: {'是' if b is True else ('否' if b is False else f'{b:.4f}')}" for a, b in v.items())
            lines.append(f"| {k} | {v} |")
    lines.append("")
    with open(os.path.join(OUT, "WP5_表格.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    with open(os.path.join(OUT, "判定.json"), "w", encoding="utf-8") as fh:
        json.dump({str(k): v for k, v in verdicts.items()}, fh, ensure_ascii=False, indent=1,
                  default=lambda o: {str(a): b for a, b in o.items()} if isinstance(o, dict) else str(o))
    print("\n".join(lines[:5]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
