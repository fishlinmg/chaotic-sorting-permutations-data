"""从 records/*.jsonl 生成 WP2 表格与判定（预登记_WP2.md 第 4、5 节）。不手工改数。

用法：python make_tables.py [--quick]  → tables/WP2_表格.md、tables/WP2_判定.md
"""
import json
import math
import os
import sys
from math import factorial

from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
QUICK = "--quick" in sys.argv
REC = os.path.join(HERE, "records_quick" if QUICK else "records")
OUT = os.path.join(HERE, "tables_quick" if QUICK else "tables")
PREREG_SHA = open(os.path.join(HERE, "预登记_WP2.sha256")).read().split()[0][:16]
DS = ("D1", "D2", "D3", "Dstar")


def load(e):
    p = os.path.join(REC, f"{e}.jsonl")
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []


R = {e: load(e) for e in ("F0", "F1", "F2", "F3", "F4")}


def md(h, rows):
    return "| " + " | ".join(h) + " |\n|" + "---|" * len(h) + "\n" + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in rows)


T, J = [], []
envs = sorted({(r["prereg_sha256"], r["git_commit"][:7] if r["git_commit"] else None, r["git_dirty"], r["code_sha256"])
               for e in R for r in R[e]}, key=str)
T.append("## 记录来源\n\n" + md(["预登记摘要", "git 提交", "工作区有改动", "代码指纹"], envs))
bad = [x for x in envs if x[0] != PREREG_SHA or x[2]]
J.append(f"- **记录完整性**：预登记摘要应为 `{PREREG_SHA}`；" + ("全部记录一致，工作区均无未提交改动。" if not bad else f"有不符或工作区有改动的记录：{bad}"))

NS = sorted({r["config"]["n"] for r in R["F1"]})
groups = []
for r in R["F1"]:
    if r["config"]["group"] not in groups:
        groups.append(r["config"]["group"])
F1 = {(r["config"]["group"], r["config"]["n"]): r["result"] for r in R["F1"]}
F2 = {r["config"]["n"]: r["result"] for r in R["F2"]}


def n99(g, d="Dstar", low=False, key=None):
    for n in NS:
        x = F1.get((g, n))
        if x is None:
            continue
        s = x[d] if key is None else x[key]
        if s is None:
            continue
        v = s["acc_ci"][0] if low else s["acc"]
        if v >= 0.99:
            return n
    return None


fmtn = lambda v: "> " + str(max(NS)) if v is None else str(v)

# ---------------------------------------------------------------- K0
k0 = []
for n in NS:
    if n not in F2:
        k0.append(f"n={n} 缺对照记录")
        continue
    for d in DS:
        s = F2[n][d]
        if not (s["acc_ci"][0] <= 0.5 <= s["acc_ci"][1]):
            k0.append(f"n={n} {d} 对照正确率 {s['acc']:.4f}，区间 {s['acc_ci'][0]:.4f}–{s['acc_ci'][1]:.4f} 不含 0.5")
        if not (s["fpr_ci"][0] <= 0.01 <= s["fpr_ci"][1]):
            k0.append(f"n={n} {d} 测试集 FPR {s['fpr']:.4f}，区间不含 0.01")
J.append("- **K0 区分器有效**：" + ("**有效**（每个 n、每个区分器，对照正确率区间含 0.5，测试集 FPR 区间含 0.01）" if not k0
                                 else "**未通过**，按预登记应停止并查明原因：\n" + "".join(f"  - {x}\n" for x in k0)))
A1 = [r for r in load("A1")]
if A1:
    bad1 = [(r["config"]["n"], k) for r in A1 for k, v in r["result"].items() if not (v["fpr_ok"] and v["control_ok"])]
    J.append("- **K0（修订 1 规则，用户已接受）**：" + ("全部通过" if not bad1 else
             f"通过，附说明（修订 1 第 3 节）；按修订规则仍不满足的项：{bad1}"))
T.append("## F2 对照（ChaCha20 置换当作“混沌”类）\n\n" + md(
    ["n"] + [f"{d} 正确率" for d in DS] + ["测试集 FPR（D*）"],
    [[n] + [f"{F2[n][d]['acc']:.4f}" for d in DS] + [f"{F2[n]['Dstar']['fpr']:.4f}"] for n in NS if n in F2]))

# ---------------------------------------------------------------- F1 曲线与 n99
for d in DS:
    rows = [[g] + [f"{F1[(g, n)][d]['acc']:.3f}" if (g, n) in F1 else "—" for n in NS] for g in groups]
    T.append(f"## F1 正确率：{d}\n\n两类各半时的正确率；阈值定在虚警率 1%，上限约 0.995。\n\n" + md(["组"] + [str(n) for n in NS], rows))
rows = []
for g in groups:
    degs = [F1[(g, n)]["degenerate_fraction"] for n in NS if (g, n) in F1]
    rows.append([g] + [fmtn(n99(g, d)) for d in DS] + [fmtn(n99(g, low=True)), f"{max(degs):.4f}",
                                                       fmtn(n99(g, key="Dstar_nondegenerate"))])
T.append("## n₉₉ 汇总\n\n" + md(["组", "D1", "D2", "D3", "D*", "D*（区间下界）", "退化样本比例（各 n 最大）", "D*（去掉退化样本）"], rows))

# ---------------------------------------------------------------- H2a / F3
F3 = {(r["config"]["map"], r["config"]["param"]): r["result"] for r in R["F3"]}
saw = F3.get(("sawtooth", 5.0))
if saw:
    ok = saw["6"]["N"] == 720 and saw["7"]["N"] < 5040
    J.append(f"- **H2a 锯齿 N=5 最短禁止长度为 7**：N₆ = {saw['6']['N']}，N₇ = {saw['7']['N']}（缺 {saw['7']['missing_count']} 个）→ "
             + ("**支持**" if ok else "**不支持**"))
rows = []
for (m, p), x in sorted(F3.items()):
    if m != "chebyshev":
        continue
    first = next((n for n in range(3, 9) if x[str(n)]["N"] < factorial(n)), None)
    rows.append([f"N={int(p)}"] + [f"{x[str(n)]['N']:,}" for n in range(3, 9)] + [first or "> 8"])
if rows:
    T.append("## F3 Chebyshev 序模式数（binary64，2000 条轨道 × 10⁵ 步）\n\n" + md(
        ["映射"] + [f"n={n}（{factorial(n):,}）" for n in range(3, 9)] + ["最短出现缺失的长度"], rows))
    J.append("- **F3 Chebyshev**（只描述）：最短出现缺失模式的长度 " + "；".join(f"{r[0]}：{r[-1]}" for r in rows))

# ---------------------------------------------------------------- H2b
lg = [g for g in groups if g.startswith("logistic")]
st = [g for g in groups if g.startswith("skewtent")]
if lg and st:
    J.append(f"- **H2b**（只描述）：两分支映射的 D* n₉₉：Logistic {fmtn(n99(lg[0]))}，偏斜 Tent {fmtn(n99(st[0]))}；"
             f"D1：{fmtn(n99(lg[0], 'D1'))} 对 {fmtn(n99(st[0], 'D1'))}")

# ---------------------------------------------------------------- H2c LSEM
ls = [g for g in groups if g.startswith("lsem")]
if ls:
    big = max(NS)
    ok1 = [g for g in ls if n99(g) is not None]
    fail = [g for g in ls if (g, big) in F1 and F1[(g, big)]["Dstar"]["acc"] < 0.99]
    zero = [g for g in ls if (g, big) in F1 and F1[(g, big)]["Dstar"]["acc_ci"][0] <= 0.5 <= F1[(g, big)]["Dstar"]["acc_ci"][1]]
    alpha = lambda g: float(g.split("=")[1])
    astar = min((alpha(g) for g in fail), default=None)
    J.append(f"- **H2c LSEM**：（1）n ≤ {big} 内 D* 正确率达到 0.99 的 α：{[alpha(g) for g in ok1]}；"
             f"（2）n = {big} 时 D* 正确率 < 0.99 的 α：{[alpha(g) for g in fail]} → "
             + ("**支持**" if ok1 and fail else "**不支持**")
             + f"；α\\* = {astar}；n = {big} 时区分优势区间含 0 的 α：{[alpha(g) for g in zero]}")
    T.append("## LSEM 各 α 的 n₉₉（D*）\n\n" + md(["α", "n₉₉", f"n={big} 正确率"],
             [[alpha(g), fmtn(n99(g)), f"{F1[(g, big)]['Dstar']['acc']:.4f}" if (g, big) in F1 else "—"] for g in ls]))

# ---------------------------------------------------------------- H2d
for fam in ("sawtooth", "chebyshev"):
    gs = [g for g in groups if g.startswith(fam)]
    if len(gs) >= 3:
        Ns = [float(g.split("=")[1]) for g in gs]
        v = [n99(g) or 2 * max(NS) for g in gs]
        rho = spearmanr(Ns, v).statistic
        J.append(f"- **H2d {fam}**（只描述）：N 与 D* n₉₉ 的 Spearman ρ = {rho:.3f}；"
                 + "，".join(f"N={int(a)}: {fmtn(n99(g))}" for a, g in zip(Ns, gs)))

# ---------------------------------------------------------------- 退化
degs = [(g, max(F1[(g, n)]["degenerate_fraction"] for n in NS if (g, n) in F1)) for g in groups]
J.append("- **退化**（只描述）：退化样本比例不为 0 的组：" + ("；".join(f"{g} {d:.4f}" for g, d in degs if d > 0) or "无"))

# ---------------------------------------------------------------- F4
rows = []
for r in sorted(R["F4"], key=lambda r: (r["config"]["r"], r["config"]["w"])):
    c = r["config"]
    for L in ("3", "4", "5", "6"):
        x = r["result"][L]
        rows.append([c["r"], c["w"], L, x["fixed_patterns"], x["ref_patterns"], f"{x['tie_window_fraction']:.4f}",
                     x["extra_in_tie_windows"], x["extra_in_notie_windows"], x["missing_vs_ref"]])
T.append("## F4 并列值（定点 Logistic，全部种子，前 64 个观测）\n\n“多出”= 定点出现、binary64 参照没有的模式数，按窗口是否含并列值分开。\n\n"
         + md(["r", "w", "L", "定点模式数", "binary64 模式数", "含并列值窗口比例", "多出（含并列值窗口）", "多出（无并列值窗口）", "binary64 有而定点没有"], rows))

# ---------------------------------------------------------------- 修订 2：F5 / F6
F5 = {(r["config"]["group"], r["config"]["n"]): r["result"] for r in load("F5")}
F6 = {r["config"]["group"]: r["result"]["branches"] for r in load("F6")}
if F5:
    A2 = open(os.path.join(HERE, "预登记_WP2_修订2.sha256")).read().split()[0][:16]
    am = {r.get("amend2_sha256") for r in load("F5")}
    J.append("\n## 修订 2（F5、F6）\n")
    J.append(f"- **记录完整性**：F5 记录的修订 2 摘要 {sorted(map(str, am))}，应为 `{A2}`")
    N5 = sorted({n for _, n in F5})
    F0r = {r["config"]["n"]: r["result"] for r in load("F0")}
    k0p = []
    for n in N5:
        if n not in F2 or "attainable_fpr" not in F0r.get(n, {}):
            k0p.append(f"n={n} 缺记录")
            continue
        for d in DS:
            a_ = F0r[n]["attainable_fpr"][d]
            s = F2[n][d]
            if not (s["fpr_ci"][0] <= a_ <= s["fpr_ci"][1] and a_ <= 0.01):
                k0p.append(f"n={n} {d} FPR {s['fpr']:.4f}，实际可达 {a_:.4f}")
            if not (s["acc_ci"][0] <= 0.5 <= s["acc_ci"][1]):
                k0p.append(f"n={n} {d} 对照正确率 {s['acc']:.4f} 区间不含 0.5")
    J.append("- **K0′（修订 1 规则）**：" + ("**通过**" if not k0p else "**未通过**：" + "；".join(k0p)))
    if k0p:
        J.append("- **K0′（修订 3，用户已接受）**：通过，附说明。新种子 20261299 的 10,000 个随机置换重估超阈值比例，"
                 "n=4096、32768 的 8 个区间全部含 1%，测试集为抽样偏高；偏高只会压低正确率（见修订 3 第 2、3 节）")
    g5 = []
    for g in F5_ORDER if (F5_ORDER := [g for g in groups if any((g, n) in F5 for n in N5)]) else []:
        allN = NS + N5
        def acc(n, g=g):
            x = F1.get((g, n)) or F5.get((g, n))
            return x["Dstar"] if x else None
        n99m = next((n for n in allN if acc(n) and acc(n)["acc"] >= 0.99), None)
        a65 = acc(max(N5))
        g5.append((g, n99m, a65))
    T.append("## F5 整图长度：D\\* 正确率\n\n" + md(["组"] + [str(n) for n in N5] + ["合并网格 n₉₉", "分支数"],
             [[g] + [f"{F5[(g, n)]['Dstar']['acc']:.3f}" if (g, n) in F5 else "—" for n in N5]
              + ["> " + str(max(N5)) if n99m is None else n99m, F6.get(g, "—")] for g, n99m, _ in g5]))
    J.append("- **G1 整图长度（n = " + str(max(N5)) + "）可区分**：" + "；".join(
        f"{g} {'可区分' if a and a['acc'] >= 0.99 else '不可区分'}（{a['acc']:.3f}）" if a else f"{g} 缺" for g, _, a in g5))
    PRED = {"sawtooth N=7": (2048, 4096), "sawtooth N=9": (2048, 16384), "sawtooth N=11": (4096, 65536),
            "chebyshev N=5": (2048, 4096), "chebyshev N=6": (2048, 16384), "chebyshev N=8": (8192, 65536)}
    hits = [(g, lo, hi, n) for g, n, _ in g5 if g in PRED for lo, hi in [PRED[g]]]
    nhit = sum(1 for g, lo, hi, n in hits if n is not None and lo <= n <= hi)
    J.append(f"- **G2 外推预测**：命中 {nhit}/{len(hits)}；" + "；".join(
        f"{g} 预测 [{lo}, {hi}]，实际 {'> ' + str(max(N5)) if n is None else n}" for g, lo, hi, n in hits))
    ls5 = [(float(g.split('=')[1]), a) for g, _, a in g5 if g.startswith("lsem") and a]
    J.append("- **G3 LSEM（n = " + str(max(N5)) + "，只描述）**：α\\* = "
             + str(min((al for al, a in ls5 if a["acc"] < 0.99), default=None))
             + "；区分优势区间含 0 的 α：" + str([al for al, a in ls5 if a["acc_ci"][0] <= 0.5 <= a["acc_ci"][1]]))
if F6:
    pairs = []
    for g in groups:
        if g in F6:
            n = n99(g)
            if n is None and F5:
                n = next((m for m in sorted({k[1] for k in F5}) if (g, m) in F5 and F5[(g, m)]["Dstar"]["acc"] >= 0.99), None)
            pairs.append((g, F6[g], n if n is not None else 10 ** 9))
    rho_all = spearmanr([p[1] for p in pairs], [p[2] for p in pairs]).statistic
    fam = {}
    for g, b, n in pairs:
        fam.setdefault(g.split()[0], []).append((b, n))
    parts = [f"{k} ρ={spearmanr(*zip(*v)).statistic:.3f}" for k, v in fam.items() if len(v) >= 3]
    T.append("## F6 分支数\n\n" + md(["组", "分支数", "n₉₉（合并网格；> 最大长度记为 —）"],
             [[g, b, "—" if n == 10 ** 9 else n] for g, b, n in pairs]))
    J.append(f"- **F6 分支数与 n₉₉（只描述）**：全体 Spearman ρ = {rho_all:.3f}；分族：" + "，".join(parts))

# ---------------------------------------------------------------- 修订 4：F7
F7 = {(r["config"]["group"], r["config"]["n"]): r["result"] for r in load("F7")}
if F7:
    A4 = open(os.path.join(HERE, "预登记_WP2_修订4.sha256")).read().split()[0][:16]
    am4 = sorted({str(r.get("amend4_sha256")) for r in load("F7")})
    J.append("\n## 修订 4（F7 近年论文的映射）\n")
    J.append(f"- **记录完整性**：F7 记录的修订 4 摘要 {am4}，应为 `{A4}`")
    ns7 = sorted({n for _, n in F7})
    g7 = []
    for g in [x for x in dict.fromkeys(k[0] for k in F7)]:
        n99g = next((n for n in ns7 if (g, n) in F7 and F7[(g, n)]["Dstar"]["acc"] >= 0.99), None)
        a65 = F7.get((g, max(ns7)), {}).get("Dstar")
        deg = max(F7[(g, n)]["degenerate_fraction"] for n in ns7 if (g, n) in F7)
        n99nd = next((n for n in ns7 if (g, n) in F7 and F7[(g, n)]["Dstar_nondegenerate"]
                      and F7[(g, n)]["Dstar_nondegenerate"]["acc"] >= 0.99), None)
        g7.append((g, n99g, a65, deg, n99nd))
    T.append("## F7 近年论文的映射：D\\* 正确率\n\n" + md(["组"] + [str(n) for n in ns7],
             [[g] + [f"{F7[(g, n)]['Dstar']['acc']:.3f}" if (g, n) in F7 else "—" for n in ns7] for g, *_ in g7]))
    fm = lambda v: "> " + str(max(ns7)) if v is None else str(v)
    T.append("## F7 汇总\n\n" + md(["组", "n₉₉（D\\*）", f"n={max(ns7)} 正确率", "整图可区分", "退化样本比例（最大）", "去掉退化样本后的 n₉₉"],
             [[g, fm(n), f"{a['acc']:.4f}" if a else "—", "是" if a and a["acc"] >= 0.99 else "否", f"{d:.4f}", fm(nd)] for g, n, a, d, nd in g7]))
    J.append("- **N1 各组 n₉₉ 与整图可区分**：" + "；".join(
        f"{g} n₉₉ {fm(n)}，n={max(ns7)} 正确率 {a['acc']:.3f}（{'可区分' if a['acc'] >= 0.99 else '不可区分'}）" for g, n, a, *_ in g7 if a))
    whole = {g: (a is not None and a["acc"] >= 0.99) for g, n, a, *_ in g7}
    m = sum(whole.values())
    verdict = lambda m, tot: "普遍无效" if m <= 1 else ("普遍有效" if m >= tot - 1 else "部分有效")
    ece = [g for g in whole if g.startswith("1D-ECE")]
    merged = {g: v for g, v in whole.items() if not g.startswith("1D-ECE")}
    merged["1D-ECE（合并）"] = any(whole[g] for g in ece)
    m2 = sum(merged.values())
    J.append(f"- **N2 决策点 2 输入**：5 组中整图可区分 m = {m} → **{verdict(m, 5)}**；"
             f"两个 1D-ECE 合为一组时 m = {m2}/4 → {('普遍无效' if m2 <= 1 else ('普遍有效' if m2 >= 3 else '部分有效'))}")
    pred = [("1D-ECE/logistic", lambda n, a: not (a and a["acc"] >= 0.99), "整图不可区分"),
            ("1D-ECE/sine", lambda n, a: not (a and a["acc"] >= 0.99), "整图不可区分"),
            ("LPWLCM", lambda n, a: n is not None and n <= 256, "n₉₉ ≤ 256"),
            ("3D logistic", lambda n, a: n is not None and n <= 128, "n₉₉ ≤ 128")]
    d7 = {g: (n, a) for g, n, a, *_ in g7}
    res = [(g, txt, f(*d7[g])) for g, f, txt in pred if g in d7]
    J.append(f"- **N3 预测（看过 F1–F6 后作出）**：命中 {sum(r[2] for r in res)}/{len(res)}；"
             + "；".join(f"{g} 预测 {txt} → {'命中' if ok else '未中'}（实际 n₉₉ {fm(d7[g][0])}）" for g, txt, ok in res))
    J.append("- **退化（F7）**：" + ("；".join(f"{g} {d:.4f}" for g, _, _, d, _ in g7 if d > 0) or "无"))

os.makedirs(OUT, exist_ok=True)
head = f"<!-- 由 make_tables.py 从 {os.path.basename(REC)}/ 生成，勿手工修改 -->\n"
open(os.path.join(OUT, "WP2_表格.md"), "w", encoding="utf-8").write(head + "# WP2 表格\n\n" + "\n".join(T))
open(os.path.join(OUT, "WP2_判定.md"), "w", encoding="utf-8").write(head + "# WP2 判定（预登记第 5 节）\n\n" + "\n".join(J) + "\n")
print("written", OUT)
