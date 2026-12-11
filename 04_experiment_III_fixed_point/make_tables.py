"""从 records/*.jsonl 生成 WP1 表格与判定（预登记第 4、5 节）。不手工改数。

用法：python make_tables.py [--quick]   → tables/WP1_表格.md、tables/WP1_判定.md
"""
import json
import math
import os
import sys
from math import factorial

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
QUICK = "--quick" in sys.argv
REC = os.path.join(HERE, "records_quick" if QUICK else "records")
OUT = os.path.join(HERE, "tables_quick" if QUICK else "tables")
PREREG_SHA = open(os.path.join(HERE, "预登记_WP1.sha256")).read().split()[0][:16]


def load(e):
    p = os.path.join(REC, f"{e}.jsonl")
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []


R = {e: load(e) for e in ("E0", "E1", "E2", "E3", "E4", "E5", "E6")}
f = lambda x, d=2: f"{x:,.{d}f}" if isinstance(x, float) and not float(x).is_integer() else f"{int(x):,}"
L2 = math.log2


def md(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    return s + "".join("| " + " | ".join(str(c) for c in r) + " |\n" for r in rows)


def find(e, **kw):
    return [r for r in R[e] if all(r["config"].get(k) == v for k, v in kw.items())]


T, J = [], []          # 表格段落、判定段落

# ---------------------------------------------------------------- 记录来源
envs = {(r["prereg_sha256"], r["git_commit"], r["git_dirty"]) for e in R for r in R[e]}
T.append("## 记录来源\n\n" + md(["预登记摘要", "git 提交", "工作区有改动"], sorted(map(list, envs))))
bad_sha = [x for x in envs if x[0] != PREREG_SHA]
J.append(f"- **记录完整性**：预登记摘要应为 `{PREREG_SHA}`；"
         + ("全部记录一致。" if not bad_sha else f"有 {len(bad_sha)} 种记录摘要不符：{bad_sha}"))

# ---------------------------------------------------------------- E0
rows = []
for r in R["E0"]:
    c, x = r["config"], r["result"]
    rows.append([c.get("map"), c.get("w"), c.get("r", c.get("alpha", "")), c.get("grid", ""), c.get("quantizer", c.get("check", "")),
                 json.dumps(x, ensure_ascii=False)])
T.append("## E0 量化核对\n\n" + md(["映射", "w", "参数", "网格", "备注", "结果"], rows))
mis = [r for r in R["E0"] if r["result"].get("mismatch_vs_exact") or r["result"].get("r_with_mismatch")
       or r["result"].get("mismatch_node_vs_numpy")]
asym = [r for r in R["E0"] if r["result"].get("r_asymmetric") or
        (r["config"].get("map") == "logistic" and r["result"].get("symmetric") is False)]
J.append(f"- **E0**：binary64 与精确形式的不一致 {len(mis)} 项；镜像不对称 {len(asym)} 项"
         + ("" if not (mis or asym) else "：" + "; ".join(json.dumps(r["config"]) for r in mis + asym)))

# ---------------------------------------------------------------- E1
rows = []
for r in sorted(R["E1"], key=lambda r: (r["config"]["w"], r["config"]["burn"], r["config"]["n"], "method" in r["config"])):
    c, x = r["config"], r["result"]
    if "method" in c:
        continue
    p = x["perm"]
    pm = p["mirror"]["stats_mod_mirror"]
    rows.append([c["w"], c["burn"], c["n"], f(x["state"]["classes"]), f(x["byte"]["classes"]), f(p["classes"]),
                 f(p["log2_loss"]), f(pm["log2_loss"]), f(pm["seed_median"], 1), f(pm["seed_p90"], 1), f(pm["max_size"]),
                 f(p["mirror"]["shared_fraction"], 4), p["method"]])
T.append("## E1 主网格（Logistic r=3.99，全部种子）\n\n键数 = 2^w。“去镜像”列把每对镜像种子算一个键。\n\n"
         + md(["w", "预热", "n", "C_state", "C_byte", "C_perm", "置换层损失(比特)", "去镜像损失", "去镜像候选中位数",
               "去镜像候选 90%", "去镜像最大类", "与镜像同类比例", "去重方法"], rows))
cx = [r for r in R["E1"] if "method" in r["config"]]
for r in cx:
    c = dict(r["config"]); c.pop("method")
    base = [b for b in R["E1"] if b["config"] == c]
    if base:
        same = all({k: v for k, v in r["result"][L].items() if k not in ("method", "verify")} ==
                   {k: v for k, v in base[0]["result"][L].items() if k not in ("method", "verify")} for L in ("byte", "perm"))
        J.append(f"- **去重方法交叉核对**（{c}）：指纹与精确去重" + ("结果相同。" if same else "**结果不同**。"))
ver = [(r["config"], L, r["result"][L]["verify"]) for e in ("E1", "E2", "E5") for r in R[e]
       for L in ("byte", "perm") if L in r["result"] and "verify" in r["result"][L]]
ver += [(r["config"], "", r["result"]["verify"]) for r in R["E4"] if "verify" in r["result"]]
vbad = [v for v in ver if v[2]["mismatched_classes"]]
J.append(f"- **指纹抽查**：{len(ver)} 格用了指纹去重，共抽查 {sum(v[2]['classes_checked'] for v in ver):,} 类，"
         + ("全部逐项相等。" if not vbad else f"**{len(vbad)} 格有不相等的类**：{vbad}"))

e1 = [r for r in R["E1"] if "method" not in r["config"]]
h1a = [r["config"] for r in e1 if r["result"]["perm"]["classes"] > r["result"]["byte"]["classes"]]
J.append(f"- **H1a**（每格 C_perm ≤ C_byte）：{len(e1)} 格中反例 {len(h1a)} 格 → "
         + ("**支持**" if not h1a else "**不支持**；反例：" + "; ".join(f"w={c['w']} 预热={c['burn']} n={c['n']}" for c in h1a)))
h1b = []
for w in sorted({r["config"]["w"] for r in e1}):
    cells = sorted((r["config"]["n"], L2(r["result"]["byte"]["classes"]) - L2(r["result"]["perm"]["classes"]))
                   for r in e1 if r["config"]["w"] == w and r["config"]["burn"] == 0)
    d = [round(v, 4) for _, v in cells]
    mono = all(d[i + 1] <= d[i] + 1e-12 for i in range(len(d) - 1))
    h1b.append((w, [n for n, _ in cells], d, mono))
J.append("- **H1b**（预热 0 时 Δ(n) = log2 C_byte − log2 C_perm 随 n 单调不增）："
         + ("**支持**" if all(m for *_, m in h1b) else "**不支持**") + "\n"
         + "".join(f"  - w={w}：n={ns} 时 Δ={d}" + ("" if m else "（不单调）") + "\n" for w, ns, d, m in h1b))
mir = [(r["config"], L) for r in e1 for L in ("state", "byte", "perm") if r["result"][L]["mirror"]["shared_fraction"] != 1.0]
J.append(f"- **镜像**：E1 中与镜像同类比例低于 1 的（格, 层）共 {len(mir)} 个" +
         ("。" if not mir else "：" + "; ".join(f"{c['w']}/{c['burn']}/{c['n']}/{L}" for c, L in mir[:30])))

# ---------------------------------------------------------------- E2
rows, nstar = [], []
for w in sorted({r["config"]["w"] for r in R["E2"]}):
    cells = sorted((r["config"]["n"], r["result"]["perm"]) for r in R["E2"] if r["config"]["w"] == w)
    first = next((n for n, p in cells if p["mirror"]["stats_mod_mirror"]["seed_median"] == 1), None)
    first90 = next((n for n, p in cells if p["mirror"]["stats_mod_mirror"]["seed_p90"] <= 2), None)
    nstar.append([w, first, first90])
    for n, p in cells:
        pm = p["mirror"]["stats_mod_mirror"]
        rows.append([w, n, f(p["classes"]), f(pm["log2_loss"]), f(pm["seed_median"], 1), f(pm["seed_p90"], 1), f(pm["max_size"])])
T.append("## E2 n 扫描（置换层，去镜像）\n\n" + md(["w", "n", "C_perm", "去镜像损失", "候选中位数", "候选 90%", "最大类"], rows))
T.append("E2 摘要（次要结果）：\n\n" + md(["w", "去镜像候选中位数首次为 1 的 n", "去镜像候选 90% 分位首次 ≤ 2 的 n"], nstar))

# ---------------------------------------------------------------- E3
E3fix = {(r["config"]["map"], r["config"]["param"], r["config"]["w"]): r["result"] for r in R["E3"] if r["config"]["part"] == "fixed"}
E3f64 = {}
for r in R["E3"]:
    if r["config"]["part"] == "binary64":
        E3f64.setdefault((r["config"]["map"], r["config"]["param"]), {})[r["config"]["seed"]] = r


def f64_union(mp, n):
    """两批种子的码集合并集（来自 E3_sets/*.npz）；没有则返回 None。"""
    sets = []
    for seed in (20261112, 20261113):
        pth = os.path.join(REC, "E3_sets", f"{mp[0]}_{mp[1]}_{seed}.npz")
        if os.path.exists(pth):
            z = np.load(pth)
            if str(n) in z:
                sets.append(z[str(n)])
    return np.unique(np.concatenate(sets)) if sets else None


Ninf = {}
for mp, seeds in E3f64.items():
    for n in range(3, 13):
        u = f64_union(mp, n)
        if u is None:
            continue
        s1 = seeds.get(20261112, {}).get("result", {}).get(str(n), {}).get("N")
        Ninf[(mp, n)] = (int(u.size), s1, int(u.size) > (s1 or 0))
htop = {r["config"]["param"]: r["result"]["htop_over_ln2"] for r in R["E3"] if r["config"]["part"] == "htop"}
htop_ref = {("logistic", 3.99): htop.get(3.99), ("logistic", 4.0): htop.get(4.0), ("sawtooth3", None): math.log2(3), ("lsem", 2.0): None}
for mp in [("logistic", 3.99), ("logistic", 4.0), ("sawtooth3", None), ("lsem", 2.0)]:
    ws = sorted(w for (m, p, w) in E3fix if (m, p) == mp)
    rows = []
    for n in range(3, 13):
        row = [n, f(factorial(n))]
        for w in ws:
            v = E3fix[(mp[0], mp[1], w)].get(str(n), {}).get("N")
            row.append(f(v) if v is not None else "—")
        ni = Ninf.get((mp, n))
        row.append("—" if ni is None else (f(ni[0]) + ("（下界）" if ni[2] else "")))
        rows.append(row)
    T.append(f"## E3 短置换：{mp[0]} {mp[1] if mp[1] is not None else ''}\n\n"
             + md(["n", "n!"] + [f"w={w}" for w in ws] + ["binary64（两批合并）"], rows))
    # H1d：局部斜率与拟合
    pts = [(n, Ninf[(mp, n)][0]) for n in range(3, 13) if (mp, n) in Ninf]
    if len(pts) >= 4:
        ns_ = np.array([p[0] for p in pts], float)
        y = np.log2([p[1] for p in pts])
        A = np.stack([ns_, np.log2(ns_), np.ones_like(ns_)], 1)
        a = float(np.linalg.lstsq(A, y, rcond=None)[0][0])
        loc = [round(float(y[i + 1] - y[i]), 3) for i in range(len(y) - 1)]
        ref = htop_ref.get(mp)
        J.append(f"- **H1d**（{mp[0]} {mp[1] if mp[1] is not None else ''}，只描述）：binary64 局部斜率 {loc}；"
                 f"拟合 log2 N = a·n + b·log2 n + c 得 a = {a:.3f}；h_top/ln2 = "
                 + ("未估计" if ref is None else f"{ref:.4f}"))

SUFF = {"b64": 8, 24: 7, 20: 6, 16: 4, 12: 0}
# H1c（Logistic 两个 r）
for mp in [("logistic", 3.99), ("logistic", 4.0)]:
    fails, onset = [], {}
    for (m, p, w), res in sorted(E3fix.items()):
        if (m, p) != mp:
            continue
        for n in range(3, 13):
            if (mp, n) not in Ninf or str(n) not in res:
                continue
            ratio = res[str(n)]["N"] / Ninf[(mp, n)][0]
            if ratio < 0.95 and w not in onset:
                onset[w] = n
            if Ninf[(mp, n)][0] <= 2 ** w / 64 and ratio < 0.95:
                fails.append((w, n, round(ratio, 4)))
    J.append(f"- **H1c**（{mp[0]} r={mp[1]}，在 N_n(∞) ≤ 2^w/64 范围内 N_n(w)/N_n(∞) ≥ 0.95）："
             + ("**支持**" if not fails else f"**不支持**，不满足的 (w, n, 比值)：{fails}")
             + f"；比值首次低于 0.95 的 n：{onset or '无'}")

# C1 锯齿
mp = ("sawtooth3", None)
c1_1, c1_2 = [], []
u5 = f64_union(mp, 5)
u5set = set(int(c) for c in u5) if u5 is not None else None
if (mp, 5) in Ninf and Ninf[(mp, 5)][0] >= 120:
    c1_1.append("binary64 N_5 = 120")
for (m, p, w), res in E3fix.items():
    if (m, p) != mp or "5" not in res:
        continue
    if res["5"]["N"] >= 120:
        c1_1.append(f"w={w} N_5 = 120")
    if u5set is not None:
        extra = set(res["5"]["codes"]) - u5set
        if extra:
            c1_1.append(f"w={w} 有 {len(extra)} 个长度 5 模式不在 binary64 中：{sorted(extra)[:10]}")
    if w in (16, 20, 24) and res["4"]["N"] != 24:
        c1_2.append(f"w={w} N_4 = {res['4']['N']}")
if (mp, 4) in Ninf and Ninf[(mp, 4)][0] != 24:
    c1_2.append(f"binary64 N_4 = {Ninf[(mp, 4)][0]}")
J.append("- **C1 锯齿**：" + ("**一致**" if not (c1_1 or c1_2) else "**不一致**：" + "; ".join(c1_1 + c1_2)))

# C2 LSEM
mp = ("lsem", 2.0)
parts = []
for src, lim in [("b64", 8), (24, 7), (20, 6), (16, 4)]:
    full_to, missing = 2, []
    for n in range(3, lim + 1):
        N = Ninf[(mp, n)][0] if src == "b64" and (mp, n) in Ninf else (E3fix.get((mp[0], mp[1], src), {}).get(str(n), {}).get("N") if src != "b64" else None)
        if N is None:
            break
        if N == factorial(n) and full_to == n - 1:
            full_to = n
        elif N < factorial(n):
            missing.append((n, factorial(n) - N))
    parts.append(f"{'binary64' if src == 'b64' else f'w={src}'}：N_n = n! 一直成立到 n = {full_to}（充分范围 n ≤ {lim}）"
                 + (f"，充分范围内缺失 (n, 个数) {missing}" if missing else ""))
J.append("- **C2 LSEM α=2**（只描述）：" + "；".join(parts))

# ---------------------------------------------------------------- E4
rows, stab = [], []
E4 = {(r["config"]["w"], r["config"]["grid"], r["config"]["n"], r["config"]["layer"]): r["result"] for r in R["E4"]}
for (w, k, n, L), x in sorted(E4.items()):
    rows.append([w, f"2^{k}", n, L, f(x["keys"]), f(x["classes"]), f(x["log2_loss"]), f(x["stats_mod_mirror"]["log2_loss"]),
                 f(x["stats_mod_mirror"]["seed_median"], 1), f(x["stats_mod_mirror"]["seed_p90"], 1),
                 f(x["stats_mod_mirror"]["max_size"]), f(x.get("multi_r_fraction", 0.0), 5), x["method"]])
T.append("## E4 联合密钥 (r, x0)，预热 0\n\n" + md(["w", "r 个数", "n", "层", "键数", "类数", "损失", "去镜像损失",
                                               "去镜像候选中位数", "去镜像候选 90%", "去镜像最大类", "多 r 类占比", "去重"], rows))
for w in sorted({k[0] for k in E4}):
    ks = sorted({k[1] for k in E4 if k[0] == w})
    if len(ks) < 2:
        continue
    k1, k2 = ks[-2], ks[-1]
    for n in sorted({k[2] for k in E4 if k[0] == w}):
        for L in ("state", "byte", "perm"):
            a, b = E4.get((w, k1, n, L)), E4.get((w, k2, n, L))
            if a and b:
                d = abs(a["stats_mod_mirror"]["log2_loss"] - b["stats_mod_mirror"]["log2_loss"])
                stab.append((w, n, L, k1, k2, round(d, 4), d < 0.05))
J.append("- **网格稳定**（两套最细网格去镜像损失相差 < 0.05 比特）："
         + ("全部稳定" if all(s[-1] for s in stab) else "有不稳定的格")
         + "\n" + "".join(f"  - w={w} n={n} {L}：2^{k1} vs 2^{k2} 相差 {d} 比特" + ("" if ok else "（不稳定）") + "\n"
                          for w, n, L, k1, k2, d, ok in stab))

# ---------------------------------------------------------------- E5 / H4
rows, h4 = [], []
for w in sorted({r["config"]["w"] for r in R["E5"]}):
    for n in (8, 32):
        base = find("E1", w=w, burn=0, n=n)
        base = [b for b in base if "method" not in b["config"]]
        if not base:
            continue
        b0 = L2(base[0]["result"]["perm"]["classes"])
        burn_eff = max((abs(L2(r["result"]["perm"]["classes"]) - b0) for r in find("E1", w=w, n=n)
                        if r["config"]["burn"] in (100, 500, 1000) and "method" not in r["config"]), default=None)
        q = find("E5", w=w, n=n, factor="quantizer")
        s = find("E5", w=w, n=n, factor="sort")
        qe = abs(L2(q[0]["result"]["perm"]["classes"]) - b0) if q else None
        se = abs(L2(s[0]["result"]["perm"]["classes"]) - b0) if s else None
        tie = s[0]["result"].get("tie_seed_fraction") if s else None
        qd = s[0]["result"].get("quicksort_differs_seed_fraction") if s else None
        rows.append([w, n, f(burn_eff, 3) if burn_eff is not None else "—", f(qe, 3) if qe is not None else "—",
                     f(se, 3) if se is not None else "—", f(tie, 4) if tie is not None else "—", f(qd, 4) if qd is not None else "—"])
        if None not in (burn_eff, qe, se):
            h4.append((w, n, burn_eff > qe and burn_eff > se))
T.append("## E5 实现因素（置换层效应量 |Δ log2 C_perm|，基线为 E1 预热 0）\n\n"
         + md(["w", "n", "预热（100/500/1000 中最大）", "量化器 rint", "非稳定排序", "有并列值的种子比例", "非稳定排序结果不同的种子比例"], rows))
J.append("- **H4**（预热效应大于量化器与并列值处理）：" +
         ("**支持**" if h4 and all(x[2] for x in h4) else ("**不支持**：" + str([x[:2] for x in h4 if not x[2]]) if h4 else "无数据")))

# ---------------------------------------------------------------- E6
e6 = R["E6"]
bad6 = [r for r in e6 if not r["result"]["match"]]
J.append(f"- **E6 独立复核**：{len(e6)} 格比对，" + ("全部一致。" if e6 and not bad6 else
         (f"**{len(bad6)} 格不一致**：" + "; ".join(json.dumps(r['config'], ensure_ascii=False) for r in bad6[:10]) if e6 else "尚未运行。")))

os.makedirs(OUT, exist_ok=True)
head = f"<!-- 由 make_tables.py 从 {os.path.basename(REC)}/ 生成，勿手工修改 -->\n"
open(os.path.join(OUT, "WP1_表格.md"), "w", encoding="utf-8").write(head + "# WP1 表格\n\n" + "\n".join(T))
open(os.path.join(OUT, "WP1_判定.md"), "w", encoding="utf-8").write(head + "# WP1 判定（预登记第 4 节）\n\n" + "\n".join(J) + "\n")
print("written", OUT)
