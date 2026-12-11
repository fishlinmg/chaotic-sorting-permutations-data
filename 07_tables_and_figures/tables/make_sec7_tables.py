"""Generate the tables for paper Section 7 from the WP5 records. No number is typed by hand.

Inputs (read only): wp5/records/{G1,G2,G3}/, wp5/records/K1_recheck_n4096.json.
Computation helpers (Wilson, accuracy interval, Bonferroni z, Newcombe 10, exact McNemar, record loader) are
imported from wp5/make_tables.py so that every number is computed exactly as in wp5/tables/WP5_表格.md.
Output: 论文/draft/tables/sec7_tables.md, and the table grids between <!-- table:7.k --> markers in
论文/draft/07_countermeasures.md and 07_countermeasures_zh.md.

Post hoc additions (marked in the captions):
  * three-level classification of distinguisher cells;
  * non-degenerate accuracies (as in the post hoc section of the WP5 tables);
  * a recomputation of the H4a challenges of G2 (XOR with a constant word): the constant K of every sample is
    regenerated from the recorded seeds, and the H4a permutation is compared with the unpatched logistic
    permutation of the same x0. No recovery is rerun.

Usage: <venv python> make_sec7_tables.py
"""
import hashlib
import importlib.util
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
WP5 = os.path.join(ROOT, "wp5")
sys.path.insert(0, WP5)
spec = importlib.util.spec_from_file_location("wp5_make_tables", os.path.join(WP5, "make_tables.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)          # defines functions only; main() is guarded
import wp5lib as L  # noqa: E402

OUT = os.path.join(HERE, "sec7_tables.md")
SRC = {}


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


for sub in ("G1", "G2", "G3"):
    for f in sorted(os.listdir(os.path.join(WP5, "records", sub))):
        SRC[f"wp5/records/{sub}/{f}"] = sha(os.path.join(WP5, "records", sub, f))
SRC["wp5/records/K1_recheck_n4096.json"] = sha(os.path.join(WP5, "records", "K1_recheck_n4096.json"))


def md(h, rows):
    return ("| " + " | ".join(h) + " |\n|" + "|".join("---" if i == 0 else "---:" for i in range(len(h))) + "|\n"
            + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in rows))


def level(acc, ci):
    if acc >= 0.99:
        return "R"
    if ci[0] > 0.5:
        return "D"
    if ci[1] < 0.5:
        return "B"
    return "N"


S = []

# ====================================================================== G1
g1 = M.load_g1()
ns = sorted({n for _, n in g1})
groups = sorted({g for g, _ in g1 if g >= 0})
name = {g: g1[(g, ns[0])][0]["config"]["name"] for g in groups}
DISP = {"B0": "B0 (warm-up 1,000)", "H1 b=0": "H1 warm-up 0", "H1 b=10000": "H1 warm-up 10,000",
        "H2 k=1": "H2 k = 1", "H2 k=2": "H2 k = 2", "H2 k=4": "H2 k = 4", "H2 k=8": "H2 k = 8",
        "H2 k=12": "H2 k = 12", "H3a": "H3a composition", "H3b": "H3b sum of two orbits",
        "H4a": "H4a XOR constant word", "H4b": "H4b XOR second orbit"}


def cell(g, n, sub=None):
    pos = g1[(g, n)][1]["dec"]["Dstar"]
    neg = g1[(-1, n)][1]["dec"]["Dstar"]
    if sub is not None:
        pos = [p for p, t in zip(pos, sub) if t]
    kT, nT, kF, nF = pos.count("1"), len(pos), neg.count("1"), len(neg)
    acc, ci = M.acc_ci(kT, nT, kF, nF, M.Z95)
    _, cib = M.acc_ci(kT, nT, kF, nF, M.ZB)
    return acc, ci, cib, kT / nT, kF / nF


rows, lev65 = [], {}
for g in groups:
    r = [DISP[name[g]]]
    for n in ns:
        acc, ci, cib, *_ = cell(g, n)
        if n == 65536:
            r.append(f"{acc:.3f} {level(acc, cib)}")
            r.append(f"[{cib[0]:.3f}, {cib[1]:.3f}]")
            lev65[name[g]] = level(acc, cib)
        else:
            r.append(f"{acc:.3f} {level(acc, ci)}")
    deg = [t == "0" for t in g1[(0, 65536)][1]["ties"]]          # non-degenerate = no ties in B0 sample
    acc, ci, *_ = cell(g, 65536, deg)
    r.append(f"{acc:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] {level(acc, ci)}")
    rows.append(r)
ndeg = {n: g1[(0, n)][1]["ties"].count("1") for n in ns}
S.append("## Table 7.2  Distinguisher D* on patched logistic permutations (WP5 G1)\n\n"
         "Accuracy = (TPR + 1 − FPR)/2; 2,000 chaotic samples per cell, paired across groups (same x₀, r ~ U[3.9, 4) "
         "for the i-th sample); false-positive rate from 2,000 CFY permutations of the same length; thresholds carried "
         "over from WP2. Level letters (post hoc classification): R = reaches 0.99; D = detectable advantage (interval "
         "above 0.5); N = no advantage detected (interval contains 0.5). n = 65,536 is the preregistered primary "
         "length, judged with Bonferroni-adjusted intervals (12 groups); the other lengths use 95% intervals and are "
         "descriptive. Last column, post hoc: samples whose unpatched B0 orbit contains repeated values (periodic "
         f"windows of r; {min(ndeg.values())}–{max(ndeg.values())} of 2,000 per length) removed, 95% interval.\n\n"
         + md(["group"] + [f"n = {n:,}" for n in ns[:-1]] + ["n = 65,536", "Bonferroni interval",
                                                             "non-degenerate, n = 65,536"], rows))

rc = json.load(open(os.path.join(WP5, "records", "K1_recheck_n4096.json"), encoding="utf-8"))
k1 = []
for n in ns:
    for d in M.DISTS:
        dec = g1[(-1, n)][1]["dec"][d]
        lo, hi = M.wilson(dec.count("1"), len(dec))
        if not lo <= 0.01 <= hi:
            k1.append(f"n = {n:,}, {d}: {dec.count('1')}/{len(dec)} [{lo:.4f}, {hi:.4f}]")
S.append("Validity (K1): test-set false-positive intervals not containing 0.01: " + ("; ".join(k1) or "none")
         + ". Recheck with 10,000 fresh CFY permutations at n = 4,096: "
         + "; ".join(f"{k} {v['count']}/{v['N']} [{v['wilson'][0]:.4f}, {v['wilson'][1]:.4f}]" for k, v in rc["result"].items())
         + ".\n")

# non-degenerate detail for H2 k = 8, 12 at all lengths (post hoc)
rows = []
for g in groups:
    if name[g] not in ("H2 k=8", "H2 k=12", "H2 k=4"):
        continue
    for n in ns:
        deg = g1[(0, n)][1]["ties"]
        pos = g1[(g, n)][1]["dec"]["Dstar"]
        dpos = [p for p, t in zip(pos, deg) if t == "1"]
        acc, ci, _, tpr, fpr = cell(g, n, [t == "0" for t in deg])
        rows.append([DISP[name[g]], f"{n:,}", len(dpos), f"{dpos.count('1') / len(dpos):.3f}", f"{tpr:.3f}",
                     f"{fpr:.4f}", f"{acc:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]", level(acc, ci)])
S.append("## Table A7.1  Degenerate and non-degenerate samples, low-digit extraction (post hoc)\n\n"
         "Degenerate = the unpatched B0 orbit of the same sample contains repeated values. FPR from the CFY test set.\n\n"
         + md(["group", "n", "degenerate samples", "TPR degenerate", "TPR non-degenerate", "FPR",
               "non-degenerate accuracy", "level"], rows))

# ====================================================================== G2
g2 = M.load_g2()
order = ["B0", "H1_b100", "H1_b1000", "CFY", "H2_k1", "H2_k4", "H3a", "H4a"]
G2D = {"B0": "B0 (no warm-up)", "H1_b100": "H1 warm-up 100", "H1_b1000": "H1 warm-up 1,000", "CFY": "CFY",
       "H2_k1": "H2 k = 1", "H2_k4": "H2 k = 4", "H3a": "H3a composition", "H4a": "H4a XOR constant word"}
rows = []
for g in order:
    for n in sorted({n for gg, n in g2 if gg == g}):
        head, rs = g2[(g, n)]
        N = len(rs)
        assert N == head["config"]["samples"]
        m2 = sum(r["m2"] for r in rs)
        m3 = sum(r["k_perm"] >= 16 for r in rs)
        lo, hi = M.wilson(m3, N)
        app = rs[0]["m1"] is not None
        m1 = f"{sum(r['m1'] for r in rs)}" if app else "n/a"
        ex = f"{sum(r['exact'] for r in rs)}" if app else "n/a"
        med = sorted(r["elapsed"] for r in rs)[N // 2] if N % 2 else sum(sorted(r["elapsed"] for r in rs)[N // 2 - 1:N // 2 + 1]) / 2
        rows.append([G2D[g], n, N, m1, ex, m2, f"{m3} ({100 * m3 / N:.1f}%) [{100 * lo:.1f}, {100 * hi:.1f}]", f"{med:.2f}"])
S.append("## Table 7.3  The WP3 recovery method applied without adaptation (WP5 G2)\n\n"
         "The attacker assumes the logistic map with r = 3.99 and the known warm-up, and runs the WP3 method "
         "unchanged (12 least reliable positions, at most 6 symbol changes). Counts out of the samples per cell; "
         "M3₁₆ with Wilson 95% interval in percent. M1 and exact are not applicable (n/a) where no logistic "
         "observation-start state exists or the model does not match the generator. Time: median seconds per sample "
         "on machine B with three worker processes on two physical cores.\n\n"
         + md(["group", "n", "samples", "M1", "exact", "M2", "M3₁₆", "time (s)"], rows))

rows = []
for g in ("H1_b100", "H1_b1000"):
    for n in sorted({n for gg, n in g2 if gg == g}):
        A = {r["i"]: r["k_perm"] >= 16 for r in g2[(g, n)][1]}
        B = {r["i"]: r["k_perm"] >= 16 for r in g2[("B0", n)][1]}
        ids = sorted(set(A) & set(B))
        a = sum(A[i] and B[i] for i in ids); b = sum(A[i] and not B[i] for i in ids)
        c = sum(B[i] and not A[i] for i in ids); d = len(ids) - a - b - c
        dlt, (lo, hi) = M.newcombe10(a, b, c, d)
        rows.append([G2D[g] + " − B0", n, f"{100 * dlt:+.1f}", f"[{100 * lo:+.1f}, {100 * hi:+.1f}]",
                     f"{b} / {c}", f"{M.mcnemar_exact(b, c):.2g}"])
S.append("## Table 7.4  Paired difference in M3₁₆, warm-up minus no warm-up (WP5 G2)\n\n"
         "Same x₀ in both groups. Difference in percentage points with Newcombe method-10 95% interval; discordant "
         "pairs (warm-up only / no-warm-up only) and exact McNemar p. The preregistered expectation Q1 concerns "
         "warm-up 1,000 at n = 64; the other rows are descriptive. No multiplicity correction.\n\n"
         + md(["comparison", "n", "difference (pp)", "95% interval", "discordant", "p"], rows))

# ---- post hoc recomputation of the H4a challenges (no recovery)
h4 = []
for n in sorted({n for gg, n in g2 if gg == "H4a"}):
    head, rs = g2[("H4a", n)]
    seeds = head["config"]["seeds"]
    cnt = head["config"]["samples"]
    x0 = np.random.default_rng(seeds["x0"]).random(500)[:cnt]
    K32 = np.random.default_rng(seeds["extra"]).integers(0, 2 ** 32, cnt, dtype=np.uint64)
    r = np.full(cnt, 3.99)
    base = L.sort_values("base", None, x0, r, 2 * n, burn=0)
    xor = L.sort_values("xorconst", None, x0, r, 2 * n, burn=0, K32=K32)
    same_obs = [np.array_equal(np.argsort(base[i, :n], kind="stable"), np.argsort(xor[i, :n], kind="stable"))
                for i in range(cnt)]
    same_both = [s and np.array_equal(np.argsort(base[i, n:], kind="stable"), np.argsort(xor[i, n:], kind="stable"))
                 for i, s in enumerate(same_obs)]
    bits = [int(k).bit_length() for k in K32]
    succ = [r_["i"] for r_ in rs if r_["m2"]]
    h4.append((n, cnt, sum(same_obs), sum(same_both), min(bits), sorted(bits)[1],
               [(i, hex(int(K32[i])), bits[i], same_obs[i], same_both[i]) for i in succ]))
S.append("## Table A7.2  H4a in G2: does XOR with the constant word change the permutation? (post hoc recomputation)\n\n"
         "For each sample, K and x₀ are regenerated from the seeds recorded in the G2 header, and the permutations "
         "of the observed and next windows are compared with those of the unpatched logistic orbit (r = 3.99, no "
         "warm-up). No recovery is rerun.\n\n"
         + md(["n", "samples", "observed permutation unchanged", "observed and next unchanged",
               "shortest K (bits)", "second shortest K (bits)", "recorded M2 successes (i, K, bits, unchanged obs., unchanged both)"],
              [[n, c, so, sb, b1, b2, "; ".join(f"{i}, {k}, {b}, {o}, {t}" for i, k, b, o, t in s) or "—"]
               for n, c, so, sb, b1, b2, s in h4]))

# ====================================================================== G3
head, trs = M.W.load_jsonl(os.path.join(WP5, "records", "G3", "G3_time.jsonl"))
env = head["env"]
objs = head["config"]["objects"]


def med(v):
    v = sorted(v)
    m = len(v)
    return v[m // 2] if m % 2 else (v[m // 2 - 1] + v[m // 2]) / 2


def warm(o, n, key=None):
    vals = [r["ns"] for r in trs if r["obj"] == o and r["n"] == n and not r["cold"]]
    return med([(sum(t.values()) if key is None else sum(t[k] for k in key)) for t in vals]) / 1e6


mh, mrs = M.W.load_jsonl(os.path.join(WP5, "records", "G3", "G3_mem.jsonl"))
mem = {(r["obj"], r["n"]): r["maxrss_after_mb"] - r["maxrss_before_mb"] for r in mrs}
G3D = {"B0": "B0 (warm-up 1,000)", "H1_b10000": "H1 warm-up 10,000", "H2_k8": "H2 k = 8", "H3a": "H3a",
       "H3b": "H3b", "H4a": "H4a", "H4b": "H4b", "CFY": "CFY", "CFY_rej": "CFY, rejection sampling"}
rows = []
b0 = {n: warm("B0", n) for n in head["config"]["ns"]}
for o in objs:
    e65, e262 = warm(o, 65536), warm(o, 262144)
    rows.append([G3D.get(o, o), f"{e65:.1f}", f"{e262:.1f}", f"{warm(o, 262144, ('init', 'gen')):.1f}",
                 f"{warm(o, 262144, ('order',)):.1f}", f"{warm(o, 262144, ('apply', 'inv')):.1f}",
                 f"{e262 / b0[262144]:.2f}", f"{mem[(o, 262144)]:.1f}"])
S.append("## Table 7.5  Cost of generating and applying one permutation (WP5 G3)\n\n"
         f"Machine B ({env['cpu']}), Python {env['python']}, NumPy {env['numpy']}, cryptography {env['cryptography']}; "
         "single process. Steady-state medians of 20 runs in milliseconds (the first run is reported separately as "
         "cold start in the WP5 tables). Chaotic orbits and the Fisher–Yates loop are pure Python scalar loops; "
         "argsort is NumPy's C implementation. The figures describe this implementation, not the algorithms.\n\n"
         + md(["object", "end-to-end, n = 65,536", "end-to-end, n = 262,144", "init + generate", "sort or shuffle",
               "apply + inverse", "ratio to B0", "peak memory increase (MB)"], rows))

# ====================================================================== consistency with wp5/tables
t5 = open(os.path.join(WP5, "tables", "WP5_表格.md"), encoding="utf-8").read()
for g in groups:
    acc, *_ = cell(g, 65536)
    m = re.search(rf"\| {re.escape(name[g])} \| 65536 \| [0-9.]+ \| ([0-9.]+) \|", t5)
    assert m and abs(float(m.group(1)) - acc) < 5e-5, (name[g], acc)
assert "| B0 | 64 | 500 | 360/500（72.0%） | 467/500（93.4%） | 327 |" in t5
assert any(n == 64 and so >= 1 for n, c, so, sb, *_ in h4)

head_txt = ("<!-- Generated by make_sec7_tables.py from the WP5 records; do not edit by hand. -->\n"
            "# Section 7 tables\n\nSource records (SHA-256, first 16 hex digits):\n\n"
            + md(["file", "sha256"], sorted(SRC.items())) + "\n")
blocks = []
for t in S:
    if t.startswith("## "):
        blocks.append([t])
    else:
        blocks[-1].append(t)
main = [b for b in blocks if not b[0].startswith("## Table A")]
app = [b for b in blocks if b[0].startswith("## Table A")]
key = lambda b: int(re.match(r"## Table A?7\.(\d+)", b[0]).group(1))
main.sort(key=key); app.sort(key=key)
open(OUT, "w", encoding="utf-8").write(head_txt + "# Main text\n\n" + "\n".join("\n".join(b) for b in main)
                                       + "\n# Appendix\n\n" + "\n".join("\n".join(b) for b in app))
print("written", OUT)

# ====================================================================== copy grids into the drafts
ZH = {"group": "组", "Bonferroni interval": "Bonferroni 区间", "non-degenerate, n = 65,536": "非退化样本，n = 65,536",
      "samples": "样本", "time (s)": "耗时（秒）", "comparison": "比较", "difference (pp)": "差（百分点）",
      "95% interval": "95% 区间", "discordant": "不一致对", "object": "对象",
      "end-to-end, n = 65,536": "端到端，n = 65,536", "end-to-end, n = 262,144": "端到端，n = 262,144",
      "init + generate": "初始化 + 生成", "sort or shuffle": "排序或洗牌", "apply + inverse": "应用 + 逆置换",
      "ratio to B0": "与 B0 之比", "peak memory increase (MB)": "峰值内存增量（MB）"}
ZH_CELL = {"B0 (warm-up 1,000)": "B0（预热 1,000）", "H1 warm-up 0": "H1 预热 0", "H1 warm-up 10,000": "H1 预热 10,000",
           "H3a composition": "H3a 逐步复合", "H3b sum of two orbits": "H3b 两轨相加",
           "H4a XOR constant word": "H4a 异或常数字", "H4b XOR second orbit": "H4b 异或第二条流",
           "B0 (no warm-up)": "B0（不预热）", "H1 warm-up 100": "H1 预热 100", "H1 warm-up 1,000": "H1 预热 1,000",
           "H1 warm-up 100 − B0": "H1 预热 100 − B0", "H1 warm-up 1,000 − B0": "H1 预热 1,000 − B0",
           "CFY, rejection sampling": "CFY，拒绝采样"}


def grid(num):
    blk = next(b for b in blocks if b[0].startswith(f"## Table {num} "))
    return [l for l in blk[0].splitlines() if l.startswith("|")]


def zh_grid(lines):
    out = []
    for i, l in enumerate(lines):
        cells = [c.strip() for c in l.strip("|").split("|")]
        if i == 0:
            cells = [ZH.get(c, c) for c in cells]
        elif i > 1:
            cells = [ZH_CELL.get(c, c.replace("n/a", "不适用")) for c in cells]
        out.append("| " + " | ".join(cells) + " |")
    return out


for path, conv in ((os.path.join(HERE, "..", "07_countermeasures.md"), lambda g: g),
                   (os.path.join(HERE, "..", "07_countermeasures_zh.md"), zh_grid)):
    if not os.path.exists(path):
        continue
    txt = open(path, encoding="utf-8").read()
    for num in ("7.2", "7.3", "7.4", "7.5"):
        a, b = f"<!-- table:{num} -->", f"<!-- /table:{num} -->"
        assert a in txt and b in txt, (path, num)
        i, j = txt.index(a) + len(a), txt.index(b)
        txt = txt[:i] + "\n" + "\n".join(conv(grid(num))) + "\n" + txt[j:]
    open(path, "w", encoding="utf-8").write(txt)
    print("tables copied into", os.path.basename(path))
