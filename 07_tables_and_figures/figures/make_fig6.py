"""Figure 6: controlled neighbours (E1): representable distance, precision and quantization of the start.

Data: 论文/创新性复核_20261115/E1/records/float_<map>_p<p>.jsonl (floating-point convention, 200 true states per map,
shared across precisions) and E1/tables/事后_簇区间.json (post hoc percentile-bootstrap intervals with true states
as clusters, B = 2000, written by E1/posthoc_cluster.py). The script recomputes every count from the records and
asserts that it equals the count stored with the interval, so the intervals belong to the plotted numbers.

A  n = 64: share of neighbours whose orbit coincides with the true orbit within the window (merge_t <= 64; merge_t is
   the 1-based time index of the first bit-identical state), vs the distance k in representable steps, per precision p.
   Intervals: post hoc cluster bootstrap, not the preregistered Wilson intervals. An all-zero cell has the degenerate
   bootstrap interval [0, 0], which is no evidence that the population rate is zero; such cells are drawn as open
   markers on the zero line and labelled 0/N in the caption.
B  Absolute offset delta = 2^-40, n = 64: every neighbour falls into one of three outcomes: start rounds back to x1;
   distinct start that coincides within the window; distinct start without coincidence. Skipped neighbours are
   counted separately (none at this offset; asserted).
Precisions are dodged horizontally in A for legibility; the tested k are exactly 1, 4, 16, 256, 4096.
"""
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from figstyle import CAT, HERE, INK, INK2, MUTED, save

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
E1D = os.path.join(ROOT, "论文", "创新性复核_20261115", "E1")
MAPS = ["Logistic, r = 3.99", "Logistic, r = 4", "Skew tent, p = 0.4", "3x mod 1"]
PS = (24, 32, 40, 53)
KS = (1, 4, 16, 256, 4096)
N = 64

rec = {}
for f in sorted(glob.glob(os.path.join(E1D, "records", "float_*.jsonl"))):
    _, mid, p = os.path.basename(f)[:-6].split("_")
    rows = [json.loads(l) for l in open(f, encoding="utf-8")]
    assert rows[0]["kind"] == "header" and rows[0]["n_truth"] == 200 == len(rows) - 1
    rec[(int(mid), int(p[1:]))] = rows[1:]
assert len(rec) == 16

ci = {(c["map"], c["p"], c["control"], c["level"], c["n"]): c
      for c in json.load(open(os.path.join(E1D, "tables", "事后_簇区间.json"), encoding="utf-8"))["cells"]}


def merged(nb):
    return nb.get("merge_t") is not None and nb["merge_t"] <= N


def count_k(mid, p, k):
    nbs = [nb for r in rec[(mid, p)] for nb in r["neighbours"]
           if nb["control"] == "k" and nb["level"] == k and not nb.get("skipped")]
    return sum(map(merged, nbs)), len(nbs)


A = {}
for mid in range(4):
    for p in PS:
        for k in KS:
            m, t = count_k(mid, p, k)
            c = ci[(mid, p, "k", k, N)]
            assert (c["merged"], c["trials"]) == (m, t), (mid, p, k)
            A[(mid, p, k)] = (m, t, c["ci"])
# numbers quoted in Section 5.5 (k = 1, n = 64)
q = {0: (24.2, 22.5, 24.5, 23.8), 1: (19.5, 15.5, 16.0, 14.2)}
for mid, vals in q.items():
    got = tuple(round(100 * A[(mid, p, 1)][0] / A[(mid, p, 1)][1], 1) for p in PS)
    assert got == vals, (mid, got)
assert all(A[(mid, p, k)][0] == 0 for mid in range(4) for p in PS for k in (256, 4096))

B = {}
for mid in range(4):
    for p in PS:
        nbs = [nb for r in rec[(mid, p)] for nb in r["neighbours"] if nb["control"] == "delta" and nb["level"] == 40]
        assert not any(nb.get("skipped") for nb in nbs)
        same = sum(bool(nb.get("start_equal")) for nb in nbs)
        ds = [nb for nb in nbs if not nb.get("start_equal")]
        mg = sum(map(merged, ds))
        B[(mid, p)] = (same, mg, len(ds) - mg, len(nbs))
assert all(B[(mid, 24)][0] == B[(mid, 24)][3] == 1600 for mid in range(4))       # p = 24: no distinct start
assert all(B[(mid, 53)][0] == 0 and B[(mid, 53)][1] == 0 for mid in range(4))    # p = 53: distinct, none merged

fig = plt.figure(figsize=(7.2, 4.6))
gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.62], hspace=0.75, wspace=0.18)
PCOL = dict(zip(PS, CAT))
PMK = dict(zip(PS, ("o", "s", "D", "^")))
dodge = dict(zip(PS, (-0.09, -0.03, 0.03, 0.09)))
zeros = []
for mid in range(4):
    ax = fig.add_subplot(gs[0, mid])
    for p in PS:
        xs = np.array([np.log2(k) for k in KS]) / 2 + dodge[p] * 2
        ys, lo, hi, zero = [], [], [], []
        for k in KS:
            m, t, (a, b) = A[(mid, p, k)]
            ys.append(m / t)
            lo.append(m / t - a)
            hi.append(b - m / t)
            zero.append(m == 0)
            if m == 0:
                zeros.append((mid, p, k, t))
        ys, zero = np.array(ys), np.array(zero)
        ax.plot(xs, ys, color=PCOL[p], lw=1.0, zorder=2)
        ax.errorbar(xs[~zero], ys[~zero], yerr=[np.array(lo)[~zero], np.array(hi)[~zero]], fmt=PMK[p], color=PCOL[p],
                    ms=3.8, elinewidth=0.9, capsize=0, zorder=3)
        ax.plot(xs[zero], ys[zero], ls="none", marker=PMK[p], mfc="none", mec=PCOL[p], ms=3.8, zorder=3)
    ax.set_xticks(np.array([np.log2(k) for k in KS]) / 2)
    ax.set_xticklabels([str(k) for k in KS])
    ax.set_ylim(-0.01, 0.32)
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    if mid == 0:
        ax.set_yticklabels(["0", "10%", "20%", "30%"])
        ax.set_ylabel("coincide within n = 64")
    else:
        ax.set_yticklabels([])
    ax.set_title(("A  " if mid == 0 else "") + MAPS[mid], loc="left", color=INK2, fontsize=8)
hA = [Line2D([], [], color=PCOL[p], marker=PMK[p], ms=4, lw=1.0, label=f"p = {p}" + (" (binary64)" if p == 53 else ""))
      for p in PS]
hA.append(Line2D([], [], color=MUTED, marker="o", mfc="none", ls="none", ms=4, label="0 of N (no interval)"))
fig.legend(handles=hA, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0), fontsize=7)

OUT3 = [("start rounds back to x₁", MUTED), ("distinct start, coincides", CAT[0]), ("distinct start, no coincidence", "#c6d9f1")]
for mid in range(4):
    ax = fig.add_subplot(gs[1, mid])
    for j, p in enumerate(PS):
        same, mg, nm, tot = B[(mid, p)]
        left = 0
        for v, (_, col) in zip((same, mg, nm), OUT3):
            if v:
                ax.barh(j, v / tot, left=left, color=col, height=0.62)
            left += v / tot
    ax.set_yticks(range(len(PS)))
    ax.set_yticklabels([f"p = {p}" for p in PS] if mid == 0 else [])
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "50%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    ax.set_title(MAPS[mid], loc="left", color=INK2, fontsize=8)
fig.text(0.5, 0.47, "distance k from x₁ in representable steps (log scale)", ha="center", fontsize=7.5, color=INK2)
fig.text(0.5, 0.035, "share of the 1,600 neighbours per cell", ha="center", fontsize=7.5, color=INK2)
fig.text(0.075, 0.375, "B  Absolute offset δ = 2⁻⁴⁰, n = 64: what happens to the neighbour's start", fontsize=8.5, color=INK2)
hB = [plt.Rectangle((0, 0), 1, 1, color=c, label=l) for l, c in OUT3]
fig.legend(handles=hB, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), fontsize=7)

digest = save(fig, "fig6_e1_neighbours")
print("fig6 written", digest)
print("zero cells (map, p, k, N):", [(m, p, k, t) for m, p, k, t in zeros if k <= 16])
print("delta 2^-40:", {k: v for k, v in B.items()})
