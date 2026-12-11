"""Figure 5: prediction without bit-exact recovery comes from machine-state coincidence (post hoc, WP3 records).

Data: 论文/创新性复核_20261115/诊断_WP3/out/<cell>.jsonl (per-sample diagnostic of all 12,000 WP3 samples;
fields exact, m3_16, merge_t, x1, value). merge_t is the 0-based index from the observation-start state, i.e. the
number of map updates after x₁ at which the returned orbit first equals the true orbit bit for bit.

A  One example, chosen by a fixed rule: in the cell logistic r = 3.99, n = 64, the non-exact sample with M3₁₆ whose
   merge_t is largest (ties: smallest index i). Both orbits are regenerated from the recorded x₁ and returned value
   with the WP3 step function (no recovery is rerun); the distance is counted in representable binary64 steps.
B  Number of updates to the first coincidence for all non-exact samples with M3₁₆, per configuration.
C  The 500 samples of the cell logistic r = 3.99, n = 64 split by exact recovery and prediction.
The script asserts the counts quoted in Section 5.2 (1,150 samples; 74/31/15/20 in the example cell; latest step 21).
"""
import collections
import glob
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

from figstyle import CAT, HERE, INK, INK2, METRIC, MUTED, save

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DIAG = os.path.join(ROOT, "论文", "创新性复核_20261115", "诊断_WP3", "out")
sys.path.insert(0, os.path.join(ROOT, "wp3"))
import challenger as C  # noqa: E402

CFG = [("logistic_3.99", "Logistic, r = 3.99", "logistic", 3.99), ("logistic_4.0", "Logistic, r = 4", "logistic", 4.0),
       ("tent_0.4", "Skew tent, p = 0.4", "tent", 0.4), ("sawtooth3_none", "3x mod 1", "sawtooth3", None)]

cells = {}
for p in glob.glob(os.path.join(DIAG, "*_n*.jsonl")):
    b = os.path.basename(p)[:-6]
    if b.startswith(("intervals", "meta")):
        continue
    key, n = b.rsplit("_n", 1)
    cells[(key, int(n))] = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
assert len(cells) == 24 and all(len(v) == 500 for v in cells.values())

gap = {k: [r for r in rs if not r["exact"] and r["m3_16"]] for k, rs in cells.items()}
assert sum(len(v) for v in gap.values()) == 1150
assert all(r.get("merge_t") is not None for v in gap.values() for r in v)
merge = {key: [r["merge_t"] for (k, n), v in gap.items() if k == key for r in v] for key, *_ in CFG}
assert max(max(v) for v in merge.values()) == 21
ex = collections.Counter(min(r["merge_t"], 4) for r in gap[("logistic_3.99", 64)])
assert (ex[1], ex[2], ex[3], ex[4]) == (74, 31, 15, 20), ex

# ---- panel A samples (fixed rules)
def bits(x):
    return int(np.array([x], dtype=np.float64).view(np.int64)[0])


def orbits(r, L):
    T, V = [r["x1"]], [r["value"]]
    for _ in range(L - 1):
        T.append(float(C.step_binary64(T[-1], "logistic", 3.99)))
        V.append(float(C.step_binary64(V[-1], "logistic", 3.99)))
    return T, V


def same_branch(r):
    T, V = orbits(r, r["merge_t"] + 1)
    k = r["merge_t"] - 1
    return (T[k] < 0.5) == (V[k] < 0.5)


pool = sorted(gap[("logistic_3.99", 64)], key=lambda r: (-r["merge_t"], r["i"]))
s1 = pool[0]                                              # latest coincidence in the cell
s2 = next(r for r in pool if same_branch(r))              # latest same-branch coincidence
examples = [(s1, "same branch" if same_branch(s1) else "cross branch"), (s2, "same branch")]
if s2["i"] == s1["i"]:
    examples = examples[:1]
L = max(r["merge_t"] for r, _ in examples) + 4

fig = plt.figure(figsize=(7.2, 4.8))
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.36], width_ratios=[1, 1.1], hspace=0.7, wspace=0.42)
axA = fig.add_subplot(gs[0, 0])
YZ = 0.25                                                  # position of the "0" band on the log axis
for (r, kind), col, mk in zip(examples, (CAT[0], CAT[1]), ("o", "D")):
    T, V = orbits(r, L)
    d = [abs(bits(a) - bits(b)) for a, b in zip(T, V)]
    m = r["merge_t"]
    assert d[m] == 0 and all(x > 0 for x in d[:m]) and all(x == 0 for x in d[m:])
    axA.plot(range(m + 1), d[:m] + [YZ], color=col, marker=mk, markevery=list(range(m)),
             label=f"sample {r['i']}, {kind}")
    axA.scatter(range(m, L), [YZ] * (L - m), marker=mk, color=col, s=14, zorder=3)
axA.set_yscale("log")
axA.set_ylim(YZ * 0.5, 1e15)
axA.axhspan(YZ * 0.5, YZ * 2, color="#eef3fb", zorder=0)
for yb in (YZ * 3.2, YZ * 4.6):                               # axis-break marks: the 0 band is not on the log scale
    axA.annotate("", xy=(0.018, yb * 1.25), xytext=(-0.018, yb / 1.25), xycoords=("axes fraction", "data"),
                 arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8), annotation_clip=False)
ticks = [YZ, 1e3, 1e6, 1e9, 1e12, 1e15]
axA.set_yticks(ticks)
axA.set_yticklabels(["0", "10³", "10⁶", "10⁹", "10¹²", "10¹⁵"])
axA.minorticks_off()
axA.set_xlabel("map updates after x₁")
axA.set_ylabel("distance in representable binary64 steps")
axA.set_title("A  Two examples, logistic r = 3.99, n = 64", loc="left", color=INK2, fontsize=8.5)
axA.set_xticks(range(0, L, 2))
axA.legend(loc="center left", bbox_to_anchor=(0.0, 0.52), fontsize=6.8, handlelength=1.6)

# ---- panel B
axB = fig.add_subplot(gs[0, 1])
steps = np.arange(0, 22)
for (key, name, *_), col in zip(CFG, CAT):
    v = np.array(merge[key])
    y = [(v <= k).mean() for k in steps]
    axB.step(steps, y, where="post", color=col, label=f"{name} (N = {len(v)})")
axB.set_xlabel("map updates to the first coincidence")
axB.set_ylabel("cumulative share of samples")
axB.set_ylim(0, 1.02)
axB.set_xlim(0, 21.5)
axB.set_xticks([0, 1, 2, 4, 8, 12, 16, 21])
axB.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
axB.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
axB.set_title("B  All 1,150 predictions without exact recovery", loc="left", color=INK2, fontsize=8.5)
axB.legend(loc="lower right")

# ---- panel C
axC = fig.add_subplot(gs[1, :])
rs = cells[("logistic_3.99", 64)]
assert all(r["m3_16"] for r in rs if r["exact"])
parts = [("exact recovery, next permutation predicted", sum(r["exact"] and r["m3_16"] for r in rs), METRIC["exact"][1]),
         ("not exact, predicted (orbits coincide)", sum((not r["exact"]) and r["m3_16"] for r in rs), CAT[0]),
         ("not predicted", sum(not r["m3_16"] for r in rs), MUTED)]
assert [p[1] for p in parts] == [336, 140, 24] and sum(p[1] for p in parts) == 500
left = 0
axC.set_axisbelow(True)
for label, k, col in parts:
    axC.barh([0], [k], left=left, height=0.5, color=col, edgecolor="white", linewidth=1.2, zorder=2)  # true width k
    short = {"exact recovery, next permutation predicted": "exact, predicted",
             "not exact, predicted (orbits coincide)": "not exact, predicted",
             "not predicted": "not predicted"}[label]
    if k >= 100:
        axC.text(left + k / 2, 0, f"{short}: {k}", ha="center", va="center", fontsize=7.5, color="white", zorder=3)
    else:
        axC.annotate(f"{short}: {k}", (left + k / 2, 0.26), xytext=(left + k / 2 - 40, 0.62), fontsize=7.5,
                     color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    left += k
axC.grid(False)
axC.set_xlim(0, 500)
axC.set_ylim(-0.45, 0.9)
axC.set_yticks([])
axC.set_xticks([0, 100, 200, 300, 400, 500])
axC.set_xlabel("samples (of 500)")
axC.spines["left"].set_visible(False)
axC.set_title("C  Logistic r = 3.99, n = 64: all 500 samples", loc="left", color=INK2, fontsize=8.5)
digest = save(fig, "fig5_merging")
print("fig5 written", digest, "examples:", [(r["i"], r["merge_t"], k) for r, k in examples])
