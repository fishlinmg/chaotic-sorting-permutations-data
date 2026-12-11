"""Figure 2: how fixed-point ambiguity changes with the permutation length and with warm-up (WP1, exhaustive counts).

Data: wp1/records/E1.jsonl (main grid: w = 12–24, warm-up 0–1000, n = 8–256) and wp1/records/E2.jsonl (n scan 2–64,
w = 12, 16, 20); logistic map, r = 3.99, all 2^w seeds, mirror pairs merged ("de-mirrored", field
result.<layer>.mirror.stats_mod_mirror). Every value is an exact count over all seeds, so no sampling interval is drawn.

A  Candidate seeds per seed (seed_median, seed_p90: quantiles over seeds of the size of the seed's own class) vs n.
   The 90th percentile is a quantile of that distribution, not a confidence bound.
B  Class-count loss log2(keys / classes) of the state, byte and permutation layers vs n, w = 20, no warm-up.
C  Number of distinct first observed states and of distinct permutations vs warm-up, w = 16, n = 32.
The script asserts the numbers quoted in Sections 3.2–3.3 (median 1 first at n = w; 79 permutations at warm-up 1000;
657 of 662 at warm-up 100) and that E1 and E2 agree wherever both exist.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from figstyle import CAT, HERE, INK, INK2, MUTED, save

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REC = os.path.join(ROOT, "wp1", "records")


def load(name):
    return [json.loads(l) for l in open(os.path.join(REC, name), encoding="utf-8") if l.strip()]


def mm(layer):
    return layer["mirror"]["stats_mod_mirror"]


E1 = {(r["config"]["w"], r["config"]["burn"], r["config"]["n"]): r["result"]
      for r in load("E1.jsonl") if "method" not in r["config"]}
E2 = {(r["config"]["w"], r["config"]["n"]): r["result"] for r in load("E2.jsonl")}
assert all(r["config"]["r"] == 3.99 for r in load("E1.jsonl") + load("E2.jsonl"))
for (w, b, n), x in E1.items():                         # E1 and E2 agree where both exist
    if b == 0 and (w, n) in E2:
        assert mm(x["perm"]) == mm(E2[(w, n)]["perm"]), (w, n)

WS = (12, 16, 20)
NS = sorted({n for (_, n) in E2})
first1 = {w: min(n for n in NS if mm(E2[(w, n)]["perm"])["seed_median"] == 1) for w in WS}
assert first1 == {12: 12, 16: 16, 20: 20}

fig = plt.figure(figsize=(7.2, 2.9))
gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1, 1], wspace=0.5)

# ---- A: candidate seeds vs n
axA = fig.add_subplot(gs[0])
for w, col, mk in zip(WS, CAT, ("o", "s", "D")):
    med = [mm(E2[(w, n)]["perm"])["seed_median"] for n in NS]
    p90 = [mm(E2[(w, n)]["perm"])["seed_p90"] for n in NS]
    axA.plot(NS, med, color=col, lw=1.4)
    axA.plot(NS, p90, color=col, lw=1.0, ls="--")
    axA.plot([w], [1], marker=mk, color=col, ms=5, zorder=4, ls="none")
axA.set_yscale("log")
ymaxA = max(mm(E2[(w, n)]["perm"])["seed_p90"] for w in WS for n in NS)
assert ymaxA == 262801                                      # w = 20, n = 2
axA.set_ylim(0.7, 5e5)
assert ymaxA < axA.get_ylim()[1]                            # no point is clipped
axA.set_xlim(2, 64)
axA.set_xticks([2, 12, 20, 32, 48, 64])
axA.set_yticks([1, 10, 100, 1e3, 1e4, 1e5])
axA.set_yticklabels(["1", "10", "10²", "10³", "10⁴", "10⁵"])
axA.minorticks_off()
axA.set_xlabel("permutation length n")
axA.set_ylabel("candidate seeds per seed (de-mirrored)")
axA.set_title("A  Candidates per seed", loc="left", color=INK2, fontsize=8.5)
hA = [Line2D([], [], color=c, lw=1.4, marker=m, ms=4, label=f"w = {w}") for w, c, m in zip(WS, CAT, ("o", "s", "D"))]
hA += [Line2D([], [], color=INK2, lw=1.4, label="median"), Line2D([], [], color=INK2, lw=1.0, ls="--", label="90th percentile")]
axA.legend(handles=hA, loc="upper right", fontsize=6.8, handlelength=1.8)

# ---- B: loss by layer, w = 20
axB = fig.add_subplot(gs[1])
n1 = sorted(n for (w, b, n) in E1 if w == 20 and b == 0)
nB = [n for n in NS if n >= 4]
axB.plot(nB, [mm(E2[(20, n)]["perm"])["log2_loss"] for n in nB], color=CAT[0], lw=1.2)
lay = [("perm", "permutation", CAT[0], "o", "full"), ("byte", "byte", CAT[1], "s", "none"),
       ("state", "state", INK, "^", "none")]
for L, lab, col, mk, fill in lay:
    y = [mm(E1[(20, 0, n)][L])["log2_loss"] for n in n1]
    axB.plot(n1, y, ls="none", marker=mk, color=col, mfc=col if fill == "full" else "none", ms=5 if L != "state" else 4,
             label=f"{lab} layer", zorder=3)
st = mm(E1[(20, 0, 256)]["state"])["log2_loss"]
by = mm(E1[(20, 0, 256)]["byte"])["log2_loss"]
pe = mm(E1[(20, 0, 256)]["perm"])["log2_loss"]
assert abs(st - 0.193) < 5e-4 and abs(by - 0.195) < 5e-4 and abs(pe - 0.311) < 5e-4
axB.set_xscale("log", base=2)
axB.set_xticks([4, 8, 16, 32, 64, 256])
axB.set_xticklabels(["4", "8", "16", "32", "64", "256"])
axB.set_yscale("log")
axB.set_ylim(0.06, 120)
axB.set_yticks([0.1, 0.3, 1, 3, 10])
axB.set_yticklabels(["0.1", "0.3", "1", "3", "10"])
axB.spines["left"].set_bounds(0.06, 30)
axB.minorticks_off()
axB.set_xlabel("permutation length n (log scale)")
axB.set_ylabel("loss log₂(keys / classes), bits")
axB.set_title("B  Loss by layer, w = 20", loc="left", color=INK2, fontsize=8.5)
axB.text(4.2, 0.085, f"state {st:.3f} and byte {by:.3f} bits\nat every n (markers overlap)", fontsize=6.5, color=INK2)
axB.legend(loc="upper right", fontsize=6.8, handlelength=1.2)

# ---- C: warm-up, w = 16, n = 32
axC = fig.add_subplot(gs[2])
burns = sorted(b for (w, b, n) in E1 if w == 16 and n == 32)
xs = np.arange(len(burns))
fs = [E1[(16, b, 32)]["state"]["classes"] for b in burns]
pc = [E1[(16, b, 32)]["perm"]["classes"] for b in burns]
assert fs == [E1[(16, b, 32)]["distinct_first_states"] for b in burns]
assert dict(zip(burns, pc))[1000] == 79 and (dict(zip(burns, fs))[100], dict(zip(burns, pc))[100]) == (662, 657)
axC.plot(xs, fs, color=INK, marker="^", mfc="none", label="first observed states")
axC.plot(xs, pc, color=CAT[0], marker="o", label="permutations")
axC.set_yscale("log")
axC.set_ylim(40, 1e5)
axC.set_yticks([100, 1e3, 1e4, 1e5])
axC.set_yticklabels(["10²", "10³", "10⁴", "10⁵"])
axC.minorticks_off()
axC.set_xticks(xs)
axC.set_xticklabels([str(b) for b in burns], rotation=90)
axC.set_xlabel("warm-up steps (not to scale)")
axC.set_ylabel("distinct values over 2¹⁶ seeds")
axC.set_title("C  Warm-up, w = 16, n = 32", loc="left", color=INK2, fontsize=8.5)
axC.annotate("both 79", (xs[-1], 79), xytext=(xs[-1] - 3.2, 250), fontsize=6.8, color=INK2,
             arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
axC.legend(loc="upper right", fontsize=6.8, handlelength=1.6)

digest = save(fig, "fig2_fixed_point")
print("fig2 written", digest)
