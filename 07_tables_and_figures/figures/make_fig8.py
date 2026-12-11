"""Figure 8: detectability and recoverability of patched generators are different questions (WP5 G1, G2).

Data: wp5/records/G1/ (distinguisher, r ~ U[3.9, 4), 2,000 + 2,000 per cell) and wp5/records/G2/ (WP3 recovery method,
unchanged, r = 3.99, 250–500 samples per cell). All numbers are computed with the functions of wp5/make_tables.py,
as for Tables 7.2–7.3, and the plotted values are checked against the grids of Tables 7.2 and 7.3 in
07_countermeasures.md.

A  D* accuracy at n = 65,536 (the preregistered primary length) with Bonferroni-adjusted interval (12 groups), and the
   post hoc accuracy after removing samples whose unpatched orbit repeats a value (95% interval).
B  Share of samples with M3₁₆ at n = 64, Wilson 95% interval. 0 of N is drawn as 0 with its upper bound, not as
   "secure"; the recovery method was not adapted to any patch.
Rows are aligned by generator, but the two experiments differ in r (distribution vs 3.99), n and samples, so the
panels are not a joint or paired comparison. Groups not run in an experiment are marked "not run".
"""
import importlib.util
import os
import re
import sys

import matplotlib.pyplot as plt
import numpy as np

from figstyle import CAT, HERE, INK, INK2, MUTED, save

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
WP5 = os.path.join(ROOT, "wp5")
sys.path.insert(0, WP5)
spec = importlib.util.spec_from_file_location("wp5_make_tables", os.path.join(WP5, "make_tables.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

g1 = M.load_g1()
g2 = M.load_g2()
gid = {g1[(g, 65536)][0]["config"]["name"]: g for g, n in g1 if n == 65536 and g >= 0}


def dstar(g, n, keep=None):
    pos = g1[(g, n)][1]["dec"]["Dstar"]
    neg = g1[(-1, n)][1]["dec"]["Dstar"]
    if keep is not None:
        pos = [p for p, t in zip(pos, keep) if t]
    kT, nT, kF, nF = pos.count("1"), len(pos), neg.count("1"), len(neg)
    acc, ci = M.acc_ci(kT, nT, kF, nF, M.Z95)
    _, cib = M.acc_ci(kT, nT, kF, nF, M.ZB)
    return acc, ci, cib


ROWS = [  # label, G1 name, G2 group
    ("no warm-up", "H1 b=0", "B0"),
    ("warm-up 100", None, "H1_b100"),
    ("warm-up 1,000", "B0", "H1_b1000"),
    ("warm-up 10,000", "H1 b=10000", None),
    ("low digits, k = 1", "H2 k=1", "H2_k1"),
    ("low digits, k = 2", "H2 k=2", None),
    ("low digits, k = 4", "H2 k=4", "H2_k4"),
    ("low digits, k = 8", "H2 k=8", None),
    ("low digits, k = 12", "H2 k=12", None),
    ("composition (H3a)", "H3a", "H3a"),
    ("sum of two orbits (H3b)", "H3b", None),
    ("XOR constant word (H4a)", "H4a", "H4a"),
    ("XOR second orbit (H4b)", "H4b", None),
    ("CFY (cryptographic shuffle)", None, "CFY"),
]
assert {r[1] for r in ROWS if r[1]} == set(gid)

keep = [t == "0" for t in g1[(0, 65536)][1]["ties"]]
A, B = {}, {}
for lab, a, b in ROWS:
    if a:
        acc, _, cib = dstar(gid[a], 65536)
        accn, cin, _ = dstar(gid[a], 65536, keep)
        A[lab] = (acc, cib, accn, cin)
    if b:
        rs = g2[(b, 64)][1]
        k, N = sum(r["k_perm"] >= 16 for r in rs), len(rs)
        B[lab] = (k, N, M.wilson(k, N))

# --- check against the generated tables in the draft
txt = open(os.path.join(HERE, "..", "07_countermeasures.md"), encoding="utf-8").read()
t72 = txt[txt.index("<!-- table:7.2 -->"):txt.index("<!-- /table:7.2 -->")]
DISP72 = {"B0": "B0 (warm-up 1,000)", "H1 b=0": "H1 warm-up 0", "H1 b=10000": "H1 warm-up 10,000",
          "H2 k=1": "H2 k = 1", "H2 k=2": "H2 k = 2", "H2 k=4": "H2 k = 4", "H2 k=8": "H2 k = 8",
          "H2 k=12": "H2 k = 12", "H3a": "H3a composition", "H3b": "H3b sum of two orbits",
          "H4a": "H4a XOR constant word", "H4b": "H4b XOR second orbit"}
for lab, a, _ in ROWS:
    if a:
        line = next(l for l in t72.splitlines() if l.startswith(f"| {DISP72[a]} |"))
        c = [x.strip() for x in line.strip("|").split("|")]
        acc, cib, accn, cin = A[lab]
        assert c[5].split()[0] == f"{acc:.3f}" and c[6] == f"[{cib[0]:.3f}, {cib[1]:.3f}]", (lab, c)
        assert c[7].startswith(f"{accn:.3f} [{cin[0]:.3f}, {cin[1]:.3f}]"), (lab, c)
t73 = txt[txt.index("<!-- table:7.3 -->"):txt.index("<!-- /table:7.3 -->")]
G2D = {"B0": "B0 (no warm-up)", "H1_b100": "H1 warm-up 100", "H1_b1000": "H1 warm-up 1,000", "CFY": "CFY",
       "H2_k1": "H2 k = 1", "H2_k4": "H2 k = 4", "H3a": "H3a composition", "H4a": "H4a XOR constant word"}
for lab, _, b in ROWS:
    if b:
        line = next(l for l in t73.splitlines() if l.startswith(f"| {G2D[b]} | 64 |"))
        k, N, (lo, hi) = B[lab]
        assert f"| {k} ({100 * k / N:.1f}%) [{100 * lo:.1f}, {100 * hi:.1f}] |" in line, (lab, line)

# --- figure
fig, (axA, axB) = plt.subplots(1, 2, figsize=(6.1, 4.3), sharey=True, gridspec_kw=dict(width_ratios=[1.2, 1], wspace=0.08))
ys = np.arange(len(ROWS))
for y, (lab, a, b) in zip(ys, ROWS):
    if lab in A:
        acc, cib, accn, cin = A[lab]
        axA.plot([cib[0], cib[1]], [y - 0.14] * 2, color=CAT[0], lw=1.6)
        axA.plot(acc, y - 0.14, "o", color=CAT[0], ms=4.5)
        axA.plot([cin[0], cin[1]], [y + 0.14] * 2, color=INK2, lw=1.0)
        axA.plot(accn, y + 0.14, "D", mfc="white", mec=INK, ms=3.8)
        if acc < 0.9:
            axA.text(max(cib[1], cin[1]) + 0.012, y, f"{acc:.3f} / {accn:.3f}", va="center", fontsize=6.3, color=INK2)
    else:
        axA.text(0.52, y, "not run" if "CFY" not in lab else "random class (reference)", va="center", fontsize=6.6,
                 color=MUTED, style="italic")
    if lab in B:
        k, N, (lo, hi) = B[lab]
        p = k / N
        axB.plot([100 * lo, 100 * hi], [y] * 2, color=CAT[1], lw=1.6)
        axB.plot(100 * p, y, "s", color=CAT[1], ms=4.2, mfc=CAT[1] if k else "white")
        axB.text(100 * hi + 2, y, f"{k}/{N}", va="center", fontsize=6.3, color=INK2)
    else:
        axB.text(3, y, "not run", va="center", fontsize=6.6, color=MUTED, style="italic")
axA.axvline(0.5, color=INK, lw=0.8, ls=":")
axA.axvline(0.99, color=MUTED, lw=0.8, ls="--")
axA.text(0.505, -1.05, "0.5", ha="left", fontsize=6.5, color=INK2)
axA.text(0.995, -1.05, "0.99", ha="left", fontsize=6.5, color=INK2)
axA.set_xlim(0.46, 1.06)
axA.set_ylim(len(ROWS) - 0.4, -1.4)
axA.set_yticks(ys)
axA.set_yticklabels([r[0] for r in ROWS], fontsize=7)
axA.set_xlabel("D* accuracy at n = 65,536")
axA.set_title("A  Distinguisher (r ~ U[3.9, 4))", loc="left", color=INK2, fontsize=8.5)
axA.plot([], [], "o-", color=CAT[0], ms=4, label="all samples, Bonferroni interval")
axA.plot([], [], "D-", color=INK2, mfc="white", mec=INK, ms=3.5, lw=1.0, label="non-degenerate samples, 95% (post hoc)")
h, l = axA.get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, fontsize=6.5, bbox_to_anchor=(0.45, 0.0), handlelength=1.6)
axB.set_xlim(0, 105)
axB.set_xticks([0, 25, 50, 75, 100])
axB.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
axB.set_xlabel("share with M3₁₆ at n = 64 (Wilson 95%)")
axB.set_title("B  Recovery method, not adapted (r = 3.99)", loc="left", color=INK2, fontsize=8.5)
axB.tick_params(axis="y", length=0)
for ax in (axA, axB):
    ax.grid(axis="y", visible=False)
digest = save(fig, "fig8_countermeasures")
print("fig8 written", digest, {k: (round(v[0], 3), round(v[2], 3)) for k, v in A.items() if v[0] < 0.9},
      {k: f"{v[0]}/{v[1]}" for k, v in B.items()})
