"""Figure 1: what is observed, what is recovered, what is predicted (schematic; no experimental data).

Panel A is an illustrative four-value example of the stable sorting permutation and its inverse; P and R are
computed here, not typed. Panel B shows the protocol of Sections 2.2–2.4 and 4.2.
INDEX_BASE selects the index convention. The paper uses 1-based indices throughout (x₁, …, xₙ; decided 2026-11-16,
overriding the figure plan's 0-based proposal), so it is 1. Setting it to 0 recomputes the panel (checked below).
"""
import os
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from figstyle import CAT, INK, INK2, MUTED, SURFACE, save

INDEX_BASE = 1
x = np.array([0.6, 0.2, 0.6, 0.1])
P = np.argsort(x, kind="stable")
R = np.argsort(P)
P1, R1 = P + INDEX_BASE, R + INDEX_BASE
assert INDEX_BASE != 0 or (P.tolist() == [3, 1, 0, 2] and R.tolist() == [2, 1, 3, 0])   # values given in the plan
times = np.arange(len(x)) + INDEX_BASE
tup = lambda v: "(" + ", ".join(str(int(a)) for a in v) + ")"

fig = plt.figure(figsize=(7.2, 5.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.75], width_ratios=[1.0, 1.15], hspace=0.42, wspace=0.05)

# ---- panel A
axA = fig.add_subplot(gs[0, 0])
axA.vlines(times, 0, x, color=MUTED, linewidth=1)
axA.scatter(times, x, s=40, color=CAT[0], zorder=3, edgecolor=SURFACE, linewidth=1.5)
for t_, v, r in zip(times, x, R1):
    axA.text(t_, v + 0.06, f"x{chr(0x2080 + int(t_))} = {v:g}", ha="center", fontsize=7, color=INK)
axA.set_xlim(times[0] - 0.6, times[-1] + 0.6)
axA.set_ylim(0, 0.8)
axA.set_xticks(times)
axA.set_xticklabels([f"t = {t_}\nrank {r}" for t_, r in zip(times, R1)])
axA.set_yticks([0, 0.2, 0.4, 0.6])
axA.grid(axis="x", visible=False)
axA.set_title("A  Illustrative example (not data)", loc="left", color=INK2, fontsize=8.5)
axT = fig.add_subplot(gs[0, 1])
axT.axis("off")
axT.text(0.02, 0.62, f"P = {tup(P1)}\n   times in increasing order of value;\n   the tie at 0.6 keeps time order\n\n"
                     f"R = P⁻¹ = {tup(R1)}\n   rank of the value at each time",
         transform=axT.transAxes, fontsize=7.8, color=INK, va="center", family="DejaVu Sans")

# ---- panel B
ax = fig.add_subplot(gs[1, :])
ax.set_xlim(0, 10)
ax.set_ylim(0, 6.0)
ax.axis("off")
ax.set_title("B  Observation, recovery and scoring", loc="left", color=INK2, fontsize=8.5)


def box(x0, y0, w, h, text, fc="#f1f0ec", ec=MUTED, fs=7.0, color=INK):
    # clip_on=False: the boxes at x0 = 0 extend 0.02 (pad) left of the axes; clipping cut off their left edge
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=0.8,
                                clip_on=False))
    ax.text(x0 + w / 2, y0 + h / 2, text, ha="center", va="center", fontsize=fs, color=color)


def arrow(p, q, ls="-", color=INK2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=color, lw=0.9, linestyle=ls))


y = 4.75
row = [(0.0, 1.4, "seed x₀\n(secret)", "#f1f0ec", MUTED), (1.75, 1.6, "warm-up\nb steps (public)", "#f1f0ec", MUTED),
       (3.7, 2.6, "observed window x₁ … xₙ\n(x₁: observation-start state)", "#e4eefa", CAT[0]),
       (6.65, 2.4, "next window\nxₙ₊₁ … x₂ₙ", "#fdeae2", CAT[1])]
for x0, w, s, fc, ec in row:
    box(x0, y, w, 0.85, s, fc=fc, ec=ec)
for (a0, aw, *_), (b0, *_) in zip(row[:-1], row[1:]):
    arrow((a0 + aw, y + 0.42), (b0, y + 0.42))
ax.text(0.0, y + 1.05, "orbit of a public map in a stated implementation (fixed point or binary64)", fontsize=7,
        color=INK2)

box(3.45, 3.35, 3.1, 0.8, "attacker receives only P\n+ public map and implementation", fc="#e4eefa", ec=CAT[0])
arrow((5.0, y), (5.0, 4.15))

steps = ["P → ranks R", "ranks →\nquantiles", "quantiles →\nsymbols", "symbols →\ninterval", "regenerate,\ncheck P",
         "one value\nreturned"]
w = 1.36
xs = [i * (w + 0.26) for i in range(len(steps))]
for i, (s, x0) in enumerate(zip(steps, xs)):
    box(x0, 1.95, w, 0.8, s, fs=6.8)
    if i:
        arrow((xs[i - 1] + w, 2.35), (x0, 2.35))
arrow((4.4, 3.35), (xs[0] + w / 2, 2.75))
ax.text(0.0, 1.55, f"recovery method (Section {os.environ.get('FIG_SEC_RECOVERY', '4.2')}): binary64, target is x₁, not x₀", fontsize=6.8, color=INK2)

box(1.0, 0.25, 7.6, 0.95, "scorer: the only module that reads the sealed x₁ and the next window\n"
                         "exact · M1 interval · M2 regenerates P · M3 agreement of the next permutation",
    fc="#f7f6f2", ec=INK2, fs=6.8)
arrow((xs[-1] + w / 2, 1.95), (8.0, 1.2))
ax.plot([9.8, 9.8], [y, 0.72], color=INK2, lw=0.9, linestyle=(0, (3, 2)))
arrow((9.8, 0.72), (8.6, 0.72), ls="-")
ax.plot([9.05, 9.8], [y, y], color=INK2, lw=0.9, linestyle=(0, (3, 2)))
ax.text(9.88, 3.2, "sealed", fontsize=6.8, color=INK2, rotation=90, va="center")
ax.text(5.0, -0.25, "\"first k positions\" of a permutation are positions in sorted order, not the next k time steps",
        ha="center", fontsize=6.6, color=INK2, style="italic")

digest = save(fig, "fig1_protocol")
print("fig1 written", digest, "P =", tup(P1), "R =", tup(R1))
