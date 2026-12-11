"""Figure 7: what was achieved on our completed Lemniscate implementation, and what was not (WP4, post hoc).

Schematic. Every number drawn is read from the WP4 archive and asserted:
  wp4/阶段归档/WP4_20261114_095425/02_实验记录/e2e_attack_result.json  (recovery / challenge queries, exactness)
  wp4/阶段归档/WP4_20261114_095425/02_实验记录/key_recovery_probe.json (4,096-point grid search for x0)
Recovery queries and the challenge query are kept apart (2/2/3 recovery + 1 challenge, not 3/3/4 recovery).
The single-orbit result of Sections 4–5 is drawn in its own box and is not connected to the scheme's chain.
"""
import json
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from figstyle import CAT, HERE, INK, INK2, MUTED, SURFACE, save

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
ARC = os.path.join(ROOT, "wp4", "阶段归档", "WP4_20261114_095425", "02_实验记录")
e2e = json.load(open(os.path.join(ARC, "e2e_attack_result.json"), encoding="utf-8"))
probe = json.load(open(os.path.join(ARC, "key_recovery_probe.json"), encoding="utf-8"))
rows = [(f"{r['shape'][0]}×{r['shape'][1]}", r["recovery_queries"], r["challenge_queries"]) for r in e2e["results"]]
assert rows == [("8×8", 2, 1), ("16×16", 2, 1), ("32×32", 3, 1)]
assert all(r["recovered_permutation_equal"] and r["recovered_mask_equal"] and r["challenge_decrypt_exact"]
           for r in e2e["results"])
g = probe["grid_search"]
assert (g["points"], g["mask_exact_hits"], g["permutation_exact_hits"], g["prefix_mask_hits"]["1"],
        g["prefix_mask_hits"]["2"]) == (4096, 0, 0, 11, 0)

DONE, DONE_EDGE = "#e3eefb", CAT[0]
NOT, NOT_EDGE = "#f3f2ee", MUTED

fig = plt.figure(figsize=(6.4, 3.9))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 101)
ax.set_ylim(0, 60)
ax.axis("off")


def box(x, y, w, h, text, fc, ec, fs=6.8, ls="-", weight="normal", color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.0,
                                ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight,
            linespacing=1.35)


def arrow(x0, y0, x1, y1, color=INK2, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, color=color, lw=1.1,
                                 linestyle=ls))


# lane labels
ax.text(1, 56.5, "Completed (post hoc; our completed implementation, key material reused)", fontsize=8, color=INK,
        weight="bold")
ax.text(1, 31.5, "Not achieved", fontsize=8, color=INK, weight="bold")

# completed chain
box(2, 38, 22, 13, "chosen plaintexts\nall-zero image\n+ index images", DONE, DONE_EDGE)
box(31, 38, 24, 13, "equivalent key\nmask m and composite\npermutation π (exact)", DONE, DONE_EDGE, weight="bold")
box(61, 38, 19, 13, "challenge image\nnever queried:\ndecrypted byte for byte", DONE, DONE_EDGE)
arrow(24.8, 44.5, 30.2, 44.5)
arrow(55.8, 44.5, 61.2, 44.5)

tabhdr = f"{'size':<9} {'recovery':>8}  {'challenge':>9}"
tabrows = "\n".join(f"{sz:<9} {a:>8}  {'+ ' + str(b):>9}" for sz, a, b in rows)
ax.text(82, 44.5, "queries\n" + tabhdr + "\n" + tabrows, fontsize=6.0, family="monospace", va="center", color=INK2)

# not achieved: dashed, broken arrow from the equivalent key down to the chaotic state
box(31, 6, 24, 11, "chaotic state\n(x₀ or the orbit)", NOT, NOT_EDGE, ls="--", color=INK2)
ax.plot([43, 43], [37.2, 30.0], color=INK2, lw=1.1, ls="--")
ax.plot([43, 43], [26.0, 18.6], color=INK2, lw=1.1, ls="--")
ax.annotate("", xy=(43, 17.6), xytext=(43, 18.8), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.1))
ax.text(43, 28.0, "✕", fontsize=11, ha="center", va="center", color="#eb6834", weight="bold")
ax.text(45.5, 28.0, "not achieved", fontsize=7, va="center", color=INK2)
obst = ("Obstacles:\n"
        "• π composes three rounds of row and column\n   sorts of a 2-D matrix, not one window of an orbit;\n"
        "• the map uses cos, sin and a full-history sum,\n   so its binary64 orbit depends on the platform;\n"
        f"• only attempt: a grid of {g['points']:,} values of x₀;\n"
        f"   {g['mask_exact_hits']} reproduce the mask, {g['permutation_exact_hits']} the permutation.")
ax.text(60, 15, obst, fontsize=6.7, color=INK2, va="center", linespacing=1.4)

# separate box: Sections 4–5
box(2, 6, 22, 15, f"Sections {os.environ.get('FIG_SEC_SINGLE', '4–5')}, other input:\none sorting permutation of\na 1-D orbit, four basic ops\n→ x₁ → next permutation",
    "#ffffff", MUTED, fs=6.6, ls=":", color=INK2)
ax.text(13, 23.6, "separate result; not part of this chain", fontsize=6.4, ha="center", color=INK2, style="italic")

digest = save(fig, "fig7_case_chain")
print("fig7 written", digest)
