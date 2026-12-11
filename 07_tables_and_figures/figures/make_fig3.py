"""Figure 3: ordinal-pattern distinguisher D* over all tested groups and lengths (WP2 F1, F5, F7; binary64, machine A).

Data: wp2/records/F1.jsonl (n = 8 … 1,024, all 23 original groups, preregistered), F5.jsonl (n = 2,048 … 65,536 for groups
with n99 > 1,024, amendment 2), F7.jsonl (five recent maps, n = 8 … 65,536, amendment 4); field result.Dstar.acc and
acc_ci. The cells are merged exactly as in tables/make_sec3_tables.py (no (group, n) occurs twice; asserted).
Colour: point accuracy on a scale that starts below the lowest recorded value, so cells below 0.5 are not clipped.
Marker: the post hoc level of the recorded interval (reaches 0.99 / detectable advantage / interval below 0.5;
no marker = interval contains 0.5). Hatched grey: length not run (not "no advantage").
Right margin: n99 (first tested n with point accuracy >= 0.99), or "> 65,536" when no tested length reaches it.
The script checks every n99 against Table 3.5 in 03_fixed_point_ordinal.md.
"""
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from figstyle import HERE, INK, INK2, MUTED, save

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REC = os.path.join(ROOT, "wp2", "records")

ALL, groups = {}, []
for f in ("F1", "F5", "F7"):
    for r in (json.loads(l) for l in open(os.path.join(REC, f + ".jsonl"), encoding="utf-8") if l.strip()):
        k = (r["config"]["group"], r["config"]["n"])
        assert k not in ALL, k
        ALL[k] = r["result"]["Dstar"]
        if k[0] not in groups:
            groups.append(k[0])
assert len(groups) == 28
NS = sorted({n for _, n in ALL})


def disp(g):
    fixed = {"logistic r~U[3.9,4)": "Logistic, r ~ U[3.9, 4)", "skewtent p~U[0.1,0.9]": "Skew tent, p ~ U[0.1, 0.9]",
             "1D-ECE/logistic": "1D-ECE (logistic)", "1D-ECE/sine": "1D-ECE (sine)", "LPWLCM": "LPWLCM",
             "2D-CCC": "2D-CCC (x)", "3D logistic": "3D logistic (x)"}
    if g in fixed:
        return fixed[g]
    fam, par = g.split()
    v = par.split("=")[1]
    return {"lsem": f"LSEM α = {v}", "sawtooth": f"{v}x mod 1", "chebyshev": f"Chebyshev T{v}"}[fam]


def level(s):
    lo, hi = s["acc_ci"]
    if s["acc"] >= 0.99:
        return "reach"
    if lo > 0.5:
        return "adv"
    if hi < 0.5:
        return "below"
    return "none"


n99 = {}
for g in groups:
    ns = sorted(n for (gg, n) in ALL if gg == g)
    n99[g] = next((n for n in ns if ALL[(g, n)]["acc"] >= 0.99), None), max(ns)

# check against Table 3.5 (n99 column) in the English draft
txt = open(os.path.join(HERE, "..", "03_fixed_point_ordinal.md"), encoding="utf-8").read()
t35 = txt[txt.index("<!-- table:3.5 -->"):txt.index("<!-- /table:3.5 -->")]
rows = {}
for line in t35.splitlines()[3:]:
    c = [x.strip() for x in line.strip("|").split("|")]
    if len(c) > 3:
        rows[c[0]] = c[2]
checked = 0
for g in groups:
    if disp(g).replace("Chebyshev T", "Chebyshev T_") in rows or disp(g) in rows:
        want = rows.get(disp(g), rows.get(disp(g).replace("Chebyshev T", "Chebyshev T_")))
        got = f"{n99[g][0]:,}" if n99[g][0] else f"> {n99[g][1]:,}"
        assert want == got, (g, want, got)
        checked += 1
assert checked == 28, checked

FAM = [("Logistic / tent", 2), ("LSEM", 10), ("N x mod 1", 5), ("Chebyshev", 6), ("Recent maps (A01 archive)", 5)]
assert sum(k for _, k in FAM) == 28

acc = np.full((28, len(NS)), np.nan)
for i, g in enumerate(groups):
    for j, n in enumerate(NS):
        if (g, n) in ALL:
            acc[i, j] = ALL[(g, n)]["acc"]
vmin = 0.49
assert np.nanmin(acc) > vmin and np.nanmax(acc) <= 1.0
cmap = LinearSegmentedColormap.from_list("acc", ["#f4f3ef", "#c6d9f1", "#7fb0e6", "#2a78d6", "#123f78"])
cmap.set_bad("#ffffff")

fig, ax = plt.subplots(figsize=(6.1, 6.4))
ax.grid(False)
m = ax.pcolormesh(np.arange(len(NS) + 1), np.arange(29), np.ma.masked_invalid(acc), cmap=cmap, vmin=vmin, vmax=1.0,
                  edgecolors="white", linewidth=0.4)
for i, g in enumerate(groups):                          # not run: hatched grey
    for j, n in enumerate(NS):
        if (g, n) not in ALL:
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="#ecebe7", hatch="////", edgecolor="#c9c8c3", lw=0))
MK = {"reach": dict(marker="o", mfc="white", mec="white", ms=3.2),
      "adv": dict(marker="o", mfc="none", mec=INK, ms=3.6, mew=0.8),
      "below": dict(marker="v", mfc="#eb6834", mec="#eb6834", ms=3.6)}
for (g, n), s in ALL.items():
    lv = level(s)
    if lv in MK:
        st = dict(MK[lv])
        if lv == "adv" and s["acc"] > 0.82:                  # open marker stays visible on dark cells
            st.update(mec="white")
        ax.plot(NS.index(n) + 0.5, groups.index(g) + 0.5, ls="none", **st)
y = 0
for name, k in FAM:
    if y:
        ax.axhline(y, color=INK, lw=0.9)
    y += k
for i, g in enumerate(groups):
    v, mx = n99[g]
    ax.text(len(NS) + 0.25, i + 0.5, f"{v:,}" if v else f"> {mx:,}", va="center", ha="left", fontsize=6.3,
            color=INK if v else INK2)
ax.text(len(NS) + 0.25, -0.6, "n₉₉", fontsize=7, color=INK2, va="center")
ax.set_xlim(0, len(NS))
ax.set_ylim(28, 0)
ax.set_yticks(np.arange(28) + 0.5)
ax.set_yticklabels([disp(g) for g in groups], fontsize=6.8)
ax.set_xticks(np.arange(len(NS)) + 0.5)
ax.set_xticklabels([f"{n:,}" for n in NS], rotation=90, fontsize=6.5)
ax.set_xlabel("permutation length n (tested values; columns not to scale)")
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(m, ax=ax, orientation="horizontal", fraction=0.035, pad=0.13, aspect=40)
cb.set_label("D* accuracy (TPR + 1 − FPR)/2; 0.5 = no advantage, ceiling ≈ 0.995", fontsize=7)
cb.set_ticks([0.5, 0.6, 0.7, 0.8, 0.9, 0.99])
cb.ax.tick_params(labelsize=6.5)
cb.outline.set_visible(False)
hl = [Line2D([], [], ls="none", marker="o", mfc=MUTED, mec=MUTED, ms=4, label="reaches 0.99"),
      Line2D([], [], ls="none", marker="o", mfc="none", mec=INK, ms=4, label="detectable advantage (interval above 0.5; white on dark cells)"),
      Line2D([], [], ls="none", marker="v", mfc="#eb6834", mec="#eb6834", ms=4, label="interval below 0.5"),
      Patch(facecolor="#ecebe7", hatch="////", edgecolor="#c9c8c3", label="not run"),
      Patch(facecolor="#f4f3ef", edgecolor="#d8d7d2", label="no marker: interval contains 0.5")]
fig.legend(handles=hl, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), fontsize=6.6, handlelength=1.4)
digest = save(fig, "fig3_distinguishers")
print("fig3 written", digest, "n99 checked:", checked)
