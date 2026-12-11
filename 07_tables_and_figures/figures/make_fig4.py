"""Figure 4: exact, M1, M2 and M3₁₆ versus permutation length for the four WP3 configurations.

Data: wp3/records_w2/*.jsonl (24 cells × 500 samples; fields exact, m1, m2, k_perm). Every proportion has the
500 samples of its cell as denominator; M3₁₆ = share with k_perm ≥ 16 (post hoc measure for WP3). Wilson 95%
intervals are drawn as thin vertical bars. Different lengths are independent samples; lines only guide the eye.
The script asserts that every plotted percentage equals Table 4.2 of 04_state_recovery.md.
"""
import glob
import json
import os
import re

import matplotlib.pyplot as plt

from figstyle import HERE, INK2, METRIC, save, wilson

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CFG = [("logistic_3.99", "Logistic, r = 3.99"), ("logistic_4.0", "Logistic, r = 4"),
       ("tent_0.4", "Skew tent, p = 0.4"), ("sawtooth3_none", "3x mod 1")]
NS = [16, 32, 48, 64, 96, 128]

counts = {}
for path in glob.glob(os.path.join(ROOT, "wp3", "records_w2", "*.jsonl")):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    head, rs = rows[0], rows[1:]
    assert head["kind"] == "header" and len(rs) == head["samples"] == 500
    key = os.path.basename(path).rsplit("_n", 1)[0]
    counts[(key, head["n"])] = {"exact": sum(bool(r["exact"]) for r in rs), "m1": sum(bool(r["m1"]) for r in rs),
                                "m2": sum(bool(r["m2"]) for r in rs), "m3_16": sum(r["k_perm"] >= 16 for r in rs),
                                "N": len(rs)}

# ---- cross-check against Table 4.2 of the draft
t = open(os.path.join(HERE, "..", "04_state_recovery.md"), encoding="utf-8").read()
blk = t.split("**Table 4.2**")[1].split("\n\n")[1]
cur = None
names = {"Logistic r = 3.99": "logistic_3.99", "Logistic r = 4.0": "logistic_4.0", "Skew tent p = 0.4": "tent_0.4",
         "Sawtooth 3x mod 1": "sawtooth3_none"}
mkey = {"exact": "exact", "M1": "m1", "M2": "m2", "M3₁₆": "m3_16"}
checked = 0
for line in blk.splitlines()[2:]:
    c = [x.strip() for x in line.strip("|").split("|")]
    if c[0]:
        cur = names[c[0]]
    for n, v in zip(NS, c[2:]):
        assert abs(100 * counts[(cur, n)][mkey[c[1]]] / 500 - float(v)) < 1e-9, (cur, n, c[1], v)
        checked += 1
assert checked == 4 * 4 * 6

fig, axes = plt.subplots(2, 2, figsize=(6.85, 4.9), sharex=True, sharey=True)
for ax, (key, title) in zip(axes.flat, CFG):
    for m in ("m1", "m2", "exact", "m3_16"):
        label, col, ls, mk, fill = METRIC[m]
        ys = [counts[(key, n)][m] / 500 for n in NS]
        ci = [wilson(counts[(key, n)][m], 500) for n in NS]
        ax.vlines(NS, [a for a, _ in ci], [b for _, b in ci], color=col, linewidth=0.8, alpha=0.7, zorder=2)
        ax.plot(NS, ys, linestyle=ls, color=col, marker=mk, markerfacecolor=(col if fill == "full" else "white"),
                markeredgecolor=col, label=label, zorder=3 if m == "m3_16" else 2)
    ax.set_title(title, loc="left", color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(NS)
    ax.set_xticklabels([str(n) for n in NS])
    ax.minorticks_off()
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
# annotations on the logistic r = 3.99 panel (values from the records)
ax = axes[0, 0]
c48, c64 = counts[("logistic_3.99", 48)], counts[("logistic_3.99", 64)]
ax.annotate(f"{c48['m3_16']}/500", (48, c48["m3_16"] / 500), xytext=(31, 0.16), fontsize=7, color=INK2,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
ax.annotate(f"M3₁₆ {c64['m3_16']}/500", (64, c64["m3_16"] / 500), xytext=(70, 0.8), fontsize=7, color=INK2,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
ax.annotate(f"exact {c64['exact']}/500", (64, c64["exact"] / 500), xytext=(70, 0.5), fontsize=7, color=INK2,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
for ax in axes[1]:
    ax.set_xlabel("permutation length n (log₂ scale)")
for ax in axes[:, 0]:
    ax.set_ylabel("share of 500 samples")
h, l = axes[0, 0].get_legend_handles_labels()
order = [3, 2, 1, 0]
fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=(0, 0.06, 1, 1))
digest = save(fig, "fig4_recovery_prediction")
print("fig4 written", digest, f"(table cells checked: {checked})")
