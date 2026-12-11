"""Generate the tables for paper Section 3 from the WP1 and WP2 records. No number is typed by hand.

Inputs (read only):
  wp1/records/E1,E2,E3,E4,E5,E6.jsonl, wp1/records/E3_sets/*.npz
  wp2/records/F1,F2,F3,F4,F5,F6,F7.jsonl, wp2/replication_thinkpad/F5.jsonl
Output:
  论文/draft/tables/sec3_tables.md

Usage: <venv python> make_sec3_tables.py

Everything below is a re-tabulation of preregistered records. Quantities that the preregistrations did not
define are marked "post hoc" in the table captions: Delta_state (state layer vs permutation layer) and the
three-level classification of distinguisher cells (detectable advantage / reaches 0.99 / none detected).
The script asserts that the key numbers equal those in wp1/tables and wp2/tables.
"""
import hashlib
import json
import math
import os
import re
from math import factorial

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))       # .../C方向
W1 = os.path.join(ROOT, "wp1")
W2 = os.path.join(ROOT, "wp2")
OUT = os.path.join(HERE, "sec3_tables.md")
L2 = math.log2


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def md(h, rows):
    return ("| " + " | ".join(h) + " |\n|" + "|".join("---" if i == 0 else "---:" for i in range(len(h))) + "|\n"
            + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in rows))


def fi(x):
    return f"{int(x):,}"


def ff(x, d=2):
    return f"{x:.{d}f}"


SRC = {}


def rec(base, name):
    p = os.path.join(base, name)
    SRC[os.path.relpath(p, ROOT)] = sha(p)
    return load(p)


E = {e: rec(os.path.join(W1, "records"), f"{e}.jsonl") for e in ("E1", "E2", "E3", "E4", "E5", "E6")}
F = {e: rec(os.path.join(W2, "records"), f"{e}.jsonl") for e in ("F1", "F2", "F3", "F4", "F5", "F6", "F7")}
TP5 = rec(os.path.join(W2, "replication_thinkpad"), "F5.jsonl")

S = []   # output sections

# ====================================================================== WP1
E1 = {(r["config"]["w"], r["config"]["burn"], r["config"]["n"]): r["result"]
      for r in E["E1"] if "method" not in r["config"]}
WS = sorted({k[0] for k in E1})
NS1 = sorted({k[2] for k in E1})


def mm(layer):              # de-mirrored stats
    return layer["mirror"]["stats_mod_mirror"]


# ---- Table 3.1: burn 0
rows, dstate, dbyte = [], {}, {}
for w in WS:
    for n in NS1:
        x = E1[(w, 0, n)]
        cs, cb, cp = x["state"]["classes"], x["byte"]["classes"], x["perm"]["classes"]
        ds, db = L2(cs) - L2(cp), L2(cb) - L2(cp)
        dstate[(w, n)], dbyte[(w, n)] = ds, db
        p = mm(x["perm"])
        rows.append([w, n, fi(cs), fi(cb), fi(cp), ff(mm(x["state"])["log2_loss"]), ff(p["log2_loss"]),
                     ff(db, 3), ff(ds, 3), fi(p["seed_median"]), fi(p["seed_p90"]), fi(p["max_size"])])
S.append("## Table 3.1  Fixed-point logistic map, r = 3.99, no warm-up, all 2^w seeds (WP1 E1)\n\n"
         "Mirror pairs {s, 2^w−1−s} merged into one key. Loss = log₂(keys / classes), a class-count quantity, not an entropy. "
         "Δ_byte = log₂C_byte − log₂C_perm is the preregistered H1b quantity; Δ_state = log₂C_state − log₂C_perm is "
         "computed post hoc from the same records. Candidates = number of de-mirrored seeds sharing the observed seed's "
         "permutation (per seed).\n\n"
         + md(["w", "n", "C_state", "C_byte", "C_perm", "state loss (bits)", "perm loss (bits)", "Δ_byte", "Δ_state",
               "cand. median", "cand. 90%", "largest class"], rows))

# ---- Table 3.2: E2 n scan
E2 = {(r["config"]["w"], r["config"]["n"]): mm(r["result"]["perm"]) for r in E["E2"]}
W2s = sorted({k[0] for k in E2})
first1 = {w: min(n for (ww, n), p in E2.items() if ww == w and p["seed_median"] == 1) for w in W2s}
sel = [4, 8, 12, 16, 20, 24, 32, 48, 64]
rows = []
for w in W2s:
    rows.append([w, first1[w]] + [f"{fi(E2[(w, n)]['seed_median'])} / {fi(E2[(w, n)]['seed_p90'])}" for n in sel])
S.append("## Table 3.2  Candidates per seed versus n (WP1 E2; r = 3.99, no warm-up, de-mirrored)\n\n"
         "Cells: median / 90th percentile of the number of candidate seeds. Secondary preregistered result.\n\n"
         + md(["w", "first n with median 1"] + [f"n={n}" for n in sel], rows))

# ---- Table 3.3: warm-up
burns = sorted({k[1] for k in E1})
rows = []
for w in WS:
    for b in burns:
        x = E1[(w, b, 32)]
        p = mm(x["perm"])
        rows.append([w, b, fi(x["state"]["classes"]), fi(x["perm"]["classes"]), ff(p["log2_loss"]),
                     fi(p["seed_median"])])
S.append("## Table A3.1  Warm-up, n = 32, full (WP1 E1; r = 3.99, all seeds)\n\n"
         "The first observed state is the state after burn + 1 iterations.\n\n"
         + md(["w", "warm-up", "C_state", "C_perm", "perm loss, de-mirrored (bits)", "cand. median"], rows))

# ---- Table 3.3: warm-up, compact
rows = []
for b in burns:
    rows.append([b] + [f"{fi(E1[(w, b, 32)]['perm']['classes'])} / {fi(mm(E1[(w, b, 32)]['perm'])['seed_median'])}" for w in WS])
S.append("## Table 3.3  Warm-up, n = 32 (WP1 E1; r = 3.99, all seeds)\n\n"
         "Cells: number of distinct permutations C_perm / median number of de-mirrored candidate seeds. "
         "The first observed state is the state after warm-up + 1 iterations. Full table: A3.1.\n\n"
         + md(["warm-up"] + [f"w={w}" for w in WS], rows))

# ---- Table 3.4: E5 implementation factors
rows = []
for w in sorted({r["config"]["w"] for r in E["E5"]}):
    for n in (8, 32):
        b0 = L2(E1[(w, 0, n)]["perm"]["classes"])
        bur = max(abs(L2(E1[(w, b, n)]["perm"]["classes"]) - b0) for b in (100, 500, 1000))
        q = [r for r in E["E5"] if r["config"]["w"] == w and r["config"]["n"] == n and r["config"]["factor"] == "quantizer"][0]
        s = [r for r in E["E5"] if r["config"]["w"] == w and r["config"]["n"] == n and r["config"]["factor"] == "sort"][0]
        rows.append([w, n, ff(bur, 3), ff(abs(L2(q["result"]["perm"]["classes"]) - b0), 3),
                     ff(abs(L2(s["result"]["perm"]["classes"]) - b0), 3), ff(s["result"]["tie_seed_fraction"], 4),
                     ff(s["result"]["quicksort_differs_seed_fraction"], 4)])
S.append("## Table A3.2  Implementation factors, effect |Δ log₂C_perm| in bits (WP1 E5, H4)\n\n"
         "Baseline: no warm-up, floor quantizer, stable sort. Warm-up column: largest effect over 100/500/1000 steps.\n\n"
         + md(["w", "n", "warm-up", "round-to-nearest quantizer", "unstable sort", "share of seeds with ties",
                                                   "share whose permutation changes under unstable sort"], rows))

# ---- Table 3.5: E4 joint key
E4 = {(r["config"]["w"], r["config"]["grid"], r["config"]["n"], r["config"]["layer"]): r["result"] for r in E["E4"]}
rows = []
for (w, g, n, L) in sorted(E4):
    if L != "perm":
        continue
    x = E4[(w, g, n, L)]
    st = E4.get((w, g, 8, "state"))
    rows.append([w, f"2^{g}", n, fi(x["keys"]), fi(x["classes"]), ff(x["stats_mod_mirror"]["log2_loss"]),
                 ff(st["stats_mod_mirror"]["log2_loss"]) if st else "—", ff(x["multi_r_fraction"], 4)])
S.append("## Table A3.3  Joint key (r, x₀), no warm-up, full (WP1 E4)\n\n"
         "r on a nested grid in [3.9, 4.0). State loss is for the key (r, first observed state). "
         "Multi-r share = fraction of permutation classes produced by more than one r.\n\n"
         + md(["w", "#r", "n", "keys", "perm classes", "perm loss, de-mirrored", "state loss, de-mirrored", "multi-r share"], rows))

# ---- Table 3.4: joint key, compact
st_loss = [x["stats_mod_mirror"]["log2_loss"] for (w_, g_, n_, L_), x in E4.items() if L_ == "state"]
rows = []
for w in sorted({k[0] for k in E4}):
    for n in sorted({k[2] for k in E4 if k[0] == w}):
        rows.append([w, n] + [f"{ff(E4[(w, g, n, 'perm')]['stats_mod_mirror']['log2_loss'])} / {ff(E4[(w, g, n, 'perm')]['multi_r_fraction'], 3)}"
                              if (w, g, n, "perm") in E4 else "—" for g in (8, 10, 12)])
S.append("## Table 3.4  Joint key (r, x₀), no warm-up (WP1 E4)\n\n"
         "r on nested grids of 2^8, 2^10, 2^12 values in [3.9, 4.0); keys = 2^w seeds × #r. Cells: de-mirrored permutation-layer "
         "loss in bits / share of permutation classes produced by more than one r. The de-mirrored state-layer loss for the key "
         "(r, first observed state) is " + f"{min(st_loss):.2f}–{max(st_loss):.2f}" + " bits in every cell. Full table: A3.3.\n\n"
         + md(["w", "n", "#r = 2^8", "#r = 2^10", "#r = 2^12"], rows))

# ---- Table 3.6: E3 short permutations
E3fix = {(r["config"]["map"], r["config"]["param"], r["config"]["w"]): r["result"] for r in E["E3"] if r["config"]["part"] == "fixed"}
htop = {r["config"]["param"]: r["result"]["htop_over_ln2"] for r in E["E3"] if r["config"]["part"] == "htop"}


def ninf(mp, n):
    sets = []
    for seed in (20261112, 20261113):
        p = os.path.join(W1, "records", "E3_sets", f"{mp[0]}_{mp[1]}_{seed}.npz")
        if os.path.exists(p):
            z = np.load(p)
            if str(n) in z:
                sets.append(z[str(n)])
    return int(np.unique(np.concatenate(sets)).size) if sets else None


for p in sorted(os.listdir(os.path.join(W1, "records", "E3_sets"))):
    SRC[os.path.join("wp1", "records", "E3_sets", p)] = sha(os.path.join(W1, "records", "E3_sets", p))

onset, slopes = {}, {}
for mp, label in [(("logistic", 3.99), "logistic r = 3.99"), (("logistic", 4.0), "logistic r = 4"),
                  (("sawtooth3", None), "sawtooth 3x mod 1"), (("lsem", 2.0), "LSEM α = 2")]:
    rows = []
    ws = sorted(w for (m, p, w) in E3fix if (m, p) == mp)
    for n in range(3, 13):
        Ni = ninf(mp, n)
        row = [n, fi(factorial(n))]
        for w in ws:
            v = E3fix[(mp[0], mp[1], w)][str(n)]["N"]
            row.append(fi(v) + (f" ({v / Ni:.2f})" if Ni and mp[0] == "logistic" else ""))
            if mp[0] == "logistic" and Ni and v / Ni < 0.95 and (mp, w) not in onset:
                onset[(mp, w)] = n
        row.append(fi(Ni) if Ni else "—")
        rows.append(row)
    pts = [(n, ninf(mp, n)) for n in range(3, 13) if ninf(mp, n)]
    ns_ = np.array([q[0] for q in pts], float)
    y = np.log2([q[1] for q in pts])
    A = np.stack([ns_, np.log2(ns_), np.ones_like(ns_)], 1)
    slopes[mp] = (float(np.linalg.lstsq(A, y, rcond=None)[0][0]), float(y[-1] - y[-2]))
    S.append(f"## Table A3.4{'abcd'[len([k for k in slopes]) - 1]}  Distinct permutations of length n, {label} (WP1 E3)\n\n"
             "Fixed point: first window of every seed, no warm-up. binary64: 2 × 2,000 orbits × 10⁵ steps after 1,000 warm-up "
             "steps; a count from that sample is a lower bound for the map. "
             + ("In parentheses: N_n(w) / N_n(binary64). " if mp[0] == "logistic" else "")
             + "Absence of a pattern is interpreted as forbidden only where n! ≤ 10⁻³ × (number of windows): "
             "n ≤ 8 for binary64, n ≤ 7, 6, 4 for w = 24, 20, 16, none for w = 12.\n\n"
             + md(["n", "n!"] + [f"w={w}" for w in ws] + ["binary64"], rows))

rows = []
for mp, ref in [(("logistic", 3.99), htop[3.99]), (("logistic", 4.0), 1.0), (("sawtooth3", None), math.log2(3))]:
    a, loc = slopes[mp]
    rows.append([f"{mp[0]} {mp[1] or ''}".strip(), ff(loc, 3), ff(a, 3), ff(ref, 4)])
S.append("## Table A3.5  Growth of binary64 pattern counts (WP1 H1d, descriptive)\n\n"
         "Local slope = log₂(N₁₂/N₁₁); a from the fit log₂N_n = a·n + b·log₂n + c over n = 3…12. "
         "h_top for r = 3.99 from the kneading determinant (200 terms).\n\n"
         + md(["map", "local slope at n = 12", "fitted a", "h_top / ln 2"], rows))
S.append("Deviation onset (first n with N_n(w)/N_n(binary64) < 0.95): "
         + "; ".join(f"r = {mp[1]}, w = {w}: n = {n}" for (mp, w), n in sorted(onset.items(), key=lambda t: (t[0][0][1], t[0][1])))
         + "; none up to n = 12 for the other widths.\n")

# ====================================================================== WP2
F1 = {(r["config"]["group"], r["config"]["n"]): r["result"] for r in F["F1"]}
F5 = {(r["config"]["group"], r["config"]["n"]): r["result"] for r in F["F5"]}
F7 = {(r["config"]["group"], r["config"]["n"]): r["result"] for r in F["F7"]}
T5 = {(r["config"]["group"], r["config"]["n"]): r["result"] for r in TP5}
BR = {r["config"]["group"]: r["result"]["branches"] for r in F["F6"]}
ALL = {**F1, **F5, **F7}
groups = list(dict.fromkeys([r["config"]["group"] for r in F["F1"]] + [r["config"]["group"] for r in F["F7"]]))


def disp(g):
    """Readable group name for the paper tables (record names are kept in the code)."""
    fixed = {"logistic r~U[3.9,4)": "Logistic, r ~ U[3.9, 4)", "skewtent p~U[0.1,0.9]": "Skew tent, p ~ U[0.1, 0.9]",
             "1D-ECE/logistic": "1D-ECE (logistic)", "1D-ECE/sine": "1D-ECE (sine)", "LPWLCM": "LPWLCM",
             "2D-CCC": "2D-CCC (x)", "3D logistic": "3D logistic (x)"}
    if g in fixed:
        return fixed[g]
    fam, par = g.split()
    v = par.split("=")[1]
    return {"lsem": f"LSEM α = {v}", "sawtooth": f"{v}x mod 1", "chebyshev": f"Chebyshev T_{v}"}[fam]


def level(s):
    lo, hi = s["acc_ci"]
    if s["acc"] >= 0.99:
        return "reaches 0.99"
    if lo > 0.5:
        return "detectable advantage"
    if hi < 0.5:
        return "below 0.5 (CI)"
    return "none detected"


def cell(s):
    return f"{s['acc']:.3f} [{s['acc_ci'][0]:.3f}, {s['acc_ci'][1]:.3f}]"


fam_of = lambda g: g.split()[0].split("/")[0] if g.split()[0] in ("logistic", "skewtent", "lsem", "sawtooth", "chebyshev") else "recent"
rows, pairs = [], []
for g in groups:
    ns = sorted(n for (gg, n) in ALL if gg == g)
    n99 = next((n for n in ns if ALL[(g, n)]["Dstar"]["acc"] >= 0.99), None)
    n99lo = next((n for n in ns if ALL[(g, n)]["Dstar"]["acc_ci"][0] >= 0.99), None)
    s1024, smax = ALL[(g, 1024)]["Dstar"], ALL[(g, max(ns))]["Dstar"]
    deg = max(ALL[(g, n)]["degenerate_fraction"] for n in ns)
    rows.append([disp(g), fi(BR[g]) if g in BR else "—", fi(n99) if n99 else f"> {fi(max(ns))}", fi(n99lo) if n99lo else f"> {fi(max(ns))}",
                 cell(s1024), level(s1024), fi(max(ns)), cell(smax), level(smax), ff(deg, 4)])
    if g in BR:
        pairs.append((fam_of(g), BR[g], n99 if n99 else 10 ** 9))
S.append("## Table 3.5  Ordinal-pattern distinguisher D*, binary64, warm-up 1,000 (WP2 F1, F5, F7)\n\n"
         "Accuracy = (TPR + 1 − FPR)/2 with 95% interval (normal combination of two Wilson intervals), 2,000 chaotic "
         "and 2,000 random permutations per cell; threshold at 1% false-positive rate, so the ceiling is about 0.995. "
         "n₉₉ = first tested n with point accuracy ≥ 0.99 (preregistered); n₉₉ˡᵒʷ uses the interval's lower bound. "
         "Level (post hoc classification of the recorded interval): reaches 0.99 = point accuracy ≥ 0.99; "
         "detectable advantage = lower bound > 0.5; none detected = interval contains 0.5. "
         "Lengths tested: 8 … 1,024 for all groups (F1, preregistered); 2,048 … 65,536 for groups with n₉₉ > 1,024 "
         "(F5, amendment 2) and for the five recent maps (F7, amendment 4). Branches: F6 (amendment 2) or the maps' "
         "definitions; for the recent maps only 3 (LPWLCM) is by definition and 26,404 (1D-ECE) is a grid lower bound, "
         "so they are not in the table.\n\n"
         + md(["group", "branches", "n₉₉", "n₉₉ˡᵒʷ", "acc. at n = 1,024", "level", "max n", "acc. at max n", "level",
               "degenerate share (max)"], rows))

rho_all = spearmanr([p[1] for p in pairs], [p[2] for p in pairs]).statistic
fam = {}
for f_, b, n in pairs:
    fam.setdefault(f_, []).append((b, n))
rho_f = {k: spearmanr(*zip(*v)).statistic for k, v in fam.items() if len(v) >= 3}
S.append("Spearman correlation between branch count and n₉₉ (n₉₉ > 65,536 ranked last; F6, descriptive): all 23 groups "
         f"ρ = {rho_all:.3f}; " + "; ".join(f"{k} ρ = {v:.3f}" for k, v in rho_f.items()) + ".\n")

S.append("LSEM α = 2 at n = 4,096 (the length of the block permutation in our JPEG reproduction): "
         f"{cell(ALL[('lsem a=2', 4096)]['Dstar'])}, {level(ALL[('lsem a=2', 4096)]['Dstar'])}.\n")
S.append("1D-ECE at n = 16,384 (a 128 × 128 image): " + "; ".join(
    f"{g} {cell(F7[(g, 16384)]['Dstar'])}, {level(F7[(g, 16384)]['Dstar'])}" for g in groups if g.startswith("1D-ECE")) + ".\n")

# control
F2 ={r["config"]["n"]: r["result"] for r in F["F2"]}
ctrl_bad = [(n, d) for n, x in F2.items() for d in ("D1", "D2", "D3", "Dstar")
            if not (x[d]["acc_ci"][0] <= 0.5 <= x[d]["acc_ci"][1])]
S.append(f"Control (F2, ChaCha20 permutations scored as the chaotic class): {len(F2)} lengths × 4 distinguishers, "
         f"intervals not containing 0.5: {ctrl_bad if ctrl_bad else 'none'}.\n")

# ---- Table 3.9: platforms
rows = []
for g in [g for g in groups if g.startswith("lsem")]:
    for n in (32768, 65536):
        if (g, n) not in F5 or (g, n) not in T5:
            continue
        a, b = F5[(g, n)], T5[(g, n)]
        nd = lambda x: (cell(x["Dstar_nondegenerate"]) if x.get("Dstar_nondegenerate") else "—")
        rows.append([disp(g), fi(n), cell(a["Dstar"]), level(a["Dstar"]), ff(a["degenerate_fraction"], 4), nd(a),
                     cell(b["Dstar"]), level(b["Dstar"]), ff(b["degenerate_fraction"], 4), nd(b)])
S.append("## Table A3.6  LSEM at the two largest lengths on two machines (WP2 F5 and its cross-machine replication)\n\n"
         "Machine A: Xeon E5-2640 v2 (formal records). Machine B: i7-6500U. Same code fingerprint, numpy 2.5.4; exp and sin "
         "differ in the last bit between the machines. Non-degenerate = after removing samples whose orbit repeats a value.\n\n"
         + md(["group", "n", "A: acc.", "A: level", "A: degenerate", "A: non-degenerate acc.",
               "B: acc.", "B: level", "B: degenerate", "B: non-degenerate acc."], rows))

below = []
for g in [g for g in groups if g.startswith("lsem")]:
    for n in (32768, 65536):
        for mach, src in (("A", F5), ("B", T5)):
            for key in ("Dstar", "Dstar_nondegenerate"):
                x = src.get((g, n), {}).get(key)
                if x and x["acc_ci"][1] < 0.5:
                    below.append(f"{mach} {g} n={n} {'non-degenerate' if key != 'Dstar' else 'all'}: "
                                 f"TPR {x['tpr']:.4f} ({x['n_pos']} samples), FPR {x['fpr']:.4f}")
S.append("Cells of Table A3.6 whose interval lies below 0.5 (TPR below the test-set FPR): " + "; ".join(below) + ".\n")

# ---- Table 3.10: forbidden patterns (F3)
rows = []
for r in F["F3"]:
    c, x = r["config"], r["result"]
    ks = sorted(x, key=int)
    rows.append([c["map"], int(c["param"])] + [f"L={k}: {fi(x[k]['N'])}/{fi(factorial(int(k)))} (missing {x[k]['missing_count']})" for k in ks])
S.append("## Table A3.7  Pattern counts from long binary64 orbits (WP2 F3; 2,000 orbits × 10⁵ steps)\n\n"
         + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [["map", "N", "counts"]] + [["---", "---:", "---"]] + [[r[0], r[1], "; ".join(r[2:])] for r in rows]) + "\n")

# ---- Table 3.11: ties (F4)
rows = []
for r in F["F4"]:
    c, x = r["config"], r["result"]
    for L in sorted(x, key=int):
        y = x[L]
        rows.append([c["r"], c["w"], L, y["fixed_patterns"], y["ref_patterns"], ff(y["tie_window_fraction"], 4),
                     y["extra_in_tie_windows"], y["extra_in_notie_windows"], y["missing_vs_ref"]])
S.append("## Table A3.8  Ties in fixed point (WP2 F4; logistic, all seeds, first 64 observations, stable sort)\n\n"
         + md(["r", "w", "L", "fixed-point patterns", "binary64 patterns", "share of windows with ties",
               "extra (tie windows)", "extra (no-tie windows)", "binary64-only"], rows))

# ====================================================================== consistency checks against the WP tables
t1 = open(os.path.join(W1, "tables", "WP1_判定.md"), encoding="utf-8").read()
for w in WS:
    reg = re.search(rf"w={w}：n=\[[^\]]*\] 时 Δ=\[([^\]]*)\]", t1).group(1)
    assert [round(dbyte[(w, n)], 4) for n in NS1] == [float(v) for v in reg.split(",")], w
assert all(first1[w] == w for w in W2s)
assert E1[(16, 1000, 32)]["perm"]["classes"] == 79 and E1[(24, 1000, 32)]["perm"]["classes"] == 13322
assert len(E["E6"]) == 71 and all(r["result"]["match"] for r in E["E6"])
t2 = open(os.path.join(W2, "tables", "WP2_表格.md"), encoding="utf-8").read()
for line in t2.split("## F6 分支数")[1].split("##")[0].strip().splitlines()[2:]:
    g, b, n = [c.strip() for c in line.strip("|").split("|")]
    ns = sorted(nn for (gg, nn) in ALL if gg == g)
    n99 = next((nn for nn in ns if ALL[(g, nn)]["Dstar"]["acc"] >= 0.99), None)
    assert (str(n99) if n99 else "—") == n, (g, n99, n)
assert abs(F5[("lsem a=3", 65536)]["Dstar"]["acc"] - 0.639) < 5e-4
assert abs(rho_all - 0.804) < 5e-4

head = ("<!-- Generated by make_sec3_tables.py from the WP1/WP2 records; do not edit by hand. -->\n"
        "# Section 3 tables\n\nSource records (SHA-256, first 16 hex digits):\n\n"
        + md(["file", "sha256"], sorted(SRC.items())) + "\n")
def order(t):
    m = re.match(r"## Table (A?)3\.(\d+)", t)
    return (2, 0) if not m else ((1 if m.group(1) else 0), int(m.group(2)))


blocks = []
for t in S:            # a note without a header belongs to the table emitted just before it
    if t.startswith("## "):
        blocks.append([t])
    else:
        blocks[-1].append(t)
main = [b for b in blocks if not b[0].startswith("## Table A")]
app = [b for b in blocks if b[0].startswith("## Table A")]
main.sort(key=lambda b: order(b[0])); app.sort(key=lambda b: order(b[0]))
body = "# Main text\n\n" + "\n".join("\n".join(b) for b in main) + "\n# Appendix\n\n" + "\n".join("\n".join(b) for b in app)
open(OUT, "w", encoding="utf-8").write(head + body)
print("written", OUT)

# ====================================================================== copy table grids into the drafts
ZH = {"w": "w", "n": "n", "C_state": "C_state", "C_byte": "C_byte", "C_perm": "C_perm",
      "state loss (bits)": "状态层损失（比特）", "perm loss (bits)": "置换层损失（比特）", "Δ_byte": "Δ_byte",
      "Δ_state": "Δ_state", "cand. median": "候选中位数", "cand. 90%": "候选 90% 分位", "largest class": "最大类",
      "first n with median 1": "中位数首次为 1 的 n", "warm-up": "预热步数", "group": "组", "branches": "分支数",
      "n₉₉": "n₉₉", "n₉₉ˡᵒʷ": "n₉₉ˡᵒʷ", "acc. at n = 1,024": "n = 1,024 正确率", "level": "分档", "max n": "最大 n",
      "acc. at max n": "最大 n 正确率", "degenerate share (max)": "退化比例（最大）",
      "#r = 2^8": "r 取 2^8 个", "#r = 2^10": "r 取 2^10 个", "#r = 2^12": "r 取 2^12 个"}
ZH_CELL = {"reaches 0.99": "达到 0.99", "detectable advantage": "可检出优势", "none detected": "未检出",
           "below 0.5 (CI)": "区间低于 0.5"}


def grid(num):
    blk = next(b for b in blocks if b[0].startswith(f"## Table {num} "))
    return [l for l in blk[0].splitlines() if l.startswith("|")]


def zh_grid(lines):
    out = []
    for i, l in enumerate(lines):
        cells = l.strip("|").split("|")
        cells = [c.strip() for c in cells]
        if i == 0:
            cells = [ZH.get(c, re.sub(r"^n=(\d+)$", r"n = \1", c).replace("w=", "w = ")) for c in cells]
        elif i > 1:
            cells = [ZH_CELL.get(c, c) for c in cells]
        out.append("| " + " | ".join(cells) + " |")
    return out


for path, conv in ((os.path.join(HERE, "..", "03_fixed_point_ordinal.md"), lambda g: g),
                   (os.path.join(HERE, "..", "03_fixed_point_ordinal_zh.md"), zh_grid)):
    if not os.path.exists(path):
        continue
    txt = open(path, encoding="utf-8").read()
    for num in ("3.1", "3.2", "3.3", "3.4", "3.5"):
        a, b = f"<!-- table:{num} -->", f"<!-- /table:{num} -->"
        assert a in txt and b in txt, (path, num)
        i, j = txt.index(a) + len(a), txt.index(b)
        g = grid(num)
        txt = txt[:i] + "\n" + "\n".join(conv(g) if conv is not None else g) + "\n" + txt[j:]
    open(path, "w", encoding="utf-8").write(txt)
    print("tables copied into", os.path.basename(path))
