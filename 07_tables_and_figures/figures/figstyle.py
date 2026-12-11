"""Shared style for the paper figures (static, print, light background).

Colours follow the dataviz reference palette; the metric encoding is fixed across the paper as planned in
论文/图表与公式规划_20261116/可视化与公式规划.md (F4): M3₁₆ blue, exact black, M2 orange dashed, M1 grey dotted.
Black and grey are neutral by design; each metric also has its own line style and marker and is named in the
legend, so identity never rests on colour alone. Categorical slots 1–4 (blue, orange, aqua, yellow) passed the
palette validator (CVD ΔE ≥ 9.1, normal-vision ΔE ≥ 22.9); aqua and yellow are below 3:1 contrast, so series
drawn in them are always named in a legend or by a direct label.
"""
import hashlib
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8984"
GRID = "#e4e3df"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]           # validated slots 1–4
METRIC = {  # label, colour, linestyle, marker, marker fill
    "m3_16": ("M3₁₆ (next permutation, first 16 positions)", "#2a78d6", "-", "o", "full"),
    "exact": ("exact (bit-exact x₁)", INK, "-", "s", "full"),
    "m2": ("M2 (observed permutation regenerated)", "#eb6834", "--", "D", "none"),
    "m1": ("M1 (interval contains x₁)", MUTED, ":", "^", "none"),
}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "lines.linewidth": 1.6, "lines.markersize": 4.5, "legend.frameon": False,
    "svg.fonttype": "none", "svg.hashsalt": "c-direction-figures",
    "pdf.fonttype": 42,          # embed TrueType fonts (journal requirement for vector artwork)
})

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_WIDTH_MM = 175          # double-column text block assumed until a journal is chosen


def save(fig, name):
    """Write SVG (vector, committed) and PNG (300 dpi preview). PDF is not written here by default (not committed);
    if the environment variable FIG_PDF_DIR is set, a PDF with embedded fonts is also written to that directory
    (used for the journal submission, see 论文/cnsns/)."""
    out = {}
    pdf_dir = os.environ.get("FIG_PDF_DIR")
    if pdf_dir:
        os.makedirs(pdf_dir, exist_ok=True)
        p = os.path.join(pdf_dir, f"{name}.pdf")
        fig.savefig(p, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None, "Creator": None,
                                                       "Producer": None})
        out["pdf"] = p
        if os.environ.get("FIG_PDF_ONLY"):          # e.g. relabelled versions for a submission; keep SVG/PNG untouched
            plt.close(fig)
            return out
    for ext, kw in (("svg", {"metadata": {"Date": None}}), ("png", {"dpi": 300, "metadata": {"Software": None}})):
        p = os.path.join(HERE, f"{name}.{ext}")
        fig.savefig(p, bbox_inches="tight", **kw)
        out[ext] = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
    from PIL import Image                                       # matplotlib dependency
    width_mm = Image.open(os.path.join(HERE, f"{name}.png")).size[0] / 300 * 25.4
    assert width_mm <= MAX_WIDTH_MM, f"{name}: {width_mm:.0f} mm wider than the {MAX_WIDTH_MM} mm text block"
    out["width_mm"] = round(width_mm)
    plt.close(fig)
    return out


def wilson(k, n, z=1.959963984540054):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, c - h), min(1.0, c + h)
