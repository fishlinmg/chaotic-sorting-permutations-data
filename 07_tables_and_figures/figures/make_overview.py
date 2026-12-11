"""Two overview figures of the CNSNS paper: A is Fig. 1 (Introduction) of the submission; B is for reading and talks only.

  overview_A_problem_<lang>   where the leak is: sorting-based scrambling, what known attacks obtain, what this paper adds
  overview_B_results_<lang>   six panels with the main results (numbers from the manuscript and ../../draft/tables)

Usage: <python with matplotlib ≥ 3.6> make_overview.py
writes PNG (300 dpi) and PDF for lang = en and zh here, and the English submission copies ../figures/overview_problem.pdf (used by latex/build_latex.py) and overview_problem.svg (HTML preview).
Width 6.85 in (174 mm), within the 175 mm text block. The Chinese versions are for reading only.
All plotted numbers are typed below from the manuscript (Table 4, Sections 4.2, 5.2, 5.5, 6) and from draft Tables 3.2,
3.5 and 4.2; the orbit and permutation in Figure A are computed (logistic map, r = 3.99), not typed.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "draft", "figures"))
from figstyle import CAT, INK, INK2, METRIC, MUTED, SURFACE  # noqa: E402  (also sets the paper's rcParams)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

from matplotlib import font_manager  # noqa: E402

for _f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"):
    if os.path.exists(_f):                  # fonts-noto-cjk; the .ttc is not always in matplotlib's font cache
        font_manager.fontManager.addfont(_f)
plt.rcParams["font.family"] = ["DejaVu Sans", "Noto Sans CJK SC"]
LANG = "en"
WIDTH_IN = 6.85                 # 174 mm: within the 175 mm text block of the submission figures
BLUE, ORANGE, GREEN, YELLOW = CAT
RED = "#c8412b"


def T(en, zh):
    return en if LANG == "en" else zh


# ------------------------------------------------------------------ drawing helpers (data coordinates of `ax`)
def box(ax, x, y, w, h, text="", fc="#f1f0ec", ec=MUTED, fs=7, color=INK, lw=0.9, ls="-", weight="normal", ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.0", fc=fc, ec=ec, lw=lw, ls=ls,
                                clip_on=False))
    if text:
        tx = x + w / 2 if ha == "center" else x + 1.0
        ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=color, weight=weight, linespacing=1.3)


def arrow(ax, p, q, color=INK2, ls="-", lw=1.0, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", clip_on=False))


def inset(fig, ax, x, y, w, h):
    """An axes placed at data rectangle (x, y, w, h) of `ax`."""
    (x0, y0), (x1, y1) = fig.transFigure.inverted().transform(ax.transData.transform([(x, y), (x + w, y + h)]))
    a = fig.add_axes([x0, y0, x1 - x0, y1 - y0])
    a.set_facecolor("none")
    return a


def logistic_orbit(x0, n, r=3.99):
    out, x = [], x0
    for _ in range(n):
        x = r * x * (1 - x)
        out.append(x)
    return np.array(out)


# ------------------------------------------------------------------ Figure A
def figure_a():
    fig = plt.figure(figsize=(WIDTH_IN, 5.0))
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 70)
    ax.axis("off")

    # band 1: the scrambling layer
    ax.text(0, 68, T("① Chaos-based image scrambling (key material fixed across encryptions)",
                     "① 混沌图像置乱（密钥材料在多次加密中固定）"), fontsize=8.5, color=INK2, weight="bold", va="top")
    box(ax, 0.5, 52, 13, 9, T("secret key\n(seed x₀)", "秘密密钥\n（种子 x₀）"), fs=7)
    arrow(ax, (14.3, 56.5), (18.2, 56.5))
    v = logistic_orbit(0.3141, 8)
    P = np.argsort(v, kind="stable") + 1
    R = np.argsort(np.argsort(v, kind="stable")) + 1
    a = inset(fig, ax, 19.5, 51.5, 24, 10.5)
    a.vlines(np.arange(1, 9), 0, v, color=MUTED, lw=1)
    a.scatter(np.arange(1, 9), v, s=14, color=BLUE, zorder=3)
    for t, (val, r) in enumerate(zip(v, R), 1):
        a.text(t, val + 0.07, str(r), ha="center", fontsize=5.8, color=INK2)
    a.set_ylim(0, 1.18)
    a.set_xlim(0.4, 8.6)
    a.set_xticks([])
    a.set_yticks([])
    a.grid(False)
    a.spines["left"].set_visible(False)
    ax.text(31.5, 49.2, T("chaotic orbit x₁ … xₙ, evaluated in finite precision\n(small numbers: rank of each value)",
                          "有限精度下迭代的混沌轨道 x₁ … xₙ\n（小数字：各值的名次）"),
            ha="center", va="top", fontsize=6.3, color=INK2)
    arrow(ax, (44.3, 56.5), (48.2, 56.5))
    box(ax, 48.7, 51.5, 20, 10, T("sort the values\n→ permutation P\n", "对数值排序\n→ 置换 P\n") +
        "(" + ", ".join(map(str, P)) + ")", fc="#e4eefa", ec=BLUE, fs=7)
    arrow(ax, (69.5, 56.5), (73.4, 56.5))
    rng = np.random.default_rng(3)
    img = np.arange(16).reshape(4, 4)
    perm = rng.permutation(16).reshape(4, 4)
    for gi, grid in enumerate((img, perm)):
        for i in range(4):
            for j in range(4):
                c = plt.cm.Greys(0.15 + 0.6 * grid[i, j] / 15)
                ax.add_patch(Rectangle((74 + gi * 13 + j * 2.4, 52.5 + (3 - i) * 2.2), 2.2, 2.0, fc=c, ec="none"))
    arrow(ax, (84, 56.8), (86.6, 56.8), lw=0.8)
    ax.text(86.5, 49.2, T("pixel positions\nscrambled by P", "按 P 置乱\n像素位置"), ha="center", va="top",
            fontsize=6.3, color=INK2)

    # band 2: what known attacks get
    ax.text(0, 44.5, T("② Known chosen-plaintext attacks", "② 已有的选择明文攻击"), fontsize=8.5, color=INK2,
            weight="bold", va="top")
    box(ax, 0.5, 33, 22, 7.5, T("a few chosen plaintexts\n(all-zero + index images)", "少量选择明文\n（全零图 + 下标图）"),
        fs=6.8)
    arrow(ax, (23.3, 36.75), (27.7, 36.75))
    box(ax, 28.2, 33, 26, 7.5, T("P recovered exactly\n= equivalent key", "精确恢复 P\n= 等效密钥"), fc="#e4eefa",
        ec=BLUE, fs=7, weight="bold")
    arrow(ax, (58.7, 51.2), (47, 41.2), ls=(0, (3, 2)), color=MUTED)
    ax.text(58, 38.6, T("…and stop there: P is used as an arbitrary\nbijection. The attacks we read do not ask what\n"
                        "P reveals about the chaotic state.",
                        "……然后就停下了：P 被当作任意双射来用。\n我们读过的攻击都没有追问\nP 透露了混沌状态的什么。"),
            fontsize=6.8, color=INK2, va="center", style="italic")

    # band 3: this paper
    ax.text(0, 28.5, T("③ This paper: what the permutation reveals about the orbit",
                       "③ 本文：置换透露了轨道的什么"), fontsize=8.5, color=RED, weight="bold", va="top")
    arrow(ax, (41, 32.6), (41, 28.8), color=RED)
    cards = [(0.5, T("order narrows the state", "顺序收窄状态")),
             (34.0, T("rounding merges orbits", "舍入使轨道合并")),
             (67.5, T("next permutation predictable", "下一张置换可被预测"))]
    for x, title in cards:
        box(ax, x, 1.0, 32, 23.5, fc="#fbfaf8", ec=MUTED, lw=0.8)
        ax.text(x + 1.2, 23.3, title, fontsize=7.4, weight="bold", color=INK, va="top")
    # card 1: interval width in bits vs n (logistic r = 3.99, samples satisfying M1; Section 3.3)
    a = inset(fig, ax, 6.0, 10.0, 24, 10.0)
    n = [16, 32, 48, 64, 96, 128]
    bits = [15.19, 30.30, 45.42, 52.0, 53.0, 53.0]      # medians over samples satisfying M1, from the W2 records
    a.axhline(53, color=RED, lw=0.8, ls="--")
    a.plot(n, bits, "-o", color=BLUE, ms=3.5, lw=1.3)
    a.text(18, 55.5, T("binary64 limit: 53 bits", "binary64 上限：53 位"), fontsize=5.8, color=RED)
    a.set_xticks([16, 32, 48, 64, 96, 128])
    a.set_yticks([0, 20, 40, 53])
    a.set_ylim(0, 62)
    a.tick_params(labelsize=5.8, length=2, pad=1)
    a.text(1.0, -0.2, "n", transform=a.transAxes, fontsize=6.3, color=INK2, ha="left", va="top")
    a.set_ylabel(T("interval width (bits)", "区间宽度（比特）"), fontsize=6, labelpad=1)
    ax.text(16.5, 2.0, T("ranks → symbols → interval for x₁:\nmedian −log₂(b − a), samples whose\ninterval contains x₁",
                         "名次 → 符号 → x₁ 的区间：\n−log₂(b − a) 的中位数\n（区间包含 x₁ 的样本）"), ha="center", fontsize=6.0, color=INK2)
    # card 2: two orbits that merge (schematic)
    a = inset(fig, ax, 37.5, 9.0, 26, 12.0)
    t = np.arange(1, 9)
    true = 0.1 + 0.8 * logistic_orbit(0.62, 8)
    cand = true.copy()
    cand[:3] += np.array([0.08, -0.07, 0.05])
    a.plot(t, true, "-o", color=BLUE, ms=3.2, lw=1.1, label=T("true orbit (from x₁)", "真值轨道（起点 x₁）"))
    a.plot(t[:4], cand[:4], "--s", color=ORANGE, ms=3.2, lw=1.1, mfc="none",
           label=T("candidate (from ẑ ≠ x₁)", "候选轨道（起点 ẑ ≠ x₁）"))
    a.axvspan(3.7, 8.5, ymax=0.52, color=GREEN, alpha=0.12, lw=0)
    a.text(8.4, 1.2, T("same machine state\n→ identical future", "同一机器状态\n→ 此后完全相同"), ha="right", va="center",
           fontsize=5.8, color="#127a55")
    a.set_ylim(0, 1.9)
    a.set_xlim(0.5, 8.5)
    a.set_xticks([])
    a.set_yticks([])
    a.grid(False)
    a.legend(loc="upper left", fontsize=5.3, handlelength=1.8, borderaxespad=0.1)
    ax.text(50, 2.0, T("all 1,150 predictions without exact recovery:\nmerged within ≤ 21 steps; exact arithmetic\ngives distinct images (post hoc)",
                       "全部 1,150 次未精确恢复的预测：\n≤ 21 步内合并；精确算术下像各不相同\n（事后分析）"),
            ha="center", fontsize=6.2, color=INK2)
    # card 3: headline numbers
    ax.text(83.5, 18.6, "476 / 500", ha="center", fontsize=15, weight="bold", color=BLUE)
    ax.text(83.5, 15.0, T("next permutation predicted\n(its first 16 positions)", "预测对下一张置换\n（前 16 个位置）"),
            ha="center", va="center", fontsize=6.8, color=INK)
    ax.text(83.5, 10.6, T("only 336 / 500 by exact state recovery", "精确恢复状态的只有 336 / 500"), ha="center",
            fontsize=6.5, color=INK2)
    ax.text(83.5, 8.2, T("(logistic r = 3.99, n = 64, binary64)", "（Logistic r = 3.99，n = 64，binary64）"),
            ha="center", fontsize=5.8, color=MUTED)
    box(ax, 69.3, 2.2, 28.4, 4.6, T("standard remedy: cryptographic\nshuffle + fresh nonce per encryption",
                                   "标准做法：密码学洗牌\n+ 每次加密使用新 nonce"), fc="#e6f5ee", ec=GREEN, fs=6.0)
    return fig


# ------------------------------------------------------------------ Figure B
def figure_b():
    fig = plt.figure(figsize=(WIDTH_IN, 5.2))
    gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.5, left=0.12, right=0.985, top=0.92, bottom=0.085)

    def title(a, s, sub):
        a.set_title(s, loc="left", fontsize=7.8, weight="bold", pad=13)
        a.text(0, 1.02, sub, transform=a.transAxes, fontsize=6.1, color=INK2, va="bottom")

    # (a) recovery vs prediction (draft Table 4.2, logistic r = 3.99)
    a = fig.add_subplot(gs[0, 0])
    n = np.array([16, 32, 48, 64, 96, 128])
    exact = [0, 0, 1.6, 67.2, 64.0, 64.8]
    m3 = [0, 0, 2.6, 95.2, 92.8, 90.8]
    lab, col, ls, mk, _ = METRIC["m3_16"]
    a.plot(n, m3, ls, marker=mk, color=col, ms=3.5)
    lab, col, ls, mk, _ = METRIC["exact"]
    a.plot(n, exact, ls, marker=mk, color=col, ms=3.2)
    a.text(60, 102, T("predicted: 476", "预测对：476"), fontsize=6.3, color=BLUE, ha="right", weight="bold")
    a.text(70, 58, T("exact\nstate: 336", "精确恢复\n状态：336"), fontsize=6.3, color=INK, weight="bold", va="top")
    a.set_xscale("log", base=2)
    a.set_xticks(n, [str(v) for v in n])
    a.set_ylim(-3, 112)
    a.set_xlabel(T("permutation length n", "置换长度 n"))
    a.set_ylabel(T("% of 500 samples", "500 个样本中的 %"))
    a.tick_params(labelsize=6.3)
    title(a, T("A  Prediction beats recovery", "A  预测多于精确恢复"),
          T("prediction = first 16 positions of next perm.", "预测 = 下一张置换的前 16 个位置"))

    # (b) steps to coincidence, logistic r = 3.99, n = 64 (Section 4.2)
    a = fig.add_subplot(gs[0, 1])
    cats, cnt = ["1", "2", "3", "4–8"], [74, 31, 15, 20]
    a.bar(cats, cnt, color=GREEN, width=0.65)
    for i, c in enumerate(cnt):
        a.text(i, c + 2, str(c), ha="center", fontsize=6.3, color=INK2)
    a.set_ylim(0, 92)
    a.set_xlabel(T("map updates until orbits coincide", "两轨道重合前的更新次数"))
    a.set_ylabel(T("samples", "样本数"))
    a.grid(axis="x", visible=False)
    a.tick_params(labelsize=6.3)
    a.text(0.97, 0.95, T("all 140 predictions from\ninexact states (r = 3.99,\nn = 64); all 1,150 over\n4 maps: merged ≤ 21 steps",
                         "140 次由非精确状态\n得到的预测（r = 3.99，\nn = 64）；4 个映射共\n1,150 次：全部 ≤ 21 步合并"),
           transform=a.transAxes, ha="right", va="top", fontsize=5.8, color=INK2)
    title(a, T("B  Why: orbit merging", "B  原因：轨道合并"),
          T("rounding maps two states to one", "舍入把两个状态映到同一个"))

    # (c) fixed point: median candidates vs n (draft Table 3.2)
    a = fig.add_subplot(gs[0, 2])
    nn = [4, 8, 12, 16, 20, 24, 32, 48, 64]
    med = {12: [284, 9, 1, 1, 1, 1, 1, 1, 1], 16: [4555, 139, 7, 1, 1, 1, 1, 1, 1],
           20: [72877, 2241, 112, 6, 1, 1, 1, 1, 1]}
    for (w, m), c in zip(med.items(), [BLUE, ORANGE, YELLOW]):
        a.plot(nn, m, "-o", color=c, ms=2.8, lw=1.2, label=f"w = {w}")
        a.plot([w], [1], "o", ms=7, mfc="none", mec=c, mew=1.2)
    a.set_yscale("log")
    a.set_xlim(2, 34)                           # the median stays 1 up to n = 64 (draft Table 3.2)
    a.set_xticks([4, 8, 12, 16, 20, 24, 32])
    a.set_xlabel(T("permutation length n", "置换长度 n"))
    a.set_ylabel(T("candidate seeds (median)", "候选种子数（中位数）"))
    a.legend(fontsize=5.8, loc="upper right")
    a.tick_params(labelsize=6.3)
    a.text(0.97, 0.42, T("warm-up 1,000 (w = 16):\n65,536 seeds\n→ 79 permutations", "预热 1,000 步（w = 16）：\n"
                         "65,536 个种子\n→ 79 种置换"), transform=a.transAxes, fontsize=5.6, color=INK2, ha="right")
    title(a, T("C  Fixed point: n = w", "C  定点：n = w 时锁定种子"),
          T("all w-bit seeds; logistic r = 3.99", "w 位种子全部穷举；Logistic r = 3.99"))

    # (d) distinguisher n99 (draft Table 3.5)
    a = fig.add_subplot(gs[1, 0])
    rows = [("skew tent", "偏斜 Tent", 32), ("logistic", "Logistic", 48), ("3x mod 1", "3x mod 1", 256),
            ("LSEM α = 1", "LSEM α = 1", 768), ("Chebyshev T₆", "Chebyshev T₆", 4096),
            ("LSEM α = 2", "LSEM α = 2", 16384), ("1D-ECE", "1D-ECE", 32768), ("LSEM α ≥ 4", "LSEM α ≥ 4", None)]
    for i, (en, zh, v) in enumerate(rows):
        y = len(rows) - 1 - i
        if v:
            a.barh(y, v, color=BLUE, height=0.62, left=1)
            a.text(v * 1.25, y, f"{v:,}", va="center", fontsize=5.6, color=INK2, zorder=4,
                   bbox=dict(fc=SURFACE, ec="none", pad=0.4))
        else:
            a.barh(y, 2 ** 17, color="none", edgecolor=MUTED, hatch="////", height=0.62, left=1, lw=0.6)
            a.text(2 ** 17 * 1.15, y, T("none\ndetected", "未检出"), va="center", fontsize=5.2, color=INK2)
    a.set_yticks(range(len(rows)), [T(en, zh) for en, zh, _ in rows][::-1])
    a.axvline(65536, color=RED, lw=0.8, ls="--")
    a.text(65536 / 1.2, len(rows) - 1, T("256×256\nimage", "256×256\n图像"), fontsize=5.4, color=RED, ha="right",
           va="center")
    a.set_xscale("log", base=2)
    a.set_xlim(16, 2 ** 20)
    a.set_xticks([2 ** 5, 2 ** 10, 2 ** 16], ["32", "1,024", "65,536"])
    a.set_xlabel(T("length where accuracy reaches 0.99", "正确率达到 0.99 的长度"))
    a.grid(axis="y", visible=False)
    a.tick_params(labelsize=6.0)
    title(a, T("D  Ordinal patterns give it away", "D  序模式暴露排序置换"),
          T("chaotic vs random permutation", "区分混沌置换与随机置换"))

    # (e) published scheme (Section 6.1)
    a = fig.add_subplot(gs[1, 1])
    a.set_xlim(0, 100)
    a.set_ylim(0, 100)
    a.axis("off")
    box(a, 2, 78, 96, 16, T("2–3 chosen plaintexts\n(+1 challenge image)", "2–3 张选择明文\n（另加 1 次挑战）"), fs=6.2)
    arrow(a, (50, 76.5), (50, 68))
    box(a, 2, 42, 96, 24, T("✓ equivalent key\n(mask + permutation);\nunseen image decrypted",
                            "✓ 等效密钥（掩码 + 置换）\n未查询过的图像\n逐字节解密"), fc="#e6f5ee", ec=GREEN, fs=6.2)
    arrow(a, (50, 40.5), (50, 32), ls=(0, (3, 2)), color=MUTED)
    box(a, 2, 6, 96, 24, T("✗ chaotic state not reached\n(2-D sorts, sin/cos,\nfull-history sum)",
                           "✗ 未能回到混沌状态\n（二维排序、sin/cos、\n全历史求和）"), fc="#f6f5f2", ec=MUTED, ls="--", fs=6.2,
        color=INK2)
    title(a, T("E  A published cipher", "E  一个已发表的密码"),
          T("fractional Lemniscate scheme, our completed code", "分数阶 Lemniscate 方案，我们补全的实现"))

    # (f) countermeasures (Section 6.3)
    a = fig.add_subplot(gs[1, 2])
    a.set_xlim(0, 100)
    a.set_ylim(0, 100)
    a.axis("off")
    items = [(RED, "✗", T("public warm-up", "公开的预热"),
              T("1,000 steps vs none:\nprediction +1.0 pp [−2.1, +4.1]", "预热 1,000 步对不预热：\n预测率 +1.0 个百分点\n[−2.1, +4.1]")),
             (ORANGE, "~", T("patches: low digits,\ncomposition, XOR …", "修补：取低位、复合、\n异或……"),
              T("12 / 12 still detectable\nat n = 65,536", "n = 65,536 时\n12 / 12 仍可检出")),
             (GREEN, "✓", T("ChaCha20 Fisher–Yates", "ChaCha20 Fisher–Yates"),
              T("recovery: 0 / 250 per length;\n1.7× time in our code", "恢复：每个长度 250 个中 0 个；\n我们的实现耗时 1.7 倍"))]
    for i, (c, mark, name, res) in enumerate(items):
        y = 84 - i * 32
        a.text(2, y, mark, fontsize=12, color=c, weight="bold", va="center")
        a.text(14, y + 6, name, fontsize=6.4, weight="bold", va="center", color=INK)
        a.text(14, y - 7, res, fontsize=6.0, va="center", color=INK2)
    title(a, T("F  Countermeasures", "F  对策"), T("permutation layer only", "仅针对置换生成层"))
    return fig


PAPER = {"overview_A_problem": "overview_problem"}   # Fig. 1 (the results overview is not in the paper)


def main():
    global LANG
    figdir = os.path.join(HERE, "..", "figures")
    for LANG in ("en", "zh"):
        for name, make in (("overview_A_problem", figure_a), ("overview_B_results", figure_b)):
            fig = make()
            out = [(os.path.join(HERE, f"{name}_{LANG}.png"), {"dpi": 300, "metadata": {"Software": None}}),
                   (os.path.join(HERE, f"{name}_{LANG}.pdf"), {"metadata": {"CreationDate": None, "Producer": None}})]
            if LANG == "en" and name in PAPER:   # submission copy: PDF for LaTeX/upload, SVG for the HTML preview of build.py
                out += [(os.path.join(figdir, PAPER[name] + ".pdf"), {"metadata": {"CreationDate": None, "Producer": None}}),
                        (os.path.join(HERE, PAPER[name] + ".svg"), {"metadata": {"Date": None}})]
            for path, kw in out:
                fig.savefig(path, facecolor=SURFACE, **kw)
            plt.close(fig)
            print("wrote", f"{name}_{LANG}" + (f" and ../figures/{PAPER[name]}.pdf" if LANG == "en" and name in PAPER else ""))


if __name__ == "__main__":
    main()
