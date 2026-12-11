"""Generate the tables for paper Section 6 from the WP4 records. No number is typed by hand.

Inputs (read only): wp4/阶段归档/WP4_20261114_095425/02_实验记录/{e2e_attack_result,key_recovery_probe,
jpeg_lsem_acceptance}.json (WP4 archive, frozen 2026-11-14; SHA-256 listed in the archive's SHA256SUMS.json).
Output: 论文/draft/tables/sec6_tables.md and the table grids between <!-- table:6.k --> markers in
06_case_study.md and 06_case_study_zh.md.

Usage: <venv python> make_sec6_tables.py
"""
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
ARC = os.path.join(ROOT, "wp4", "阶段归档", "WP4_20261114_095425")
REC = os.path.join(ARC, "02_实验记录")
OUT = os.path.join(HERE, "sec6_tables.md")

sums = json.load(open(os.path.join(ARC, "SHA256SUMS.json"), encoding="utf-8"))
SRC = {}


def load(name):
    p = os.path.join(REC, name)
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    listed = [v for k, v in (sums.items() if isinstance(sums, dict) else []) if k.endswith(name)]
    if not listed and isinstance(sums, dict) and "files" in sums:
        listed = [f["sha256"] for f in sums["files"] if f["path"].endswith(name)]
    assert listed and h in listed, (name, "SHA-256 differs from the archive manifest")
    SRC[f"wp4/…/02_实验记录/{name}"] = h[:16]
    return json.load(open(p, encoding="utf-8"))


def md(h, rows):
    return ("| " + " | ".join(h) + " |\n|" + "|".join("---" if i == 0 else "---:" for i in range(len(h))) + "|\n"
            + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in rows))


yn = lambda b: "yes" if b else "no"
S = []

e2e = load("e2e_attack_result.json")
rows = []
for r in e2e["results"]:
    h, w = r["shape"]
    assert r["recovered_sha256"] == r["challenge_sha256"] != r["ciphertext_sha256"]
    rows.append([f"{h} × {w}", f"{h * w:,}", r["recovery_queries"], r["challenge_queries"], r["total_queries"],
                 yn(r["recovered_permutation_equal"]), yn(r["recovered_mask_equal"]), yn(r["challenge_decrypt_exact"])])
S.append(("6.2", "Equivalent-key attack on our completed Lemniscate implementation (WP4)",
          f"One key (rounds = {e2e['rounds']}, θ = {e2e['theta']}, r = {e2e['r']}, x₀ = {e2e['x0']}); grayscale; "
          "recovery queries = one all-zero image plus index images; one further query encrypts the independent challenge "
          "image. \"Exact\" = equal to the scheme's internal permutation and mask; \"decrypted\" = the decrypted challenge "
          "equals the challenge plaintext byte for byte (SHA-256 of both recorded).",
          md(["size", "pixels", "recovery queries", "challenge query", "total", "permutation exact", "mask exact",
              "challenge decrypted"], rows)))

kp = load("key_recovery_probe.json")
u, g = kp["ulp_sensitivity"], kp["grid_search"]
rows = [["1-ulp change of x₀: first state differing by > 10⁻⁶", u["first_state_diff_gt_1e-6"]],
        ["1-ulp change of x₀: first state differing by > 10⁻²", u["first_state_diff_gt_1e-2"]],
        ["1-ulp change of x₀: first differing mask position", u["first_mask_diff"]],
        [f"grid of {g['points']:,} uniform x₀: candidates reproducing the full mask", g["mask_exact_hits"]],
        [f"grid of {g['points']:,} uniform x₀: candidates reproducing the composite permutation", g["permutation_exact_hits"]]]
rows += [[f"grid of {g['points']:,} uniform x₀: candidates matching the first {k} mask value(s)", v]
         for k, v in g["prefix_mask_hits"].items()]
S.append(("6.3", "From the equivalent key back to x₀: direct grid search (WP4)",
          f"Size {kp['shape'][0]} × {kp['shape'][1]}, rounds = {kp['rounds']}, θ = {kp['theta']}, r = {kp['r']} (known), "
          f"x₀ = {kp['x0']}; {kp['states']} states; small-image XOR diffusion branch. A different configuration from "
          "Table 6.2. Mask positions and states are counted from 0.",
          md(["quantity", "value"], rows)))

jp = load("jpeg_lsem_acceptance.json")
rows = []
for v in jp["vectors"]:
    rows.append([v["input"].replace(".png", ""), f"{v['size'][0]} × {v['size'][1]}",
                 yn(v["roundtrip_coefficients_equal"] and v["roundtrip_bytes_equal"]), yn(v["deterministic"]),
                 f"{v['blocks']:,}", f"{v['within_median']:g}", v["within_max"], f"{100 * v['within_le16_fraction']:.1f}%"])
c = jp["config"]
pd = jp["plaintext_dependence"]
S.append(("6.4", "JPEG LSEM reproduction: module facts (WP4)",
          f"Configuration: mode = {c['mode']}, α = {c['alpha']}, μ = {c['mu']}, variant = {c['variant']}, warm-up "
          f"{c['burn']}, JPEG quality {c['quality']}, baseline grayscale; Python {jp['environment']['python']}, NumPy "
          f"{jp['environment']['numpy']} (machine C). Seeds derived as \"{pd['derivation']}\"; same image gives the same "
          f"seeds: {yn(pd['same_image_same_key'])}; the two images give different seeds: "
          f"{yn(pd['different_image_different_key'])}. Within-block lengths: number of entries permuted inside each block's "
          "AC data (0–63 by construction).",
          md(["image", "size", "round trip exact (coefficients and bytes)", "deterministic", "blocks permuted",
              "within-block length, median", "max", "share ≤ 16"], rows)))

head = ("<!-- Generated by make_sec6_tables.py from the WP4 records; do not edit by hand. -->\n# Section 6 tables\n\n"
        "Source records (SHA-256, first 16 hex digits; each checked against the WP4 archive manifest):\n\n"
        + md(["file", "sha256"], sorted(SRC.items())) + "\n")
open(OUT, "w", encoding="utf-8").write(head + "\n".join(f"## Table {n}  {t}\n\n{c}\n\n{g}" for n, t, c, g in S))
print("written", OUT)

ZH = {"size": "尺寸", "pixels": "像素数", "recovery queries": "恢复阶段查询", "challenge query": "挑战密文查询",
      "total": "合计", "permutation exact": "置换精确", "mask exact": "掩码精确", "challenge decrypted": "挑战图解开",
      "quantity": "量", "value": "值", "image": "图像", "round trip exact (coefficients and bytes)": "往返精确（系数与字节）",
      "deterministic": "确定性", "blocks permuted": "块间置换长度", "within-block length, median": "块内长度中位数",
      "max": "最大", "share ≤ 16": "≤ 16 的比例"}
ZH_CELL = {"yes": "是", "no": "否"}
ZH_Q = [("1-ulp change of x₀: first state differing by > 10⁻⁶", "x₀ 改动 1 ulp：差异首次 > 10⁻⁶ 的状态序号"),
        ("1-ulp change of x₀: first state differing by > 10⁻²", "x₀ 改动 1 ulp：差异首次 > 10⁻² 的状态序号"),
        ("1-ulp change of x₀: first differing mask position", "x₀ 改动 1 ulp：掩码首次不同的位置"),
        ("uniform x₀: candidates reproducing the full mask", "个均匀 x₀：重现完整掩码的候选数"),
        ("uniform x₀: candidates reproducing the composite permutation", "个均匀 x₀：重现复合置换的候选数"),
        ("uniform x₀: candidates matching the first", "个均匀 x₀：前若干个掩码值相同的候选数，前"),
        ("grid of ", "网格 "), (" mask value(s)", " 个")]


def zh_cell(c):
    c = ZH_CELL.get(c, c)
    for a, b in ZH_Q:
        c = c.replace(a, b)
    return c


for path, zh in ((os.path.join(HERE, "..", "06_case_study.md"), False),
                 (os.path.join(HERE, "..", "06_case_study_zh.md"), True)):
    if not os.path.exists(path):
        continue
    txt = open(path, encoding="utf-8").read()
    for n, _, _, g in S:
        lines = [l for l in g.splitlines() if l.startswith("|")]
        if zh:
            out = []
            for i, l in enumerate(lines):
                cells = [x.strip() for x in l.strip("|").split("|")]
                cells = [ZH.get(x, x) for x in cells] if i == 0 else ([zh_cell(x) for x in cells] if i > 1 else cells)
                out.append("| " + " | ".join(cells) + " |")
            lines = out
        a, b = f"<!-- table:{n} -->", f"<!-- /table:{n} -->"
        assert a in txt and b in txt, (path, n)
        i, j = txt.index(a) + len(a), txt.index(b)
        txt = txt[:i] + "\n" + "\n".join(lines) + "\n" + txt[j:]
    open(path, "w", encoding="utf-8").write(txt)
    print("tables copied into", os.path.basename(path))
