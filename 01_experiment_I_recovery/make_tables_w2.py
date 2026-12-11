"""由 records_w2/ 生成 W2 汇总表（M1 / M2 / M3 分列）。

用法：python make_tables_w2.py [--out tables_w2.md]
表格只从记录文件生成，不手工编辑。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys

import numpy as np

import score as S

HERE = pathlib.Path(__file__).resolve().parent
RECORDS = HERE / "records_w2"


def load_cells() -> list[dict]:
    cells = []
    for path in sorted(RECORDS.glob("*.jsonl")):
        header, rows = None, []
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    break
                if rec.get("kind") == "header":
                    header = rec
                elif "i" in rec:
                    rows.append(rec)
        if header and rows:
            cells.append({"header": header, "rows": rows, "file": path.name})
    return cells


def summarize(cell: dict) -> dict:
    h, rows = cell["header"], cell["rows"]
    n_total = len(rows)
    m1 = [r for r in rows if r["m1"]]
    m2 = [r for r in rows if r["m2"]]
    ks = [r["k_perm"] for r in m1]
    bits = [r["interval_bits"] for r in m1 if r["interval_bits"] is not None]
    lo, hi = S.wilson(len(m1), n_total)
    return {
        "map": h["map"], "param": h["param"], "n": h["n"], "n_total": n_total,
        "m1": len(m1), "m1_rate": len(m1) / n_total if n_total else 0.0,
        "m1_ci": (lo, hi), "m2": len(m2), "n_eligible": len(m1),
        "exact": sum(1 for r in rows if r["exact"]),
        "k_median": statistics.median(ks) if ks else None,
        "bits_median": statistics.median(bits) if bits else None,
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    cells = sorted((summarize(c) for c in load_cells()),
                   key=lambda c: (c["map"], -1 if c["param"] is None else c["param"], c["n"]))
    if not cells:
        print("no records")
        return 1

    lines = [
        "# W2 汇总（由 records_w2/ 生成）",
        "",
        "M1 = 候选区间含真值（主指标）；M2 = 置换吻合；M3 = 下游置换连续一致步数，"
        "只对 M1 成功的样本统计。",
        "",
        "| 映射 | 参数 | n | 样本 | M1 | M1 95% CI | M2 | 逐位相同 | M3 中位数 | 区间位宽中位数 |",
        "|---|---|---:|---:|---|---|---:|---:|---:|---:|",
    ]
    for c in cells:
        lo, hi = c["m1_ci"]
        k = "—" if c["k_median"] is None else f"{c['k_median']:.0f}"
        if c["bits_median"] is None:
            b = "—"
        elif c["bits_median"] > 60:
            b = ">60"
        else:
            b = f"{c['bits_median']:.0f}"
        lines.append(
            f"| {c['map']} | {c['param'] if c['param'] is not None else '—'} | {c['n']} | "
            f"{c['n_total']} | {c['m1']} | [{lo:.3f}, {hi:.3f}] | {c['m2']} | "
            f"{c['exact']} | {k} | {b} |"
        )
    text = "\n".join(lines) + "\n"
    if args.out:
        pathlib.Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
