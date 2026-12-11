"""按 跨机器复核计划.md 比对本机与 ThinkPad 的修订 2 记录。输出 tables/跨机器复核.md。"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def load(d, e):
    p = os.path.join(HERE, d, f"{e}.jsonl")
    return {json.dumps(json.loads(l)["config"], sort_keys=True): json.loads(l) for l in open(p, encoding="utf-8")}


def strip(r):
    return json.loads(json.dumps(r["result"]))


def se(s):
    return math.sqrt((s["tpr"] * (1 - s["tpr"]) / s["n_pos"] + s["fpr"] * (1 - s["fpr"]) / s["n_neg"]) / 4)


lines, exact_bad, stat = [], [], []
N5 = {2048, 4096, 8192, 16384, 32768, 65536}
for e in ("F0", "F2"):
    A, B = load("records", e), load("replication_thinkpad", e)
    for k in B:
        if json.loads(k)["n"] in N5:
            if k not in A:
                exact_bad.append(f"{e} {k} 本机缺")
            elif strip(A[k]) != strip(B[k]):
                exact_bad.append(f"{e} {k}")
A, B = load("records", "F5"), load("replication_thinkpad", "F5")
for k, rb in B.items():
    if k not in A:
        exact_bad.append(f"F5 {k} 本机缺")
        continue
    g = json.loads(k)["group"]
    if g.startswith("sawtooth"):
        if strip(A[k]) != strip(rb):
            exact_bad.append(f"F5 {k}")
    else:
        a, b = A[k]["result"]["Dstar"], rb["result"]["Dstar"]
        d = a["acc"] - b["acc"]
        lim = 1.959963984540054 * math.sqrt(se(a) ** 2 + se(b) ** 2)
        stat.append((g, json.loads(k)["n"], a["acc"], b["acc"], d, lim, abs(d) <= lim + 1e-15))
A6, B6 = load("records", "F6"), load("replication_thinkpad", "F6")
f6 = [(json.loads(k)["group"], A6[k]["result"]["branches"], B6[k]["result"]["branches"]) for k in B6 if k in A6]
ok = sum(s[-1] for s in stat)
lines.append("# WP2 跨机器复核（本机 vs ThinkPad）\n\n规则见 `跨机器复核计划.md`。由 compare_machines.py 生成。\n")
lines.append(f"- **应逐项相同的项（F0、F2 新长度，F5 锯齿）**：不同 {len(exact_bad)} 项" + ("" if not exact_bad else "：" + "；".join(exact_bad[:20])))
lines.append(f"- **统计一致（F5 LSEM、Chebyshev，D\\* 正确率）**：{ok}/{len(stat)} 格在 95% 范围内一致（{ok / len(stat):.1%}）" if stat else "- 统计一致：无数据")
lines.append(f"- **F6 分支数**：{sum(a == b for _, a, b in f6)}/{len(f6)} 组相同" + "".join(f"；{g} 本机 {a}、ThinkPad {b}" for g, a, b in f6 if a != b))
lines.append("\n| 组 | n | 本机 | ThinkPad | 差 | 95% 范围 | 一致 |\n|---|---|---|---|---|---|---|")
for g, n, a, b, d, lim, okk in sorted(stat):
    lines.append(f"| {g} | {n} | {a:.4f} | {b:.4f} | {d:+.4f} | ±{lim:.4f} | {'是' if okk else '**否**'} |")
os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)
open(os.path.join(HERE, "tables", "跨机器复核.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines[:4]))
