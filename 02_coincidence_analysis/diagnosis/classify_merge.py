"""对“预测成功但未逐位恢复”的样本，按合并前一步两值是否同在一个单调分支分组（事后诊断）。

修订 1（2026-11-15）：本脚本只做分组，不判断合并原因。初版文档把“不同分支”解释为
“实数下也存在的原像合并”，是错的：复审（../复审_72e8c90/audit.py）用精确有理数代入理想公式，
1,150 对的精确函数值全部不同，跨分支的 111 对也一样。输出键名 rounding / preimage 沿用初版，
含义仅为 same_branch / cross_branch。
"""
import json, glob, os, sys
import numpy as np
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "wp3"))
import challenger as C
def branch(x, m, p):
    if m == "logistic": return 0 if x < 0.5 else 1
    if m == "tent": return 0 if x < p else 1
    return min(int(3 * x), 2)
def ulp(a, b): return abs(int(np.array([a]).view(np.int64)[0]) - int(np.array([b]).view(np.int64)[0]))
out = {}
for f in sorted(glob.glob("out/*_n*.jsonl")):
    name = os.path.basename(f)[:-6]
    if name.startswith("intervals"): continue
    m, ps, _ = name.split("_"); p = None if ps == "none" else float(ps)
    c = Counter(); ul = []
    for l in open(f):
        r = json.loads(l)
        if not r["m3_16"] or r["exact"]: continue
        k = r["merge_t"]; v = r["value"]; x = r["x1"]
        for _ in range(k - 1):
            v = float(C.step_binary64(v, m, p)); x = float(C.step_binary64(x, m, p))
        if branch(v, m, p) == branch(x, m, p):
            c["rounding"] += 1; ul.append(ulp(v, x))
        else:
            c["preimage"] += 1
    if c: out[name] = {**c, "rounding_max_ulp_before_merge": max(ul) if ul else None}
json.dump(out, open("out/merge_mechanism.json", "w"), indent=1)
tot = Counter()
for k, v in out.items():
    print(f"{k:22s} {v}"); tot["rounding"] += v.get("rounding", 0); tot["preimage"] += v.get("preimage", 0)
print("TOTAL", dict(tot))
