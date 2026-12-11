"""修订 2 K0′ 未通过的诊断（看过数据后）：用全新种子 20261299 的 10,000 个随机置换，
在 F0 记录的阈值下估计真实的超阈值比例。只用随机置换。"""
import json, sys, numpy as np, wp2lib as w, run_wp2 as rw
F0 = {r["config"]["n"]: r["result"] for r in rw.load("F0")}
for n in map(int, sys.argv[1:]):
    cal = F0[n]
    d = w.decide_chunks(w.perm_rank_chunks(20261299, n, 10_000), cal)
    out = {k: [round(float(v.mean()), 5), [round(x, 5) for x in w.wilson(int(v.sum()), v.size)]] for k, v in d.items()}
    print(json.dumps({"n": n, "fresh_null_exceedance": out}), flush=True)
