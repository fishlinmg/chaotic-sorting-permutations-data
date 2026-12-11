"""WP2 修订 1：按修订后的 K0 规则重新检验（写于看过正式数据之后）。

修订后的虚警率条件：测试集 FPR 的 Wilson 95% 区间包含调参集上的实际超阈值比例 a，且 a ≤ 1%。
对照正确率区间含 0.5 的条件不变。结果写入 records/A1.jsonl。
"""
import json
import numpy as np
import run_wp2 as rw
import wp2lib as w

F0 = {r["config"]["n"]: r["result"] for r in rw.load("F0")}
F2 = {r["config"]["n"]: r["result"] for r in rw.load("F2")}
fails = []
for n in w.NS:
    cfg = {"revision": 1, "check": "K0", "n": n}
    if rw.cfg_hash(cfg) in rw.done("A1"):
        continue
    t0 = __import__("time").time()
    cal = F0[n]
    s = w.statistics(w.ranks_from_perm(w.chacha_perms(20261201, n, 10_000)), np.array(cal["d3_expected"]))
    st = {k: s[k] for k in ("D1", "D2", "D3")}
    st["Dstar"] = np.max(np.stack([s[k] / cal["tau"][k] for k in ("D1", "D2", "D3")]), axis=0)
    res = {}
    for k in ("D1", "D2", "D3", "Dstar"):
        a = float((st[k] > cal["tau"][k]).mean())
        lo, hi = F2[n][k]["fpr_ci"]
        ok_fpr = lo <= a <= hi and a <= 0.01
        ok_ctl = F2[n][k]["acc_ci"][0] <= 0.5 <= F2[n][k]["acc_ci"][1]
        res[k] = {"attainable_fpr": a, "test_fpr": F2[n][k]["fpr"], "test_fpr_ci": [lo, hi],
                  "fpr_ok": ok_fpr, "control_ok": ok_ctl}
        if not (ok_fpr and ok_ctl):
            fails.append((n, k, res[k]))
    rw.write("A1", cfg, res, t0)
print("修订后 K0：" + ("全部通过" if not fails else f"{len(fails)} 项未通过"))
for f in fails:
    print("  ", f)
