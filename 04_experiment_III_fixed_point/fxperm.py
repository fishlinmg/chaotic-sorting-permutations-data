"""定点混沌映射的排序置换：三层等价类计数（C 方向 WP1）。

由探针 c_pilot.py 的 P2/P3 部分改写，约定见 预登记_WP1.md 第 1 节：

量化器   状态 s ∈ {0, …, M−1}，M = 2^w。中点解码 x = (s + 1/2)/M，
         在 binary64 下算 y = f(x)，基线取 s' = floor(y·M)；对照取 rint(y·M) mod M。
观测     先预热 burn 步，再取 n 个状态；第一个观测是第 burn+1 次迭代之后的状态。
置换     对长度 n 的状态序列做稳定 argsort，并列值按时刻先后。
字节读出 A01 的精确整数式 floor((2s+1)·10^14 / 2^(w+1)) mod 256。

三层等价（键为初始状态 s0）：
  state  第一个观测状态相同（之后整条轨道必然相同）
  byte   n 个字节读出相同
  perm   长度 n 的排序置换相同

观测序列只由第一个观测状态决定，所以每格只对不同的第一个状态各算一次，再按种子数加权。
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass, asdict
from fractions import Fraction
from math import factorial

import numpy as np

EXACT_LIMIT = 1 << 27      # 待去重行数据总字节数上限，超过则用指纹（预登记第 5 节）

# ================================================================ 映射与量化


def logistic(x, r):
    return r * x * (1.0 - x)


def sawtooth3(x, _=None):
    y = 3.0 * x
    return y - np.floor(y)


def lsem(x, a):
    return np.fmod((a + np.exp(x - a)) * x * (np.exp(a + x) - np.sin(np.pi * x)), 1.0)


MAPS = {"logistic": logistic, "sawtooth3": sawtooth3, "lsem": lsem}


def successor(w: int, r, f=logistic, quantizer: str = "floor") -> np.ndarray:
    """全部 2^w 个状态的后继数组（binary64 求值）。f 可为函数或 MAPS 中的名字。"""
    if isinstance(f, str):
        f = MAPS[f]
    M = 1 << w
    x = (np.arange(M, dtype=np.float64) + 0.5) / M
    y = f(x, r)
    if not ((y >= 0.0) & (y < 1.0)).all():
        raise ValueError("f(x) 超出 [0,1)，量化约定未定义")
    if quantizer == "floor":
        q = np.floor(y * M)
    elif quantizer == "rint":
        q = np.mod(np.rint(y * M), M)
    else:
        raise ValueError(quantizer)
    return q.astype(np.int64 if w > 30 else np.int32)


def successor_exact(w: int, r) -> np.ndarray:
    """Logistic 后继的精确有理数版本：floor(r·(2s+1)(2M−2s−1) / (4M))。

    r 可传 float（按其 binary64 精确值）或 Fraction / 字符串（如 "3.99" 表示 399/100）。
    """
    M = 1 << w
    R = Fraction(r)
    p, q = R.numerator, R.denominator
    out = np.empty(M, dtype=np.int64)
    step = 1 << 18                                             # 分块，避免一次建 2^w 个大整数
    for lo in range(0, M, step):
        s = np.arange(lo, min(M, lo + step), dtype=np.int64)
        A = ((2 * s + 1) * (2 * M - 2 * s - 1)).astype(object)   # < 4M² ，w ≤ 30 时 int64 不溢出
        out[lo:lo + s.size] = np.array((A * p) // (4 * M * q), dtype=np.int64)
    return out


def sawtooth3_exact(w: int) -> np.ndarray:
    """锯齿 3x mod 1 的精确定点形式 s' = (3s+1) mod 2^w。"""
    M = 1 << w
    return (3 * np.arange(M, dtype=np.int64) + 1) % M


def r_grid(i):
    """预登记的 r 网格：r_i = (159744 + i)/40960，一次正确舍入的除法。"""
    return (159744 + np.asarray(i, dtype=np.float64)) / 40960.0


def grid_indices(k: int):
    return np.arange(0, 4096, 4096 >> k)

# ================================================================ 轨道与观测


def trajectories(succ: np.ndarray, n: int, burn: int = 0) -> np.ndarray:
    """形状 (M, n)：从每个初始状态出发，预热 burn 步后的 n 个观测状态。"""
    s = np.arange(succ.size, dtype=np.int64)
    for _ in range(burn):
        s = succ[s]
    out = np.empty((succ.size, n), dtype=np.int32)
    for i in range(n):
        s = succ[s]
        out[:, i] = s
    return out


def obs_rows(succ: np.ndarray, first: np.ndarray, n: int) -> np.ndarray:
    """从给定的第一个观测状态出发的 n 个观测，形状 (len(first), n)。"""
    out = np.empty((first.size, n), dtype=np.int32)
    s = first.astype(np.int64)
    out[:, 0] = s
    for i in range(1, n):
        s = succ[s]
        out[:, i] = s
    return out


def emit_byte(states: np.ndarray, w: int) -> np.ndarray:
    """A01 的字节读出 floor((2s+1)·10^14 / 2^(w+1)) mod 256，整数精确计算。

    10^14 = 2^14·5^14，故等于 ((2s+1)·5^14) 右移 (w−13) 位（w<13 时左移）。
    w ≤ 29 时中间量小于 2^63。
    """
    if not 1 <= w <= 29:
        raise ValueError("emit_byte 只支持 1 ≤ w ≤ 29")
    v = (2 * states.astype(np.int64) + 1) * (5 ** 14)
    k = w - 13
    v = (v >> k) if k >= 0 else (v << -k)
    return (v & 0xFF).astype(np.uint8)


def emit_byte_reference(states, w: int) -> np.ndarray:
    """emit_byte 的 Python 大整数版本，仅用于测试。"""
    den = 1 << (w + 1)
    return np.array([((2 * int(s) + 1) * 10 ** 14 // den) % 256
                     for s in np.ravel(states)], dtype=np.uint8).reshape(np.shape(states))


def sort_permutation(X: np.ndarray, kind: str = "stable") -> np.ndarray:
    """逐行 argsort；n ≤ 256 时用 uint8 存储。"""
    P = np.argsort(X, axis=1, kind=kind)
    return P.astype(np.uint8 if X.shape[1] <= 256 else np.uint16)


def layer_rows(X: np.ndarray, layer: str, w: int, sort_kind: str = "stable") -> np.ndarray:
    if layer == "perm":
        return sort_permutation(X, sort_kind)
    if layer == "byte":
        return emit_byte(X, w)
    raise ValueError(layer)


def has_ties(X: np.ndarray) -> np.ndarray:
    S = np.sort(X, axis=1)
    return (S[:, 1:] == S[:, :-1]).any(axis=1)

# ================================================================ 序模式编码（Lehmer 码）


def pattern_code(X: np.ndarray) -> np.ndarray:
    """X 每行（长度 n）的序模式，编成 [0, n!) 中的整数。

    d_a = #{b > a : X[a] > X[b]}，码 = (((d_0)(n−1) + d_1)(n−2) + …)。
    严格大于才计逆序，所以并列值按时刻先后，与稳定 argsort 一一对应。
    """
    n = X.shape[1]
    code = np.zeros(X.shape[0], dtype=np.uint64)
    for a in range(n):
        d = np.zeros(X.shape[0], dtype=np.uint64)
        for b in range(a + 1, n):
            d += (X[:, a] > X[:, b])
        code = code * np.uint64(n - a) + d
    return code


def window_codes(x: np.ndarray, n: int, cmp=None) -> np.ndarray:
    """一组长轨道 x（形状 (k, T)）所有长度 n 滑动窗口的 Lehmer 码，展平。

    cmp[L] = x[:, :-L] > x[:, L:]，可预先算好传入以便多个 n 共用。
    """
    T = x.shape[1]
    m = T - n + 1
    if cmp is None:
        cmp = {L: x[:, :-L] > x[:, L:] for L in range(1, n)}
    code = np.zeros((x.shape[0], m), dtype=np.uint64)
    for a in range(n):
        d = np.zeros((x.shape[0], m), dtype=np.uint64)
        for L in range(1, n - a):
            d += cmp[L][:, a:a + m]
        code = code * np.uint64(n - a) + d
    return code.ravel()


def decode_pattern(code: int, n: int) -> list[int]:
    """Lehmer 码还原为排序置换 P（P[k] 为第 k 小的值所在时刻）。"""
    d = []
    for a in range(n - 1, -1, -1):
        d.append(code % (n - a))
        code //= (n - a)
    d = d[::-1]
    # d_a 是 a 之后比 X[a] 小的个数：从后往前把时刻 a 插到第 d_a 位，得到按值升序的时刻表
    order: list[int] = []
    for a in range(n - 1, -1, -1):
        order.insert(d[a], a)
    return order


def all_codes(n: int) -> np.ndarray:
    return np.arange(factorial(n), dtype=np.uint64)

# ================================================================ 统计


@dataclass
class ClassStats:
    keys: int            # 键（种子）总数
    classes: int         # 等价类数
    log2_loss: float     # log2(keys / classes)
    seed_median: float   # 按键加权：看到观测后剩余候选数
    seed_p90: float
    class_median: float  # 按类：每类大小
    class_p90: float
    max_size: int

    def as_dict(self):
        return asdict(self)


def _rep_quantile(values: np.ndarray, q: float) -> float:
    """等价于 np.quantile(np.repeat(values, values), q)，但不展开数组。"""
    v = np.sort(values.astype(np.int64))
    c = np.cumsum(v)
    N = int(c[-1])
    pos = q * (N - 1)
    i = int(np.floor(pos))
    frac = pos - i
    at = lambda j: int(v[np.searchsorted(c, j, side="right")])
    lo = at(i)
    return float(lo if frac == 0 else lo + frac * (at(min(i + 1, N - 1)) - lo))


def _hist_quantile(v: np.ndarray, wts: np.ndarray, q: float) -> float:
    """有序不同值 v、各自重数 wts 展开后的数组上做 np.quantile（线性插值）。"""
    c = np.cumsum(wts)
    N = int(c[-1])
    pos = q * (N - 1)
    i = int(np.floor(pos))
    frac = pos - i
    at = lambda j: int(v[np.searchsorted(c, j, side="right")])
    lo = at(i)
    return float(lo if frac == 0 else lo + frac * (at(min(i + 1, N - 1)) - lo))


def class_stats(cnt: np.ndarray) -> ClassStats:
    """先做“类大小 → 类个数”的频数表，再算统计量；与直接展开逐项相等，但内存小得多。"""
    cnt = np.asarray(cnt)
    v, m = np.unique(cnt[cnt > 0], return_counts=True)
    return class_stats_hist(v, m)


def class_stats_hist(v: np.ndarray, m: np.ndarray) -> ClassStats:
    """由频数表（类大小 v 升序、各有 m 个类）算统计量。"""
    v = np.asarray(v, dtype=np.int64)
    m = np.asarray(m, dtype=np.int64)
    keys = int((v * m).sum())
    classes = int(m.sum())
    return ClassStats(keys=keys, classes=classes,
                      log2_loss=float(np.log2(keys / classes)),
                      seed_median=_hist_quantile(v, v * m, 0.5),
                      seed_p90=_hist_quantile(v, v * m, 0.9),
                      class_median=_hist_quantile(v, m, 0.5),
                      class_p90=_hist_quantile(v, m, 0.9),
                      max_size=int(v[-1]))


def mirror_report(cls_seed: np.ndarray, w: int) -> dict:
    """镜像 s ↔ M−1−s（对应 x0 ↔ 1−x0）。

    shared_fraction: 与镜像落在同一类的种子比例。
    stats_mod_mirror: 每对镜像算一个键后的类统计；某类的大小 = 触及该类的镜像对数。
    （镜像对分在两类时，它在两类中各算一次。）
    """
    M = 1 << w
    if cls_seed.size != M:
        raise ValueError("cls_seed 必须覆盖全部 2^w 个种子")
    same = cls_seed == cls_seed[::-1]
    h = M // 2
    K = int(cls_seed.max()) + 1
    orb = np.bincount(cls_seed[:h], minlength=K) + \
        np.bincount(cls_seed[h:][~same[h:]], minlength=K)
    return {"shared_fraction": float(same.mean()),
            "split_pairs": int((~same[:h]).sum()),
            "stats_mod_mirror": class_stats(orb).as_dict()}

# ================================================================ 去重


def classes(rows: np.ndarray):
    """精确去重。返回 (每行的类编号, 每类大小)。"""
    rows = np.ascontiguousarray(rows)
    if rows.ndim == 1:
        rows = rows[:, None]
    _, inv, cnt = np.unique(rows, axis=0, return_inverse=True, return_counts=True)
    return inv.reshape(-1).astype(np.int64), cnt.astype(np.int64)


def fingerprints(rows: np.ndarray) -> np.ndarray:
    """每行字节的 BLAKE2b-128，返回形状 (R, 2) 的 uint64。"""
    rows = np.ascontiguousarray(rows)
    L = rows.shape[1] * rows.itemsize
    mv = memoryview(rows.tobytes())
    b2 = hashlib.blake2b
    dig = b"".join(b2(mv[i * L:(i + 1) * L], digest_size=16).digest() for i in range(rows.shape[0]))
    return np.frombuffer(dig, dtype="<u8").reshape(-1, 2)


def group_by_fp(fp: np.ndarray) -> np.ndarray:
    """按指纹分组，返回每行的类编号。"""
    order = np.lexsort((fp[:, 1], fp[:, 0]))
    f = fp[order]
    new = np.empty(len(f), dtype=bool)
    new[0] = True
    new[1:] = (f[1:, 0] != f[:-1, 0]) | (f[1:, 1] != f[:-1, 1])
    inv = np.empty(len(f), dtype=np.int64)
    inv[order] = np.cumsum(new) - 1
    return inv


def dedup(rows_fn, U: int, row_bytes: int, method: str | None = None, chunk_bytes=1 << 25):
    """对 U 行去重，rows_fn(idx) 返回第 idx 行（idx 为整数数组）。

    method=None 时按 EXACT_LIMIT 自动选择 'exact' 或 'fp'。返回 (类编号, 方法)。
    """
    if method is None:
        method = "exact" if U * row_bytes <= EXACT_LIMIT else "fp"
    step = max(1, chunk_bytes // max(row_bytes, 1) // 8)
    parts = []
    for lo in range(0, U, step):
        r = rows_fn(np.arange(lo, min(U, lo + step)))
        parts.append(r if method == "exact" else fingerprints(r))
    allp = np.concatenate(parts)
    del parts
    if method == "exact":
        inv, _ = classes(allp)
    else:
        inv = group_by_fp(allp)
    return inv, method


def verify_classes(inv: np.ndarray, rows_fn, rng, k: int = 10_000, max_members: int = 2_000_000):
    """抽查 k 个成员数 ≥ 2 的类，核对类内各行逐项相等。"""
    cnt = np.bincount(inv)
    multi = np.flatnonzero(cnt >= 2)
    if multi.size == 0:
        return {"classes_checked": 0, "members_checked": 0, "mismatched_classes": 0}
    pick = rng.choice(multi, size=min(k, multi.size), replace=False)
    # 控制成员总数
    pick = pick[np.argsort(cnt[pick], kind="stable")]
    keep = np.cumsum(cnt[pick]) <= max_members
    keep[0] = True
    pick = pick[keep]
    mask = np.zeros(cnt.size, dtype=bool)
    mask[pick] = True
    mem = np.flatnonzero(mask[inv])
    mem = mem[np.argsort(inv[mem], kind="stable")]
    rows = rows_fn(mem)
    c = inv[mem]
    first = np.r_[True, c[1:] != c[:-1]]
    ref_idx = np.cumsum(first) - 1
    ref = rows[first][ref_idx]
    bad_rows = (rows != ref).any(axis=1)
    bad = np.unique(c[bad_rows]).size
    return {"classes_checked": int(pick.size), "members_checked": int(mem.size),
            "mismatched_classes": int(bad)}

# ================================================================ 单参数格


def first_states_after(succ: np.ndarray, s: np.ndarray) -> np.ndarray:
    return succ[s]


def cell(succ: np.ndarray, w: int, n: int, fs: np.ndarray,
         layers=("state", "byte", "perm"), sort_kind="stable", method=None,
         verify_rng=None, extra_tie_stats=False) -> dict:
    """单个 r 下全部种子的一格。fs[s] 是种子 s 的第一个观测状态。"""
    u, inv_u, wt = np.unique(fs, return_inverse=True, return_counts=True)
    inv_u = inv_u.reshape(-1)
    out = {"distinct_first_states": int(u.size)}
    for layer in layers:
        if layer == "state":
            cls_u, how, ver = np.arange(u.size), "exact", None
        else:
            fn = lambda idx, L=layer: layer_rows(obs_rows(succ, u[idx], n), L, w, sort_kind)
            rb = n * (1 if layer == "byte" or n <= 256 else 2)
            cls_u, how = dedup(fn, u.size, rb, method)
            ver = verify_classes(cls_u, fn, verify_rng) if (how == "fp" and verify_rng is not None) else None
        cls_seed = cls_u[inv_u]
        cnt = np.bincount(cls_seed)
        d = class_stats(cnt).as_dict()
        d["method"] = how
        if ver is not None:
            d["verify"] = ver
        if w <= 30:
            d["mirror"] = mirror_report(cls_seed, w)
        out[layer] = d
    if extra_tie_stats:
        X = obs_rows(succ, u, n)
        t = has_ties(X)
        out["tie_seed_fraction"] = float(wt[t].sum() / wt.sum())
        diff = (sort_permutation(X, "stable") != sort_permutation(X, "quicksort")).any(axis=1)
        out["quicksort_differs_seed_fraction"] = float(wt[diff].sum() / wt.sum())
    return out


def three_layers(w: int, r: float, n: int, burn: int = 0, succ=None) -> dict:
    """单个 r 下全部 2^w 个种子的三层计数（测试与探针对照用）。"""
    if succ is None:
        succ = successor(w, r)
    s = np.arange(1 << w, dtype=np.int64)
    for _ in range(burn):
        s = succ[s]
    res = cell(succ, w, n, succ[s])
    out = {"w": w, "r": r, "n": n, "burn": burn, "image": int(np.unique(succ).size)}
    for L in ("state", "byte", "perm"):
        out[L] = {k: v for k, v in res[L].items() if k not in ("method", "mirror", "verify")}
    out["perm_mirror"] = res["perm"]["mirror"]
    return out

# ================================================================ 联合密钥 (r, s0)


def joint_cell(w: int, rs, n: int, layer: str = "perm", method=None, verify_rng=None,
               tmpdir=None, buckets=256) -> dict:
    """联合密钥 (r, s0) 的一层，burn = 0。

    要求每个 r 的后继数组严格镜像对称（否则抛错）：只对 s < M/2 计算，计数乘 2。
    记录 (r 序号, 第一个观测状态, 镜像对数) 后按行去重。
    """
    M = 1 << w
    h = M // 2
    per_r = []                     # 每个 r 只保留 (r, 不同的首状态, 镜像对数)；后继数组用到时现算
    total = 0
    for i, r in enumerate(rs):
        succ = successor(w, float(r))
        if not np.array_equal(succ, succ[::-1]):
            raise RuntimeError(f"r={r!r} 的后继数组不对称，按预登记须先写修订")
        u, wt = np.unique(succ[:h], return_counts=True)
        per_r.append((float(r), u.astype(np.int32), wt.astype(np.int32)))
        total += u.size
        del succ
    rb = n
    if method is None:
        method = "exact" if total * rb <= EXACT_LIMIT else "fp"

    def rows_of(r, u):
        if layer == "state":
            return None
        return layer_rows(obs_rows(successor(w, r), u, n), layer, w)

    if layer == "state":
        orb = np.concatenate([wt for _, _, wt in per_r]).astype(np.int64)
        st = class_stats(2 * orb).as_dict()
        st_m = class_stats(orb).as_dict()
        return {"method": "exact", "keys": 2 * int(orb.sum()), **st, "stats_mod_mirror": st_m,
                "multi_r_fraction": 0.0}

    if method == "exact":
        R = np.concatenate([rows_of(s, u) for s, u, _ in per_r])
        ridx = np.concatenate([np.full(u.size, i, dtype=np.int32) for i, (_, u, _) in enumerate(per_r)])
        wts = np.concatenate([wt for _, _, wt in per_r])
        inv, _ = classes(R)
        del R
        orb = np.bincount(inv, weights=wts).astype(np.int64)
        pairs = np.unique(inv.astype(np.int64) * len(rs) + ridx)
        n_r = np.bincount(pairs // len(rs), minlength=orb.size)
        n_multi, n_cls = int((n_r > 1).sum()), int(orb.size)
        ver = None
    else:
        tmp = tempfile.mkdtemp(dir=tmpdir, prefix="joint_")
        dt = np.dtype([("hi", "<u8"), ("lo", "<u8"), ("r", "<u2"), ("s", "<u4"), ("wt", "<u4")])
        fhs = [open(os.path.join(tmp, f"b{b:03d}.bin"), "ab") for b in range(buckets)]
        try:
            for i, (r, u, wt) in enumerate(per_r):
                fp = fingerprints(rows_of(r, u))
                rec = np.empty(u.size, dtype=dt)
                rec["hi"], rec["lo"], rec["r"], rec["s"], rec["wt"] = fp[:, 0], fp[:, 1], i, u, wt
                bk = (fp[:, 0] >> np.uint64(56)).astype(np.int64) % buckets
                order = np.argsort(bk, kind="stable")
                bounds = np.searchsorted(bk[order], np.arange(buckets + 1))
                for b in range(buckets):
                    if bounds[b + 1] > bounds[b]:
                        rec[order[bounds[b]:bounds[b + 1]]].tofile(fhs[b])
        finally:
            for f in fhs:
                f.close()
        orbs = []
        n_multi = n_cls = 0
        ver = None
        if verify_rng is not None:
            # 抽查：同一类的成员必在同一桶，每桶抽若干类，分块核对每类全部成员
            SUCC = np.stack([successor(w, r) for r, _, _ in per_r])
            kpb = -(-10_000 // buckets)
            ver = {"classes_checked": 0, "members_checked": 0, "mismatched_classes": 0}
        for b in range(buckets):
            p = os.path.join(tmp, f"b{b:03d}.bin")
            rec = np.fromfile(p, dtype=dt)
            os.remove(p)
            if rec.size == 0:
                continue
            inv = group_by_fp(np.stack([rec["hi"], rec["lo"]], axis=1))
            ob = np.bincount(inv, weights=rec["wt"]).astype(np.int32)
            pairs = np.unique(inv.astype(np.int64) * len(rs) + rec["r"])
            n_multi += int((np.bincount(pairs // len(rs), minlength=ob.size) > 1).sum())
            n_cls += int(ob.size)
            orbs.append(ob)
            del pairs
            if ver is not None:
                c = np.bincount(inv)
                m = np.flatnonzero(c >= 2)
                for cl in (verify_rng.choice(m, size=min(m.size, kpb), replace=False) if m.size else []):
                    idx = np.flatnonzero(inv == cl)
                    ref, bad = None, False
                    for lo in range(0, idx.size, 1 << 18):
                        sub = idx[lo:lo + (1 << 18)]
                        ri, s = rec["r"][sub].astype(np.int64), rec["s"][sub].astype(np.int64)
                        X = np.empty((sub.size, n), dtype=np.int32)
                        X[:, 0] = s
                        for k in range(1, n):
                            s = SUCC[ri, s].astype(np.int64)
                            X[:, k] = s
                        rows = layer_rows(X, layer, w)
                        if ref is None:
                            ref = rows[0]
                        bad |= bool((rows != ref).any())
                    ver["classes_checked"] += 1
                    ver["members_checked"] += int(idx.size)
                    ver["mismatched_classes"] += int(bad)
        os.rmdir(tmp)
        orb = np.concatenate(orbs)
        del orbs
    v, m = np.unique(orb[orb > 0], return_counts=True)
    del orb
    st_m = class_stats_hist(v, m).as_dict()
    st = class_stats_hist(2 * v.astype(np.int64), m).as_dict()      # 计入镜像：每类大小翻倍
    out = {"method": method, **st, "stats_mod_mirror": st_m,
           "multi_r_classes": n_multi,
           "multi_r_fraction": n_multi / n_cls}
    if ver is not None:
        out["verify"] = ver
    return out



def joint_perm_classes(w: int, rs, n: int, burn: int = 0):
    """探针 P3 的直接写法（测试对照用）：返回 (每个密钥的类编号, 每类大小, 每类涉及的 r 个数)。"""
    M = 1 << w
    P = np.concatenate([sort_permutation(trajectories(successor(w, r), n, burn)) for r in rs])
    inv, cnt = classes(P)
    r_idx = np.repeat(np.arange(len(rs)), M)
    pairs = np.unique(np.stack([inv, r_idx], axis=1), axis=0)
    n_r = np.bincount(pairs[:, 0], minlength=cnt.size)
    return inv, cnt, n_r

# ================================================================ 序模式（binary64）


def orbit_f64(f, p, x0: np.ndarray, n: int, burn: int = 1000) -> np.ndarray:
    if isinstance(f, str):
        f = MAPS[f]
    x = np.array(x0, dtype=np.float64)
    out = np.empty((x.size, n))
    for i in range(burn + n):
        x = f(x, p)
        if i >= burn:
            out[:, i - burn] = x
    return out


def ordinal_patterns(X: np.ndarray, L: int) -> np.ndarray:
    """X 每行所有长度 L 窗口中出现过的不同序模式（稳定 argsort），每行一个模式。"""
    W = np.lib.stride_tricks.sliding_window_view(X, L, axis=1).reshape(-1, L)
    return np.unique(np.argsort(W, axis=1, kind="stable").astype(np.int8), axis=0)


def f64_pattern_sets(f, p, x0: np.ndarray, T: int, ns, burn: int = 1000, block: int = 5000):
    """binary64 长轨道所有长度 n 窗口出现过的 Lehmer 码集合，按块计算以控制内存。"""
    if isinstance(f, str):
        f = MAPS[f]
    nmax = max(ns)
    x = np.array(x0, dtype=np.float64)
    for _ in range(burn):
        x = f(x, p)
    sets = {n: np.empty(0, dtype=np.uint64) for n in ns}
    tail = np.empty((x.size, 0))
    done = 0
    while done < T:
        m = min(block, T - done)
        B = np.empty((x.size, m))
        for i in range(m):
            B[:, i] = x
            x = f(x, p)
        done += m
        Z = np.concatenate([tail, B], axis=1)
        cmp = {L: Z[:, :-L] > Z[:, L:] for L in range(1, nmax)}
        for n in ns:
            if Z.shape[1] >= n:
                c = window_codes(Z, n, cmp)
                sets[n] = np.union1d(sets[n], np.unique(c))
        tail = Z[:, -(nmax - 1):] if nmax > 1 else np.empty((x.size, 0))
    return sets
