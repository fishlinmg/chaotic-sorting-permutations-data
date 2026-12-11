"""WP2 序模式区分器（预登记_WP2.md 第 1、2、4 节）。

序模式编码沿用 WP1 的 Lehmer 码（../wp1/fxperm.py）：长度 L 的窗口编成 [0, L!) 的整数，
严格大于才计逆序，与稳定 argsort 一一对应。
"""
from __future__ import annotations

import hashlib
import math
import os
import sys

import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "wp1"))
import fxperm  # noqa: E402

NS = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
BURN = 1000

# ================================================================ 映射


def logistic(x, r):
    return r * x * (1.0 - x)


def skewtent(x, p):
    return np.where(x < p, x / p, (1.0 - x) / (1.0 - p))


def lsem(x, a):
    return np.fmod((a + np.exp(x - a)) * x * (np.exp(a + x) - np.sin(np.pi * x)), 1.0)


def sawtooth(x, N):
    y = N * x
    return y - np.floor(y)


def chebyshev(x, N):
    return (np.cos(N * np.arccos(np.clip(2.0 * x - 1.0, -1.0, 1.0))) + 1.0) / 2.0


def groups():
    """预登记第 1 节的 23 组，顺序即组号。每项：(名称, 映射, 参数抽样方式)。"""
    g = [("logistic r~U[3.9,4)", logistic, ("uniform", 3.9, 4.0)),
         ("skewtent p~U[0.1,0.9]", skewtent, ("uniform", 0.1, 0.9))]
    g += [(f"lsem a={a}", lsem, ("fixed", a)) for a in (0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12)]
    g += [(f"sawtooth N={N}", sawtooth, ("fixed", float(N))) for N in (3, 5, 7, 9, 11)]
    g += [(f"chebyshev N={N}", chebyshev, ("fixed", float(N))) for N in (2, 3, 4, 5, 6, 8)]
    return g


def chaotic_values(group_idx: int, n: int, K: int = 2000, seed: int = 20261204) -> np.ndarray:
    """第 group_idx 组、长度 n 的 K 个混沌样本（binary64，预热 1000）。"""
    name, f, spec = groups()[group_idx]
    rng = np.random.default_rng([seed, group_idx, n])
    p = rng.uniform(spec[1], spec[2], K) if spec[0] == "uniform" else np.full(K, spec[1])
    x = rng.random(K)
    for _ in range(BURN):
        x = f(x, p)
    X = np.empty((K, n))
    for i in range(n):
        x = f(x, p)
        X[:, i] = x
    return X


def ranks_from_values(X: np.ndarray) -> np.ndarray:
    """稳定 argsort 得置换 P，再求名次序列 R（R[t] = 第 t 个值的名次）。"""
    P = np.argsort(X, axis=1, kind="stable")
    R = np.empty_like(P)
    np.put_along_axis(R, P, np.arange(X.shape[1])[None, :].repeat(X.shape[0], 0), axis=1)
    return R


def has_ties(X: np.ndarray) -> np.ndarray:
    S = np.sort(X, axis=1)
    return (S[:, 1:] == S[:, :-1]).any(axis=1)

# ================================================================ ChaCha20 Fisher–Yates


def chacha_key(seed: int, i: int) -> bytes:
    return hashlib.sha256(f"WP2/{seed}/{i}".encode()).digest()


def keystream(key: bytes, nbytes: int) -> bytes:
    return Cipher(algorithms.ChaCha20(key, bytes(16)), mode=None).encryptor().update(bytes(nbytes))


def mulhi64(u: np.ndarray, m: np.ndarray) -> np.ndarray:
    """⌊u·m / 2⁶⁴⌋，u 为 uint64，m < 2³²，精确。"""
    u = u.astype(np.uint64)
    m = m.astype(np.uint64)
    lo = (u & np.uint64(0xFFFFFFFF)) * m
    hi = (u >> np.uint64(32)) * m + (lo >> np.uint64(32))
    return hi >> np.uint64(32)


def chacha_perms(seed: int, n: int, K: int, start: int = 0) -> np.ndarray:
    """K 个长度 n 的随机置换（第 start…start+K−1 个密钥）。

    Fisher–Yates：i 从 n−1 降到 1，依次读一个 64 位小端字 u，j = ⌊u·(i+1)/2⁶⁴⌋，交换 a[i]、a[j]。
    """
    U = np.frombuffer(b"".join(keystream(chacha_key(seed, start + k), 8 * (n - 1)) for k in range(K)),
                      dtype="<u8").reshape(K, n - 1)
    a = np.tile(np.arange(n, dtype=np.int64), (K, 1))
    rows = np.arange(K)
    for step, i in enumerate(range(n - 1, 0, -1)):
        j = mulhi64(U[:, step], np.full(K, i + 1)).astype(np.int64)
        ai = a[rows, i].copy()
        a[rows, i] = a[rows, j]
        a[rows, j] = ai
    return a


def ranks_from_perm(P: np.ndarray) -> np.ndarray:
    R = np.empty_like(P)
    np.put_along_axis(R, P, np.arange(P.shape[1])[None, :].repeat(P.shape[0], 0), axis=1)
    return R

# ================================================================ 区分器


def L_of(n: int) -> int:
    L = 2
    while L < 6 and math.factorial(L + 2) <= n:
        L += 1
    return L


def codes(R: np.ndarray, L: int) -> np.ndarray:
    """每行所有长度 L 窗口的 Lehmer 码，形状 (K, n−L+1)。"""
    return fxperm.window_codes(R.astype(np.float64), L).reshape(R.shape[0], -1).astype(np.int64)


def hist(C: np.ndarray, m: int) -> np.ndarray:
    K = C.shape[0]
    return np.bincount((C + m * np.arange(K)[:, None]).ravel(), minlength=K * m).reshape(K, m)


# 长度 3 模式的允许转移：相邻窗口重叠两个元素，每个模式恰有 3 个后继
def _feasible_pairs():
    pats = [fxperm.decode_pattern(c, 3) for c in range(6)]
    def code_of(seq):
        return int(fxperm.pattern_code(np.array([seq], dtype=float))[0])
    ok = set()
    for c in range(6):
        order = pats[c]                 # 按值升序的时刻
        rank = [0] * 3
        for k, t in enumerate(order):
            rank[t] = k
        for v in (-0.5, 0.5, 1.5, 2.5):   # 新元素相对后两个元素只有 3 种位置，集合去重
            seq = [rank[1], rank[2], v]
            ok.add((c, code_of(seq)))
    return sorted(ok)


FEASIBLE = _feasible_pairs()


def statistics(R: np.ndarray, d3_expected: np.ndarray | None = None) -> dict:
    """返回 D1、D2、D3 三个统计量（每行一个值）以及 D3 用到的转移计数。"""
    K, n = R.shape
    C3 = codes(R, 3)
    H3 = hist(C3, 6)
    e3 = (n - 2) / 6
    D1 = ((H3 - e3) ** 2 / e3).sum(axis=1)
    L = L_of(n)
    if L == 3:
        D2 = D1.copy()
    else:
        CL = codes(R, L)
        m = math.factorial(L)
        eL = (n - L + 1) / m
        D2 = ((hist(CL, m) - eL) ** 2 / eL).sum(axis=1)
    pair = C3[:, :-1] * 6 + C3[:, 1:]
    T = hist(pair, 36)[:, [a * 6 + b for a, b in FEASIBLE]]
    out = {"D1": D1, "D2": D2, "T": T, "L": L}
    if d3_expected is not None:
        E = d3_expected
        out["D3"] = ((T - E) ** 2 / np.where(E > 0, E, 1)).sum(axis=1)
    return out


def calibrate(n: int, K: int = 10_000, seed: int = 20261201) -> dict:
    """用调参集随机置换标定 D3 期望计数和四个阈值（99% 分位）。"""
    R = ranks_from_perm(chacha_perms(seed, n, K))
    s = statistics(R)
    E = s["T"].mean(axis=0)
    s = statistics(R, E)
    tau = {k: float(np.quantile(s[k], 0.99)) for k in ("D1", "D2", "D3")}
    Dstar = np.max(np.stack([s[k] / tau[k] for k in ("D1", "D2", "D3")]), axis=0)
    tau["Dstar"] = float(np.quantile(Dstar, 0.99))
    return {"n": n, "L": s["L"], "tau": tau, "d3_expected": E.tolist()}


def decide(R: np.ndarray, cal: dict) -> dict:
    """每个区分器对每行的判决（True = 判为“混沌”）。"""
    s = statistics(R, np.array(cal["d3_expected"]))
    tau = cal["tau"]
    out = {k: s[k] > tau[k] for k in ("D1", "D2", "D3")}
    Dstar = np.max(np.stack([s[k] / tau[k] for k in ("D1", "D2", "D3")]), axis=0)
    out["Dstar"] = Dstar > tau["Dstar"]
    return out

# ================================================================ 指标


def wilson(k: int, N: int, z: float = 1.959963984540054):
    if N == 0:
        return (float("nan"), float("nan"))
    p = k / N
    d = 1 + z * z / N
    c = (p + z * z / (2 * N)) / d
    h = z * math.sqrt(p * (1 - p) / N + z * z / (4 * N * N)) / d
    return (c - h, c + h)


def score(pos: np.ndarray, neg: np.ndarray) -> dict:
    """pos：混沌（或对照）样本的判决；neg：测试集随机置换的判决。"""
    kT, nT, kF, nF = int(pos.sum()), pos.size, int(neg.sum()), neg.size
    tpr, fpr = kT / nT, kF / nF
    acc = (tpr + 1 - fpr) / 2
    se = math.sqrt((tpr * (1 - tpr) / nT + fpr * (1 - fpr) / nF) / 4)
    z = 1.959963984540054
    return {"tpr": tpr, "tpr_ci": wilson(kT, nT), "fpr": fpr, "fpr_ci": wilson(kF, nF),
            "acc": acc, "acc_ci": (acc - z * se, acc + z * se), "adv": acc - 0.5, "n_pos": nT, "n_neg": nF}

# ================================================================ 修订 2：分块计算（F5）与分支计数（F6）


def chaotic_value_chunks(group_idx: int, n: int, K: int = 2000, seed: int = 20261204, chunk: int = 250):
    """与 chaotic_values 逐项相同，但按样本分块产出，控制内存。"""
    name, f, spec = groups()[group_idx]
    rng = np.random.default_rng([seed, group_idx, n])
    p_all = rng.uniform(spec[1], spec[2], K) if spec[0] == "uniform" else np.full(K, spec[1])
    x_all = rng.random(K)
    for lo in range(0, K, chunk):
        p, x = p_all[lo:lo + chunk], x_all[lo:lo + chunk].copy()
        for _ in range(BURN):
            x = f(x, p)
        X = np.empty((x.size, n))
        for i in range(n):
            x = f(x, p)
            X[:, i] = x
        yield X


def calibrate_chunked(n: int, K: int = 10_000, seed: int = 20261201, chunk: int = 100) -> dict:
    """与 calibrate 结果相同：一遍收集 D1、D2 与转移计数，D3 由期望计数事后算出。"""
    D1, D2, T, L = [], [], [], None
    for lo in range(0, K, chunk):
        s = statistics(ranks_from_perm(chacha_perms(seed, n, min(chunk, K - lo), start=lo)))
        D1.append(s["D1"]); D2.append(s["D2"]); T.append(s["T"]); L = s["L"]
    D1, D2, T = np.concatenate(D1), np.concatenate(D2), np.concatenate(T)
    E = T.mean(axis=0)
    D3 = ((T - E) ** 2 / np.where(E > 0, E, 1)).sum(axis=1)
    st = {"D1": D1, "D2": D2, "D3": D3}
    tau = {k: float(np.quantile(st[k], 0.99)) for k in st}
    Dstar = np.max(np.stack([st[k] / tau[k] for k in st]), axis=0)
    tau["Dstar"] = float(np.quantile(Dstar, 0.99))
    st["Dstar"] = Dstar
    attain = {k: float((st[k] > tau[k]).mean()) for k in st}      # 调参集上实际超阈值比例（修订 1）
    return {"n": n, "L": L, "tau": tau, "d3_expected": E.tolist(), "attainable_fpr": attain}


def decide_chunks(R_chunks, cal: dict) -> dict:
    parts = [decide(R, cal) for R in R_chunks]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def perm_rank_chunks(seed: int, n: int, K: int, chunk: int = 100):
    for lo in range(0, K, chunk):
        yield ranks_from_perm(chacha_perms(seed, n, min(chunk, K - lo), start=lo))


def g_premod(name: str, param: float, x: np.ndarray) -> np.ndarray:
    if name == "lsem":
        a = param
        return (a + np.exp(x - a)) * x * (np.exp(a + x) - np.sin(np.pi * x))
    if name == "sawtooth":
        return param * x
    if name == "chebyshev":
        return chebyshev(x, param)
    raise ValueError(name)


def branch_count(name: str, param: float, grid: int = 1 << 24) -> int:
    """取模前函数 g 的单调段，每段跨过 k 个整数贡献 k+1 个分支（修订 2 第 3 节）。"""
    x = (np.arange(grid) + 0.5) / grid
    g = g_premod(name, param, x)
    d = np.sign(np.diff(g))
    d[d == 0] = 1
    cut = np.flatnonzero(d[1:] != d[:-1]) + 1          # 单调段边界（g 的下标）
    starts = np.r_[0, cut]
    ends = np.r_[cut, g.size - 1]
    fl = np.floor(g)
    return int((np.abs(fl[ends] - fl[starts]) + 1).sum())

# ================================================================ 修订 4：近年论文的映射（F7）
# 公式取自 Alfarajat 等 2026（A01）归档 code/maps_all.py，参数同 A01；未对照原论文核对。

ECE_ALPHA, ECE_MU = 3141.65, 0.22


def _ece(g_mu, g_beta):
    beta = np.exp(ECE_MU)
    y = np.abs(1.0 - np.sin((beta + 2.0 * ECE_MU) * ECE_ALPHA * np.pi * g_beta)) / np.log(3.0 - g_mu)
    return y - np.floor(y)


def ece_logistic(s):
    x, = s
    b = np.exp(ECE_MU)
    return [_ece(4 * ECE_MU * x * (1 - x), 4 * b * x * (1 - x))]


def ece_sine(s):
    x, = s
    b = np.exp(ECE_MU)
    return [_ece(ECE_MU * np.sin(np.pi * x), b * np.sin(np.pi * x))]


def lpwlcm(s, r=3.99, p=0.6):
    x, = s
    return [np.where(x < 0.5, r * x * (1 - x), np.where(x < p, x / p, (1 - x) / (1 - p)))]


def ccc_2d(s, theta=0.67):
    x, y = 2.0 * s[0] - 1.0, 2.0 * s[1] - 1.0
    k = 3.3 - theta
    xn = np.sin(np.pi * (np.cos(k * np.arccos(np.clip(x, -1, 1))) + theta * y * (1 - y * y)))
    yn = np.sin(np.pi * (np.cos(k * np.arccos(np.clip(y, -1, 1))) + theta * x * (1 - x * x)))
    return [(xn + 1.0) / 2.0, (yn + 1.0) / 2.0]


def logistic_3d(s, a=3.77, b=0.011, c=0.007):
    x, y, z = s
    return [a * x * (1 - x) + b * y * y * x + c * z ** 3,
            a * y * (1 - y) + b * z * z * y + c * x ** 3,
            a * z * (1 - z) + b * x * x * z + c * y ** 3]


NEW_GROUPS = [("1D-ECE/logistic", ece_logistic, 1), ("1D-ECE/sine", ece_sine, 1), ("LPWLCM", lpwlcm, 1),
              ("2D-CCC", ccc_2d, 2), ("3D logistic", logistic_3d, 3)]
NEW_OFFSET = 23          # 组号 23–27，接在 F1 的 23 组之后


def new_value_chunks(j: int, n: int, K: int = 2000, seed: int = 20261204, chunk: int = 250):
    """第 j 个新映射（组号 23+j）的 K 个样本，按块产出；密钥为各分量初值 U(0,1)，排序用 x 分量。"""
    name, f, dim = NEW_GROUPS[j]
    rng = np.random.default_rng([seed, NEW_OFFSET + j, n])
    S0 = rng.random((dim, K))
    for lo in range(0, K, chunk):
        s = [S0[d, lo:lo + chunk].copy() for d in range(dim)]
        for _ in range(BURN):
            s = f(s)
        X = np.empty((s[0].size, n))
        for i in range(n):
            s = f(s)
            X[:, i] = s[0]
        yield X
