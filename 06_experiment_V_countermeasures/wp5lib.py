"""WP5：ChaCha20/Fisher–Yates（CFY）与混沌排序的四类修补（预登记_WP5.md 第 1 节）。

区分器、阈值、Wilson 区间一律从 wp2lib 导入，不复制。WP3 的恢复代码只由 g2 调用，本模块不导入。
所有混沌生成器按样本向量化：输入 K 个样本的初值与参数，输出 (K, n) 的排序值。
"""
from __future__ import annotations

import hashlib
import os
import sys

import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "wp2"), os.path.join(HERE, "..", "wp2")):  # 同目录 / ThinkPad / VPS
    if os.path.exists(os.path.join(_p, "wp2lib.py")):
        sys.path.insert(0, _p)
        break
import wp2lib  # noqa: E402

TENT_P = 0.4
TWO32 = float(2 ** 32)

# ================================================================ CFY（§1.2）


def cfy_key(seed: int, i: int, prefix: str = "WP5") -> bytes:
    return hashlib.sha256(f"{prefix}/{seed}/{i}".encode()).digest()


def keystream(key: bytes, nbytes: int) -> bytes:
    """cryptography 的 ChaCha20：16 字节 nonce = 4 字节小端计数器 + 12 字节 nonce，此处全零。"""
    return Cipher(algorithms.ChaCha20(key, bytes(16)), mode=None).encryptor().update(bytes(nbytes))


def fy_from_words(U: np.ndarray, n: int) -> np.ndarray:
    """U：(K, n−1) 的 uint64 字。i 从 n−1 降到 1，j = ⌊u·(i+1)/2⁶⁴⌋，交换 a[i]、a[j]。"""
    K = U.shape[0]
    a = np.tile(np.arange(n, dtype=np.int64), (K, 1))
    rows = np.arange(K)
    for step, i in enumerate(range(n - 1, 0, -1)):
        j = wp2lib.mulhi64(U[:, step], np.full(K, i + 1)).astype(np.int64)
        ai = a[rows, i].copy()
        a[rows, i] = a[rows, j]
        a[rows, j] = ai
    return a


def cfy_perms(seed: int, n: int, K: int, start: int = 0, prefix: str = "WP5",
              segments: int = 1) -> np.ndarray:
    """K 个置换；segments = 2 时返回 (2, K, n)：同一 key 的密钥流先后两段。"""
    if n == 1:
        P = np.zeros((K, 1), dtype=np.int64)
        return P if segments == 1 else np.stack([P] * segments)
    w = n - 1
    raw = b"".join(keystream(cfy_key(seed, start + k, prefix), 8 * w * segments) for k in range(K))
    U = np.frombuffer(raw, dtype="<u8").reshape(K, segments, w)
    out = np.stack([fy_from_words(U[:, s, :], n) for s in range(segments)])
    return out[0] if segments == 1 else out


def fy_scalar(words, n: int) -> list[int]:
    """G3 用的纯 Python 版本（主版本，乘法取高位）。words 为可迭代的 64 位整数。"""
    a = list(range(n))
    it = iter(words)
    for i in range(n - 1, 0, -1):
        j = (next(it) * (i + 1)) >> 64
        a[i], a[j] = a[j], a[i]
    return a


def fy_scalar_rejection(words, n: int) -> list[int]:
    """G3 附加行：Lemire 拒绝采样（无偏），消耗的字数可多于 n−1。"""
    a = list(range(n))
    it = iter(words)
    M = 1 << 64
    for i in range(n - 1, 0, -1):
        s = i + 1
        thresh = (M - s) % s
        while True:
            m = next(it) * s
            if (m & (M - 1)) >= thresh:
                break
        j = m >> 64
        a[i], a[j] = a[j], a[i]
    return a

# ================================================================ 混沌基线与修补（§1.3）


GROUPS = (
    # (组号, 名称, 种类, 参数)
    (0, "B0", "base", None),
    (1, "H1 b=0", "burn", 0),
    (2, "H1 b=10000", "burn", 10_000),
    (3, "H2 k=1", "lowdec", 1),
    (4, "H2 k=2", "lowdec", 2),
    (5, "H2 k=4", "lowdec", 4),
    (6, "H2 k=8", "lowdec", 8),
    (7, "H2 k=12", "lowdec", 12),
    (8, "H3a", "compose", None),
    (9, "H3b", "sum", None),
    (10, "H4a", "xorconst", None),
    (11, "H4b", "xorstream", None),
)
G2_BURNS = (0, 100, 1000)


def tent(x, p=TENT_P):
    return wp2lib.skewtent(x, p)


def lowdec(x: np.ndarray, k: int) -> np.ndarray:
    """frac(10ᵏ·x)：10ᵏ 为精确整数常数，乘法一次舍入，再 fmod 1。"""
    return np.fmod(x * float(10 ** k), 1.0)


def quant32(x: np.ndarray) -> np.ndarray:
    return np.floor(x * TWO32).astype(np.uint64)


def sort_values(kind: str, param, x0: np.ndarray, r: np.ndarray, n: int,
                burn: int = wp2lib.BURN, z0: np.ndarray | None = None,
                K32: np.ndarray | None = None, t0: int = 0) -> np.ndarray:
    """返回 (K, n) 的排序值 y_t，t = t0 … t0+n−1（t0 = n 即“下一段”）。

    burn：基础预热步数；kind == "burn" 时由 param 覆盖。
    z0：H3b/H4b 第二条（Tent）轨道的初值；K32：H4a 的 32 位常数字。
    """
    if kind == "burn":
        burn = int(param)
    x = np.array(x0, dtype=np.float64)
    z = None if z0 is None else np.array(z0, dtype=np.float64)
    if kind == "compose":
        f = lambda v: tent(wp2lib.logistic(v, r))  # noqa: E731
    else:
        f = lambda v: wp2lib.logistic(v, r)  # noqa: E731
    need_z = kind in ("sum", "xorstream")
    for _ in range(burn + t0):
        x = f(x)
        if need_z:
            z = tent(z)
    X = np.empty((x.size, n))
    Z = np.empty((x.size, n)) if need_z else None
    for i in range(n):
        x = f(x)
        X[:, i] = x
        if need_z:
            z = tent(z)
            Z[:, i] = z
    if kind in ("base", "burn", "compose"):
        return X
    if kind == "lowdec":
        return lowdec(X, int(param))
    if kind == "sum":
        return np.fmod(X + Z, 1.0)
    if kind == "xorconst":
        return quant32(X) ^ np.asarray(K32, dtype=np.uint64)[:, None]
    if kind == "xorstream":
        return quant32(X) ^ quant32(Z)
    raise ValueError(kind)


def g1_inputs(n: int, K: int = 2000, group: int = 0):
    """G1 的配对输入：(x0, r) 各组共用；额外随机量 (z0, K32) 按组单独抽。"""
    rng = np.random.default_rng([20261501, n])
    r = rng.uniform(3.9, 4.0, K)
    x0 = rng.random(K)
    rng2 = np.random.default_rng([20261502, group, n])
    z0 = rng2.random(K)
    K32 = rng2.integers(0, 2 ** 32, K, dtype=np.uint64)
    return x0, r, z0, K32


def has_ties(Y: np.ndarray) -> np.ndarray:
    S = np.sort(Y, axis=1)
    return (S[:, 1:] == S[:, :-1]).any(axis=1)
