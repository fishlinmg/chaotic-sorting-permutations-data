"""E1：有限精度状态合并与排序观测（预登记_E1.md §2–§4）。

约定 A（浮点精度扫描）：p 位有效数字、就近偶数舍入、每个运算一次舍入、无 FMA、无指数上下限。
  p < 53 用精确有理数运算后舍入（round_p）；p = 53 用 Python 原生 binary64。
约定 B（定点）：WP3 challenger.successors 的规则，逐状态计算。
"""
from __future__ import annotations

import math
from fractions import Fraction as F

import numpy as np

MAPS = (("logistic", 3.99), ("logistic", 4.0), ("tent", 0.4), ("sawtooth3", None))
PRECISIONS = (24, 32, 40, 53)
FIXED_W = (16, 24, 32)
K_LEVELS = (1, 4, 16, 256, 4096)
DELTA_EXP = (20, 30, 40, 50)          # δ = 2^-e
N_WINDOWS = (32, 64, 128)
T_MAX = 256
N_TRUTH = 200
SEED_BASE = 20261521
TINY = F(1, 1 << 200)


# ---------------------------------------------------------------- p 位舍入


def round_p(q: F, p: int) -> F:
    """非负有理数按 p 位有效数字 RNE 舍入；0 原样返回。"""
    if q == 0:
        return q
    if q < 0:
        raise ValueError("negative")
    num, den = q.numerator, q.denominator
    e = num.bit_length() - den.bit_length()
    if (num << max(0, -e)) < (den << max(0, e)):
        e -= 1                                     # 2^e <= q < 2^(e+1)
    shift = p - 1 - e
    a = num << shift if shift >= 0 else num
    b = den if shift >= 0 else den << (-shift)
    m, r = divmod(a, b)
    if 2 * r > b or (2 * r == b and (m & 1)):
        m += 1
    return F(m, 1 << shift) if shift >= 0 else F(m << (-shift), 1)


def ulp_p(x: F, p: int) -> F:
    """x > 0 所在 binade 的单位步长 2^(e−p+1)。"""
    e = x.numerator.bit_length() - x.denominator.bit_length()
    if (x.numerator << max(0, -e)) < (x.denominator << max(0, e)):
        e -= 1
    s = e - p + 1
    return F(1 << s) if s >= 0 else F(1, 1 << (-s))


def move_k(x: F, k: int, sign: int, p: int) -> F | None:
    """沿 p 位可表示数序列从 x 移动 k 步（sign = ±1）；越出 (0, 1) 返回 None。"""
    y = x
    left = k
    while left > 0:
        u = ulp_p(y, p)
        if sign > 0:
            # 到本 binade 上界 2^(e+1) 的步数
            top = u * (1 << (p - 1)) * 2         # = 2^(e+1)
            room = int((top - y) / u)
            step = min(left, room)
            y = y + step * u
            left -= step
        else:
            bottom = u * (1 << (p - 1))          # = 2^e
            room = int((y - bottom) / u)          # 可在本 binade 内下移的步数
            if room == 0:
                y = y - u / 2                     # 跨到下一个 binade（步长减半）
                left -= 1
                continue
            step = min(left, room)
            y = y - step * u
            left -= step
        if y <= 0 or y >= 1:
            return None
    return y if 0 < y < 1 else None


# ---------------------------------------------------------------- 一步映射


class Arith:
    """一种浮点约定下的映射一步。值在 p < 53 时为 Fraction，p = 53 时为 float。"""

    def __init__(self, name: str, param, p: int):
        self.name, self.p = name, p
        self.native = p == 53
        if name == "sawtooth3":
            self.param = None
        elif self.native:
            self.param = float(param)
        else:
            self.param = round_p(F(param), p)       # F(3.99) 即 binary64 的 3.99
        if name == "tent" and not self.native:
            self.one_minus_param = round_p(1 - self.param, p)

    def r(self, q):
        return round_p(q, self.p)

    def coerce(self, x):
        return float(x) if self.native else self.r(F(x))

    def step(self, x):
        n = self.name
        if self.native:
            if n == "logistic":
                return self.param * x * (1.0 - x)
            if n == "tent":
                return x / self.param if x < self.param else (1.0 - x) / (1.0 - self.param)
            return (3.0 * x) % 1.0
        if n == "logistic":
            t = self.r(self.param * x)
            u = self.r(1 - x)
            return self.r(t * u)
        if n == "tent":
            if x < self.param:
                return self.r(x / self.param)
            return self.r(self.r(1 - x) / self.one_minus_param)
        y = self.r(3 * x)
        return y - math.floor(y)

    def branch(self, x) -> int:
        if self.name == "logistic":
            return int(x >= 0.5)
        if self.name == "tent":
            return int(x >= self.param)
        return min(int(3 * x), 2)

    def ideal(self, x) -> F:
        """不含舍入的理想一步（精确有理数，参数取本约定下的精确值）。"""
        q = F(x)
        par = None if self.param is None else F(self.param)
        if self.name == "logistic":
            return par * q * (1 - q)
        if self.name == "tent":
            return q / par if q < par else (1 - q) / (1 - par)
        y = 3 * q
        return y - (y.numerator // y.denominator)


class Fixed:
    """WP3 challenger.successors 的定点规则，逐状态计算。"""

    def __init__(self, name: str, param, w: int):
        self.name, self.w, self.M = name, w, 1 << w
        self.param = None if param is None else float(param)

    def step(self, s: int) -> int:
        M = self.M
        if self.name == "sawtooth3":
            return (3 * s + 1) % M
        x = (s + 0.5) / M
        if self.name == "logistic":
            y = self.param * x * (1.0 - x)
        else:
            y = x / self.param if x < self.param else (1.0 - x) / (1.0 - self.param)
        v = math.floor(y * M)
        return min(max(v, 0), M - 1)

    def value(self, s: int) -> float:
        return (s + 0.5) / self.M

    def branch(self, s: int) -> int:
        x = self.value(s)
        if self.name == "logistic":
            return int(x >= 0.5)
        if self.name == "tent":
            return int(x >= self.param)
        return min(int(3 * x), 2)

    def ideal(self, s: int) -> F:
        q = F(2 * s + 1, 2 * self.M)
        par = None if self.param is None else F(self.param)
        if self.name == "logistic":
            return par * q * (1 - q)
        if self.name == "tent":
            return q / par if q < par else (1 - q) / (1 - par)
        y = 3 * q
        return y - (y.numerator // y.denominator)


# ---------------------------------------------------------------- 轨道与测量


def orbit(step, x1, T: int) -> list:
    """A[0] = x1 对应预登记的 t = 1；长度 T。"""
    out = [x1]
    x = x1
    for _ in range(T - 1):
        x = step(x)
        out.append(x)
    return out


def neighbour_orbit(step, v1, truth: list) -> tuple[list, int | None]:
    """邻点轨道；合并后直接沿用真值轨道。返回 (轨道, 合并下标 j，A[j] == B[j] 的首个 j ≥ 1)。"""
    T = len(truth)
    out = [v1]
    x = v1
    for j in range(1, T):
        x = step(x)
        if x == truth[j]:
            out.extend(truth[j:])
            return out, j
        out.append(x)
    return out, None


def perm(vals) -> tuple:
    return tuple(np.argsort(np.array([float(v) for v in vals]), kind="stable").tolist())


def measure(truth: list, nb: list, merge_j: int | None, arith) -> dict:
    """预登记 §4 的全部测量。merge_t = merge_j + 1（t 从 1 计）。"""
    rec = {"merge_t": None if merge_j is None else merge_j + 1}
    if merge_j is not None:
        a, b = truth[merge_j - 1], nb[merge_j - 1]
        rec["pre_same_branch"] = arith.branch(a) == arith.branch(b)
        rec["pre_ideal_equal"] = arith.ideal(a) == arith.ideal(b)
    for n in N_WINDOWS:
        rec[f"obs{n}"] = perm(truth[:n]) == perm(nb[:n])
        pa, pb = perm(truth[n:2 * n]), perm(nb[n:2 * n])
        rec[f"next{n}"] = pa == pb
        rec[f"next16_{n}"] = pa[:16] == pb[:16]
    rec["absorb"] = any(v in (0, 1) for v in truth) or any(v in (0, 1) for v in nb)
    return rec


def truth_x0(map_id: int, i: int) -> tuple[float, np.ndarray]:
    rng = np.random.default_rng([SEED_BASE, map_id, i])
    x0 = float(rng.random())
    u = rng.random(len(DELTA_EXP) * 8)
    return x0, u
