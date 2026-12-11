"""Logistic 映射的拓扑熵：Milnor–Thurston 揉搓行列式（预登记 E3）。

D(t) = 1 + Σ_{k≥1} θ_k t^k，θ_k = ε(x_1)…ε(x_k)，x_k = f^k(½)，
ε(x) = +1 (x<½)，−1 (x>½)，0 (x=½)。h_top = −ln t*，t* 为 D 在 (0,1) 内的最小正根；
D 在 (0,1) 内无根时 h_top = 0。
"""
from __future__ import annotations

from decimal import Decimal, getcontext
from fractions import Fraction
import math


def kneading_signs(r, K: int = 200, digits: int = 400) -> list[int]:
    getcontext().prec = digits
    R = Decimal(Fraction(r).numerator) / Decimal(Fraction(r).denominator)
    half = Decimal(1) / 2
    x = half
    eps = []
    for _ in range(K):
        x = R * x * (1 - x)
        eps.append(1 if x < half else (-1 if x > half else 0))
    return eps


def kneading_poly(r, K: int = 200, digits: int = 400) -> list[int]:
    th, coef = 1, [1]
    for e in kneading_signs(r, K, digits):
        th *= e
        coef.append(th)
    return coef


def htop(r, K: int = 200, digits: int = 400, grid: int = 20000) -> float:
    """返回 h_top（自然对数）。先在 (0,1) 上细格找第一次变号，再二分。"""
    c = kneading_poly(r, K, digits)

    def D(t):
        s, p = 0.0, 1.0
        for a in c:
            s += a * p
            p *= t
            if p < 1e-300:
                break
        return s

    prev_t, prev = 1e-9, D(1e-9)
    for i in range(1, grid):
        t = i / grid
        v = D(t)
        if v == 0.0:
            return -math.log(t)
        if (v > 0) != (prev > 0):
            lo, hi = prev_t, t
            for _ in range(200):
                mid = (lo + hi) / 2
                if (D(mid) > 0) == (D(lo) > 0):
                    lo = mid
                else:
                    hi = mid
            return -math.log((lo + hi) / 2)
        prev_t, prev = t, v
    return 0.0
