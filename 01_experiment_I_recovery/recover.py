"""W2 恢复：名次 → 符号序列 → 逆映射 → 末位核对。

支持三类映射：
  logistic r   单峰（临界点 1/2），符号 0/1，按奇偶字典序二分求初值；
  tent p       单峰（临界点 p），符号 0/1，同上；
  sawtooth N   三分支（N=3），符号 0/1/2 即三进制位，直接由符号拼出初值。

步骤：
  1. 用不变分布把名次映射成近似值，取符号；
  2. 符号可能有少数错误：在最靠近分支边界的若干位置做符号替换搜索；
  3. 由符号求初值，再用完整置换核对（n ≥ 54 时只需试相邻几个 double）。

真值只由 score 读取；本模块不接触 Sealed。
"""
from __future__ import annotations

import itertools

import numpy as np

from challenger import PublicConfig, step_binary64


def critical_point(public: PublicConfig) -> float:
    if public.map == "tent":
        return float(public.param)
    return 0.5


def symbol_count(public: PublicConfig) -> int:
    return 3 if public.map == "sawtooth3" else 2


def symbol_of(x: float, public: PublicConfig) -> int:
    if public.map == "sawtooth3":
        return min(int(x * 3.0), 2)
    return 1 if x > critical_point(public) else 0


def invariant_quantiles(public: PublicConfig, m: int = 400_000, seed: int = 0) -> np.ndarray:
    """用已知参数模拟一条长轨道，作为不变分布的样本（升序）。"""
    rng = np.random.default_rng(seed)
    x = float(rng.random())
    vals = np.empty(m)
    for i in range(m):
        x = float(step_binary64(x, public.map, public.param))
        vals[i] = x
    return np.sort(vals)


def ranks_of(perm: np.ndarray) -> np.ndarray:
    n = len(perm)
    r = np.empty(n, dtype=np.int64)
    r[np.asarray(perm)] = np.arange(n)
    return r


def symbols_of(x0: float, n: int, public: PublicConfig) -> np.ndarray:
    s = np.empty(n, dtype=np.int8)
    x = float(x0)
    for i in range(n):
        s[i] = symbol_of(x, public)
        x = float(step_binary64(x, public.map, public.param))
    return s


def _symbol_margin(est: np.ndarray, public: PublicConfig) -> np.ndarray:
    """每个时刻到最近分支边界的距离，越小越不可靠。"""
    if public.map == "sawtooth3":
        d = np.minimum(np.abs(est - 1 / 3), np.abs(est - 2 / 3))
        d = np.where(est < 1 / 3, np.minimum(np.abs(est - 1 / 3), est + 1),
                     np.where(est < 2 / 3, d, np.minimum(np.abs(est - 2 / 3), 1 - est)))
        return d
    return np.abs(est - critical_point(public))


def _parity_lex_less(a: np.ndarray, b: np.ndarray) -> bool:
    par = 0
    for i in range(len(a)):
        if a[i] != b[i]:
            return bool(a[i] < b[i]) if par == 0 else bool(a[i] > b[i])
        par ^= int(a[i])
    return False


def bisect_itinerary(target: np.ndarray, n: int, public: PublicConfig) -> tuple[float, float]:
    """单峰映射：返回符号序列恰为 target 的参数区间 [low, high]。

    只做一次二分只能得到区间的一端（收敛到边界），必须分别求左右端：
      low  = sup{ x : itinerary(x) <  target }
      high = inf{ x : itinerary(x) >  target }
    """
    lo, hi = 0.0, 1.0
    for _ in range(n + 2):
        mid = 0.5 * (lo + hi)
        if _parity_lex_less(symbols_of(mid, n, public), target):
            lo = mid
        else:
            hi = mid
    low = lo

    lo, hi = 0.0, 1.0
    for _ in range(n + 2):
        mid = 0.5 * (lo + hi)
        if _parity_lex_less(target, symbols_of(mid, n, public)):
            hi = mid
        else:
            lo = mid
    return low, hi


def from_symbols(syms: np.ndarray, public: PublicConfig) -> tuple[float, float]:
    """由符号求初值所在区间；锯齿映射按三进制拼出左端。"""
    if public.map == "sawtooth3":
        x = 0.0
        for d in reversed(syms):
            x = (x + float(d)) / 3.0
        return x, x + 3.0 ** (-len(syms))
    return bisect_itinerary(syms, len(syms), public)


def _perm_matches(x: float, perm: np.ndarray, public: PublicConfig) -> bool:
    n = len(perm)
    vals = np.empty(n)
    v = float(x)
    for i in range(n):
        vals[i] = v
        v = float(step_binary64(v, public.map, public.param))
    return np.array_equal(np.argsort(vals, kind="stable"), perm)


def _candidates_from(lo: float, hi: float):
    mid = 0.5 * (lo + hi)
    yield lo
    yield hi
    yield mid
    yield np.nextafter(lo, 0.0)
    yield np.nextafter(hi, 1.0)


def recover_sawtooth(perm: np.ndarray, public: PublicConfig) -> tuple[float, bool]:
    """锯齿映射：由后缀序直接反解三进制位，不需要估计符号。

    排序键是 (d_t, rank(t+1))，所以沿置换顺序数字按块单调；
    枚举两个分块点即可确定全部位：x = Σ d_t 3^-t。
    """
    n = public.n
    ranks = ranks_of(perm)
    for k1 in range(n + 1):
        for k2 in range(k1, n + 1):
            d = (ranks >= k1).astype(np.int64) + (ranks >= k2)
            x = 0.0
            for i in range(n - 1, -1, -1):
                x = (x + float(d[i])) / 3.0
            if _perm_matches(x, perm, public):
                return x, True
    return float("nan"), False


def recover_full(perm: np.ndarray, public: PublicConfig, quantiles: np.ndarray,
                 max_uncertain: int = 12, max_flips: int = 6) -> dict:
    """恢复一次，返回可直接写进记录的字典。

    字段：
      value       恢复值（失败为 nan）
      perm_match  M2：复原置换是否与观测置换一致
      flips       改动符号个数（失败为 -1）
      interval    与最终符号序列一致的参数区间；失败时为初始符号给出的区间，
                  锯齿失败时为 None（无法给出有意义的区间）
    interval 用于在评分时算 M1：区间是否包含真值。
    """
    if public.map == "sawtooth3":
        x, ok = recover_sawtooth(perm, public)
        return {"value": x, "perm_match": ok, "flips": 0 if ok else -1,
                "interval": (x, x + 3.0 ** (-public.n)) if ok else None}

    n = public.n
    ranks = ranks_of(perm)
    est = np.quantile(quantiles, (ranks + 0.5) / n)
    base = np.array([symbol_of(float(v), public) for v in est], dtype=np.int8)
    order = np.argsort(_symbol_margin(est, public))[:max_uncertain]
    nsym = symbol_count(public)

    for k in range(max_flips + 1):
        for combo in itertools.combinations(order, k):
            # 每个被选位置的符号取遍其余取值
            alternatives = [[d for d in range(nsym) if d != base[p]] for p in combo]
            for repl in itertools.product(*alternatives):
                s = base.copy()
                for p, d in zip(combo, repl):
                    s[p] = d
                lo, hi = from_symbols(s, public)
                for x in _candidates_from(lo, hi):
                    if _perm_matches(float(x), perm, public):
                        return {"value": float(x), "perm_match": True,
                                "flips": k, "interval": (lo, hi)}
    lo, hi = from_symbols(base, public)
    return {"value": float("nan"), "perm_match": False, "flips": -1, "interval": (lo, hi)}


def recover(perm: np.ndarray, public: PublicConfig, quantiles: np.ndarray,
            max_uncertain: int = 12, max_flips: int = 6) -> tuple[float, bool, int]:
    """兼容接口：返回 (恢复值, 是否成功, 改动符号个数)。"""
    r = recover_full(perm, public, quantiles, max_uncertain, max_flips)
    return r["value"], r["perm_match"], r["flips"]
