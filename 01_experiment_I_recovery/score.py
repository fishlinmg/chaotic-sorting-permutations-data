"""WP3 评分：唯一读取 Sealed 的模块。

三个量分开报告，互不替代（见 预登记_WP3_修订2.md 第 2 节）：
  1. 候选集是否包含真值 —— 预登记的主指标；
  2. 复原的置换是否与观测置换逐位一致 —— 次级指标；
  3. 下游材料从第一步起连续一致的步数 —— 预登记的 k，单候选计算，不做事后择优。

表格与成功率只从这里出，攻击者模块不导入本文件。
"""
from __future__ import annotations

import numpy as np

from challenger import (PublicConfig, Sealed, observe, orbit_binary64,
                        sort_permutation, step_binary64, successors)


def score_fixed_point(candidates: np.ndarray, sealed: Sealed) -> dict:
    """主指标：候选集是否包含真实初始状态。"""
    return {
        "contains_truth": bool(np.any(candidates == sealed.state)),
        "n_candidates": int(candidates.size),
    }


def downstream_steps(state, public: PublicConfig, sealed: Sealed,
                     material: str = "bytes") -> int:
    """单个恢复值对应的下游材料，从第一步起连续一致的步数。

    注意是“连续一致”，遇第一个不一致即停止；不是把散落的命中相加。
    不在这里比较多个候选——择优等于用了真值，只能作为事后上界单独报告。
    """
    states = _next_segment(state, public, sealed)
    if material == "bytes":
        if public.w is None:
            raise ValueError("binary64 下没有掩码字节材料（需先量化到定点）")
        got, want = emit(states, public.w), sealed.next_bytes
    elif material == "perm":
        got, want = sort_permutation(states), sealed.next_perm
    else:
        raise ValueError(f"unknown material: {material}")
    run = 0
    for a, b in zip(got, want):
        if a != b:
            break
        run += 1
    return run


def downstream_steps_best(candidates: np.ndarray, public: PublicConfig, sealed: Sealed,
                          material: str = "bytes") -> dict:
    """对每个候选分别计算连续步数；最大值只作**事后上界**，不是预登记指标。"""
    values = [downstream_steps(int(s), public, sealed, material) for s in candidates]
    return {
        "per_candidate": values,
        "best_upper_bound": int(max(values)) if values else 0,
        "n_candidates": len(values),
    }


def _next_segment(state, public: PublicConfig, sealed: Sealed) -> np.ndarray:
    param = public.param if public.param is not None else sealed.param
    if public.w is None:
        # state 是“第一个观测值”：第一段是 state, f(state), …, f^(n-1)(state)；
        # 下游从 f^(n-1)(state) 继续走 n 步，得到 f^n … f^(2n-1)
        vals = np.empty(public.n, dtype=np.float64)
        v = float(state)
        for i in range(public.n):
            vals[i] = v
            v = float(step_binary64(v, public.map, param))
        return orbit_binary64(float(vals[-1]), public.n, 0, public.map, param)
    succ = successors(public.w, public.map, param, public.quantizer)
    first = observe(succ, [int(state)], public.n, public.burn)[0]
    return observe(succ, [int(first[-1])], public.n, 0)[0]


def emit(states: np.ndarray, w: int) -> np.ndarray:
    flat = np.asarray(states, dtype=np.int64).ravel()
    return np.array([((2 * int(v) + 1) * 10**14 >> (w + 1)) & 0xFF for v in flat], dtype=np.uint8)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 区间，用于成功率。"""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, center - half), min(1.0, center + half))
