"""WP3 攻击者：只接收置换与公开配置。

隔离规则（wp3/预登记_WP3.md 第 6 节）：本模块不导入 score，不接触 Sealed，
函数签名里不出现任何真值参数。
"""
from __future__ import annotations

import numpy as np

from challenger import PublicConfig, observe, sort_permutation, successors

CHUNK = 4096


def candidates_fixed_point(perm: np.ndarray, public: PublicConfig,
                           param: float | None = None) -> np.ndarray:
    """定点下的候选状态：逐个状态生成观测窗口，比较排序置换。

    param 为 None 时使用 public.param（W2）；两者都缺表示参数未知（W3），
    此时需要调用方给出参数网格，见 candidates_over_grid。
    """
    if public.w is None:
        raise ValueError("candidates_fixed_point 只处理定点配置")
    p = public.param if param is None else param
    if p is None and public.map != "sawtooth3":
        raise ValueError("参数未知，需要显式给出参数网格")
    return _scan(perm, public, p)


def _scan(perm: np.ndarray, public: PublicConfig, param: float | None) -> np.ndarray:
    M = 1 << public.w
    succ = successors(public.w, public.map, param, public.quantizer)
    hits = []
    for start in range(0, M, CHUNK):
        states = np.arange(start, min(start + CHUNK, M), dtype=np.int64)
        obs = observe(succ, states, public.n, public.burn)
        perms = sort_permutation(obs)
        match = np.all(perms == perm[None, :], axis=1)
        hits.append(states[match])
    return np.concatenate(hits) if hits else np.empty(0, dtype=np.int64)


def candidates_over_grid(perm: np.ndarray, public: PublicConfig,
                         grid: np.ndarray) -> dict[float, np.ndarray]:
    """W3：在给定的参数网格上逐个扫描，返回 {参数: 候选状态}。"""
    return {float(p): _scan(perm, public, float(p)) for p in grid}
