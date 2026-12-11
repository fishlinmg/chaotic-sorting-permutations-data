"""WP3 挑战者：生成合成置乱模块的观测、置换与下游材料。

约定见 wp3/预登记_WP3.md 第 1、6 节：
  定点   状态 s ∈ {0, …, M−1}，M = 2^w；中点解码 x = (s + 1/2)/M，先算 f(x)，再取 floor(y·M)
  置换   对长度 n 的观测做稳定 argsort，返回 P（P[i] = 第 i 小的观测所在时刻）
  下游   同一派生材料下紧接着的 n 个观测，给出置换与掩码字节
  真值   只写入 Sealed，攻击者模块不接触
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

MAPS = ("logistic", "tent", "sawtooth3")


@dataclass(frozen=True)
class Config:
    map: str
    n: int
    burn: int = 0
    w: int | None = None          # None 表示 binary64（阶段 A 只做定点）
    param: float | None = None    # logistic 的 r；tent 的 p；sawtooth3 固定为 3
    quantizer: str = "floor"
    param_public: bool = True     # W2（r 已知）为 True；W3（参数未知）为 False

    def public(self) -> "PublicConfig":
        return PublicConfig(
            map=self.map,
            n=self.n,
            burn=self.burn,
            w=self.w,
            quantizer=self.quantizer,
            param=self.param if self.param_public else None,
        )


@dataclass(frozen=True)
class PublicConfig:
    """攻击者可见的配置；param 为 None 时表示参数未知。"""
    map: str
    n: int
    burn: int
    w: int | None
    quantizer: str
    param: float | None


@dataclass(frozen=True)
class Challenge:
    perm: np.ndarray
    config: PublicConfig


@dataclass(frozen=True)
class Sealed:
    state: int | float
    first_obs: int | float
    map: str
    param: float | None
    next_perm: np.ndarray
    next_bytes: np.ndarray | None


def successors(w: int, map_name: str, param: float | None, quantizer: str = "floor") -> np.ndarray:
    """全部 2^w 个状态的后继数组，int64。"""
    M = 1 << w
    s = np.arange(M, dtype=np.int64)
    x = (s + 0.5) / M
    if map_name == "logistic":
        y = param * x * (1.0 - x)
    elif map_name == "tent":
        p = param
        y = np.where(x < p, x / p, (1.0 - x) / (1.0 - p))
    elif map_name == "sawtooth3":
        return (3 * s + 1) % M
    else:
        raise ValueError(f"unknown map: {map_name}")
    if quantizer == "floor":
        nxt = np.floor(y * M)
    elif quantizer == "rint":
        nxt = np.rint(y * M)
    else:
        raise ValueError(f"unknown quantizer: {quantizer}")
    return np.clip(nxt, 0, M - 1).astype(np.int64)


def observe(succ: np.ndarray, starts, n: int, burn: int) -> np.ndarray:
    """从若干起始状态出发，预热 burn 步后的 n 个观测状态，形状 (len(starts), n)。"""
    s = np.asarray(starts, dtype=np.int64)
    for _ in range(burn):
        s = succ[s]
    out = np.empty((s.size, n), dtype=np.int64)
    for i in range(n):
        s = succ[s]
        out[:, i] = s
    return out


def sort_permutation(values: np.ndarray) -> np.ndarray:
    """稳定 argsort：P[i] = 第 i 小的值所在时刻。"""
    return np.argsort(values, kind="stable", axis=-1)


def emit_byte(states: np.ndarray, w: int) -> np.ndarray:
    """A01 的字节读出 floor((2s+1)·10^14 / 2^(w+1)) mod 256，整数精确计算。"""
    flat = np.asarray(states, dtype=np.int64).ravel()
    return np.array([((2 * int(v) + 1) * 10**14 >> (w + 1)) & 0xFF for v in flat],
                    dtype=np.uint8).reshape(states.shape)


def step_binary64(x, map_name: str, param: float | None):
    """binary64 下一步（阶段 A 的映射都只用四则运算）。"""
    if map_name == "logistic":
        return param * x * (1.0 - x)
    if map_name == "tent":
        p = param
        return np.where(x < p, x / p, (1.0 - x) / (1.0 - p))
    if map_name == "sawtooth3":
        return (3.0 * x) % 1.0
    raise ValueError(f"unknown map: {map_name}")


def orbit_binary64(x0: float, n: int, burn: int, map_name: str,
                   param: float | None) -> np.ndarray:
    """从 x0 出发，预热 burn 步后取 n 个观测值。"""
    x = float(x0)
    for _ in range(burn):
        x = float(step_binary64(x, map_name, param))
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        x = float(step_binary64(x, map_name, param))
        out[i] = x
    return out


def generate(seed: int, cfg: Config) -> tuple[Challenge, Sealed]:
    """按种子与配置生成一次挑战，同时封存真值与下游材料。"""
    if cfg.map not in MAPS:
        raise ValueError(f"unknown map: {cfg.map}")
    rng = np.random.default_rng(seed)

    if cfg.w is None:
        x0 = float(rng.random())
        first = orbit_binary64(x0, cfg.n, cfg.burn, cfg.map, cfg.param)
        second = orbit_binary64(float(first[-1]), cfg.n, 0, cfg.map, cfg.param)
        return (
            Challenge(perm=sort_permutation(first), config=cfg.public()),
            Sealed(state=x0, first_obs=float(first[0]), map=cfg.map, param=cfg.param,
                   next_perm=sort_permutation(second), next_bytes=None),
        )

    M = 1 << cfg.w
    s0 = int(rng.integers(0, M))
    succ = successors(cfg.w, cfg.map, cfg.param, cfg.quantizer)

    first = observe(succ, [s0], cfg.n, cfg.burn)[0]
    second = observe(succ, [int(first[-1])], cfg.n, 0)[0]

    return (
        Challenge(perm=sort_permutation(first), config=cfg.public()),
        Sealed(
            state=s0,
            first_obs=int(first[0]),
            map=cfg.map,
            param=cfg.param,
            next_perm=sort_permutation(second),
            next_bytes=emit_byte(second, cfg.w),
        ),
    )


def with_public_param(cfg: Config, known: bool) -> Config:
    """W2/W3 的开关：参数是否交给攻击者。"""
    return replace(cfg, param_public=known)
