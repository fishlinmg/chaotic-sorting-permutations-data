import math
from itertools import permutations

import numpy as np
import pytest

import wp2lib as w


def fxperm_code_of_decreasing():
    return int(w.fxperm.pattern_code(np.array([[2.0, 1.0, 0.0]]))[0])


def test_chacha_rfc8439_vector():
    ks = w.keystream(bytes(32), 64)
    assert ks.hex() == ("76b8e0ada0f13d90405d6ae55386bd28bdd219b8a08ded1aa836efcc8b770dc7"
                        "da41597c5157488d7724e03fb8d84a376a43b8f41518a11cc387b669b2ee6586")


def test_mulhi64_exact():
    rng = np.random.default_rng(0)
    u = rng.integers(0, 2**63, 5000, dtype=np.uint64) * np.uint64(2) + rng.integers(0, 2, 5000, dtype=np.uint64)
    m = rng.integers(1, 2000, 5000)
    got = w.mulhi64(u, m)
    assert all(int(g) == (int(a) * int(b)) >> 64 for g, a, b in zip(got, u, m))


def test_fisher_yates_valid_and_uniform():
    P = w.chacha_perms(99, 4, 24_000)
    assert all(sorted(p) == [0, 1, 2, 3] for p in P[:500])
    keys = [tuple(p) for p in P]
    cnt = np.array([keys.count(q) for q in permutations(range(4))])
    chi2 = ((cnt - 1000) ** 2 / 1000).sum()
    assert chi2 < 49.7            # 23 自由度的 99.9% 分位


def test_chacha_perms_deterministic_and_disjoint_keys():
    a = w.chacha_perms(1, 16, 5)
    assert np.array_equal(a, w.chacha_perms(1, 16, 5))
    assert np.array_equal(a[3:], w.chacha_perms(1, 16, 2, start=3))
    assert not np.array_equal(a, w.chacha_perms(2, 16, 5))


def test_feasible_transitions():
    assert len(w.FEASIBLE) == 18 and len({a for a, _ in w.FEASIBLE}) == 6
    R = w.ranks_from_perm(w.chacha_perms(5, 64, 300))
    C = w.codes(R, 3)
    seen = set(zip(C[:, :-1].ravel().tolist(), C[:, 1:].ravel().tolist()))
    assert seen <= set(w.FEASIBLE) and len(seen) == 18


def test_ranks_roundtrip():
    X = np.array([[0.3, 0.1, 0.3, 0.9]])
    R = w.ranks_from_values(X)
    assert R[0].tolist() == [1, 0, 2, 3]       # 并列值按时刻先后


def test_L_of():
    assert [w.L_of(n) for n in (8, 23, 24, 119, 120, 719, 720, 1024)] == [2, 2, 3, 3, 4, 4, 5, 5]


def test_statistics_on_known_input():
    R = np.arange(10)[None, :]                  # 单调递增：8 个窗口全是同一模式
    s = w.statistics(R)
    e = 8 / 6
    assert s["D1"][0] == pytest.approx((8 - e) ** 2 / e + 5 * e)


def test_logistic_has_no_decreasing_triple_and_is_flagged():
    X = w.chaotic_values(0, 256, K=200, seed=1)          # 测试种子，不用正式种子
    C = w.codes(w.ranks_from_values(X), 3)
    assert fxperm_code_of_decreasing() == 5
    assert not (C == 5).any()                            # Logistic 不会连降两次
    cal = w.calibrate(256, K=2000, seed=777)
    d = w.decide(w.ranks_from_values(X), cal)
    assert d["D1"].mean() > 0.95


def test_calibration_fpr_near_one_percent():
    cal = w.calibrate(64, K=4000, seed=11)
    d = w.decide(w.ranks_from_perm(w.chacha_perms(12, 64, 4000)), cal)
    for k in ("D1", "D2", "D3", "Dstar"):
        assert 0.004 < d[k].mean() < 0.02


def test_wilson():
    lo, hi = w.wilson(10, 1000)
    assert lo < 0.01 < hi
