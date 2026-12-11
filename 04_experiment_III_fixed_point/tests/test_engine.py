"""新增部件的测试：对照映射、量化器、首状态化简、指纹去重、镜像统计、序模式码、联合密钥、揉搓熵。"""
import math
from math import factorial

import numpy as np
import pytest

import fxperm as fp
import kneading


# ---------------------------------------------------------------- 映射
def test_sawtooth_fixed_point_is_exact_integer_map():
    for w in (12, 16, 20):
        assert np.array_equal(fp.successor(w, None, "sawtooth3"), fp.sawtooth3_exact(w))


def test_lsem_in_range_and_matches_reproduction_formula():
    import math as m
    succ = fp.successor(12, 2.0, "lsem")
    s = 1234
    x = (s + 0.5) / 4096
    y = m.fmod((2.0 + m.exp(x - 2.0)) * x * (m.exp(2.0 + x) - m.sin(m.pi * x)), 1.0)
    assert succ[s] == int(m.floor(y * 4096))


def test_rint_quantizer_differs_and_stays_in_range():
    a, b = fp.successor(12, 3.99), fp.successor(12, 3.99, quantizer="rint")
    assert (b >= 0).all() and (b < 4096).all() and (a != b).any()


def test_r_grid():
    r = fp.r_grid(np.arange(4096))
    assert r[0] == 3.9 and r.max() < 4.0 and np.all(np.diff(r) > 0)
    from fractions import Fraction
    assert all(r[i] == float(Fraction(159744 + i, 40960)) for i in (0, 1, 777, 4095))
    assert set(fp.grid_indices(8)) <= set(fp.grid_indices(10)) <= set(fp.grid_indices(12))

# ---------------------------------------------------------------- 统计与镜像


def test_rep_quantile_matches_numpy():
    rng = np.random.default_rng(3)
    for _ in range(50):
        c = rng.integers(1, 30, rng.integers(1, 40))
        rep = np.repeat(c, c)
        for q in (0.5, 0.9):
            assert fp._rep_quantile(c, q) == pytest.approx(float(np.quantile(rep, q)))


def test_mirror_report_matches_pair_definition():
    rng = np.random.default_rng(5)
    w, M = 6, 64
    cls = rng.integers(0, 10, M)
    rep = fp.mirror_report(cls, w)
    orbit = np.minimum(np.arange(M), M - 1 - np.arange(M))
    pairs = np.unique(np.stack([cls, orbit], 1), axis=0)
    ref = fp.class_stats(np.bincount(pairs[:, 0])).as_dict()
    assert rep["stats_mod_mirror"] == ref
    assert rep["shared_fraction"] == np.mean(cls == cls[::-1])

# ---------------------------------------------------------------- 单参数格


@pytest.mark.parametrize("burn", [0, 3])
def test_cell_reduction_equals_brute_force(burn):
    w, n = 12, 16
    succ = fp.successor(w, 3.99)
    X = fp.trajectories(succ, n, burn)
    s = np.arange(1 << w)
    for _ in range(burn):
        s = succ[s]
    res = fp.cell(succ, w, n, succ[s])
    for layer, rows in (("state", X[:, :1]), ("byte", fp.emit_byte(X, w)), ("perm", fp.sort_permutation(X))):
        inv, cnt = fp.classes(rows)
        ref = fp.class_stats(cnt).as_dict()
        got = {k: v for k, v in res[layer].items() if k in ref}
        assert got == ref
        assert res[layer]["mirror"] == fp.mirror_report(inv, w)


def test_fingerprint_path_equals_exact_and_verifies():
    w, n = 16, 32
    succ = fp.successor(w, 3.99)
    a = fp.cell(succ, w, n, succ, layers=("perm", "byte"), method="exact")
    b = fp.cell(succ, w, n, succ, layers=("perm", "byte"), method="fp",
                verify_rng=np.random.default_rng(20261114))
    for L in ("perm", "byte"):
        assert {k: v for k, v in a[L].items() if k not in ("method", "verify")} == \
               {k: v for k, v in b[L].items() if k not in ("method", "verify")}
        assert b[L]["verify"]["mismatched_classes"] == 0 and b[L]["verify"]["classes_checked"] > 0


def test_tie_stats():
    succ = fp.successor(12, 3.99)
    r = fp.cell(succ, 12, 32, succ, layers=("perm",), extra_tie_stats=True)
    assert 0.0 <= r["quicksort_differs_seed_fraction"] <= r["tie_seed_fraction"] <= 1.0

# ---------------------------------------------------------------- 序模式码


def test_pattern_code_bijective_with_stable_argsort():
    rng = np.random.default_rng(0)
    X = rng.integers(0, 4, (20000, 6))
    c = fp.pattern_code(X)
    P = fp.sort_permutation(X)
    assert len(np.unique(c)) == len(np.unique(P, axis=0))
    assert all(fp.decode_pattern(int(ci), 6) == list(pi) for ci, pi in zip(c[:2000], P[:2000]))
    assert c.max() < factorial(6)


def test_window_codes_match_rowwise():
    rng = np.random.default_rng(1)
    x = rng.random((3, 50))
    for n in (3, 5, 7):
        W = np.lib.stride_tricks.sliding_window_view(x, n, axis=1).reshape(-1, n)
        assert np.array_equal(fp.window_codes(x, n), fp.pattern_code(W))


def test_f64_pattern_sets_logistic_r4():
    rng = np.random.default_rng(20261110)
    sets = fp.f64_pattern_sets("logistic", 4.0, rng.random(200), 5000, ns=(3, 4, 5, 6), block=1700)
    assert [len(sets[n]) for n in (3, 4, 5, 6)] == [5, 12, 31, 75]


def test_f64_pattern_sets_sawtooth_forbidden_at_5():
    rng = np.random.default_rng(7)
    sets = fp.f64_pattern_sets("sawtooth3", None, rng.random(200), 5000, ns=(4, 5))
    assert len(sets[4]) == 24 and len(sets[5]) < 120

# ---------------------------------------------------------------- 联合密钥


def test_joint_cell_exact_equals_fp_small():
    rs = fp.r_grid(fp.grid_indices(4))
    a = fp.joint_cell(12, rs, 16, "perm", method="exact")
    b = fp.joint_cell(12, rs, 16, "perm", method="fp", verify_rng=np.random.default_rng(1), buckets=8)
    assert {k: v for k, v in a.items() if k not in ("method", "verify")} == \
           {k: v for k, v in b.items() if k not in ("method", "verify")}
    assert b["verify"]["mismatched_classes"] == 0


def test_joint_cell_matches_direct_small():
    rs = fp.r_grid(fp.grid_indices(3))
    inv, cnt, n_r = fp.joint_perm_classes(12, rs, 16)
    a = fp.joint_cell(12, rs, 16, "perm")
    ref = fp.class_stats(cnt).as_dict()
    assert {k: a[k] for k in ref} == ref
    assert a["multi_r_classes"] == int((n_r > 1).sum())


@pytest.mark.slow
def test_joint_cell_reproduces_probe_P3():
    rs = np.linspace(3.9, 4.0, 64)
    a = fp.joint_cell(16, rs, 32, "perm")
    assert a["keys"] == 4_194_304 and a["classes"] == 1_614_655
    assert a["multi_r_classes"] == 1590
    assert (a["seed_median"], a["seed_p90"], a["max_size"]) == (2, 10, 342)

# ---------------------------------------------------------------- 揉搓熵


def test_htop_known_values():
    assert kneading.htop(4.0) == pytest.approx(math.log(2), abs=1e-9)
    assert kneading.htop(3.8318740552833155) == pytest.approx(math.log((1 + 5 ** .5) / 2), abs=1e-6)
    assert kneading.htop(3.5) == 0.0


def _stats_expanded(cnt):
    cnt = np.asarray(cnt)
    cnt = cnt[cnt > 0]
    rep = np.repeat(cnt, cnt)
    return {"keys": int(cnt.sum()), "classes": int(cnt.size), "log2_loss": float(np.log2(cnt.sum() / cnt.size)),
            "seed_median": float(np.median(rep)), "seed_p90": float(np.quantile(rep, 0.9)),
            "class_median": float(np.median(cnt)), "class_p90": float(np.quantile(cnt, 0.9)), "max_size": int(cnt.max())}


def test_class_stats_equals_expanded_definition():
    rng = np.random.default_rng(11)
    cases = [rng.integers(0, 50, rng.integers(1, 300)) for _ in range(200)]
    succ = fp.successor(16, 3.99)
    cases.append(fp.classes(fp.sort_permutation(fp.trajectories(succ, 16)))[1])
    cases.append(fp.classes(fp.sort_permutation(fp.trajectories(succ, 8)))[1])
    for c in cases:
        if (c > 0).any():
            assert fp.class_stats(c).as_dict() == _stats_expanded(c)
