"""验收测试。数字来源：
- 像集大小、字节输出类：Alfarajat 等 2026 (A01) records/casestudy.json、exact_audit_nw16/20.json
- 允许序模式 5/12/31：F01 p.6、p.11；F02 p.7（75 为探针值）
- 置换类数：探针结果_20261110.md 的 P2、P3（探针用哈希去重，这里是精确去重）
- 镜像：mirror_check_结果_20261111.txt
"""
import numpy as np
import pytest

import fxperm as fp

# ---------------------------------------------------------------- 量化器


@pytest.mark.parametrize("w,image", [(12, 1792), (16, 28663),
                                     pytest.param(20, 458588, marks=pytest.mark.slow)])
def test_image_size_matches_A01(w, image):
    assert np.unique(fp.successor(w, 3.99)).size == image


@pytest.mark.parametrize("w", [12, 16])
@pytest.mark.parametrize("r", [3.99, 4.0, "3.99"])
def test_binary64_successor_equals_exact(w, r):
    rf = float(r)
    assert np.array_equal(fp.successor(w, rf), fp.successor_exact(w, r))


def test_successor_rejects_out_of_range():
    with pytest.raises(ValueError):
        fp.successor(8, 4.5)


def test_trajectory_and_burn_semantics():
    succ = np.array([1, 2, 3, 0])            # 4 状态环
    X = fp.trajectories(succ, 3, burn=0)
    assert X[0].tolist() == [1, 2, 3]        # 第一个观测是一次迭代之后
    X = fp.trajectories(succ, 2, burn=2)
    assert X[0].tolist() == [3, 0]

# ---------------------------------------------------------------- 字节读出


@pytest.mark.parametrize("w", [12, 16])
def test_emit_byte_all_states(w):
    s = np.arange(1 << w)
    assert np.array_equal(fp.emit_byte(s, w), fp.emit_byte_reference(s, w))


@pytest.mark.parametrize("w", [5, 13, 20, 24, 29])
def test_emit_byte_sample(w):
    rng = np.random.default_rng(w)
    s = np.concatenate([[0, (1 << w) - 1], rng.integers(0, 1 << w, 3000)])
    assert np.array_equal(fp.emit_byte(s, w), fp.emit_byte_reference(s, w))


@pytest.mark.parametrize("w,expected", [
    (16, [256, 23224, 28620, 28638, 28638]),
    pytest.param(20, [256, 65465, 451762, 457937, 457966, 457966], marks=pytest.mark.slow)])
def test_byte_classes_match_A01(w, expected):
    succ = fp.successor(w, 3.99)
    X = fp.trajectories(succ, len(expected))
    B = fp.emit_byte(X, w)
    got = [fp.classes(B[:, :t])[1].size for t in range(1, len(expected) + 1)]
    assert got == expected

# ---------------------------------------------------------------- 置换与去重


def test_stable_sort_ties_in_time_order():
    X = np.array([[5, 3, 5, 3, 1]])
    assert fp.sort_permutation(X)[0].tolist() == [4, 1, 3, 0, 2]


def test_classes_exact():
    rows = np.array([[1, 2], [1, 2], [2, 1], [1, 3]])
    inv, cnt = fp.classes(rows)
    assert inv[0] == inv[1] != inv[2] and sorted(cnt.tolist()) == [1, 1, 2]


def test_class_stats_simple():
    st = fp.class_stats(np.array([1, 1, 2]))
    assert (st.keys, st.classes, st.max_size) == (4, 3, 2)
    assert st.seed_median == 1.5 and st.class_median == 1


# 探针 P2：(w, n, burn) -> (像集, 不同置换数, 每置换种子数中位数, 最大值)
P2 = [(12, 8, 0, 1792, 336, 18, 74), (12, 8, 500, 96, 87, 64, 202),
      (12, 16, 0, 1792, 1569, 2, 56), (12, 16, 500, 96, 96, 62, 128),
      (12, 32, 0, 1792, 1651, 2, 56), (12, 32, 500, 96, 96, 62, 128),
      (16, 8, 0, 28663, 354, 278, 1180), (16, 8, 500, 79, 71, 1232, 2724),
      (16, 16, 0, 28663, 23121, 2, 174), (16, 16, 500, 79, 79, 1224, 1412),
      (16, 32, 0, 28663, 25517, 2, 174), (16, 32, 500, 79, 79, 1224, 1412)]
P2_SLOW = [(20, 8, 0, 458588, 362, 4482, 18916), (20, 16, 0, 458588, 117564, 12, 1280),
           (20, 32, 0, 458588, 408160, 2, 768)]


@pytest.mark.parametrize("w,n,burn,image,nperm,med,mx",
                         P2 + [pytest.param(*r, marks=pytest.mark.slow) for r in P2_SLOW])
def test_probe_P2_exact_dedup(w, n, burn, image, nperm, med, mx):
    res = fp.three_layers(w, 3.99, n, burn)
    # 状态层：无预热时等于像集；有预热时等于预热后的像集（探针的“像集”列）
    assert res["state"]["classes"] == image
    # 第一个状态决定整条轨道，所以字节层和置换层都不会多于状态层
    assert res["byte"]["classes"] <= res["state"]["classes"]
    assert res["perm"]["classes"] == nperm
    assert res["perm"]["seed_median"] == med
    assert res["perm"]["max_size"] == mx


@pytest.mark.slow
def test_probe_P3_joint_key():
    rs = np.linspace(3.9, 4.0, 64)
    inv, cnt, n_r = fp.joint_perm_classes(16, rs, 32)
    st = fp.class_stats(cnt)
    assert st.keys == 4_194_304 and st.classes == 1_614_655
    assert round(st.log2_loss, 2) == 1.38
    assert int((n_r > 1).sum()) == 1590
    assert (st.seed_median, st.seed_p90, st.max_size) == (2, 10, 342)

# ---------------------------------------------------------------- 镜像


def test_mirror_successor_symmetric_w16():
    succ = fp.successor(16, 3.99)
    assert np.array_equal(succ, succ[::-1])


def test_mirror_perm_w16_n32():
    res = fp.three_layers(16, 3.99, 32)
    assert res["perm_mirror"]["shared_fraction"] == 1.0
    # mirror_check.js：大小为 2 的类共 44,024 个种子，全部是镜像对
    succ = fp.successor(16, 3.99)
    inv, cnt = fp.classes(fp.sort_permutation(fp.trajectories(succ, 32)))
    M = 1 << 16
    two = np.flatnonzero(cnt[inv] == 2)
    assert two.size == 44024
    assert np.all(inv[two] == inv[M - 1 - two])

# ---------------------------------------------------------------- 序模式


def test_allowed_patterns_logistic_r4():
    rng = np.random.default_rng(20261110)
    X = fp.orbit_f64(fp.logistic, 4.0, rng.random(200), 5000)
    got = [len(fp.ordinal_patterns(X, L)) for L in (3, 4, 5, 6)]
    assert got == [5, 12, 31, 75]


def test_all_patterns_for_random():
    rng = np.random.default_rng(1)
    assert len(fp.ordinal_patterns(rng.random((50, 2000)), 4)) == 24
