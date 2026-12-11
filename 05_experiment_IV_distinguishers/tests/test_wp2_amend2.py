import numpy as np
import wp2lib as w


def test_chaotic_chunks_equal_unchunked():
    for g in (0, 7, 20):
        a = w.chaotic_values(g, 40, K=37, seed=5)
        b = np.concatenate(list(w.chaotic_value_chunks(g, 40, K=37, seed=5, chunk=10)))
        assert np.array_equal(a, b)


def test_calibrate_chunked_equals_calibrate():
    a = w.calibrate(64, K=700, seed=9)
    b = w.calibrate_chunked(64, K=700, seed=9, chunk=150)
    assert a["tau"] == b["tau"] and np.allclose(a["d3_expected"], b["d3_expected"], rtol=0, atol=1e-12)


def test_decide_chunks_equals_decide():
    cal = w.calibrate(48, K=500, seed=3)
    R = w.ranks_from_perm(w.chacha_perms(4, 48, 230))
    a = w.decide(R, cal)
    b = w.decide_chunks(w.perm_rank_chunks(4, 48, 230, chunk=70), cal)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_branch_counts_known():
    assert w.branch_count("sawtooth", 7.0, grid=1 << 16) == 7
    assert w.branch_count("chebyshev", 5.0, grid=1 << 16) == 5
    assert w.branch_count("lsem", 2.0, grid=1 << 20) >= 2


def test_L_cap_for_long_n():
    assert w.L_of(5040) == 6 and w.L_of(65536) == 6
