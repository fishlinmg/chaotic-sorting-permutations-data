import importlib.util, os
import numpy as np
import wp2lib as w

A01 = os.path.join(os.path.dirname(__file__), "..", "..", "C方向_文献", "论文", "A01_Alfarajat2026_FiniteStateAudit",
                   "zenodo_v3", "paper2-finite-state-audit", "code", "maps_all.py")


def test_new_maps_match_a01_implementation():
    if not os.path.exists(A01):
        return                                # 打包环境里没有 A01 归档时跳过
    spec = importlib.util.spec_from_file_location("a01maps", A01)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    rng = np.random.default_rng(0)
    x, y, z = rng.random(5000), rng.random(5000), rng.random(5000)
    pairs = [(w.ece_logistic([x]), m.step_ece_lg([x])), (w.ece_sine([x]), m.step_ece_sn([x])),
             (w.lpwlcm([x]), m.step_lpwlcm([x])), (w.ccc_2d([x, y]), m.step_ccc_2d([x, y])),
             (w.logistic_3d([x, y, z]), m.step_logistic_3d([x, y, z]))]
    for ours, theirs in pairs:
        for a, b in zip(ours, theirs):
            assert np.array_equal(a, b)


def test_new_chunks_shape_and_determinism():
    a = np.concatenate(list(w.new_value_chunks(3, 64, K=30, seed=1, chunk=7)))
    b = np.concatenate(list(w.new_value_chunks(3, 64, K=30, seed=1, chunk=30)))
    assert a.shape == (30, 64) and np.array_equal(a, b)
