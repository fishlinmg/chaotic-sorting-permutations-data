"""跑批脚本的一致性测试：判决与 WP2 相同、G2 挑战者与 WP3 语义一致、G3 标量版与向量版一致。"""
from __future__ import annotations

import json
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import wp5lib as L  # noqa: E402
import run_g1  # noqa: E402
import run_g2  # noqa: E402
import run_g3  # noqa: E402
from wp5lib import wp2lib  # noqa: E402


class TestG1(unittest.TestCase):
    def test_decisions_equal_wp2_decide(self):
        cal = run_g1.thresholds()[256]
        x0, r, z0, K32 = L.g1_inputs(256, 200, 6)
        R = wp2lib.ranks_from_values(L.sort_values("lowdec", 8, x0, r, 256, z0=z0, K32=K32))
        mine = run_g1.stats_and_decisions(R, cal)["dec"]
        ref = wp2lib.decide(R, cal)
        for k in ref:
            self.assertTrue(np.array_equal(mine[k], ref[k]), k)


class TestG2(unittest.TestCase):
    def test_b0_and_h1_match_wp3_orbit(self):
        for group, burn in (("B0", 0), ("H1_b100", 100), ("H1_b1000", 1000)):
            x0, _ = run_g2.sample_inputs(group, 32, 500)
            perm, sealed, ties = run_g2.challenge(group, 32, 7)
            first = run_g2.C.orbit_binary64(float(x0[7]), 32, burn, "logistic", 3.99)
            second = run_g2.C.orbit_binary64(float(first[-1]), 32, 0, "logistic", 3.99)
            self.assertTrue(np.array_equal(perm, run_g2.C.sort_permutation(first)), group)
            self.assertTrue(np.array_equal(sealed.next_perm, run_g2.C.sort_permutation(second)), group)
            self.assertEqual(sealed.first_obs, float(first[0]))

    def test_paired_x0(self):
        a, _ = run_g2.sample_inputs("B0", 64, 500)
        b, _ = run_g2.sample_inputs("H4a", 64, 250)
        self.assertTrue(np.array_equal(a[:250], b))

    def test_cfy_segments(self):
        perm, sealed, _ = run_g2.challenge("CFY", 32, 3)
        P = L.cfy_perms(20261505, 32, 1, start=3, prefix="WP5/G2/n32", segments=2)
        self.assertTrue(np.array_equal(perm, P[0][0]))
        self.assertTrue(np.array_equal(sealed.next_perm, P[1][0]))

    def test_b0_recovery_smoke(self):
        run_g2._init()
        rec = run_g2.run_sample(("B0", 64, 0))
        self.assertIn("m1", rec)
        self.assertIsInstance(rec["m1"], bool)
        rec = run_g2.run_sample(("H4a", 32, 0))
        self.assertIsNone(rec["m1"])


class TestG3(unittest.TestCase):
    def test_scalar_equals_vector(self):
        n = 2048
        inp = run_g3.inputs(n)
        x0, z0 = np.array([inp["x0"]]), np.array([inp["z0"]])
        r = np.array([3.99])
        K32 = np.array([inp["K"]], dtype=np.uint64)
        cases = {"B0": ("base", None), "H1_b10000": ("burn", 10_000), "H2_k8": ("lowdec", 8),
                 "H3a": ("compose", None), "H3b": ("sum", None), "H4a": ("xorconst", None),
                 "H4b": ("xorstream", None)}
        for obj, (kind, param) in cases.items():
            _, P = run_g3.run_once(obj, n, inp)
            Y = L.sort_values(kind, param, x0, r, n, z0=z0, K32=K32)[0]
            self.assertTrue(np.array_equal(P, np.argsort(Y, kind="stable")), obj)

    def test_cfy_scalar_equals_vector(self):
        n = 1000
        _, P = run_g3.run_once("CFY", n, run_g3.inputs(n))
        key_perm = L.fy_from_words(
            np.frombuffer(L.keystream(L.cfy_key(run_g3.SEED, n), 8 * (n - 1)), dtype="<u8")[None, :], n)[0]
        self.assertTrue(np.array_equal(P, key_perm))
        _, Pr = run_g3.run_once("CFY_rej", n, run_g3.inputs(n))
        self.assertEqual(sorted(Pr.tolist()), list(range(n)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
