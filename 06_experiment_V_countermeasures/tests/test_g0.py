"""G0 功能与兼容测试（预登记_WP5.md §3 G0 第 1–6 项）。第 7 项见 g0_wp3_check.py。"""
from __future__ import annotations

import json
import math
import os
import sys
import unittest
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import wp5lib as L  # noqa: E402
from wp5lib import wp2lib  # noqa: E402

KEY = bytes(range(32))


def _find(name: str) -> str | None:
    for d in (os.path.join(HERE, "..", "wp2", "records"), os.path.join(HERE, "..", "..", "wp2", "records")):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return None


class T1_RFC8439(unittest.TestCase):
    def test_block_2_3_2(self):
        nonce = (1).to_bytes(4, "little") + bytes.fromhex("000000090000004a00000000")
        from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
        ks = Cipher(algorithms.ChaCha20(KEY, nonce), mode=None).encryptor().update(bytes(64))
        want = bytes.fromhex(
            "10f1e7e4d13b5915500fdd1fa32071c4c7d1f4c733c068030422aa9ac3d46c4e"
            "d2826446079faa0914c2d705d98b02a2b5129cd1de164eb9cbd083e8a2503c4e")
        self.assertEqual(ks, want)

    def test_encrypt_2_4_2(self):
        pt = (b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip "
              b"for the future, sunscreen would be it.")
        nonce = (1).to_bytes(4, "little") + bytes.fromhex("000000000000004a00000000")
        from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
        ct = Cipher(algorithms.ChaCha20(KEY, nonce), mode=None).encryptor().update(pt)
        want = bytes.fromhex(
            "6e2e359a2568f98041ba0728dd0d6981e97e7aec1d4360c20a27afccfd9fae0b"
            "f91b65c5524733ab8f593dabcd62b3571639d624e65152ab8f530c359f0861d8"
            "07ca0dbf500d6a6156a38e088a22b65e52bc514d16ccf806818ce91ab7793736"
            "5af90bbf74a35be6b40b8eedf2785e42874d")
        self.assertEqual(ct, want)


class T2_CFY(unittest.TestCase):
    def test_bijection_inverse_determinism(self):
        for n in (1, 2, 3, 8, 256, 65_536):
            K = 3 if n < 65_536 else 1
            P = L.cfy_perms(20261506, n, K)
            Q = L.cfy_perms(20261506, n, K)
            self.assertTrue(np.array_equal(P, Q), n)
            for row in P:
                self.assertTrue(np.array_equal(np.sort(row), np.arange(n)), n)
                inv = np.empty_like(row)
                inv[row] = np.arange(n)
                self.assertTrue(np.array_equal(inv[row], np.arange(n)), n)

    def test_two_segments_first_equals_single(self):
        P2 = L.cfy_perms(20261505, 64, 4, segments=2)
        P1 = L.cfy_perms(20261505, 64, 4)
        self.assertTrue(np.array_equal(P2[0], P1))
        self.assertFalse(np.array_equal(P2[0], P2[1]))

    def test_scalar_matches_vector(self):
        n = 300
        raw = L.keystream(L.cfy_key(20261506, 0), 8 * (n - 1))
        words = [int.from_bytes(raw[8 * i:8 * i + 8], "little") for i in range(n - 1)]
        self.assertEqual(L.fy_scalar(words, n), L.cfy_perms(20261506, n, 1)[0].tolist())

    def test_rejection_variant_is_permutation_and_differs_in_definition(self):
        n = 300
        raw = L.keystream(L.cfy_key(20261506, 0), 16 * n)
        words = [int.from_bytes(raw[8 * i:8 * i + 8], "little") for i in range(2 * n)]
        a = L.fy_scalar_rejection(words, n)
        self.assertEqual(sorted(a), list(range(n)))


class T3_WP2Compat(unittest.TestCase):
    def test_same_as_wp2(self):
        P5 = L.cfy_perms(20261201, 256, 100, prefix="WP2")
        P2 = wp2lib.chacha_perms(20261201, 256, 100)
        self.assertTrue(np.array_equal(P5, P2))


class T4_Uniform(unittest.TestCase):
    def test_n4_chi2(self):
        N = 240_000
        P = L.cfy_perms(20261506, 4, N, prefix="WP5/G0uniform")
        c = Counter(map(tuple, P.tolist()))
        self.assertEqual(len(c), 24)
        e = N / 24
        chi2 = sum((v - e) ** 2 / e for v in c.values())
        # 23 自由度，p = 0.001 的临界值 49.73
        self.assertLess(chi2, 49.73, chi2)


class T5_Patches(unittest.TestCase):
    def test_lowdec_hand(self):
        x = np.array([0.123456789, 0.5, 0.987654321])
        self.assertTrue(np.allclose(L.lowdec(x, 1), [0.23456789, 0.0, 0.87654321]))
        self.assertTrue(np.allclose(L.lowdec(x, 4), [0.56789, 0.0, 0.54321], atol=1e-9))
        self.assertTrue(np.allclose(L.lowdec(np.array([0.25]), 2), [0.0]))

    def test_lowdec_k12_has_ties(self):
        x0, r, z0, K32 = L.g1_inputs(4096, K=20, group=7)
        Y = L.sort_values("lowdec", 12, x0, r, 4096)
        self.assertTrue(L.has_ties(Y).any())

    def test_xor_hand(self):
        x = np.array([[0.5, 0.25, 0.75]])
        q = L.quant32(x)
        self.assertEqual(q.tolist(), [[2 ** 31, 2 ** 30, 3 * 2 ** 30]])
        self.assertEqual((q ^ np.uint64(2 ** 31)).tolist(), [[0, 3 * 2 ** 30, 2 ** 30]])

    def test_compose_and_sum_hand(self):
        x0, r = np.array([0.3]), np.array([3.99])
        y = L.sort_values("compose", None, x0, r, 2, burn=0)
        l1 = 3.99 * 0.3 * 0.7
        t1 = l1 / 0.4 if l1 < 0.4 else (1 - l1) / 0.6
        self.assertEqual(y[0, 0], t1)
        z0 = np.array([0.2])
        s = L.sort_values("sum", None, x0, r, 1, burn=0, z0=z0)
        self.assertEqual(s[0, 0], math.fmod(3.99 * 0.3 * 0.7 + 0.5, 1.0))

    def test_next_segment_continues(self):
        x0, r, z0, K32 = L.g1_inputs(16, K=5, group=11)
        both = L.sort_values("xorstream", None, x0, r, 32, burn=100, z0=z0)
        a = L.sort_values("xorstream", None, x0, r, 16, burn=100, z0=z0)
        b = L.sort_values("xorstream", None, x0, r, 16, burn=100, z0=z0, t0=16)
        self.assertTrue(np.array_equal(both, np.concatenate([a, b], axis=1)))

    def test_burn_group_overrides(self):
        x0, r, _, _ = L.g1_inputs(64, K=5)
        self.assertTrue(np.array_equal(L.sort_values("burn", 1000, x0, r, 64),
                                       L.sort_values("base", None, x0, r, 64)))


class T6_BaselineReproducesWP2(unittest.TestCase):
    def test_f1_logistic_n256(self):
        f0, f1 = _find("F0.jsonl"), _find("F1.jsonl")
        if not (f0 and f1):
            self.skipTest("WP2 记录不在本机")
        with open(f0) as fh:
            cal = next(json.loads(l)["result"] for l in fh if json.loads(l)["config"]["n"] == 256)
        with open(f1) as fh:
            rec = next(json.loads(l)["result"] for l in fh
                       if (c := json.loads(l)["config"])["n"] == 256 and c["group"].startswith("logistic"))
        X = wp2lib.chaotic_values(0, 256)
        # 用 WP5 的生成函数按 WP2 的种子重算，应逐位相同
        rng = np.random.default_rng([20261204, 0, 256])
        r = rng.uniform(3.9, 4.0, 2000)
        x0 = rng.random(2000)
        Y = L.sort_values("base", None, x0, r, 256)
        self.assertTrue(np.array_equal(X, Y))
        d = wp2lib.decide(wp2lib.ranks_from_values(Y), cal)
        for k in ("D1", "D2", "D3", "Dstar"):
            self.assertEqual(int(d[k].sum()), round(rec[k]["tpr"] * 2000), k)


if __name__ == "__main__":
    unittest.main(verbosity=2)
