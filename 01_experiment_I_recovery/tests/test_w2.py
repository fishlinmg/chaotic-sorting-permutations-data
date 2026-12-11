"""W2 恢复流程测试：符号序列 + 保序二分 + 末位枚举。

标定种子与配置见 wp3/预登记_WP3.md 第 3 节；这里只做流程回归，不是正式结果。
"""
from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import challenger as C  # noqa: E402
import recover as R  # noqa: E402


class TestRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = C.Config(map="logistic", n=64, param=3.99)
        cls.pub = cls.cfg.public()
        cls.q = R.invariant_quantiles(cls.pub)

    def test_itinerary_bisection_is_exact(self):
        rng = np.random.default_rng(11)
        x0 = float(rng.random())
        s = R.symbols_of(x0, 64, self.pub)
        lo, hi = R.bisect_itinerary(s, 64, self.pub)
        self.assertTrue(lo <= x0 <= hi or abs(lo - hi) < 1e-15)

    def test_recovers_permutation(self):
        ok = 0
        for seed in range(5):
            chal, _ = C.generate(seed, self.cfg)
            x, good, _ = R.recover(chal.perm, self.pub, self.q)
            ok += good
        self.assertGreaterEqual(ok, 4)

    def test_downstream_permutation(self):
        chal, sealed = C.generate(0, self.cfg)
        x, good, _ = R.recover(chal.perm, self.pub, self.q)
        self.assertTrue(good)
        vals = np.empty(64)
        v = x
        for _ in range(64):
            v = float(C.step_binary64(v, "logistic", 3.99))
        for i in range(64):
            vals[i] = v
            v = float(C.step_binary64(v, "logistic", 3.99))
        self.assertTrue(np.array_equal(np.argsort(vals, kind="stable"), sealed.next_perm))

    def test_ranks_of_roundtrip(self):
        perm = np.array([3, 0, 2, 1])
        self.assertTrue(np.array_equal(R.ranks_of(perm), np.array([1, 3, 2, 0])))


if __name__ == "__main__":
    unittest.main()
