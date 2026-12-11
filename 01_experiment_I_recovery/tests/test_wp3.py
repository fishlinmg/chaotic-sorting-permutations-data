"""WP3 骨架测试：置换、确定性、定点恢复、镜像等价、隔离规则。

运行：python -m unittest discover -s wp3/tests -v
"""
from __future__ import annotations

import inspect
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import attacker  # noqa: E402
import challenger  # noqa: E402
import score  # noqa: E402
from challenger import Config, emit_byte, sort_permutation, successors  # noqa: E402


class TestChallenger(unittest.TestCase):
    def test_permutation_is_valid(self):
        cfg = Config(map="logistic", n=32, w=12, param=3.99)
        chal, sealed = challenger.generate(1, cfg)
        self.assertEqual(chal.perm.shape, (32,))
        self.assertTrue(np.array_equal(np.sort(chal.perm), np.arange(32)))
        self.assertEqual(sealed.next_perm.shape, (32,))
        self.assertEqual(sealed.next_bytes.shape, (32,))

    def test_deterministic(self):
        cfg = Config(map="logistic", n=32, w=12, param=3.99)
        a, _ = challenger.generate(7, cfg)
        b, _ = challenger.generate(7, cfg)
        self.assertTrue(np.array_equal(a.perm, b.perm))

    def test_sawtooth_exact(self):
        w = 12
        succ = successors(w, "sawtooth3", None)
        s = np.arange(1 << w)
        self.assertTrue(np.array_equal(succ, (3 * s + 1) % (1 << w)))

    def test_emit_byte_matches_reference(self):
        w = 12
        states = np.array([0, 1, 1234, (1 << w) - 1])
        ref = np.array([((2 * int(v) + 1) * 10**14 // (1 << (w + 1))) % 256 for v in states],
                       dtype=np.uint8)
        self.assertTrue(np.array_equal(emit_byte(states, w), ref))

    def test_mirror_symmetry(self):
        w = 12
        succ = successors(w, "logistic", 3.99)
        M = 1 << w
        s = np.arange(M)
        # f(1−x) = f(x)：镜像状态在第一步后汇合，后继必须相同
        self.assertTrue(np.array_equal(succ[M - 1 - s], succ[s]))


class TestAttacker(unittest.TestCase):
    def test_recovers_truth(self):
        cfg = Config(map="logistic", n=32, w=12, param=3.99)
        chal, sealed = challenger.generate(3, cfg)
        cands = attacker.candidates_fixed_point(chal.perm, chal.config)
        self.assertIn(sealed.state, cands.tolist())

    def test_mirror_in_candidates(self):
        cfg = Config(map="logistic", n=32, w=12, param=3.99)
        chal, sealed = challenger.generate(4, cfg)
        cands = attacker.candidates_fixed_point(chal.perm, chal.config)
        M = 1 << 12
        self.assertIn(M - 1 - sealed.state, cands.tolist())

    def test_param_unknown_requires_grid(self):
        cfg = Config(map="logistic", n=32, w=12, param=3.99, param_public=False)
        chal, _ = challenger.generate(5, cfg)
        with self.assertRaises(ValueError):
            attacker.candidates_fixed_point(chal.perm, chal.config)


class TestIsolation(unittest.TestCase):
    def test_attacker_signature_has_no_truth(self):
        for name in ("candidates_fixed_point", "candidates_over_grid"):
            params = inspect.signature(getattr(attacker, name)).parameters
            self.assertNotIn("sealed", params)
            self.assertNotIn("truth", params)

    def test_attacker_does_not_import_score(self):
        src = pathlib.Path(attacker.__file__).read_text(encoding="utf-8")
        self.assertNotIn("import score", src)
        self.assertNotIn("from score", src)


class TestScore(unittest.TestCase):
    def test_contains_truth_and_downstream(self):
        cfg = Config(map="logistic", n=32, w=12, param=3.99)
        chal, sealed = challenger.generate(9, cfg)
        cands = attacker.candidates_fixed_point(chal.perm, chal.config)
        res = score.score_fixed_point(cands, sealed)
        self.assertTrue(res["contains_truth"])
        # 单候选、不择优：用真值算连续步数
        self.assertEqual(score.downstream_steps(sealed.state, chal.config, sealed, "perm"), 32)
        best = score.downstream_steps_best(cands, chal.config, sealed, "perm")
        self.assertEqual(best["best_upper_bound"], 32)
        self.assertEqual(best["n_candidates"], int(cands.size))

    def test_leading_run_stops_at_first_mismatch(self):
        cfg = Config(map="logistic", n=16, w=12, param=3.99)
        chal, sealed = challenger.generate(2, cfg)
        bad_bytes = sealed.next_bytes.copy()
        bad_bytes[5] ^= 0xFF
        broken = challenger.Sealed(state=sealed.state, first_obs=sealed.first_obs,
                                   map=sealed.map, param=sealed.param,
                                   next_perm=sealed.next_perm, next_bytes=bad_bytes)
        self.assertEqual(score.downstream_steps(sealed.state, chal.config, broken, "bytes"), 5)

    def test_binary64_downstream_reaches_full_length(self):
        cfg = challenger.Config(map="logistic", n=16, param=3.99)
        chal, sealed = challenger.generate(0, cfg)
        # 用真值算：置换材料应当整段一致，M3 = n
        self.assertEqual(
            score.downstream_steps(sealed.first_obs, chal.config, sealed, "perm"), 16)

    def test_wilson_range(self):
        lo, hi = score.wilson(9, 10)
        self.assertTrue(0.0 <= lo < 0.9 < hi <= 1.0)


if __name__ == "__main__":
    unittest.main()
