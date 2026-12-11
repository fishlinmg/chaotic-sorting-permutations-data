"""E1 功能测试（预登记_E1.md §8）。只测实现，不看任何合并率。"""
from __future__ import annotations

import os
import random
import sys
import unittest
from fractions import Fraction as F

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", "wp3")))
import e1lib as E  # noqa: E402
import challenger as C  # noqa: E402


class RoundP(unittest.TestCase):
    def test_p53_equals_native_for_every_map(self):
        rnd = random.Random(7)
        for name, param in E.MAPS:
            emu = E.Arith(name, param, 53)
            emu.native = False                      # 强制走有理数路径
            emu.param = None if param is None else E.round_p(F(param), 53)
            if name == "tent":
                emu.one_minus_param = E.round_p(1 - emu.param, 53)
            nat = E.Arith(name, param, 53)
            for _ in range(5000):
                x = rnd.random()
                self.assertEqual(F(nat.step(x)), emu.step(F(x)), (name, x))

    def test_native_matches_wp3_step(self):
        rnd = random.Random(8)
        for name, param in E.MAPS:
            nat = E.Arith(name, param, 53)
            for _ in range(2000):
                x = rnd.random()
                self.assertEqual(nat.step(x), float(C.step_binary64(x, name, param)))

    def test_round_basic(self):
        self.assertEqual(E.round_p(F(3, 2), 1), F(2))         # 1.5 -> 2（平局取偶）
        self.assertEqual(E.round_p(F(5, 2), 2), F(2))         # 2.5 -> 2
        self.assertEqual(E.round_p(F(7, 2), 2), F(4))         # 3.5 -> 4
        x = E.round_p(F(1, 3), 24)
        self.assertEqual(x, F(float(np.float32(1 / 3))))       # 与 float32 一致


class MoveK(unittest.TestCase):
    def test_against_nextafter_p53(self):
        rnd = random.Random(9)
        for _ in range(300):
            x = rnd.random()
            for k in (1, 4, 16, 256):
                for sign in (1, -1):
                    y = x
                    for _ in range(k):
                        y = float(np.nextafter(y, 2.0 if sign > 0 else -1.0))
                    m = E.move_k(F(x), k, sign, 53)
                    if 0 < y < 1:
                        self.assertEqual(m, F(y))

    def test_binade_crossing_p24(self):
        f32 = np.float32
        for x0 in (0.5, 0.25, 0.125):
            for sign in (1, -1):
                y = f32(x0)
                for _ in range(40):
                    y = np.nextafter(y, f32(2.0) if sign > 0 else f32(-1.0))
                self.assertEqual(E.move_k(F(x0), 40, sign, 24), F(float(y)))


class FixedPoint(unittest.TestCase):
    def test_w16_all_states_match_successors(self):
        for name, param in E.MAPS:
            succ = C.successors(16, name, param)
            X = E.Fixed(name, param, 16)
            for s in range(1 << 16):
                self.assertEqual(X.step(s), int(succ[s]), (name, s))


class Measure(unittest.TestCase):
    def test_merge_copies_truth_and_measures(self):
        A = E.Arith("logistic", 3.99, 53)
        truth = E.orbit(A.step, 0.3, E.T_MAX)
        nb, j = E.neighbour_orbit(A.step, 0.3, truth)   # 起点相同：第 1 步即相等
        self.assertEqual(j, 1)
        m = E.measure(truth, nb, j, A)
        self.assertTrue(m["obs64"] and m["next64"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
