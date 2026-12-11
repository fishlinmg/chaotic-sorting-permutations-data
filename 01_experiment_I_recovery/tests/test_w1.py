"""W1 对表回归：WP3 复算的置换层统计必须与 WP1 的 E2 表逐格一致。

参考值取自 WP1 的 tables/WP1_表格.md（E2 段，2026-11-12，提交 aecdcca 起）。
"""
from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from run_w1 import cell, compare, parse_expected  # noqa: E402
import tempfile  # noqa: E402

# (w, n): (C_perm, 去镜像损失, 候选中位数, 候选 90%, 最大类)
REFERENCE = {
    (12, 2): (2, 10.00, 1027, 1027, 1027),
    (12, 8): (336, 2.61, 9, 22, 37),
    (12, 12): (1471, 0.48, 1, 5, 28),
    (12, 16): (1569, 0.38, 1, 5, 28),
    (12, 32): (1651, 0.31, 1, 4, 28),
    (16, 2): (2, 14.00, 16425, 16425, 16425),
    (16, 8): (354, 6.53, 139, 350, 590),
    (16, 12): (6663, 2.30, 7, 21, 185),
    (16, 16): (23121, 0.50, 1, 6, 87),
    (16, 32): (25517, 0.36, 1, 5, 87),
}


class TestW1Reconcile(unittest.TestCase):
    def test_cells_match_wp1(self):
        for (w, n), exp in REFERENCE.items():
            with self.subTest(w=w, n=n):
                c = cell(w, n)
                self.assertEqual(c["C_perm"], exp[0])
                self.assertAlmostEqual(c["loss_mod_mirror"], exp[1], places=2)
                self.assertEqual(c["seed_median"], exp[2])
                self.assertEqual(c["seed_p90"], exp[3])
                self.assertEqual(c["max_class"], exp[4])


SAMPLE = """# 表

## E2 n 扫描（置换层，去镜像）

| w | n | C_perm | 去镜像损失 | 候选中位数 | 候选 90% | 最大类 |
|---|---|---|---|---|---|---|
| 12 | 2 | 2 | 10 | 1,027 | 1,027 | 1,027 |

## E3 短置换

| 5,040 | 1 | 2 | 3 |
"""


class TestW1Parsing(unittest.TestCase):
    def _write(self, text: str) -> str:
        fh = tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8")
        fh.write(text)
        fh.close()
        return fh.name

    def test_only_e2_section_is_parsed(self):
        got = parse_expected(self._write(SAMPLE))
        self.assertEqual(list(got), [(12, 2)])
        self.assertEqual(got[(12, 2)][2], 1027)

    def test_missing_reference_cell_fails(self):
        path = self._write(SAMPLE)
        # 请求 (12, 2) 与 (12, 3)，后者没有参考值
        self.assertEqual(compare(path, [12], 2, 3), 1)
        # 只请求已有的一格才通过
        self.assertEqual(compare(path, [12], 2, 2), 0)


if __name__ == "__main__":
    unittest.main()
