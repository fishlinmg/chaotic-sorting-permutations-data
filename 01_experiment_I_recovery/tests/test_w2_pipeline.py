"""W2 记录管线测试：种子派生、配置哈希、记录写出与汇总。

不起进程池，用一个保序的替身 pool 驱动 run_cell。
"""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import make_tables_w2  # noqa: E402
import run_w2  # noqa: E402


class _InlinePool:
    """代替 mp.Pool：按顺序同步执行，保持 imap 语义。"""

    def imap(self, fn, tasks, chunksize=1):
        return map(fn, tasks)


class TestW2Pipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self._orig = run_w2.RECORDS
        run_w2.RECORDS = self.tmp
        make_tables_w2.RECORDS = self.tmp
        run_w2._worker_init("logistic", 3.99)

    def tearDown(self):
        run_w2.RECORDS = self._orig

    def test_seed_derivation_is_deterministic(self):
        a = run_w2.sample_seed("logistic", 3.99, 64, 7)
        b = run_w2.sample_seed("logistic", 3.99, 64, 7)
        c = run_w2.sample_seed("logistic", 3.99, 64, 8)
        d = run_w2.sample_seed("tent", 0.4, 64, 7)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertNotEqual(a, d)
        self.assertLess(a, 2**63)

    def test_expected_seed_value_is_pinned(self):
        # 固定值：派生规则一旦改动，这个测试会失败
        self.assertEqual(run_w2.sample_seed("logistic", 3.99, 64, 0),
                         4149146733390467750)

    def test_run_cell_writes_header_and_rows(self):
        fp = run_w2.code_fingerprint()
        prereg, amd = run_w2.prereg_digest()
        run_w2.run_cell("logistic", 3.99, 16, 3, fp, prereg, amd, _InlinePool())

        path = self.tmp / "logistic_3.99_n16.jsonl"
        lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(lines[0]["kind"], "header")
        self.assertEqual(lines[0]["samples"], 3)
        rows = [x for x in lines if "i" in x]
        self.assertEqual([r["i"] for r in rows], [0, 1, 2])
        for r in rows:
            for key in ("m1", "m2", "exact", "flips", "k_perm", "seed"):
                self.assertIn(key, r)

    def test_skip_when_complete(self):
        fp = run_w2.code_fingerprint()
        prereg, amd = run_w2.prereg_digest()
        run_w2.run_cell("logistic", 3.99, 16, 2, fp, prereg, amd, _InlinePool())
        n_before = len(self.tmp.joinpath("logistic_3.99_n16.jsonl").read_text(
            encoding="utf-8").splitlines())
        run_w2.run_cell("logistic", 3.99, 16, 2, fp, prereg, amd, _InlinePool())
        n_after = len(self.tmp.joinpath("logistic_3.99_n16.jsonl").read_text(
            encoding="utf-8").splitlines())
        self.assertEqual(n_before, n_after)

    def test_tables_read_records(self):
        fp = run_w2.code_fingerprint()
        prereg, amd = run_w2.prereg_digest()
        run_w2.run_cell("logistic", 3.99, 16, 2, fp, prereg, amd, _InlinePool())
        cells = make_tables_w2.load_cells()
        self.assertEqual(len(cells), 1)
        s = make_tables_w2.summarize(cells[0])
        self.assertEqual(s["n_total"], 2)
        self.assertLessEqual(s["m1"], s["n_total"])


if __name__ == "__main__":
    unittest.main()
