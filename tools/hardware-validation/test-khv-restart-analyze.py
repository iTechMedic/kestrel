#!/usr/bin/env python3
"""CPU tests for `khv-restart-analyze.py`: the statistics and the classification it reports.

    python3 tools/hardware-validation/test-khv-restart-analyze.py

The probe's whole value is that "the two repeats of an item disagreed" gets sorted into *inside one process* or
*across processes*, and that a proportion is quoted with an interval honest about n.  A test corpus is built in two
shapes — one where every start agrees with itself and disagrees with another start (process-level), one where the two
repeats disagree inside every start (request-level) — and the classifier must tell them apart, because those two
findings mean different things for the engine.
"""

import importlib.util
import math
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = HERE / "khv-restart-analyze.py"


def load_tool():
    spec = importlib.util.spec_from_file_location("khv_restart_analyze", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T = load_tool()


class Stats(unittest.TestCase):
    def test_wilson_interval_brackets_the_proportion_and_degrades_with_small_n(self):
        lo, hi = T.wilson(50, 100)
        self.assertLessEqual(lo, 0.5)
        self.assertGreaterEqual(hi, 0.5)
        self.assertLess(hi - lo, 0.2)                    # 50/100 is 0.5 +/- 0.096: the standard width
        wide_lo, wide_hi = T.wilson(1, 2)
        self.assertLess(wide_hi - wide_lo, 1.0)
        self.assertGreater(wide_hi - wide_lo, hi - lo, "a quarter of the data must not look more certain")
        lo0, hi0 = T.wilson(0, 0)
        self.assertTrue(math.isnan(lo0) and math.isnan(hi0), "no observations must not print as a percentage")

    def test_fisher_exact_flags_separated_tables_and_not_identical_ones(self):
        self.assertGreater(T.fisher_two_sided(10, 10, 10, 10), 0.9)
        self.assertLess(T.fisher_two_sided(20, 0, 0, 20), 1e-6)
        self.assertLess(T.fisher_two_sided(18, 2, 2, 18), 0.001)
        self.assertEqual(T.fisher_two_sided(0, 0, 0, 0), 1.0, "no data is not evidence")

    def test_first_diff_reports_the_position_not_a_boolean(self):
        self.assertEqual(T.first_diff("same", "same"), -1)
        self.assertEqual(T.first_diff("xabc", "yabc"), 0)
        self.assertEqual(T.first_diff("abc", "abcde"), 3, "a prefix diverges where the shorter one ends")


class ProbeClassification(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="khv-restart-"))
        self.ids = ["a-01", "b-02", "c-03"]

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def start(self, index, texts):
        d = self.dir / ("start%d" % index)
        d.mkdir(parents=True)
        rows = []
        for position, item in enumerate(self.ids):
            for rep in (1, 2):
                text = texts[item][rep - 1]
                rows.append({"id": item, "category": "reasoning", "position": position, "rep": rep,
                             "start_index": index, "input_ids_sha256": "in-" + item, "input_tokens": 5,
                             "output_ids_sha256": text, "output_ids": [len(text)], "answer": text,
                             "answer_sha256": text, "prompt_tokens": 5, "reused": rep * 10, "prompt_ms": 100.0,
                             "decode_ms": 200.0, "produced": 3, "finish": "stop", "draft_accepted": 1,
                             "draft_offered": 2, "wall_s": 0.1, "truncated": False})
        (d / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        (d / "start-summary.json").write_text(json.dumps({"start_index": index, "identity": {"sha256": "e" * 64},
                                                          "route_setting": "0", "p2p": "unset"}), encoding="utf-8")
        return d

    @staticmethod
    def row(out, item):
        """The report's table line for one item: that is where the classification of that item lives."""
        return next(line for line in out.splitlines() if line.startswith("| `%s`" % item))

    def run_probe(self, starts):
        proc = subprocess.run([sys.executable, str(TOOL), "probe", "--runs", ",".join(str(s) for s in starts)],
                              capture_output=True, text=True, cwd=str(HERE.parent.parent))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        return proc.stdout + proc.stderr

    def test_repeats_that_agree_inside_a_start_but_differ_between_starts_are_process_level(self):
        one = self.start(1, {"a-01": ["A", "A"], "b-02": ["B", "B"], "c-03": ["C", "C"]})
        two = self.start(2, {"a-01": ["Z", "Z"], "b-02": ["B", "B"], "c-03": ["C", "C"]})
        out = self.run_probe([one, two])
        self.assertNotIn("request-level", out)
        self.assertIn("process-level", self.row(out, "a-01"))
        self.assertIn("all identical", self.row(out, "b-02"))
        self.assertIn("p =", out)
        self.assertIn("reproduced the session", out)

    def test_repeats_that_disagree_inside_every_start_are_request_level(self):
        one = self.start(1, {"a-01": ["A", "A2"], "b-02": ["B", "B"], "c-03": ["C", "C"]})
        two = self.start(2, {"a-01": ["A", "A2"], "b-02": ["B", "B"], "c-03": ["C", "C"]})
        out = self.run_probe([one, two])
        self.assertIn("request-level", self.row(out, "a-01"))
        self.assertNotIn("process-level", out)
        self.assertIn("all identical", self.row(out, "c-03"))
        self.assertIn("At least two starts reproduced the session byte-for-byte", out)

    def test_a_prompt_that_renders_differently_is_named_not_silently_scored(self):
        one = self.start(1, {"a-01": ["A", "A"], "b-02": ["B", "B"], "c-03": ["C", "C"]})
        two = self.start(2, {"a-01": ["A", "A"], "b-02": ["B", "B"], "c-03": ["C", "C"]})
        rows = [json.loads(l) for l in (two / "probe.jsonl").read_text().splitlines()]
        rows[0]["input_ids_sha256"] = "different"
        (two / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        out = self.run_probe([one, two])
        self.assertIn("these did not: a-01", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
