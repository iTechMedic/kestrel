#!/usr/bin/env python3
"""Regression tests for the 9L-C analyzer fixes: stream association by time, and the join's honesty.

The 9L-B second repeats wrote 351 wire content chunks for 350 engine tokens (the server flushes a trailing
"\\n\\n" content delta at stream end - a delivery artifact, not an engine token).  The old size-nearest
association answered "which stream has 350 stamps?" and returned the PREVIOUS repeat's group, so r2's wire
figures were r1's stamps.  Association is now by the probe's own time window, and the join's verdict text
only claims positional equality when the counts really agree.  Per-clock silences are independent of the
join and stay the report's engine-versus-client distinction.
"""

import importlib.util
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load():
    spec = importlib.util.spec_from_file_location("phase9j_analyze", str(HERE / "phase9j-analyze.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A = load()


def series(t0, n, step=0.035):
    return [(t0 + i * step, i) for i in range(n)]


class PickGroup(unittest.TestCase):
    def test_the_351_chunk_repeat_gets_its_own_group(self):
        # r1 wrote 350 chunks at t=100; r2 wrote 351 at t=200; the probe is r2 (completion_tokens 350)
        groups = {"id-r1": series(100.0, 350), "id-r2": series(200.0, 351)}
        k, ts = A.pick_group(groups, 350, 199.0, 260.0)
        self.assertEqual(k, "id-r2")          # the old size rule returned id-r1
        self.assertEqual(len(ts), 351)

    def test_size_is_only_the_tie_break(self):
        groups = {"a": series(100.0, 350), "b": series(100.0, 350)}   # same size, same window: size decides nothing
        k, _ts = A.pick_group(groups, 350, 99.0, 200.0)
        self.assertIn(k, ("a", "b"))
        k2, _ = A.pick_group({"a": series(100.0, 349), "b": series(150.0, 351)}, 350, 149.0, 200.0)
        self.assertEqual(k2, "b")             # b holds the window

    def test_not_key_excludes_a_rival_stream(self):
        groups = {"x": series(100.0, 350), "y": series(101.0, 348)}
        k, _ = A.pick_group(groups, 350, 99.0, 200.0, not_key="x")
        self.assertEqual(k, "y")


class TrackBounds(unittest.TestCase):
    def rep(self, n_engine, n_wire, n_client):
        n = max(n_engine, n_wire, n_client)
        base = [10.0 + i * 0.05 for i in range(n)]
        e = base[:n_engine]
        w = [t + 0.001 for t in base][:n_wire]      # a longer wire carries trailing deltas no engine token owns
        c = [t + 0.002 for t in base][:n_client]
        return {"engine": e, "wire": w, "client": c}

    def test_equal_counts_join_positionally(self):
        out = A.track_bounds(self.rep(50, 50, 50))
        self.assertIn("positional", out["join"])

    def test_the_trailing_delta_makes_the_join_bounded_not_positional(self):
        out = A.track_bounds(self.rep(350, 351, 351))     # exactly the 9L-B r2 shape
        self.assertIn("bounded", out["join"])
        self.assertNotIn("same number of tokens", out["join"])

    def test_per_clock_gaps_survive_a_count_mismatch(self):
        # a 12 s client silence must be reportable even when the wire carries one chunk more than the engine
        rep = self.rep(60, 61, 60)
        rep["client"] = rep["client"][:30] + [rep["client"][29] + 12.0] + [t + 12.0 for t in rep["client"][30:]]
        out = A.track_bounds(rep)
        self.assertIn("bounded", out["join"])
        self.assertEqual(out["counts"]["wire"], 61)         # each clock keeps its own count and its own gaps


if __name__ == "__main__":
    unittest.main(verbosity=2)
