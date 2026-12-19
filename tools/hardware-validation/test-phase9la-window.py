#!/usr/bin/env python3
"""Regression tests for 9L-B review point 1: the two honest window rates.

`tok_s_full_window` charges leading and trailing starvation to the rate (tokens_in_window / window_s);
`tok_s_active_span` is the old first-to-last figure, which stays duplicated under the historical key
`tok_s_in_window` so 9D-9L-A evidence files remain readable.  These tests pin the arithmetic on synthetic
clocks, including the shapes a starved slot actually produces: an empty window, a single token, sparse
bursts, and long leading/trailing silences.
"""

import importlib.util
import math
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_probe():
    spec = importlib.util.spec_from_file_location("phase9la_hold", str(HERE / "phase9la-hold.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = load_probe()


class WindowMetrics(unittest.TestCase):
    def test_zero_tokens_is_a_measurement_not_a_gap(self):
        stamps = [0.0, 100.0]                       # tokens only outside the window
        w = P.window_metrics(stamps, 10.0, 90.0)
        self.assertEqual(w["tokens_in_window"], 0)
        self.assertEqual(w["tok_s_full_window"], 0.0)
        self.assertIsNone(w["active_span_s"])
        self.assertEqual(w["longest_silence_ms"], 80000.0)   # the 10..90 silence, clipped to the window

    def test_one_token(self):
        w = P.window_metrics([5.0, 75.0], 0.0, 50.0)
        self.assertEqual(w["tokens_in_window"], 1)
        self.assertEqual(w["tok_s_full_window"], 0.02)       # 1 / 50 s
        self.assertIsNone(w["active_span_s"])                # no span from a single token

    def test_sparse_burst_separates_the_two_rates(self):
        # six tokens in a 0.5 s burst in the middle of the clock, window over the burst plus its edges
        stamps = [10.0] + [50.0 + 0.1 * k for k in range(6)] + [90.0]
        w = P.window_metrics(stamps, 0.0, 100.0)
        self.assertEqual(w["tokens_in_window"], 8)
        self.assertAlmostEqual(w["tok_s_full_window"], 0.08, places=3)
        self.assertEqual(w["longest_silence_ms"], 40000.0)   # the 10..50 gap, clipped to the window
        burst = P.window_metrics(stamps, 49.0, 51.0)
        self.assertEqual(burst["tokens_in_window"], 6)
        self.assertAlmostEqual(burst["tok_s_full_window"], 3.0, places=3)
        self.assertAlmostEqual(burst["active_span_s"], 0.5, places=2)

    def test_long_leading_and_trailing_silence_are_charged(self):
        # tokens answer between 40 and 60; the window 20..80 makes both edges pure starvation
        stamps = [10.0] + [40.0 + 4.0 * k for k in range(6)] + [95.0]
        w = P.window_metrics(stamps, 20.0, 80.0)
        self.assertEqual(w["tokens_in_window"], 6)
        self.assertAlmostEqual(w["tok_s_full_window"], 0.1, places=3)      # 6 / 60 s
        self.assertAlmostEqual(w["active_span_s"], 20.0, places=2)
        self.assertEqual(w["longest_silence_ms"], 20000.0)   # leading 20..40 == trailing 60..80

    def test_silence_outside_the_window_is_not_charged(self):
        # the request idled 0..40 but the window only covers the answering stretch
        stamps = [10.0, 40.0, 44.0, 48.0, 52.0, 56.0, 60.0]
        w = P.window_metrics(stamps, 40.0, 60.0)
        self.assertEqual(w["tokens_in_window"], 6)
        self.assertEqual(w["longest_silence_ms"], 4000.0)    # the largest in-window gap, not the 0..40 idle

    def test_zero_length_window_reports_none_rates(self):
        w = P.window_metrics([1.0, 2.0], 5.0, 5.0)
        self.assertIsNone(w["tok_s_full_window"])
        self.assertIsNone(w["silence_pct_of_window"])
        self.assertEqual(w["tokens_in_window"], 0)

    def test_la_b_1_reproduction(self):
        # LA-B-1 repeat 1: 12 tokens in a 40.68 s window whose in-window tokens spanned ~21 s; the review's
        # full-window figure is 12/40.68 = 0.295 against the historical ~0.47 active-span rate.
        stamps = [5.0] + [23.3 + 1.95 * k for k in range(12)] + [60.0]
        w = P.window_metrics(stamps, 17.3, 17.3 + 40.68)
        self.assertEqual(w["tokens_in_window"], 12)
        self.assertAlmostEqual(w["tok_s_full_window"], 12 / 40.68, places=3)
        self.assertLess(w["tok_s_full_window"], 0.31)
        self.assertGreater(w["active_span_s"], 20.0)         # the active-span rate would read ~2× higher


class ItlStatsCarriesBoth(unittest.TestCase):
    def setUp(self):
        P.RUN.clear()

    def tearDown(self):
        P.RUN.clear()

    def test_dense_window_keeps_the_historical_key_equal_to_the_active_span(self):
        arr = [float(k) for k in range(50)]                  # one token per second
        P.RUN["dec"] = {"arrivals": arr}
        w = P.itl_stats({"tag": "dec", "completion_tokens": 50}, 10.0, 20.0)["during_other_prefill"]
        self.assertEqual(w["tokens_in_window"], 11)
        self.assertIn("tok_s_active_span", w)
        self.assertEqual(w["tok_s_in_window"], w["tok_s_active_span"])     # historical key, same value
        self.assertAlmostEqual(w["tok_s_full_window"], 11 / 10.0, places=2)

    def test_starved_window_still_reports_the_full_window_rate(self):
        arr = [0.0, 30.0, 60.0, 90.0, 120.0, 150.0]          # nothing between 10 and 25
        P.RUN["dec"] = {"arrivals": arr}
        w = P.itl_stats({"tag": "dec", "completion_tokens": 6}, 10.0, 25.0)["during_other_prefill"]
        self.assertEqual(w["tokens_in_window"], 0)
        self.assertEqual(w["tok_s_full_window"], 0.0)
        self.assertNotIn("tok_s_active_span", w)
        self.assertIn("note", w)                             # the old starvation note survives


if __name__ == "__main__":
    unittest.main(verbosity=2)
