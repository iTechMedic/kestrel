#!/usr/bin/env python3
"""CPU tests for khv-state-audit.py: the join that maps a logged prefill onto a request record, the fixed class
rule, and the fail-closed paths.  Nothing here touches the engine or a GPU; run it anywhere.

    python3 test-khv-state-audit.py
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib.util

_spec = importlib.util.spec_from_file_location("khv_state_audit",
                                               Path(__file__).resolve().parent / "khv-state-audit.py")
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)

CHUNK_LINE = ("glm prefill: CUDA0 chunk 1/1, {tokens} tokens, wall 3127 ms | the copy lane 21 ms | experts: staged {staged}, "
              "resident {resident} ({rows} rows), prestaged 0, cpu {cpu} ({crows} rows, 806 ms) | plan 6 ms host")
LOG_HEAD = ("glm settings from the environment: MAYA_GLM_CPU_CAL=/tmp/cal.txt, MAYA_GLM_P2P=0, "
            "MAYA_GLM_RESIDENT_TOPK={topk}\n"
            "glm fast: CUDA0 tiers warm: 12384 experts (88.7 GB) in {secs} s ({mbps} MB/s; slot order, parallel reads)\n"
            "glm fast: CUDA0 CPU lane: 16 threads, an expert 0.094 ms on the CPU vs 1.056 ms over PCIe -> "
            "of 0..8 RAM-tier experts the CPU takes 0 1 2 3 4 5 6 7 8\n"
            "INFO context=262144 kv=int8 kv_resident=32768 expert_slots=3572 expert_cache_mib=24384 "
            "engine_kind=glm-fast experts=12096 vram_slots=3572 vram_gb=23.8 ram_slots=9849 ram_gb=65.7 mtp=1\n"
            "glm helper: CUDA1 owns {helper} complementary experts in 59.63 GiB of mapped RAM (no extra weight copy); "
            "CUDA0 keeps all trunk layers\n"
            "glm mtp: 40 rounds, 2.5 tokens a round | rounds by draft length 2:40\n")


def make_run(root, name, *, mbps, topk="0", helper=8941, placement=None, answers=None, with_log=True,
             reused=None, chunks=None, omit_reuse=()):
    """One run directory: engine.log plus answers.jsonl, with placement defaulting to a fixed tuple."""
    d = Path(root) / name
    d.mkdir(parents=True)
    answers = answers or {"i1": "alpha", "i2": "beta"}
    reused = reused or {}
    if with_log:
        lines = [LOG_HEAD.format(topk=topk, mbps=mbps, secs=round(88.7 * 1000 / mbps), helper=helper)]
        for item, index in zip(sorted(answers), range(len(answers))):
            if reused.get(item, 0):
                continue  # a cached repeat logs no fresh prefill
            p = (placement or {})[item] if placement else (2400 - index, 2733, 30532, 0, 5118, 19614)
            tokens = (chunks or {}).get(item, 262)
            lines.append(CHUNK_LINE.format(tokens=tokens, staged=p[0], resident=p[1], rows=p[2], cpu=p[4],
                                           crows=p[5]))
        (d / "engine.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (d / "answers.jsonl").open("w", encoding="utf-8") as fh:
        for item, text in answers.items():
            row = {"id": item, "answer": text, "prompt_tokens": (chunks or {}).get(item, 262) + 1,
                   "draft_offered": 40, "category": "coding"}
            if item not in omit_reuse:
                row["reused"] = reused.get(item, 0)
            fh.write(json.dumps(row) + "\n")
    (d / "start-summary.json").write_text(json.dumps({"cmd": ["/bin/true"], "engine_settings": {}}), encoding="utf-8")
    return d


def run_audit(*dirs):
    return subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "khv-state-audit.py")]
                          + [str(d) for d in dirs], capture_output=True, text=True)


class PlacementJoin(unittest.TestCase):
    def records(self, order, tokens, reused=None):
        reused = reused or {}
        return {i: {"prompt_tokens": tokens[i] + 1, "reused": reused.get(i, 0)} for i in order}

    def test_prefill_lines_zip_onto_first_ask_records_in_order(self):
        recs = self.records(["a", "b", "c"], {"a": 262, "b": 300, "c": 262})
        chunks = [("1", "1", "262", "10", "20", "30", "0", "40", "50", "9"),
                  ("1", "1", "300", "11", "21", "31", "0", "41", "51", "9"),
                  ("1", "1", "262", "12", "22", "32", "0", "42", "52", "9")]
        out, note = audit.placement_for(recs, chunks)
        self.assertEqual(note, "")
        self.assertEqual(out["a"], ("10", "20", "30", "0", "40", "50"))
        self.assertEqual(out["c"], ("12", "22", "32", "0", "42", "52"),
                         "equal token counts must not be joined by token count; order decides")

    def test_timing_column_is_not_state(self):
        recs = self.records(["a"], {"a": 262})
        one, _ = audit.placement_for(recs, [("1", "1", "262", "1", "2", "3", "0", "4", "5", "111")])
        two, _ = audit.placement_for(recs, [("1", "1", "262", "1", "2", "3", "0", "4", "5", "999")])
        self.assertEqual(one, two, "only the milliseconds differ, so the placement is the same")

    def test_a_multi_chunk_prompt_keeps_every_chunks_placement(self):
        recs = self.records(["a"], {"a": 40000})
        chunks = [("1", "3", "16384", "1", "2", "3", "0", "4", "5", "9"),
                  ("2", "3", "16384", "6", "7", "8", "0", "9", "10", "9"),
                  ("3", "3", "7232", "1", "2", "3", "0", "4", "5", "9")]
        out, note = audit.placement_for(recs, chunks)
        self.assertEqual(note, "")
        self.assertEqual(out["a"], (("1", "2", "3", "0", "4", "5"), ("6", "7", "8", "0", "9", "10"),
                                    ("1", "2", "3", "0", "4", "5")), "every chunk of the prompt is part of its state")

    def test_a_cut_off_prefill_is_refused_rather_than_counted(self):
        recs = self.records(["a"], {"a": 40000})
        out, note = audit.placement_for(recs, [("1", "3", "16384", "1", "2", "3", "0", "4", "5", "9"),
                                              ("2", "3", "16384", "6", "7", "8", "0", "9", "10", "9")])
        self.assertEqual(out, {})
        self.assertIn("stops at chunk 2 of 3", note)

    def test_count_mismatch_drops_placement_instead_of_guessing(self):
        recs = self.records(["a", "b"], {"a": 262, "b": 262})
        out, note = audit.placement_for(recs, [("1", "1", "262", "1", "2", "3", "0", "4", "5", "9")])
        self.assertEqual(out, {})
        self.assertIn("1 prefills logged for 2 first-ask requests", note)

    def test_broken_token_alignment_drops_placement(self):
        recs = self.records(["a"], {"a": 262})
        out, note = audit.placement_for(recs, [("1", "1", "999", "1", "2", "3", "0", "4", "5", "9")])
        self.assertEqual(out, {})
        self.assertIn("token alignment broke at a", note)


class Classification(unittest.TestCase):
    def test_the_committed_2400_rule_is_unchanged(self):
        # the pair that started this audit: 2327 and 1440 MB/s are both "cold", and they disagreed
        with tempfile.TemporaryDirectory() as tmp:
            slow = make_run(tmp, "slow", mbps=2326.9)
            slower = make_run(tmp, "slower", mbps=1439.7)
            warm = make_run(tmp, "warm", mbps=2942.6)
            out = run_audit(slow, slower, warm)
            self.assertEqual(out.returncode, 0, out.stderr)
            rows = {cells[1]: l for l in out.stdout.splitlines()
                    if l.startswith("| ") and len(cells := [c.strip() for c in l.split("|")]) > 1
                    and cells[1] in ("slow", "slower", "warm")}
            self.assertIn("cold", rows["slow"], "2327 MB/s is cold by the committed rule")
            self.assertIn("cold", rows["slower"])
            self.assertIn("warm", rows["warm"])
            # and the pair that started the audit is therefore cold/cold yet disagreed: the rule is kept, the
            # inference from it is not
            self.assertIn("cold/cold", pair_line(out, "slow", "slower"))


def pair_line(out, a, b):
    """The reproducibility row for a pair: it is the one carrying the rates, not the placement-summary row."""
    rows = [l for l in out.stdout.splitlines() if l.startswith("| %s vs %s " % (a, b)) and "MB/s" in l]
    assert len(rows) == 1, rows
    return rows[0]


class FailClosed(unittest.TestCase):
    def test_a_run_without_a_load_log_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = make_run(tmp, "good", mbps=2942.6)
            blind = make_run(tmp, "blind", mbps=2942.6, with_log=False)
            out = run_audit(good, blind)
            self.assertEqual(out.returncode, 1)
            self.assertIn("blind: no `tiers warm` line", out.stderr)

    def test_a_run_without_answer_records_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "empty"
            d.mkdir()
            (d / "engine.log").write_text("nothing useful\n", encoding="utf-8")
            out = run_audit(d)
            self.assertEqual(out.returncode, 1)
            self.assertIn("no probe.jsonl or answers.jsonl", out.stderr)

    def test_runs_with_disjoint_items_are_not_compared(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = make_run(tmp, "a", mbps=2942.6, answers={"i1": "x"})
            b = make_run(tmp, "b", mbps=2942.6, answers={"i2": "x"})
            out = run_audit(a, b)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("1 pairs were skipped", out.stdout)
            self.assertNotIn("a vs b", out.stdout)


class ReuseMetadata(unittest.TestCase):
    def test_the_three_states_of_the_reused_field(self):
        self.assertEqual(audit.reuse_state({"reused": "0"}), "first")
        self.assertEqual(audit.reuse_state({"reused": 332}), "cached")
        for row in ({}, {"reused": None}, {"reused": ""}):
            self.assertIsNone(audit.reuse_state(row), "%r is not evidence of a cold prefill" % (row,))

    def test_records_without_reuse_metadata_make_the_pair_inconclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = make_run(tmp, "a", mbps=2942.6, answers={"i1": "alpha", "i2": "beta"}, omit_reuse=("i1", "i2"))
            b = make_run(tmp, "b", mbps=2935.3, answers={"i1": "alpha", "i2": "beta"}, omit_reuse=("i1", "i2"))
            out = run_audit(a, b)
            self.assertEqual(out.returncode, 2, out.stdout)
            self.assertIn("inconclusive", out.stdout)
            self.assertIn("carry no reuse field", out.stderr)
            self.assertIn("Inconclusive", out.stderr)
            self.assertNotIn("100 %", out.stdout, "identical text is not reproducibility evidence without reuse state")

    def test_unknown_records_are_excluded_from_an_otherwise_decidable_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = make_run(tmp, "a", mbps=2942.6, answers={"i1": "alpha", "i2": "beta", "i3": "gamma"},
                         omit_reuse=("i2",))
            b = make_run(tmp, "b", mbps=2935.3, answers={"i1": "alpha", "i2": "different", "i3": "gamma"})
            out = run_audit(a, b)
            self.assertEqual(out.returncode, 2, out.stdout)
            pair = pair_line(out, "a", "b")
            self.assertIn("| 2 | 2 (100 %", pair, "i2 drops out; the other two are verified and agree")
            self.assertIn("a vs b: 1 of 3 items carry no reuse field", out.stderr)

    def test_placement_is_dropped_when_any_record_lacks_reuse_metadata(self):
        recs = {"a": {"prompt_tokens": 263}, "b": {"prompt_tokens": 263, "reused": 0}}
        chunks = [("1", "1", "262", "1", "2", "3", "0", "4", "5", "9")]
        out, note = audit.placement_for(recs, chunks)
        self.assertEqual(out, {})
        self.assertIn("carry no `reused` field", note)

    def test_a_within_process_pair_needs_a_verified_cache_hit_on_the_second_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = make_run(tmp, "s", mbps=2942.6, answers={"i1#1": "alpha", "i1#2": "alpha"},
                         omit_reuse=("i1#2",), chunks={"i1#1": 262, "i1#2": 262})
            out = run_audit(d)
            row = [l for l in out.stdout.splitlines() if l.startswith("| s |")][-1]
            self.assertIn("| s | 0 | inconclusive | - | n/a | 1 |", row)


class Agreement(unittest.TestCase):
    def test_identical_placement_and_text_reports_full_agreement(self):
        with tempfile.TemporaryDirectory() as tmp:
            placement = {"i1": (2400, 2733, 30532, 0, 5118, 19614), "i2": (2399, 2730, 30515, 0, 5120, 19000)}
            a = make_run(tmp, "a", mbps=2942.6, placement=placement)
            b = make_run(tmp, "b", mbps=2935.3, placement=placement)
            out = run_audit(a, b)
            self.assertEqual(out.returncode, 0, out.stderr)
            pair = pair_line(out, "a", "b")
            self.assertIn("2 (100 %", pair)
            self.assertIn("0/2", pair)
            self.assertIn("had identical counters and 0 had different", out.stdout)

    def test_different_placement_with_different_text_is_reported_as_unexplained_by_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = make_run(tmp, "a", mbps=2942.6, answers={"i1": "alpha", "i2": "beta"})
            b = make_run(tmp, "b", mbps=2935.3, answers={"i1": "gamma", "i2": "delta"},
                         placement={"i1": (2200, 2700, 30000, 0, 5000, 19000),
                                    "i2": (2211, 2711, 30111, 0, 5011, 19111)})
            out = run_audit(a, b)
            self.assertEqual(out.returncode, 0, out.stderr)
            pair = pair_line(out, "a", "b")
            self.assertIn("0 (0 %", pair)
            self.assertIn("2/2", pair)
            self.assertIn("Every pair that agreed byte-for-byte: 0", out.stdout)

    def test_different_setting_pairs_are_kept_out_of_the_placement_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = make_run(tmp, "a", mbps=2942.6, topk="0", answers={"i1": "alpha"})
            b = make_run(tmp, "b", mbps=2935.3, topk="4", answers={"i1": "beta"})
            out = run_audit(a, b)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("not reproducibility pairs", out.stdout)
            self.assertIn("No pair had placement counters logged on both sides", out.stdout)

    def test_cached_repeats_never_enter_a_reproducibility_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            probe = {
                "start1": {"i1#1": "alpha", "i1#2": "omega", "i2#1": "beta", "i2#2": "beta"},
                "start2": {"i1#1": "alpha", "i1#2": "alpha", "i2#1": "beta", "i2#2": "kappa"},
            }
            dirs = []
            for name, answers in probe.items():
                # reused marks the cached repeats: they have no prefill line of their own
                dirs.append(make_run(tmp, name, mbps=2942.6, answers=answers,
                                     reused={"i1#2": 300, "i2#2": 300},
                                     chunks={"i1#1": 262, "i2#1": 300}))
            out = run_audit(*dirs)
            self.assertEqual(out.returncode, 0, out.stderr)
            pair = pair_line(out, "start1", "start2")
            self.assertIn("2 (100 %", pair, "only the two first asks are comparable across processes")
            self.assertIn("| start1 | 2 | 1 (50 %)", out.stdout, "within a process the cached repeat is its own axis")


if __name__ == "__main__":
    unittest.main(verbosity=2)
