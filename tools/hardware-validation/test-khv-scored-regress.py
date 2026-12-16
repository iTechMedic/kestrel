#!/usr/bin/env python3
"""CPU regression tests for `khv-scored-regress.py`: the thing that decides whether a future Kestrel, upstream merge or
ROCm update broke answer quality.

A gate that only prints numbers is not a gate: each test pins one way a real regression could slip past — an item that
used to pass, a corpus that moved under the baseline, an arm that quietly disappeared, a route setting that changed so
the comparison is no longer the same comparison, and the speed-only case that must *not* fail.

    python3 tools/hardware-validation/test-khv-scored-regress.py
"""

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = HERE / "khv-scored-regress.py"
SUBSET = HERE / "khv-scored-subset.py"


def load_sibling(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PASSING = {"num-01": "ANSWER: 4", "txt-01": "Sunday", "ins-01": "Two words"}
WRONG = {"num-01": "ANSWER: 5", "txt-01": "Monday", "ins-01": "One"}


class Regress(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="khv-regress-"))
        self.corpus = self.dir / "corpus"
        self.corpus.mkdir()
        tests = load_sibling("test-khv-scored")
        corpus_tool = load_sibling("khv-scored-corpus")
        tests.prose_corpus(str(self.corpus))
        (self.corpus / "RULES.md").write_text("# contract\n", encoding="utf-8")
        corpus_tool.CORPUS = self.corpus
        corpus_tool.WANTED = {"reasoning": 1, "extraction": 1, "instruction": 1}
        corpus_tool.freeze()
        self.runs = self.dir / "runs"
        self.runs.mkdir()
        self.baseline = self.dir / "baseline.json"
        self.spec = ",".join(["nonturbo=%s" % self.start("nonturbo", 1, PASSING),
                              "nonturbo=%s" % self.start("nonturbo", 2, PASSING),
                              "turbo=%s" % self.start("turbo", 1, PASSING),
                              "turbo=%s" % self.start("turbo", 2, PASSING)])

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def run_subset(self, *argv):
        proc = subprocess.run([sys.executable, str(SUBSET)] + [str(a) for a in argv],
                              capture_output=True, text=True, cwd=str(HERE.parent.parent))
        return proc.returncode, proc.stdout + proc.stderr

    def start(self, arm, index, answers, topk=None, engine="a" * 64, manifest=""):
        """One answered start.  `manifest` is the corpus it was asked from: a subset run must carry the subset's own
        manifest, or the checker would accept answers cut from a different set of items."""
        d = Path(tempfile.mkdtemp(prefix="%s%d-" % (arm, index), dir=self.runs))
        rows = []
        for item_id, text in answers.items():
            rows.append({"id": item_id, "category": {"num-01": "reasoning", "txt-01": "extraction",
                                                     "ins-01": "instruction"}[item_id],
                         "answer": text, "produced": 10, "prompt_tokens": 20, "reused": 0, "prompt_ms": 100.0,
                         "decode_ms": 250.0, "finish": "stop", "draft_accepted": 2, "draft_offered": 3,
                         "wall_s": 0.4, "truncated": False})
        (d / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        (d / "start-summary.json").write_text(json.dumps({
            "arm": arm, "start_index": index, "load_s": 30.0, "corpus_items": len(answers),
            "corpus_manifest": manifest or json.loads((self.corpus / "manifest.json").read_text())["manifest_sha256"],
            "identity": {"sha256": engine, "exe": "/opt/kestrel/maya"},
            "arm_settings": {"MAYA_GLM_RESIDENT_TOPK": str(topk if topk is not None else
                                                           (0 if arm == "nonturbo" else 4)),
                             "MAYA_GLM_P2P": "0"}}), encoding="utf-8")
        return d

    def run_tool(self, *argv):
        proc = subprocess.run([sys.executable, str(TOOL)] + [str(a) for a in argv],
                              capture_output=True, text=True, cwd=str(HERE.parent.parent))
        return proc.returncode, proc.stdout + proc.stderr

    def record(self):
        code, out = self.run_tool("record", "--corpus", self.corpus, "--runs", self.spec, "--out", self.baseline,
                                 "--label", "reference")
        self.assertEqual(code, 0, out)
        return out

    def test_record_then_check_passes(self):
        out = self.record()
        self.assertIn("nonturbo  3/3", out)
        code, out = self.run_tool("check", "--corpus", self.corpus, "--runs", self.spec, "--baseline", self.baseline)
        self.assertEqual(code, 0, out)
        self.assertIn("PASS", out)

    def test_a_newly_failing_item_is_named_and_fails_at_zero_tolerance(self):
        self.record()
        broken = ",".join(["nonturbo=%s" % self.start("nonturbo", 1, PASSING),
                           "nonturbo=%s" % self.start("nonturbo", 2, PASSING),
                           "turbo=%s" % self.start("turbo", 1, dict(PASSING, **{"txt-01": WRONG["txt-01"]})),
                           "turbo=%s" % self.start("turbo", 2, PASSING)])
        code, out = self.run_tool("check", "--corpus", self.corpus, "--runs", broken, "--baseline", self.baseline,
                                  "--tolerance", "0")
        self.assertEqual(code, 1, out)
        self.assertIn("turbo now fails: `txt-01`", out)
        self.assertIn("REGRESSION", out)
        code, out = self.run_tool("check", "--corpus", self.corpus, "--runs", broken, "--baseline", self.baseline,
                                  "--tolerance", "1")
        self.assertEqual(code, 0, "the tolerance the operator set was not honoured" + "\n" + out)

    def test_one_start_failing_is_a_regression_even_if_its_repeat_passed(self):
        self.record()
        broken = ",".join(["nonturbo=%s" % self.start("nonturbo", 1, dict(PASSING, **{"num-01": WRONG["num-01"]})),
                           "nonturbo=%s" % self.start("nonturbo", 2, PASSING),
                           "turbo=%s" % self.start("turbo", 1, PASSING),
                           "turbo=%s" % self.start("turbo", 2, PASSING)])
        code, out = self.run_tool("check", "--corpus", self.corpus, "--runs", broken, "--baseline", self.baseline,
                                  "--tolerance", "0")
        self.assertEqual(code, 1, "an unstable arm that passes only on its repeat was not caught" + "\n" + out)

    def test_a_moved_corpus_refuses_the_comparison(self):
        self.record()
        data = json.loads(self.baseline.read_text())
        data["corpus_manifest"] = "0" * 64
        self.baseline.write_text(json.dumps(data), encoding="utf-8")
        code, out = self.run_tool("check", "--corpus", self.corpus, "--runs", self.spec, "--baseline", self.baseline)
        self.assertEqual(code, 2, out)
        self.assertIn("corpus moved", out)

    def test_a_missing_arm_refuses_the_comparison(self):
        self.record()
        one_arm = "nonturbo=%s,nonturbo=%s" % (self.start("nonturbo", 1, PASSING), self.start("nonturbo", 2, PASSING))
        code, out = self.run_tool("check", "--corpus", self.corpus, "--runs", one_arm, "--baseline", self.baseline)
        self.assertEqual(code, 2, out)
        self.assertIn("not in the runs given", out)

    def test_a_changed_route_setting_is_not_the_same_comparison(self):
        self.record()
        swapped = ",".join(["nonturbo=%s" % self.start("nonturbo", 1, PASSING, topk=4),
                            "nonturbo=%s" % self.start("nonturbo", 2, PASSING, topk=4),
                            "turbo=%s" % self.start("turbo", 1, PASSING),
                            "turbo=%s" % self.start("turbo", 2, PASSING)])
        code, out = self.run_tool("check", "--corpus", self.corpus, "--runs", swapped, "--baseline", self.baseline)
        self.assertEqual(code, 1, out)
        self.assertIn("route setting changed", out)

    def test_speed_drift_warns_and_new_engine_is_noted_but_neither_fails(self):
        self.record()
        slow = ",".join(["nonturbo=%s" % self.slow_start("nonturbo", 1),
                         "nonturbo=%s" % self.slow_start("nonturbo", 2),
                         "turbo=%s" % self.start("turbo", 1, PASSING, engine="b" * 64),
                         "turbo=%s" % self.start("turbo", 2, PASSING, engine="b" * 64)])
        code, out = self.run_tool("check", "--corpus", self.corpus, "--runs", slow, "--baseline", self.baseline)
        self.assertEqual(code, 0, out)
        self.assertIn("slower", out)
        self.assertIn("engine", out)

    def make_subset(self, n=2, seed=7, name="subset"):
        code, out = self.run_subset("make", "--corpus", self.corpus, "--out", self.dir / name, "--n", n,
                                    "--seed", seed)
        self.assertEqual(code, 0, out)
        return self.dir / name

    def subset_spec(self, path, answers):
        """Two starts per arm, answered from the subset corpus, so the checker sees a real subset run."""
        sha = json.loads((path / "manifest.json").read_text())["manifest_sha256"]
        return ",".join(["nonturbo=%s" % self.start("nonturbo", i, answers, manifest=sha) for i in (1, 2)]
                        + ["turbo=%s" % self.start("turbo", i, answers, manifest=sha) for i in (1, 2)])

    def check_subset(self, subset, spec, *extra):
        return self.run_tool("check", "--corpus", subset, "--baseline", self.baseline, "--runs", spec,
                             "--subset", subset, *extra)

    def test_the_subset_tool_freezes_parent_rows_byte_for_byte_and_repeats_itself(self):
        first = self.make_subset(n=2, name="sub-a")
        second = self.run_subset("make", "--corpus", self.corpus, "--out", self.dir / "sub-b", "--n", 2, "--seed", 7)
        self.assertEqual(second[0], 0, second[1])
        ids_a = json.loads((first / "subset.json").read_text())
        ids_b = json.loads((self.dir / "sub-b" / "subset.json").read_text())
        self.assertEqual(ids_a["ids"], ids_b["ids"], "the same seed cut a different subset")
        self.assertEqual(ids_a["items"], 2, ids_a)
        parent_items = (self.corpus / "items.jsonl").read_text(encoding="utf-8").splitlines()
        for line in (first / "items.jsonl").read_text(encoding="utf-8").splitlines():
            self.assertIn(line, parent_items, "a subset row is not the frozen parent row")
        code, out = self.run_subset("verify", "--corpus", first, "--from", self.corpus)
        self.assertEqual(code, 0, out)
        self.assertIn("VERIFY OK", out)

    def test_verify_catches_an_id_the_subset_does_not_carry(self):
        subset = self.make_subset(n=2)
        meta = json.loads((subset / "subset.json").read_text())
        meta["ids"] = meta["ids"] + ["never-asked"]
        (subset / "subset.json").write_text(json.dumps(meta), encoding="utf-8")
        code, out = self.run_subset("verify", "--corpus", subset, "--from", self.corpus)
        self.assertEqual(code, 1, out)
        self.assertIn("never-asked", out)

    def test_a_subset_check_passes_and_ignores_items_outside_the_frozen_ids(self):
        self.record()
        subset = self.make_subset(n=2)
        ids = json.loads((subset / "subset.json").read_text())["ids"]
        answers = {i: PASSING[i] for i in ids}
        code, out = self.check_subset(subset, self.subset_spec(subset, answers))
        self.assertEqual(code, 0, out)
        self.assertIn("PASS", out)
        self.assertIn("frozen 2-item subset", out)
        self.assertIn("| nonturbo | 2/2 | 2/2 |", out)

    def test_a_subset_item_the_run_never_answered_fails_verification(self):
        self.record()
        subset = self.make_subset(n=2)
        ids = json.loads((subset / "subset.json").read_text())["ids"]
        answers = {i: PASSING[i] for i in ids}
        spec = self.subset_spec(subset, answers)
        spec += ",nonturbo=%s" % self.start("nonturbo", 9, {ids[0]: PASSING[ids[0]]},
                                            manifest=json.loads((subset / "manifest.json").read_text())
                                            ["manifest_sha256"])
        code, out = self.check_subset(subset, spec)
        self.assertEqual(code, 2, "an unanswered frozen item was not a verification failure" + "\n" + out)
        self.assertIn("did not answer", out)
        self.assertIn(ids[1], out)

    def test_a_lost_subset_item_fails_at_zero_tolerance(self):
        self.record()
        subset = self.make_subset(n=2)
        ids = json.loads((subset / "subset.json").read_text())["ids"]
        answers = {i: PASSING[i] for i in ids}
        answers[ids[0]] = WRONG[ids[0]]
        code, out = self.check_subset(subset, self.subset_spec(subset, answers), "--tolerance", 0)
        self.assertEqual(code, 1, "an item the reference passed is not in scope any more" + "\n" + out)
        self.assertIn(ids[0], out)

    def test_a_subset_cut_from_another_corpus_refuses_the_comparison(self):
        self.record()
        subset = self.make_subset(n=2)
        meta = json.loads((subset / "subset.json").read_text())
        meta["source_manifest"] = "0" * 64
        (subset / "subset.json").write_text(json.dumps(meta), encoding="utf-8")
        ids = json.loads((subset / "subset.json").read_text())["ids"]
        code, out = self.check_subset(subset, self.subset_spec(subset, {i: PASSING[i] for i in ids}))
        self.assertEqual(code, 2, out)
        self.assertIn("cut from", out)

    def test_one_arm_can_be_checked_while_a_regression_in_the_other_is_left_for_review(self):
        self.record()
        broken = ",".join(["nonturbo=%s" % self.start("nonturbo", i, PASSING) for i in (1, 2)]
                          + ["turbo=%s" % self.start("turbo", i, WRONG) for i in (1, 2)])
        code, out = self.run_tool("check", "--corpus", self.corpus, "--baseline", self.baseline, "--runs", broken,
                                  "--arm", "nonturbo")
        self.assertEqual(code, 0, "the Quality arm was failed for something the Turbo arm did" + "\n" + out)
        self.assertNotIn("| turbo ", out)
        code, out = self.run_tool("check", "--corpus", self.corpus, "--baseline", self.baseline, "--runs", broken)
        self.assertEqual(code, 1, "both arms in scope did not catch the Turbo regression" + "\n" + out)

    def slow_start(self, arm, index):
        d = self.start(arm, index, PASSING)
        rows = [json.loads(l) for l in (d / "answers.jsonl").read_text().splitlines()]
        for r in rows:
            r["decode_ms"] = 5000.0
        (d / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return d


if __name__ == "__main__":
    unittest.main(verbosity=2)
