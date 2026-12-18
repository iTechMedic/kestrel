#!/usr/bin/env python3
"""CPU regressions for the 1214 route comparison - no engine, no GPU, no rig.

Four things are held here, because each of them was either broken or unsupported before this harness existed:

* the frozen **subset** is validated (not just its 140-item parent), its scorers are proved to discriminate in both
  directions, and validation coverage is a number that has to be complete - `test_subset_validation_covers...`;
* the preflight is eight items, two per category, derived by a rule, and the committed sidecar is checked against that
  rule, so the list the rig is asked to run cannot drift or be hand-edited - `test_preflight_sidecar_is_the_rule...`;
* the runner keeps mutable state out of the installed pack, which is what `validate.py` used to do by deleting the
  pack's `lane-times.txt` - `test_isolating_state_never_writes...`, and it fails closed on a live engine it did not
  start and on a process table it cannot read;
* the whole reporting pipeline runs over synthetic evidence: named arms, three primary starts, a fourth reported
  separately, and the frozen GLM report still refusing these arms - `test_the_pipeline_reports...`.

Run it: `python3 tools/hardware-validation/test-ds4-scored.py` (or `-m unittest`, from the repo root).
"""

import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
SUBSET = HERE / "bench-subset-40"
PARENT = HERE / "bench-corpus"
SIDECAR = HERE / "ds4-scored-preflight8.json"
SMOKE7 = HERE / "ds4-scored-smoke7.json"
CORPUS_TOOL = HERE / "ds4-scored-corpus.py"
RUNNER = HERE / "ds4-scored-run.py"
REPORT = HERE / "ds4-scored-report.py"
GLM_REPORT = HERE / "khv-scored-report.py"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_tool(path, *argv, cwd=REPO):
    return subprocess.run([sys.executable, str(path)] + list(argv), capture_output=True, text=True, cwd=str(cwd))


def corpus_digests(directory):
    return {p.name: module_corpus.sha(p) for p in sorted(Path(directory).iterdir()) if p.is_file()}


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=True) + "\n" for r in rows), encoding="utf-8")


module_corpus = load("ds4_scored_corpus_under_test", CORPUS_TOOL)
module_runner = load("ds4_scored_run_under_test", RUNNER)
module_report = load("ds4_scored_report_under_test", REPORT)

ITEMS = {row["id"]: row for row in module_corpus.read_jsonl(SUBSET / "items.jsonl")}
ANSWERS = {row["id"]: row for row in module_corpus.read_jsonl(SUBSET / "answers.jsonl")}
IMPOSTOR_SCORER = '''"""A scorer that always passes, for the regression that proves validation catches one."""
RULES_VERSION = 2
RULES_AMENDMENTS = {2: "strip-template-tokens-1"}


def score(item, answer, run=None, rules_version=RULES_VERSION):
    return {"verdict": "pass", "reason": "", "passed": 1, "total": 1, "flag": ""}


def selfcheck(item, run=None):
    problems = []
    for label, text, want in ([("gold", item.get("gold"), "pass")] +
                              [("bad%d" % i, b, "fail") for i, b in enumerate(item["validation"].get("bad", []))]):
        if want == "fail" and score(item, str(text))["verdict"] == "pass":
            problems.append("%s: scorer accepted a wrong answer" % label)
    return problems
'''
# the eight items the preflight asks, so the synthetic evidence is graded over the same small set
PREFLIGHT_IDS = [row["id"] for row in json.loads(SIDECAR.read_text(encoding="utf-8"))["items"]]


# ------------------------------------------------------------------ the corpus tool
class CorpusValidation(unittest.TestCase):
    def test_subset_validation_covers_every_item_and_kind(self):
        """Correction: `--validate` is the sandbox flag's opposite, not a flag of its own - and coverage is complete."""
        r = run_tool(CORPUS_TOOL, "--corpus", str(SUBSET), "--validate", "--no-sandbox")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("covered 40/40 items", r.stdout)
        self.assertIn("14/14 coding executed", r.stdout)
        self.assertIn("0 scorer problems", r.stdout)
        self.assertIn("NOT the sandbox", r.stdout)                  # the weaker grader is said out loud
        self.assertIn("byte-identical to bench-corpus", r.stdout)   # lineage to the frozen parent is proved, not assumed
        self.assertNotIn("--sandbox", r.stderr)                     # and it is a real CLI, so this must not be a usage error
        # the frozen tool's own CLI is what it always was: --validate without --no-sandbox means "use the sandbox",
        # so the correction is that --sandbox was never a flag there
        frozen = run_tool(HERE / "khv-scored-corpus.py", "--validate", "--sandbox")
        self.assertNotEqual(frozen.returncode, 0)
        self.assertIn("unrecognized arguments: --sandbox", frozen.stderr)

    def test_validation_catches_a_checker_that_accepts_a_wrong_answer(self):
        """An always-passing scorer must not be allowed to call the corpus validated.

        The scorer itself is frozen by digest, so the broken one goes in a scratch tool directory - corpus bytes
        untouched, the parent manifest rewritten to name the impostor, exactly as a real tool drift would.
        """
        with tempfile.TemporaryDirectory() as tmp:
            tools = Path(tmp) / "tools"
            tools.mkdir()
            shutil.copy(CORPUS_TOOL, tools / CORPUS_TOOL.name)
            shutil.copy(HERE / "khv-scored-sandbox.py", tools / "khv-scored-sandbox.py")
            shutil.copytree(PARENT, tools / "bench-corpus")
            shutil.copytree(SUBSET, tools / "bench-subset-40")
            (tools / "khv-scored-score.py").write_text(IMPOSTOR_SCORER, encoding="utf-8")
            manifest_path = tools / "bench-corpus" / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["files"]["khv-scored-score.py"] = module_corpus.sha(tools / "khv-scored-score.py")
            manifest.pop("manifest_sha256")
            manifest["manifest_sha256"] = module_corpus.sha_text(json.dumps(manifest, sort_keys=True))
            manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
            r = run_tool(tools / "ds4-scored-corpus.py", "--corpus", str(tools / "bench-subset-40"), "--validate",
                         "--no-sandbox")
            self.assertNotEqual(r.returncode, 0, "an always-passing scorer validated the corpus")
            self.assertIn("SCORER", r.stdout)
            self.assertIn("scorer accepted a wrong answer", r.stdout)
            self.assertIn("covered 40/40 items", r.stdout)        # coverage is reported even when the scorers fail

    def test_an_impostor_scorer_is_refused_before_anything_is_scored(self):
        """The subset manifest carries no tool digests, so the guard is the parent's: a scorer on disk that is not
        the one frozen with the parent stops the run rather than quietly re-defining what "pass" means."""
        with tempfile.TemporaryDirectory() as tmp:
            tools = Path(tmp) / "tools"
            tools.mkdir()
            shutil.copy(CORPUS_TOOL, tools / CORPUS_TOOL.name)
            shutil.copy(HERE / "khv-scored-score.py", tools / "khv-scored-score.py")
            shutil.copytree(PARENT, tools / "bench-corpus")
            shutil.copytree(SUBSET, tools / "bench-subset-40")
            manifest_path = tools / "bench-corpus" / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["files"]["khv-scored-score.py"] = "e" * 64          # the manifest, not the file, is what moved
            manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
            r = run_tool(tools / "ds4-scored-corpus.py", "--corpus", str(tools / "bench-subset-40"), "--validate",
                         "--no-sandbox")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("not the ones frozen with its parent", r.stdout + r.stderr)

    def test_the_frozen_corpus_is_never_touched(self):
        before = corpus_digests(SUBSET)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "pf.json"
            self.assertEqual(run_tool(CORPUS_TOOL, "--corpus", str(SUBSET), "--validate", "--no-sandbox").returncode, 0)
            self.assertEqual(run_tool(CORPUS_TOOL, "--corpus", str(SUBSET), "--preflight", "--out", str(out)).returncode, 0)
            self.assertEqual(run_tool(CORPUS_TOOL, "--corpus", str(SUBSET), "--check-preflight", str(out)).returncode, 0)
        self.assertEqual(corpus_digests(SUBSET), before)
        self.assertEqual(sorted(corpus_digests(SUBSET)), ["RULES.md", "answers.jsonl", "items.jsonl", "manifest.json",
                                                          "subset.json"])

    def test_a_renamed_corpus_directory_loses_its_lineage_proof(self):
        """The lineage check reads the parent beside the tool, not the string in the manifest: a copy of the subset
        elsewhere is still checked against the same frozen parent, and still refuses a parent that is not there."""
        with tempfile.TemporaryDirectory() as tmp:
            elsewhere = Path(tmp) / "somewhere-else"
            shutil.copytree(SUBSET, elsewhere)
            notes = module_corpus.load_corpus(elsewhere, parent=PARENT)[3]
            self.assertTrue(any("byte-identical to bench-corpus" in n for n in notes), notes)
            missing = module_corpus.load_corpus(elsewhere, parent=Path(tmp) / "no-such-parent")[3]
            self.assertTrue(any("its lineage was not" in n for n in missing), missing)


class Preflight(unittest.TestCase):
    def test_preflight_sidecar_is_the_rule_applied_to_the_frozen_subset(self):
        body = module_corpus.preflight_body(SUBSET)
        self.assertEqual(len(body["items"]), 8)
        per = {}
        for row in body["items"]:
            per.setdefault(row["category"], []).append(row["id"])
        self.assertEqual({k: len(v) for k, v in per.items()}, {"coding": 2, "extraction": 2, "instruction": 2,
                                                              "reasoning": 2})
        self.assertEqual(sorted({row["check_kind"] for row in body["items"]}),
                         ["constraints", "exact", "numeric", "unittests"],
                         "a preflight that misses a checker kind leaves that path unexercised")
        self.assertEqual([row["id"] for row in body["items"]], PREFLIGHT_IDS,
                         "ds4-scored-preflight8.json is stale: regenerate it with --preflight")
        self.assertEqual(module_corpus.check_preflight(SUBSET, SIDECAR), 0)

    def test_the_preflight_selection_is_deterministic(self):
        first = [row["id"] for row in module_corpus.preflight_body(SUBSET)["items"]]
        second = [row["id"] for row in module_corpus.preflight_body(SUBSET)["items"]]
        self.assertEqual(first, second)

    def test_a_stale_or_edited_preflight_list_is_refused(self):
        """A hand-edited list fails the rule even when its own digest is recomputed, and a list written against
        another corpus stops the runner before an engine is forked."""
        with tempfile.TemporaryDirectory() as tmp:
            body = module_corpus.preflight_body(SUBSET)
            body["items"][0]["id"] = "code-a01"                      # a swap the rule no longer selects
            body.pop("preflight_sha256")
            body["preflight_sha256"] = module_corpus.sha_text(json.dumps(body, sort_keys=True))
            edited = Path(tmp) / "edited.json"
            edited.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            self.assertGreater(module_corpus.check_preflight(SUBSET, edited), 0)
            body = module_corpus.preflight_body(SUBSET)
            body.pop("preflight_sha256")
            body["corpus_manifest"] = "0" * 64                       # a list from a corpus that is not this one
            body["preflight_sha256"] = module_corpus.sha_text(json.dumps(body, sort_keys=True))
            other = Path(tmp) / "wrong-corpus.json"
            other.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            self.assertGreater(module_corpus.check_preflight(SUBSET, other), 0)
            with self.assertRaises(SystemExit) as got:
                module_corpus.items_of(SUBSET, other)                # what the runner calls before forking anything
            self.assertIn("does not match its corpus", str(got.exception))


# ------------------------------------------------------------------ the runner, without an engine
class Rebudget(unittest.TestCase):
    """A later freeze may move token budgets.  Nothing else may move, and the corpus has to declare what it did.

    The budgets are inside the item lines, so a corpus that asks for more tokens cannot also be the parent's bytes
    literally.  These tests hold the line that makes that safe: one field, declared, proven against the parent, and a
    prompt edit bought back by re-sealing the manifest still refused.
    """

    def freeze(self, tmp, budgets, version="scored-2-subset", reason="test freeze"):
        out = Path(tmp) / version
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            problems = module_corpus.rebudget(SUBSET, out, budgets, version, reason=reason, parent=PARENT,
                                              use_sandbox=False)
        return out, problems, buf.getvalue()

    def test_a_rebudget_moves_max_tokens_and_nothing_else(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, problems, printed = self.freeze(tmp, {"extraction": 256})
            self.assertEqual(problems, 0, "the re-frozen bytes must validate: " + printed)
            self.assertEqual((out / "answers.jsonl").read_bytes(), (SUBSET / "answers.jsonl").read_bytes())
            before = (SUBSET / "items.jsonl").read_text(encoding="utf-8").splitlines()
            after = (out / "items.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(after), len(before))
            self.assertEqual(len(after), 40)
            moved = kept = 0
            for old, new in zip(before, after):
                if old == new:
                    kept += 1                                    # untouched lines stay verbatim, bytes included
                    continue
                a, b = json.loads(old), json.loads(new)
                self.assertEqual({k for k in set(a) | set(b) if a.get(k) != b.get(k)}, {"max_tokens"}, b["id"])
                self.assertEqual(b["max_tokens"], 256 if a["category"] == "extraction" else a["max_tokens"])
                moved += 1
            self.assertEqual((kept, moved), (34, 6))
            frozen = json.loads((SUBSET / "manifest.json").read_text(encoding="utf-8"))
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["version"], "scored-2-subset")
            self.assertEqual(manifest["budgets"], {"coding": 640, "extraction": 256, "instruction": 320,
                                                   "reasoning": 384})
            self.assertEqual(manifest["budget_overrides"]["parent_manifest"], frozen["manifest_sha256"])
            self.assertEqual(manifest["budget_overrides"]["items_moved"], 6)
            self.assertIn("budget deviation", " ".join(module_corpus.load_corpus(out, parent=PARENT)[3]))
            self.assertIn("## Budget revision", (out / "RULES.md").read_text(encoding="utf-8"))

    def test_the_cli_freezes_from_paths_on_disk(self):
        """A shell hands the tool strings; only the Python API is handed Path objects, and the freeze touches files."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "scored-2-subset"
            done = run_tool(CORPUS_TOOL, "--corpus", str(SUBSET), "--parent", str(PARENT), "--rebudget",
                            "extraction=256", "--out", str(out), "--version", "scored-2-subset", "--no-sandbox")
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertEqual(json.loads((out / "manifest.json").read_text(encoding="utf-8"))["version"],
                             "scored-2-subset")
            self.assertIn("froze scored-1-subset", done.stdout)

    def test_a_prompt_edit_is_refused_even_with_budgets_declared(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, _problems, _printed = self.freeze(tmp, {"extraction": 256})
            lines = (out / "items.jsonl").read_text(encoding="utf-8").splitlines()
            row = json.loads(lines[0])
            row["prompt"] = row["prompt"] + " "
            lines[0] = json.dumps(row, ensure_ascii=False)
            (out / "items.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            module_corpus.recompute(out)                    # a re-sealed manifest must not buy this a pass
            with self.assertRaises(SystemExit) as caught:
                module_corpus.load_corpus(out, parent=PARENT)
            self.assertIn("differs from the parent's line in prompt", str(caught.exception))

    def test_an_undeclared_budget_move_is_refused(self):
        """The relaxed rule is only for a corpus that says it moved; the GLM subset's bytes stay under the old one."""
        with tempfile.TemporaryDirectory() as tmp:
            out, _problems, _printed = self.freeze(tmp, {"extraction": 256})
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            del manifest["budget_overrides"]
            manifest.pop("manifest_sha256")
            manifest["manifest_sha256"] = module_corpus.sha_text(json.dumps(manifest, sort_keys=True))
            (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as caught:
                module_corpus.load_corpus(out, parent=PARENT)
            self.assertIn("differs from the parent's line in max_tokens", str(caught.exception))

    def test_it_never_rewrites_a_frozen_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, _problems, _printed = self.freeze(tmp, {"extraction": 256})
            with self.assertRaises(SystemExit) as caught:
                module_corpus.rebudget(SUBSET, out, {"extraction": 512}, "scored-3-subset", parent=PARENT,
                                       use_sandbox=False)
            self.assertIn("never rewritten", str(caught.exception))


class StateIsolation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pack = Path(self.tmp.name) / "pack"
        (self.pack / "tokenizer").mkdir(parents=True)
        (self.pack / "tokenizer" / "tokenizer.json").write_text("{}")
        (self.pack / "tensors.txt").write_text("1234 tensors\n")
        (self.pack / "expert-profile.bin").write_bytes(b"profile-as-packed")
        (self.pack / "lane-times.txt").write_text("flow\t1.0\nram\t2.0\n")     # the file validate.py used to delete
        (self.pack / "vram-late.txt").write_text("late ctx 32768\t192\n")
        self.out = Path(self.tmp.name) / "run1"
        self.out.mkdir()
        self.before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(self.pack.rglob("*")) if p.is_file()}

    def assert_pack_untouched(self):
        after = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(self.pack.rglob("*")) if p.is_file()}
        self.assertEqual(set(after), set(self.before), "the pack's file set changed")
        for path, (body, _mtime) in self.before.items():
            self.assertEqual(after[path][0], body, "%s was written" % path.name)

    def test_isolating_state_never_writes_the_pack_and_keeps_lane_times(self):
        plan = module_runner.isolate_state(self.pack, self.out)
        self.assertEqual(sorted(plan), ["expert-profile.bin", "lane-times.txt", "lt-picks.txt", "vram-late.txt"])
        self.assertEqual(plan["lane-times.txt"]["mode"], "copy")
        self.assertEqual(plan["expert-profile.bin"]["mode"], "readonly")
        self.assertTrue((self.pack / "lane-times.txt").exists(), "the pack's lane-times.txt must survive")
        self.assertEqual((self.out / "lane-times.txt").read_text(), "flow\t1.0\nram\t2.0\n")
        self.assertEqual((self.out / "vram-late.txt").read_text(), "late ctx 32768\t192\n")
        self.assert_pack_untouched()
        env = module_runner.mutable_paths(self.out, plan)
        self.assertEqual(env["DS4_LANE_CAL"], str(self.out / "lane-times.txt"))
        self.assertEqual(env["MAYA_DS4_LATE_FILE"], str(self.out / "vram-late.txt"))
        self.assertEqual(env["MAYA_DS4_LT_STORE"], str(self.out / "lt-picks.txt"))
        self.assertNotIn(str(self.pack), json.dumps(env), "no mutable path may point into the pack")

    def test_none_is_the_other_honest_setting(self):
        plan = module_runner.isolate_state(self.pack, self.out, lane_cal="none", late_file="none")
        env = module_runner.mutable_paths(self.out, plan)
        self.assertEqual(env["DS4_LANE_CAL"], "none")
        self.assertEqual(env["MAYA_DS4_LATE_FILE"], "none")
        self.assertFalse((self.out / "lane-times.txt").exists(), "none must not copy it either")
        self.assert_pack_untouched()

    def test_the_start_command_redirects_pack_context_and_profile(self):
        bench = Path(self.tmp.name) / "kestrel-ds4.json"
        bench.write_text(json.dumps({"exe": "/bin/true", "args": ["--pack", "/other/pack", "--max-context", "262144",
                                                                  "--mmap-experts", "on", "--vision", "on"],
                                     "env": {"KESTREL_DS4_HELPER_GB": "100"}}, indent=1), encoding="utf-8")
        plan = module_runner.isolate_state(self.pack, self.out)
        args, env, _cfg = module_runner.start_command(bench, self.pack, 32768, self.out, plan,
                                                      ["--vram-experts", "0.7"])
        self.assertEqual(args[args.index("--pack") + 1], str(self.pack.resolve()))
        self.assertEqual(args[args.index("--max-context") + 1], "32768")
        self.assertEqual(args[args.index("--profile-out") + 1], str(self.out / "profile-this-run.bin"))
        self.assertIn("--profile-readonly", args)
        self.assertEqual(env["MAYA_DS4_SLOT_DIR"], str(self.out / "slots"))
        self.assertEqual(env["MAYA_GLM_P2P"], "0")
        self.assertEqual(args[-2:], ["--vram-experts", "0.7"])
        self.assertEqual(env["KESTREL_DS4_HELPER_GB"], "100")        # the bench config's settings carry over untouched
        self.assertNotIn("--profile-out", json.loads(bench.read_text())["args"], "the config was not written")
        plan2 = module_runner.isolate_state(self.pack, self.out)
        clash = Path(self.tmp.name) / "clash.json"
        clash.write_text(json.dumps({"exe": "/bin/true", "args": ["--pack", "/x", "--max-context", "8",
                                                                  "--profile-out", "/somewhere/else.bin"]}),
                         encoding="utf-8")
        with self.assertRaises(SystemExit) as got:
            module_runner.start_command(clash, self.pack, 32768, self.out, plan2)
        self.assertIn("will not pass it twice", str(got.exception))

    def test_pack_state_sees_add_remove_and_modify(self):
        before = module_runner.pack_state(self.pack)
        (self.pack / "lane-times.txt").write_text("ram\t9.0\n")
        (self.pack / "new-file.txt").write_text("x")
        os.remove(self.pack / "vram-late.txt")
        after = module_runner.pack_state(self.pack)
        changed = {k for k in after if before.get(k) != after[k]}
        self.assertEqual(changed, {"lane-times.txt", "new-file.txt"})
        self.assertEqual(sorted(set(before) - set(after)), ["vram-late.txt"])

    def test_a_directory_with_evidence_is_never_resumed(self):
        out = Path(self.tmp.name) / "used"
        out.mkdir()
        (out / "answers.jsonl").write_text("{}\n")
        with self.assertRaises(SystemExit) as got:
            module_runner.fresh_start_dir(out)
        self.assertIn("one engine process per directory", str(got.exception))
        self.assertEqual((out / "answers.jsonl").read_text(), "{}\n", "refusing must not disturb existing evidence")

    def test_the_engine_gate_refuses_a_live_engine_and_a_table_it_cannot_read(self):
        with tempfile.TemporaryDirectory() as fake:
            proc = Path(fake) / "proc"
            self.make_pid(proc, 100, ["/usr/bin/env", "other"], ppid=1)
            self.make_pid(proc, 101, [str(self.pack / ".." / "maya-ds4"), "--serve", "--pack", "/p"], ppid=1)
            with self.assertRaises(SystemExit) as got:
                module_runner.guard_no_live_engine(proc=str(proc), own_pid=100)
            self.assertIn("an engine is already running", str(got.exception))
            self.assertTrue((proc / "101").exists(), "detection only: the gate never touches the other process")
            # the same engine, but this run's own child: allowed
            (proc / "101" / "status").write_text("PPid:\t100\n")
            self.assertIsNone(module_runner.guard_no_live_engine(proc=str(proc), own_pid=100))
        with self.assertRaises(SystemExit) as got:
            module_runner.guard_no_live_engine(proc=str(self.pack / "no-such-proc"), own_pid=os.getpid())
        self.assertIn("cannot be read", str(got.exception))

    def test_the_wrapper_that_started_this_run_is_not_an_engine_beside_it(self):
        """`systemd-run --wait --pack …/maya-ds4` carries this start's own argv and outlives the exec: read as an engine
        beside the run, it refused four starts on a machine that had none beside them.  A carrier that is not this run's
        ancestry still is one, and a process that calls itself an engine is refused wherever it sits."""
        with tempfile.TemporaryDirectory() as fake:
            proc = Path(fake) / "proc"
            wrapped = ["systemd-run", "--user", "--collect", "--wait", "--pack", str(self.pack / "maya-ds4"), "--arm"]
            self.make_pid(proc, 9, wrapped, ppid=1)                              # (the unit this run runs under)
            self.make_pid(proc, 100, ["python3", "ds4-scored-run.py", "--pack", str(self.pack / "maya-ds4")], ppid=9)
            self.assertIsNone(module_runner.guard_no_live_engine(proc=str(proc), own_pid=100))
            self.make_pid(proc, 700, wrapped, ppid=1)                            # (another start, the same shape)
            with self.assertRaises(SystemExit) as got:
                module_runner.guard_no_live_engine(proc=str(proc), own_pid=100)
            self.assertIn("pid 700", str(got.exception))
            self.make_pid(proc, 800, ["maya-ds4", "--serve", "--pack", "/p"], ppid=1)
            (proc / "100" / "status").write_text("PPid:\t800\n")       # (… and one that started this run by its own name)
            with self.assertRaises(SystemExit) as got:
                module_runner.guard_no_live_engine(proc=str(proc), own_pid=100)
            self.assertIn("pid 800", str(got.exception))

    @staticmethod
    def make_pid(proc, pid, argv, ppid=1, exe=None):
        d = Path(proc) / str(pid)
        d.mkdir(parents=True)
        (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
        (d / "status").write_text("PPid:\t%d\n" % ppid)
        if exe:
            if not Path(exe).exists():                               # the caller's binary keeps its own bytes
                Path(exe).write_bytes(b"an engine nobody declared")
            os.symlink(exe, d / "exe")

    def test_engine_identity_reads_the_kernel_not_the_banner(self):
        with tempfile.TemporaryDirectory() as fake:
            proc = Path(fake) / "proc"
            binary = Path(fake) / "maya-ds4"
            binary.write_bytes(b"the validated build")
            digest = module_runner.sha256_file(binary)
            self.make_pid(proc, 10, [sys.executable, str(REPO / "serve" / "server.py"), "--engine", "maya"], ppid=1)
            self.make_pid(proc, 11, ["maya-ds4", "--serve", "--pack", "/p"], ppid=10, exe=str(binary))
            (proc / "11" / "environ").write_bytes(b"MAYA_GLM_P2P=0\0DS4_LANE_CAL=none\0")
            declared = {"MAYA_GLM_P2P": "0", "DS4_LANE_CAL": "none"}
            ident = module_runner.verify_engine(10, digest, declared, proc=str(proc))
            self.assertEqual(ident["pid"], 11)
            self.assertEqual(ident["sha256"], digest)
            with self.assertRaises(RuntimeError) as got:
                module_runner.verify_engine(10, "f" * 64, declared, proc=str(proc))
            self.assertIn("expected", str(got.exception))
            with self.assertRaises(RuntimeError) as got:
                module_runner.verify_engine(10, digest, {"MAYA_GLM_P2P": "1"}, proc=str(proc))
            self.assertIn("not started as the arm declared", str(got.exception))

    def test_a_request_is_greedy_thinking_off_and_streamed(self):
        body = module_runner.request_body("prompt", 640)
        self.assertEqual(body["temperature"], 0)
        # the OpenAI path reads chat_template_kwargs (serve/model_api.py:124); Anthropic's "thinking" field is ignored
        # there, so a preflight start asked with that field and got a thinking block on all eight items
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("thinking", body, "an ignored field is a claim about the switch, not the switch")
        self.assertTrue(body["stream"])
        self.assertEqual(body["max_tokens"], 640)
        self.assertEqual(body["messages"], [{"role": "user", "content": "prompt"}])

    def test_truncation_is_the_cap_not_a_missing_stop_word(self):
        self.assertTrue(module_runner.is_truncated("length", 640, 640))
        self.assertTrue(module_runner.is_truncated(None, 640, 640))
        self.assertFalse(module_runner.is_truncated("stop", 639, 640))
        self.assertFalse(module_runner.is_truncated("tool_calls", 640, 640))
        self.assertFalse(module_runner.is_truncated("stop", 640, 640), "an engine that says stop at the cap stopped")

    def test_the_stream_is_read_and_the_first_token_is_timed(self):
        events = [b"event: ping\n", b"\n",
                  b'data: {"choices":[{"delta":{"reasoning_content":"thin"}}]}\n\n',
                  b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n',
                  b'data: {"choices":[{"delta":{"content":"lo"},"finish_reason":null}]}\n\n',
                  b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
                  b'"usage":{"prompt_tokens":41,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":7}},'
                  b'"timings":{"prompt_n":34,"prompt_ms":200.0,"prompt_per_second":170.0,'
                  b'"predicted_n":2,"predicted_ms":40.0,"predicted_per_second":50.0}}\n\n',
                  b"data: [DONE]\n\n"]
        answer, reasoning, finish, usage, timings, ttft, ttft_reason, calls = module_runner.read_stream(
            FakeResponse(events, "text/event-stream; charset=utf-8"))
        self.assertEqual(answer, "Hello")
        self.assertEqual(reasoning, "thin")                        # with thinking off this is a finding, not an answer
        self.assertEqual(finish, "stop")
        self.assertEqual(calls, 0)
        self.assertEqual(usage["completion_tokens"], 2)
        self.assertEqual(timings["predicted_per_second"], 50.0)
        self.assertIsNotNone(ttft)
        self.assertLessEqual(ttft, ttft_reason if ttft_reason is not None else ttft)
        answer, _r, _f, usage, _t, ttft, _tr, _c = module_runner.read_stream(
            FakeResponse([json.dumps({"choices": [{"message": {"content": "one shot"}, "finish_reason": "stop"}],
                                      "usage": {"prompt_tokens": 5, "completion_tokens": 1}}).encode()],
                         "application/json"))
        self.assertEqual(answer, "one shot")
        self.assertIsNone(ttft, "a front end that did not stream has no first-token time; that is said, not zeroed")
        self.assertEqual(usage["prompt_tokens"], 5)


class Sampler(unittest.TestCase):
    """The sampler's key names are a contract with the report; the first version of it broke that contract silently."""

    MEMINFO = ("MemTotal:       131064692 kB\n"
               "MemAvailable:   31083644 kB\n"
               "GPUReclaim:     17825792 kB\n"
               "SwapTotal:             0 kB\n")

    def test_memavailable_and_gpureclaim_are_keyed_as_the_report_reads_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "meminfo"
            path.write_text(self.MEMINFO, encoding="utf-8")
            got = module_runner.meminfo_gib(str(path))
            self.assertEqual(sorted(got), ["gpureclaim_gib", "memavailable_gib"])
            self.assertAlmostEqual(got["memavailable_gib"], 31083644 / 1048576, places=6)
            self.assertAlmostEqual(got["gpureclaim_gib"], 17825792 / 1048576, places=6)

    def test_an_unreadable_meminfo_is_not_a_reading_of_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(module_runner.meminfo_gib(str(Path(tmp) / "absent")), {})

    @staticmethod
    def fake_proc(tmp, pid, argv, rss_kb):
        d = Path(tmp) / "proc" / str(pid)
        d.mkdir(parents=True)
        (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
        (d / "status").write_text("VmRSS:\t%d kB\nPPid:\t1\n" % rss_kb)
        return d.parent

    def test_engine_rss_is_the_process_holding_the_pack(self):
        """The first version asked `pgrep -f "--pack <path>"`, which reads as an option to pgrep: it found no process,
        and the start recorded no engine RSS while its VRAM figures went on looking healthy.  A missing figure is a
        missing figure - the sampler has to find the engine the way the gate does."""
        with tempfile.TemporaryDirectory() as tmp:
            proc = self.fake_proc(tmp, 4242, ["maya-ds4", "--serve", "--pack", "/models/pack"], 8 * 1048576)
            self.fake_proc(tmp, 4243, ["python3", "serve/server.py", "--engine", "maya", "--config", "c.json"], 512)
            empty = str(Path(tmp) / "nothing")
            sampler = module_runner.Sample("/models/pack", drm=empty, meminfo=empty, proc=str(proc))
            self.assertAlmostEqual(sampler.engine_rss(), 8.0, places=6)
            other = module_runner.Sample("/models/other-pack", drm=empty, meminfo=empty, proc=str(proc))
            self.assertIsNone(other.engine_rss(), "an engine holding a different pack is not this run's memory")

    def test_free_memory_folds_as_a_floor_and_use_as_a_ceiling(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = str(Path(tmp) / "nothing")
            sampler = module_runner.Sample("/models/pack", drm=empty, meminfo=empty, proc=empty)
            readings = [{"card1:discrete:vram_free_mib": 900.0, "card1:discrete:gtt_gib": 40.0,
                         "engine_rss_gib": 60.0, "memavailable_gib": 30.0},
                        {"card1:discrete:vram_free_mib": 700.0, "card1:discrete:gtt_gib": 91.0,
                         "engine_rss_gib": 80.0, "memavailable_gib": 22.0}]
            for reading in readings:
                sampler.measure = lambda reading=reading: reading
                sampler.observe()
            self.assertEqual(sampler.peak["card1:discrete:vram_free_mib"], 700.0)   # the reserve is a floor question
            self.assertEqual(sampler.peak["memavailable_gib"], 22.0)
            self.assertEqual(sampler.peak["card1:discrete:gtt_gib"], 91.0)
            self.assertEqual(sampler.peak["engine_rss_gib"], 80.0)

    def test_one_gpu_gives_one_card_entry(self):
        """renderD128 is card1 behind a render node and reports the same numbers: sampling both turns one GPU into two
        columns in the report's memory table."""
        with tempfile.TemporaryDirectory() as tmp:
            drm = Path(tmp) / "drm"
            # card2 is rig-01's 8060S: its 512 MiB dedicated slice is over the sampler's 20 MiB line, so the label
            # it gets ("discrete") means "has a VRAM pool of its own", not "is a discrete card" - which is what the
            # report's per-card column says it is reporting, and what the Phase 4 evidence recorded under the same keys
            for node, total in (("card1", 32 * 2**30), ("card2", 512 * 2**20), ("card3", 8 * 2**20),
                                ("renderD128", 32 * 2**30), ("renderD129", 512 * 2**20),
                                ("card1-HDMI-A-1", 32 * 2**30)):
                (drm / node / "device").mkdir(parents=True)
                (drm / node / "device" / "mem_info_vram_total").write_text(str(total))
            sampler = module_runner.Sample("--pack nowhere", drm=str(drm), meminfo=str(Path(tmp) / "none"))
            self.assertEqual(sorted(sampler.cards), ["card1", "card2", "card3"])
            self.assertEqual(sampler.cards["card1"][1], "discrete")
            self.assertEqual(sampler.cards["card2"][1], "discrete")
            self.assertEqual(sampler.cards["card3"][1], "apu")


class FakeResponse:
    """A `urllib` response: headers plus the line iteration the reader consumes."""

    def __init__(self, lines, content_type):
        self.lines, self.headers = lines, {"Content-Type": content_type}

    def __iter__(self):
        return iter(self.lines)

    def read(self):
        return b"".join(self.lines)

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False


# ------------------------------------------------------------------ the functional smoke, without an engine
def smoke_row(name, **facts):
    return dict({"name": name, "ok": True, "answer": "", "reasoning_chars": 0, "tool_calls": 0, "produced": 0,
                 "finish": "stop", "truncated": False}, **facts)


class Smoke(unittest.TestCase):
    """Seven prompts that ask what forty text questions cannot: does the vision tower run, does a tool get called,
    does a tool result come back through the template, does thinking turn on when asked."""

    def test_the_sidecar_names_seven_prompts_each_with_a_pass_mark(self):
        spec = json.loads(SMOKE7.read_text(encoding="utf-8"))
        self.assertEqual([row["name"] for row in spec["prompts"]],
                         ["reason", "coding", "tools", "vision", "facts", "multi", "toolret"])
        for prompt in spec["prompts"]:
            self.assertTrue(prompt.get("asks"), "%s says nothing about what it shows" % prompt["name"])
            self.assertIsInstance(prompt["enable_thinking"], bool)
            self.assertTrue(prompt.get("expect"), "%s has no pass mark, so it cannot fail" % prompt["name"])
        self.assertEqual({row["name"] for row in spec["prompts"] if row.get("tools")}, {"tools", "toolret"})
        self.assertEqual([row["name"] for row in spec["prompts"] if row.get("image")], ["vision"])

    def sidecar_in(self, tmp, picture=None):
        """A copy of the sidecar in a directory of its own, optionally with a picture beside it."""
        here = Path(tmp) / ("sidecar-%s" % (picture or "empty"))
        here.mkdir(parents=True)
        copy = here / SMOKE7.name
        copy.write_bytes(SMOKE7.read_bytes())
        if picture is not None:
            (here / "maya-logo.png").write_bytes(picture)
        return copy

    def test_the_picture_is_chosen_by_digest_and_a_prompt_without_one_is_not_asked(self):
        """The packs carry no picture, so the committed copy beside the sidecar is the check.  A file that is not these
        bytes is a different question that the report would still have called `vision`, and validate.py's
        `missing.png` fallback could report a description of nothing as a vision result."""
        good = (HERE / "maya-logo.png").read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            pack = Path(tmp) / "pack"
            pack.mkdir()
            _spec, entries = module_runner.smoke_bodies(SMOKE7, pack)          # committed copy, no pack picture
            vision = [entry for entry in entries if entry["name"] == "vision"][0]
            self.assertIsNone(vision["missing"])
            self.assertEqual(vision["picture_from"], str(HERE))
            parts = vision["body"]["messages"][0]["content"]
            self.assertTrue([p for p in parts if p.get("type") == "image_url"][0]["image_url"]["url"]
                            .startswith("data:image/png;base64,"))
            self.assertNotIn("missing.png", json.dumps(vision["body"]))

            wrong = self.sidecar_in(tmp, picture=b"\x89PNG\r\n\x1a\nnot the frozen logo")
            _spec, entries = module_runner.smoke_bodies(wrong, pack)
            vision = [entry for entry in entries if entry["name"] == "vision"][0]
            self.assertIn("frozen with", vision["missing"])
            asked = module_runner.ask_smoke(8111, "key", vision)
            self.assertFalse(asked["ok"])
            self.assertIn("frozen with", asked["error"])
            self.assertNotIn("answer", asked)                          # nothing was asked, so nothing can be described

            nowhere = self.sidecar_in(tmp)                             # sidecar directory with no picture either
            (pack / "maya-logo.png").write_bytes(good)                 # ...but the pack has the real one
            _spec, entries = module_runner.smoke_bodies(nowhere, pack)
            vision = [entry for entry in entries if entry["name"] == "vision"][0]
            self.assertIsNone(vision["missing"])
            self.assertEqual(vision["picture_from"], str(pack))

            (pack / "maya-logo.png").write_bytes(b"other bytes")
            _spec, entries = module_runner.smoke_bodies(nowhere, pack)
            vision = [entry for entry in entries if entry["name"] == "vision"][0]
            self.assertIn("no maya-logo.png", vision["missing"])             # the sidecar's copy is absent...
            self.assertIn("this check was frozen with", vision["missing"])  # ...and the pack's is not these bytes

            tools = [entry for entry in entries if entry["name"] == "tools"][0]
            self.assertEqual(tools["body"]["tools"][0]["function"]["name"], "get_weather")
            thinking = [entry["body"]["chat_template_kwargs"]["enable_thinking"] for entry in entries]
            self.assertEqual(thinking, [True] + [False] * 6, "only `reason` asks for thinking, by name")

    def test_a_check_says_what_it_needed_to_see(self):
        check = module_report.smoke_check
        self.assertEqual(check([{"kind": "tool_calls", "min": 1}], smoke_row("tools", tool_calls=1)), (True, "shown"))
        self.assertEqual(check([{"kind": "tool_calls", "min": 1}], smoke_row("tools", answer="sunny in Berlin")),
                         (False, "0 tool call(s), wanted 1"))
        self.assertEqual(check([{"kind": "reasoning"}], smoke_row("reason", answer="x" * 200)),
                         (False, "no reasoning block: thinking did not turn on"))
        self.assertEqual(check([{"kind": "min_chars", "min": 40}], smoke_row("reason", answer="too short")),
                         (False, "9 characters, wanted 40"))
        self.assertEqual(check([{"kind": "contains_any", "any": ["nile", "amazon"]}],
                               smoke_row("facts", answer="1. Amazon 6992 km")), (True, "shown"))
        self.assertEqual(check(None, smoke_row("vision", answer="anything")),
                         (None, "no sidecar beside this start: nothing was asked to be shown"))
        self.assertEqual(check([{"kind": "min_chars", "min": 5}],
                               {"name": "vision", "ok": False, "error": "connection refused"})[0], False)
        self.assertEqual(check([{"kind": "min_chars", "min": 4}], smoke_row("facts", answer="Nile", truncated=True)),
                         (True, "cut at its token cap"))


# ------------------------------------------------------------------ the pipeline, end to end
class FakeStart:
    """One synthetic engine start: the answer text, the engine's own figures, and the identity record around them."""

    def __init__(self, root, arm, index, answers, pack, peaks=None, extra=()):
        self.dir = Path(root) / ("%s-%d%s" % (arm, index, "-extra" if extra else ""))
        self.dir.mkdir(parents=True)
        self.arm, self.start_index = arm, index
        self.records = []
        for item_id, kind in answers.items():
            answer = self.answer_for(item_id, kind)
            self.records.append({"id": item_id, "category": ITEMS[item_id]["category"], "answer": answer,
                                 "reasoning": "", "tool_calls": 0, "finish": kind == "truncated" and "length" or "stop",
                                 "produced": 120, "completion_tokens": 120, "prompt_tokens": 100, "cached": 4,
                                 "reused": 4, "prompt_ms": 500.0, "decode_ms": 2000.0, "ttft_s": 0.42,
                                 "wall_s": 2.6, "max_tokens": int(ITEMS[item_id]["max_tokens"]),
                                 "truncated": kind == "truncated",
                                 "timings": {"prompt_n": 96, "prompt_ms": 500.0, "prompt_per_second": 192.0,
                                             "predicted_n": 120, "predicted_ms": 2000.0,
                                             "predicted_per_second": 60.0},
                                 "arm": arm, "start_index": index})
        write_jsonl(self.dir / "answers.jsonl", self.records)
        (self.dir / "start-summary.json").write_text(json.dumps({
            "arm": arm, "start_index": index, "role": "primary" if index <= 3 else "diagnostic",
            "expect_starts": 3, "pack": str(pack), "ctx": 32768, "corpus": SUBSET.name,
            "corpus_manifest": json.loads((SUBSET / "manifest.json").read_text())["manifest_sha256"],
            "engine_args": ["--pack", str(pack), "--max-context", "32768", "--mmap-experts", "on",
                            "--profile-readonly", "--profile-out", str(self.dir / "profile-this-run.bin")],
            "declared_env": {"MAYA_GLM_P2P": "0", "MAYA_DS4_LT_STORE": str(self.dir / "lt-picks.txt"),
                             "DS4_LANE_CAL": str(self.dir / "lane-times.txt")},
            "mutable_state": {"lane-times.txt": {"mode": "copy", "in_pack": False},
                              "expert-profile.bin": {"mode": "readonly", "in_pack": True}},
            "identity": {"pid": 4000 + index, "exe": "/rig/build/maya-ds4", "sha256": "a" * 64},
            "ready_s": 58.0 + index, "total_s": 300.0 + index, "answered": len(self.records), "stop_reason": None,
            "pack_modified": False, "peaks": peaks or {"engine_rss_gib": 88.0, "memavailable_gib": 24.0,
                                                       "card0:apu:gtt_gib": 91.0, "card0:apu:vram_free_mib": 1180.0,
                                                       "card1:discrete:vram_free_mib": 700.0,
                                                       "gpureclaim_gib": 190.0}}, indent=1), encoding="utf-8")

    def write_smoke(self, rows):
        """The functional prompts this start was asked after its items, with the sidecar that says what each had to
        show.  Separate from the constructor because not every fixture start is asked them, and a report has to be
        able to tell "not asked" from "asked and failed"."""
        write_jsonl(self.dir / "smoke.jsonl", [dict(row, arm=self.arm, start_index=self.start_index) for row in rows])
        (self.dir / "smoke-sidecar.json").write_bytes(SMOKE7.read_bytes())

    @staticmethod
    def answer_for(item_id, kind):
        answer = ANSWERS[item_id]
        if kind == "pass":
            return answer["gold"] if isinstance(answer["gold"], str) else str(answer["gold"])
        if kind == "truncated":
            return answer["validation"]["bad"][0]
        return answer["validation"]["bad"][0]


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.pack_a = cls.root / "pack-gguf" / "maya-ds4"
        cls.pack_b = cls.root / "pack-exl3" / "maya-ds4"
        for pack in (cls.pack_a, cls.pack_b):
            (pack / "tokenizer").mkdir(parents=True)
        # 8 preflight items. gguf-xs fails rsn-39 in every start and truncates ext-15 in every start; exl3-29 passes
        # them all, except that ins-08 passes in starts 1 and 3 and fails in start 2 - so it is unstable, which the
        # merge must call a failure and the repeatability table must name.
        cls.base_a = {i: "pass" for i in PREFLIGHT_IDS}
        cls.base_a["rsn-39"] = "fail"
        cls.base_a["ext-15"] = "truncated"
        cls.base_b = {i: "pass" for i in PREFLIGHT_IDS}
        cls.starts_a = [FakeStart(cls.root, "gguf-xs", n, dict(cls.base_a), cls.pack_a) for n in (1, 2, 3)]
        cls.starts_b = []
        for n in (1, 2, 3):
            per = dict(cls.base_b)
            if n == 2:
                per["ins-08"] = "fail"
            cls.starts_b.append(FakeStart(cls.root, "exl3-29", n, per, cls.pack_b))
        # every primary start is also asked the functional prompts; the Maya-XS arm cannot read the picture in its
        # second start, which is the case the report must not average away
        for start in cls.starts_a + cls.starts_b:
            missing = start.arm == "gguf-xs" and start.start_index == 2
            start.write_smoke([smoke_row("tools", answer="", tool_calls=1, produced=12),
                               smoke_row("vision", answer="" if missing else "a blue ring on a white field",
                                         ok=not missing, produced=0 if missing else 11,
                                         **({"error": "no maya-logo.png in /rig/packs/maya-ds4"} if missing else {})),
                               smoke_row("reason", answer="Rayleigh scattering, and the longer path at horizon",
                                         reasoning_chars=412, produced=210)])
        cls.addClassCleanup(cls.tmp.cleanup)

    def spec(self, extra_a=(), extra_b=()):
        parts = ["%s=%s" % (arm, start.dir) for arm, starts in (("gguf-xs", self.starts_a), ("exl3-29", self.starts_b))
                 for start in starts]
        parts += ["%s=%s" % ("gguf-xs", d) for d in extra_a] + ["%s=%s" % ("exl3-29", d) for d in extra_b]
        return ",".join(parts)

    def report(self, tag="report", argv=(), extra_a=(), extra_b=()):
        out = Path(self.tmp.name) / ("report-%s-%d.md" % (tag, time.time_ns()))
        result = run_tool(REPORT, "--corpus", str(SUBSET), "--runs", self.spec(extra_a, extra_b), "--out", str(out),
                          "--no-sandbox", *argv)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return out.read_text(encoding="utf-8")

    def test_the_functional_checks_are_reported_and_stay_out_of_the_accuracy(self):
        text = self.report(tag="smoke")
        self.assertIn("## Functional checks (not graded)", text)
        self.assertIn("`ds4-smoke-1`", text)
        self.assertRegex(text, r"\| `tools` \| [^|]* \| ✓ 3/3 \| ✓ 3/3 \|")
        self.assertRegex(text, r"\| `vision` \| [^|]* \| ✓ 3/3 \| ✗ 2/3 \(")
        self.assertIn("no maya-logo.png", text)
        self.assertIn("**gguf-xs start 2, `vision`**", text)
        self.assertIn("`reason`", text)
        # the accuracy tables above are unchanged by their presence: the same counts the graded items alone give
        self.assertRegex(text, r"\| overall \| 7/8 = 87\.5 % [^|]* \| 6/8 = 75\.0 %")

    def test_the_pipeline_reports_named_arms_and_three_starts(self):
        text = self.report(tag="main")
        self.assertIn("# The 1214 routes, scored: exl3-29 against gguf-xs", text)
        self.assertNotIn("turbo", text.lower(), "the GLM arm names must not leak into a route comparison")
        self.assertNotIn("nonturbo", text.lower())
        # merged accuracy, by hand: exl3-29 loses only ins-08 (its start 2), gguf-xs loses rsn-39 and ext-15
        self.assertRegex(text, r"\| overall \| 7/8 = 87\.5 % [^|]* \| 6/8 = 75\.0 %")
        self.assertRegex(text, r"\| instruction \| 1/2 = 50\.0 % [^|]* \| 2/2 = 100\.0 %")
        self.assertRegex(text, r"\| reasoning \| 2/2 = 100\.0 % [^|]* \| 1/2 = 50\.0 %")
        # a truncated answer is graded like any other and counted separately: ext-15 fails gguf-xs on every start
        self.assertRegex(text, r"\| extraction \| 2/2 = 100\.0 % [^|]* \| 1/2 = 50\.0 %")
        self.assertIn("counted, not silently scored: exl3-29 0; gguf-xs 3.", text)
        # a stable fail is a disagreement, not an instability: rsn-39 is named as a disagreement, never as unrepeatable
        self.assertIn("### rsn-39 - exl3-29 only", text)
        self.assertIn("### ext-15 - exl3-29 only", text)
        self.assertNotIn("| rsn-39 |", text)
        self.assertRegex(text, r"\| gguf-xs \| 8 \| 8 \(100 %\) \| none \|")
        # and the item that disagrees with itself inside one arm is called a failure and named as unrepeatable
        self.assertRegex(text, r"\| exl3-29 \| 8 \| 7 \(88 %\) \| ins-08 \['pass', 'fail', 'pass'\] \|")
        self.assertNotIn("unstable", text.lower())
        # McNemar over the 8 items both arms scored: 2 passed only by exl3-29, 1 only by gguf-xs
        self.assertIn("n (items scored in both arms)      8", text)
        self.assertIn("McNemar exact two-sided p = 1.0000", text)
        self.assertIn("2 were passed only by exl3-29 and 1 only by gguf-xs", text)
        self.assertIn("Coding pass@1 (every hidden test passing, all-or-nothing): exl3-29 2/2, gguf-xs 2/2", text)
        # performance and memory come from the records, not from a re-run
        self.assertIn("| gguf-xs | 60.0 | 0.420 | 0.420 | 192.0 | 60.00 | 2.60 | 62 | 2880 / 8832 | 3 | n/a |", text)
        self.assertIn("engine RSS max GiB", text)
        self.assertRegex(text, r"\| gguf-xs \| 1 \| 88\.00 \| 24\.00 \| 91\.00 \| 190\.00 \| 1180\.00 \| 700\.00 \|")
        self.assertIn("least free VRAM MiB (card1:discrete:vram_free_mib)", text)
        self.assertIn("mutable state: expert-profile.bin readonly (in pack); lane-times.txt copy (absent)", text)

    def test_the_route_difference_is_stated_from_the_record(self):
        text = self.report(tag="diff")
        self.assertIn("## What differs between the arms, read off what ran", text)
        # the columns follow the arms' sorted names, so exl3-29's pack is the first value
        self.assertIn("| `--pack` | %s | %s |" % (self.pack_b, self.pack_a), text)
        self.assertNotIn("| `--max-context` |", text, "an argument both arms ran with the same value is not a difference")
        env_line = [line for line in text.splitlines()
                    if line.startswith("Settings the two arms were told differently:")][0]
        # the mutable state lives in the run directory, so its path differs per start by design and is named;
        # a setting held equal across the arms is not reported as a difference at all
        self.assertIn("`DS4_LANE_CAL`", env_line)
        self.assertIn("`MAYA_DS4_LT_STORE`", env_line)
        self.assertNotIn("MAYA_GLM_P2P", env_line)
        self.assertIn("rendered by its own pack's chat template and tokenizer", text)
        self.assertIn("no per-token identity between the arms is expected or claimed", text)

    def test_a_fourth_start_is_reported_and_kept_out_of_the_paired_test(self):
        without = self.report(tag="three")
        extra = FakeStart(self.root, "gguf-xs", 4, {i: "pass" for i in PREFLIGHT_IDS}, self.pack_a, extra=[4])
        with_fourth = self.report(extra_a=[extra.dir], tag="four")
        self.assertEqual(without.split("## Does the route repeat itself")[0],
                         with_fourth.split("## Does the route repeat itself")[0],
                         "a diagnostic start moved the accuracy or the paired test")
        self.assertIn("| gguf-xs | 4 | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 60.00 | 0.420 | 304.0 |", with_fourth)
        self.assertIn("kept out of the paired test", with_fourth)
        self.assertIn("excluded from the accuracy figures", with_fourth)

    def test_the_frozen_glm_report_still_refuses_these_arms(self):
        """Correction 1 preserved: the GLM report's own gate stands, so nothing here quietly reuses its tool."""
        r = run_tool(GLM_REPORT, "--corpus", str(SUBSET), "--runs", self.spec())
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("Turbo against non-Turbo, two starts each", r.stdout + r.stderr)

    def test_the_loader_refuses_evidence_that_cannot_be_trusted(self):
        items, _manifest, _notes = module_report.load_corpus(SUBSET)
        scorer = module_report.load_module("scorer_for_test", HERE / "khv-scored-score.py")
        spec = self.spec()
        module_report.load_runs(spec, items, scorer, run=module_report.unsandboxed_runner())
        duplicate = spec + "," + "gguf-xs=%s" % self.starts_a[1].dir
        with self.assertRaises(SystemExit) as got:
            module_report.load_runs(duplicate, items, scorer, run=module_report.unsandboxed_runner())
        self.assertIn("given twice", str(got.exception))
        mislabelled = self.starts_b[0].dir
        summary = json.loads((mislabelled / "start-summary.json").read_text())
        summary["arm"] = "something-else"
        (mislabelled / "start-summary.json").write_text(json.dumps(summary), encoding="utf-8")
        try:
            with self.assertRaises(SystemExit) as got:
                module_report.load_runs(self.spec(), items, scorer, run=module_report.unsandboxed_runner())
            self.assertIn("files it under", str(got.exception))
        finally:                                          # leave the shared fixture as the other tests expect it
            summary["arm"] = "exl3-29"
            (mislabelled / "start-summary.json").write_text(json.dumps(summary), encoding="utf-8")
        bare = Path(self.tmp.name) / "answers-without-identity"
        bare.mkdir()
        (bare / "answers.jsonl").write_text(json.dumps(self.starts_a[0].records[0]) + "\n", encoding="utf-8")
        with self.assertRaises(SystemExit) as got:
            module_report.load_runs("gguf-xs=%s" % bare, items, scorer, run=module_report.unsandboxed_runner())
        self.assertIn("no start-summary.json", str(got.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
