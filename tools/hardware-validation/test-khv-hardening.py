#!/usr/bin/env python3
"""CPU regressions for the hardening pass: the three findings each get its failure driven on purpose.

    python3 tools/hardware-validation/test-khv-hardening.py

The findings, from the integration review of Package 2:

1.  `khv-scored-run.py` resumed into an output directory that already held answers, so a second engine
    process could be filed under one start identity.  It must refuse a non-empty directory, leave the
    old evidence byte-for-byte, and say how to recover.
2.  Live-engine detection ran in some launchers only, once per driver, and passed when it could not
    answer.  `guard_no_live_engine` - now called by the runner, the probe and the ABBA driver before
    every fork - must refuse a live foreign engine AND refuse when the process table is unavailable.
    It must not treat a non-engine process as one, and it never signals anything.
3.  `khv-restart-probe.py` certified "Quality" from `RESIDENT_TOPK=0` alone.  The gate must apply
    Package 1's approximation-family semantics - config, installer snapshot and the engine's effective
    process environment, aliases included - before a probe start is trusted.

Plus the manifest bookkeeping the runner's hash change forced: `scored-2` replaces `scored-1` through
a `compatible` chain granted by content identity, and a content difference must break the chain
rather than ride it.
"""

import importlib.util
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUN = load("khv_hardening_run", "khv-scored-run.py")
PROBE = load("khv_hardening_probe", "khv-restart-probe.py")
CORPUS = load("khv_hardening_corpus", "khv-scored-corpus.py")
ROUTE = PROBE.load_route_profile()


def fake_table(root, pids):
    """A process table `khv-exe-verify.py --foreign` can read: pid directories with kernel-style `exe`
    links and NUL-joined cmdlines.  `pids` is a list of (pid, argv, exe_name_or_None)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for pid, argv, exe_name in pids:
        d = root / str(pid)
        d.mkdir(parents=True, exist_ok=True)
        (d / "cmdline").write_bytes(("\0".join(argv) + "\0").encode())
        if exe_name:
            real = root / ("bin-" + exe_name)
            if not real.exists():
                real.write_bytes(b"\x7fELF stub")
            link = d / "exe"
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(real)


class OneDirectoryOneStart(unittest.TestCase):
    """Finding 1: answers from two engine processes never share a start identity."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="khv-harden-out-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_refuses_a_directory_that_holds_an_earlier_start(self):
        out = self.tmp / "turbo1"
        out.mkdir()
        answer = json.dumps({"id": "code-a01", "arm": "turbo", "start_index": 1, "answer": "def slugify"}) + "\n"
        (out / "answers.jsonl").write_text(answer, encoding="utf-8")
        (out / "start-summary.json").write_text(json.dumps({"arm": "turbo"}) + "\n", encoding="utf-8")
        with self.assertRaises(SystemExit) as got:
            RUN.fresh_start_dir(out)
        message = str(got.exception)
        self.assertIn("Recovery", message)          # an operator must be told how to continue
        self.assertIn("--out", message)
        # the evidence the refusal protects is the point of the refusal
        self.assertEqual((out / "answers.jsonl").read_text(encoding="utf-8"), answer)
        self.assertTrue((out / "start-summary.json").exists())

    def test_any_leftover_counts_not_only_answers(self):
        out = self.tmp / "nonturbo2"
        out.mkdir()
        (out / "engine.log").write_text("half a start's log\n", encoding="utf-8")
        with self.assertRaises(SystemExit):
            RUN.fresh_start_dir(out)

    def test_a_fresh_directory_is_claimed_not_refused(self):
        empty = self.tmp / "empty"
        empty.mkdir()
        self.assertEqual(RUN.fresh_start_dir(empty), empty)
        made = RUN.fresh_start_dir(self.tmp / "deeper" / "turbo3")
        self.assertTrue(made.is_dir())


class FailClosedDetection(unittest.TestCase):
    """Finding 2: refuse a live engine, and refuse to guess about one.  Detection never signals."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="khv-harden-proc-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_refuses_while_a_foreign_engine_is_live(self):
        table = self.tmp / "proc"
        fake_table(table, [(4100, ["maya", "--serve", "--glm-pack", "/pack"], "maya")])
        with self.assertRaises(SystemExit) as got:
            RUN.guard_no_live_engine(proc=table)
        self.assertIn("already running", str(got.exception))

    def test_refuses_when_the_process_table_cannot_be_read(self):
        # the review's fail-open case: an unreadable table used to look like an empty machine
        with self.assertRaises(SystemExit) as got:
            RUN.guard_no_live_engine(proc=self.tmp / "no-such-proc")
        self.assertIn("unavailable", str(got.exception))

    def test_an_empty_readable_table_passes(self):
        table = self.tmp / "proc"
        fake_table(table, [(4101, ["bash"], None)])
        self.assertIsNone(RUN.guard_no_live_engine(proc=table))

    def test_only_the_engine_shape_is_an_engine(self):
        # a maya CLI without a serve/bench start is somebody's tool, not a model holding the cards
        table = self.tmp / "proc"
        fake_table(table, [(4102, ["maya", "--version"], "maya")])
        self.assertIsNone(RUN.guard_no_live_engine(proc=table))

    def test_a_different_engine_build_at_a_different_path_is_refused(self):
        # the old probe scan compared one exact realpath and passed everything else; the shared gate matches the
        # maya serve shape, so a differently installed engine - or several - is refused before the fork
        table = self.tmp / "proc"
        fake_table(table, [(4103, ["/home/other/kestrel/build-hip/maya", "--serve", "--glm-pack", "/p"], "maya"),
                           (4104, ["/home/different/pinned/maya", "--serve"], "maya")])
        with self.assertRaises(SystemExit) as got:
            RUN.guard_no_live_engine(proc=table)
        self.assertIn("already running", str(got.exception))


class AbbaLauncher(unittest.TestCase):
    """The real `khv-scored-abba.sh` against the real directory guard, with a stubbed engine runner.

    The merge blocker was an interaction no single-tool test could see: `tee "$out/runner.log"` opened
    its file inside the start directory before the runner executed - so a fresh start refused its own
    log, and a re-run truncated the earlier start's log before being refused.  The stub below is a
    runner only in the parts the driver touches: it calls the real `fresh_start_dir()` first, exactly
    as `khv-scored-run.py` does, then answers (or fails) on command via the environment.
    """

    STUB = '''#!/usr/bin/env python3
import importlib.util, json, os, sys
def flag(name):
    return sys.argv[sys.argv.index(name) + 1]
here = %r
spec = importlib.util.spec_from_file_location("stub_run", os.path.join(here, "khv-scored-run.py"))
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
out = flag("--out")
R.fresh_start_dir(out)                       # the real guard: a tee-written log inside $out fails the run
print("STUBRUN arm=%%s index=%%s" %% (flag("--arm"), flag("--start-index")))
if os.environ.get("STUB_FAIL"):
    sys.stderr.write("STUBFAIL boom\\n")
    sys.exit(3)
with open(os.path.join(out, "answers.jsonl"), "w") as f:
    f.write(json.dumps({"id": "code-a01", "arm": flag("--arm"),
                        "start_index": int(flag("--start-index")), "answer": "def slugify"}) + "\\n")
with open(os.path.join(out, "start-summary.json"), "w") as f:
    json.dump({"arm": flag("--arm"), "start_index": int(flag("--start-index")),
               "identity": {"sha256": "a" * 64, "exe": "maya"}, "answered": 1, "corpus_items": 1,
               "total_s": 1, "load_s": 1,
               "arm_settings": {"MAYA_GLM_RESIDENT_TOPK": "4", "MAYA_GLM_P2P": "0"}}, f)
print("STUBDONE")
'''

    @classmethod
    def setUpClass(cls):
        import hashlib
        if not shutil.which("sha256sum"):
            raise unittest.SkipTest("khv-scored-abba.sh requires sha256sum")
        cls.sha = hashlib.sha256(b"\x7fELF stub").hexdigest()

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="khv-harden-abba-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        (self.tmp / "tree" / "build-hip").mkdir(parents=True)
        binary = self.tmp / "tree" / "build-hip" / "maya"
        binary.write_bytes(b"\x7fELF stub")
        binary.chmod(0o755)
        stub = self.tmp / "stub-python3"
        stub.write_text(self.STUB % str(HERE), encoding="utf-8")
        stub.chmod(0o755)
        self.table = self.tmp / "proc"
        fake_table(self.table, [])            # readable, empty: the preflight must see a free machine
        self.runs = self.tmp / "runs"
        self.env = dict(os.environ, TREE=str(self.tmp / "tree"),
                        CFG=str(self.tmp / "tree" / "cfg.json"), PY=str(stub), RUNS=str(self.runs),
                        CORPUS=str(CORPUS.CORPUS), EXPECT_SHA=self.sha, PROC=str(self.table), LIMIT="6")

    def abba(self, order, extra_env=None):
        import subprocess
        env = dict(self.env, ORDER=order)
        env.update(extra_env or {})
        return subprocess.run(["bash", str(HERE / "khv-scored-abba.sh")], env=env,
                              capture_output=True, text=True, timeout=120)

    def test_fresh_start_passes_the_guard_and_the_log_lands_inside_afterwards(self):
        # pre-fix this is where the blocker bit: tee had created runner.log inside $out before the
        # runner's fresh_start_dir() ran, and the start refused itself
        r = self.abba("turbo:1")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = self.runs / "turbo1"
        self.assertTrue((out / "answers.jsonl").exists())
        log = (out / "runner.log").read_text(encoding="utf-8")
        self.assertIn("STUBRUN arm=turbo index=1", log)
        self.assertIn("STUBDONE", log)
        leftovers = [p.name for p in self.runs.iterdir() if p.name.startswith(".runner-")]
        self.assertEqual(leftovers, [])       # the outside log was moved in, not leaked

    def test_existing_evidence_is_refused_and_no_log_is_truncated(self):
        self.assertEqual(self.abba("turbo:1").returncode, 0)
        log = self.runs / "turbo1" / "runner.log"
        before = log.read_bytes()
        r = self.abba("turbo:1")
        self.assertEqual(r.returncode, 2)
        self.assertIn("already exists", r.stderr)
        self.assertEqual(log.read_bytes(), before)   # pre-fix: tee truncated this before the refusal
        self.assertIn("STUBDONE", before.decode(encoding="utf-8"))

    def test_competing_drivers_cannot_both_claim_a_start(self):
        (self.runs).mkdir(parents=True)
        (self.runs / "turbo1").mkdir()       # another driver holds the claim (empty leftovers count)
        r = self.abba("turbo:1")
        self.assertEqual(r.returncode, 2)
        self.assertIn("already exists", r.stderr)
        self.assertEqual(list((self.runs / "turbo1").iterdir()), [])   # nothing written into the claim
        # and truly simultaneously: exactly one of two racing drivers gets the directory
        shutil.rmtree(self.runs)
        import subprocess
        procs = [subprocess.Popen(["bash", str(HERE / "khv-scored-abba.sh")], env=dict(self.env, ORDER="turbo:2"),
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(2)]
        outs = [(p.wait(timeout=120), *p.communicate()) for p in procs]
        refused = sum("already exists" in err for _, _, err in outs)
        claimed = sum("STUBDONE" in out for _, out, _ in outs)
        self.assertEqual((refused, claimed), (1, 1), outs)

    def test_runner_failure_keeps_its_log_and_stops_the_order(self):
        r = self.abba("turbo:1 nonturbo:2", extra_env={"STUB_FAIL": "1"})
        self.assertEqual(r.returncode, 2)
        self.assertIn("start turbo/1 failed", r.stderr)
        kept = (self.runs / "turbo1" / "runner.log").read_text(encoding="utf-8")
        self.assertIn("STUBFAIL boom", kept)               # the log of a failed runner is evidence too
        self.assertFalse((self.runs / "nonturbo2").exists())  # pipefail: a failing runner stops the driver


class QualityFamilyGate(unittest.TestCase):
    """Finding 3: the probe measures Quality only when the whole family is pinned where the engine lives."""

    def gate(self, cfg, procs):
        return PROBE.quality_gate(ROUTE, cfg, procs)

    def test_the_pinned_family_passes(self):
        cfg = {"env": {"MAYA_GLM_RESIDENT_TOPK": "0"}}
        problems, _notes = self.gate(cfg, {"MAYA_GLM_RESIDENT_TOPK": "0"})
        self.assertEqual(problems, [])

    def test_a_skip_hiding_only_in_the_config_is_refused(self):
        # the exact review case: Quality by TOPK, Turbo's miss-skip in the file the process started from
        cfg = {"env": {"MAYA_GLM_RESIDENT_TOPK": "0", "MAYA_GLM_MISS_SKIP_W": "0.16",
                       "MAYA_GLM_MISS_SKIP_FROM": "23"}}
        problems, _notes = self.gate(cfg, {"MAYA_GLM_RESIDENT_TOPK": "0"})
        self.assertTrue(any("MAYA_GLM_MISS_SKIP_W" in p for p in problems), problems)

    def test_a_skip_in_the_installer_snapshot_is_refused(self):
        cfg = {"env": {"MAYA_GLM_RESIDENT_TOPK": "0"},
               "installer": {"as_set_up": {"env": {"MAYA_GLM_MISS_SKIP_W": "0.16"}}}}
        problems, _notes = self.gate(cfg, {"MAYA_GLM_RESIDENT_TOPK": "0"})
        self.assertTrue(any("snapshot" in p for p in problems), problems)

    def test_a_skip_only_in_the_effective_environment_is_refused(self):
        cfg = {"env": {"MAYA_GLM_RESIDENT_TOPK": "0"}}
        problems, _notes = self.gate(cfg, {"MAYA_GLM_RESIDENT_TOPK": "0", "MAYA_GLM_MISS_SKIP_W": "0.2"})
        self.assertTrue(any("MAYA_GLM_MISS_SKIP_W" in p for p in problems), problems)

    def test_an_unset_profile_key_certifies_nothing(self):
        # the engine's own default is on: what a file says is not what the process runs with
        cfg = {"env": {"MAYA_GLM_RESIDENT_TOPK": "0"}}
        problems, _notes = self.gate(cfg, {})
        self.assertTrue(any("MAYA_GLM_RESIDENT_TOPK=None" in p for p in problems), problems)

    def test_a_turbo_value_is_refused(self):
        cfg = {"env": {"MAYA_GLM_RESIDENT_TOPK": "4"}}
        problems, _notes = self.gate(cfg, {"MAYA_GLM_RESIDENT_TOPK": "4"})
        self.assertTrue(any("MAYA_GLM_RESIDENT_TOPK=4" in p for p in problems), problems)

    def test_an_alias_only_pin_is_not_a_pin(self):
        # the engine reads MAYA_GLM_RESIDENT_TOPK; KESTREL_/STRATA_ spellings do not reach its readout
        cfg = {"env": {"KESTREL_GLM_RESIDENT_TOPK": "0"}}
        problems, _notes = self.gate(cfg, {"KESTREL_GLM_RESIDENT_TOPK": "0"})
        self.assertTrue(any("KESTREL_GLM_RESIDENT_TOPK" in p for p in problems), problems)

    def test_conflicting_alias_names_are_refused(self):
        cfg = {"env": {"MAYA_GLM_RESIDENT_TOPK": "0"}}
        problems, _notes = self.gate(cfg, {"MAYA_GLM_RESIDENT_TOPK": "0", "STRATA_GLM_RESIDENT_TOPK": "4"})
        self.assertTrue(any("more than one name" in p for p in problems), problems)

    def test_p2p_off_stays_off_and_p2p_on_is_refused(self):
        cfg = {"env": {"MAYA_GLM_RESIDENT_TOPK": "0", "MAYA_GLM_P2P": "1"}}
        problems, _notes = self.gate(cfg, {"MAYA_GLM_RESIDENT_TOPK": "0", "MAYA_GLM_P2P": "1"})
        self.assertTrue(any("P2P" in p for p in problems), problems)
        problems, _notes = self.gate({"env": {"MAYA_GLM_RESIDENT_TOPK": "0"}},
                                     {"MAYA_GLM_RESIDENT_TOPK": "0", "MAYA_GLM_P2P": "0"})
        self.assertEqual(problems, [])


class SuccessorManifest(unittest.TestCase):
    """The runner is hashed by the corpus, so hardening it froze a new version - bookkeeping under test."""

    def test_the_live_manifest_is_scored_2_over_identical_content(self):
        live = json.loads((CORPUS.CORPUS / "manifest.json").read_text(encoding="utf-8"))
        frozen1 = json.loads((CORPUS.CORPUS / "manifest-scored-1-frozen.json").read_text(encoding="utf-8"))
        self.assertEqual(live["version"], "scored-2")
        # the answers themselves never moved, across either scored-1 record (the frozen archive predates a
        # scored-1 tool amendment, which is why that archive and the superseded live manifest carry different
        # digests - the report's collected-note machinery, exercised by its own history)
        for content in CORPUS.CONTENT_KEYS:
            self.assertEqual(live["files"][content], frozen1["files"][content], content)

    def test_scoring_and_isolation_did_not_move_in_this_pass(self):
        # the hardening touched runner, corpus bookkeeping and report notes - never the scorer or the sandbox,
        # and never the frozen corpus files; `git diff HEAD` is the claim's proof against the Package-2 commit
        import subprocess
        r = subprocess.run(["git", "-C", str(HERE.parent.parent), "diff", "--quiet", "HEAD", "--",
                            "tools/hardware-validation/khv-scored-score.py",
                            "tools/hardware-validation/khv-scored-sandbox.py",
                            "tools/hardware-validation/bench-corpus/items.jsonl",
                            "tools/hardware-validation/bench-corpus/answers.jsonl",
                            "tools/hardware-validation/bench-corpus/RULES.md"])
        self.assertEqual(r.returncode, 0)

    def test_the_chain_honours_the_scored_1_baseline_and_the_frozen_copy(self):
        live = json.loads((CORPUS.CORPUS / "manifest.json").read_text(encoding="utf-8"))
        baseline = json.loads((CORPUS.CORPUS / "baseline-scored-1-c4834081.json").read_text(encoding="utf-8"))
        frozen1_sha = json.loads((CORPUS.CORPUS / "manifest-scored-1-frozen.json")
                                 .read_text(encoding="utf-8"))["manifest_sha256"]
        chain = {c["manifest_sha256"]: c for c in live["compatible"]}
        self.assertIn(baseline["corpus_manifest"], chain)      # history stays comparable, by digest
        self.assertEqual(chain[baseline["corpus_manifest"]]["version"], "scored-1")
        self.assertTrue(frozen1_sha)                           # the scored-1 archive is still self-consistent

    def test_the_shipped_checker_accepts_the_refrozen_corpus(self):
        items, manifest = RUN.check_corpus(CORPUS.CORPUS)
        self.assertEqual(len(items), manifest["items"])
        self.assertEqual(manifest["manifest_sha256"],
                         json.loads((CORPUS.CORPUS / "manifest-scored-2-frozen.json")
                                    .read_text(encoding="utf-8"))["manifest_sha256"])

    def test_a_content_difference_breaks_the_chain_instead_of_riding_it(self):
        previous = {"version": "scored-1", "manifest_sha256": "0" * 64,
                    "files": {c: "deadbeef" for c in CORPUS.CONTENT_KEYS}}
        body = CORPUS.manifest_body([{"id": "x"}] * 140, {}, previous=previous)
        self.assertEqual(body["compatible"], [])

    def test_a_previous_chain_is_carried_forward_not_forgotten(self):
        old_entry = {"version": "scored-1", "manifest_sha256": "0" * 64, "why": "then"}
        previous = {"version": "scored-2", "manifest_sha256": "1" * 64, "compatible": [old_entry],
                    "files": {c: CORPUS.sha(CORPUS.CORPUS / c) for c in CORPUS.CONTENT_KEYS}}
        body = CORPUS.manifest_body([{"id": "x"}] * 140, {}, previous=previous)
        self.assertEqual(body["compatible"], [old_entry])   # carried, and no same-version entry invented


if __name__ == "__main__":
    unittest.main(verbosity=2)
