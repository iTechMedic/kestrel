"""tools/test_golden.py - tools/maya_golden.py and the bench's parts behind it (no GPU, no engine).

    python -m unittest tools.test_golden -v
"""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import types
from unittest import mock
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import maya_bench as MB  # noqa: E402
import maya_golden as G  # noqa: E402

CFG = {"args": ["--model", "/m/x.gguf", "--max-context", "32768"], "env": {"IK2_WARM": "1"}, "backend": "cuda",
       "port": 8080}


def tokens(**over):
    """A --bench-tokens file as maya.py writes it (short answers)."""
    run = {"warm-up": [5, 6, 7], "decode 1": list(range(100, 140)), "decode 2": list(range(200, 240)),
           "prompt 2K #1": [9], "prompt 8K #1": [11]}
    t = {"machine": "box", "gpus": "Tesla V100-PCIE-32GB", "driver": "595.1", "model": "Inkling-2 Mini UD-Q4_K_XL",
         "date": "2026-11-24", "config": "", "family": "ik2", "backend": "cuda", "gpu_index": [1], "context": 32768,
         "commit": "8c618a59", "version": "1.1.76", "text_ref": "v1.1.76", "compare": "",
         "inputs": {k: "in-" + k for k in run}, "choices": {"data/expert-profile-ik2mini.bin": "aaaa"},
         "heads": {k: "text of " + k for k in run}, "runs": {"this": [run]}, "records": []}
    t.update(over)
    return t


def changed(t, name, at, value=-1, rounds=None):
    """A copy of a tokens file with one answer changed from token `at`."""
    t = json.loads(json.dumps(t))
    for r in (t["runs"]["this"] if rounds is None else [t["runs"]["this"][i] for i in rounds]):
        r[name] = r[name][:at] + [value] + r[name][at + 1:]
    return t


# The two layout lines the archived prefill-pair run printed for one and the same capture layout (`primed12r24`): the
# reference start (arm A) and the check that differed from it (arm Cp, upstream 7feea0ab plus our corrections).
# Verbatim from docs/hardware-validation/raw/integration/p6-prefill.log lines 2 and 11, minus the leading indent and
# the "layout: " the harness prints.  Their aggregates agree - vram_slots=3588, ram_slots=3598, the same 86-81 slots a
# layer, 7037 warmed experts between the two cards - while the RAM tier sits differently: 1769+1829 against
# 1809+1789, and the warm-up followed with 3504+3533 against 3544+3493.  Two different sets of resident experts that
# add up the same way, and the run whose answers then diverged.  Only the VRAM left differs too (80025 against
# 80029 MiB), which is telemetry and must not be what a verdict turns on.
P6_A_LAYOUT = ("GPUs: CUDA0,CUDA1 | "
               "engine: engine_kind=glm-fast vram_slots=3588 ram_slots=3598 mtp=1 dflash=0 | "
               "lane pool: a pool per part | "
               "lane times: read from the saved file | "
               "split: [0, 24) on CUDA0, [24, 45) on CUDA1 | "
               "slots a layer: CUDA0 86-86 / CUDA1 81-81 | "
               "RAM-tier slots: CUDA0 1769 / CUDA1 1829 | "
               "warmed experts: CUDA0 3504 / CUDA1 3533 | "
               "lane: CUDA0 8 threads, takes 0 1 2 3 4 5 5 6 7 / CUDA1 8 threads, takes 0 0 0 1 1 1 2 2 2 | "
               "VRAM free MiB: CUDA0 16936 / CUDA1 80025 | "
               "drafting: MTP  (engine log kept: ~/khval/A/.bench-logs/this-r1.log)")
P6_CP_LAYOUT = ("GPUs: CUDA0,CUDA1 | "
                "engine: engine_kind=glm-fast vram_slots=3588 ram_slots=3598 mtp=1 dflash=0 | "
                "lane pool: a pool per part | "
                "lane times: read from the saved file | "
                "split: [0, 24) on CUDA0, [24, 45) on CUDA1 | "
                "slots a layer: CUDA0 86-86 / CUDA1 81-81 | "
                "RAM-tier slots: CUDA0 1809 / CUDA1 1789 | "
                "warmed experts: CUDA0 3544 / CUDA1 3493 | "
                "lane: CUDA0 8 threads, takes 0 1 2 3 4 5 5 6 7 / CUDA1 8 threads, takes 0 0 0 1 1 1 2 2 2 | "
                "VRAM free MiB: CUDA0 16936 / CUDA1 80029 | "
                "drafting: MTP  (engine log kept: ~/khval/Cp-p6/.bench-logs/this-r1.log)")
P6_PER_DEVICE = ("slots a layer", "RAM-tier slots", "warmed experts", "lane", "VRAM free MiB")


def placement_of(layout_line: str) -> dict:
    """One of those archived `layout:` lines back in MB.placement()'s shape: --bench printed the line straight out of
    the engine log, so the numbers are the runs' own.  The line states no pool slot totals, no caps and no draft
    layer, so those stay absent on both sides of a comparison (absent against absent is no finding)."""
    log, devices = {}, {}
    body = re.sub(r"\s*\(engine log kept: .*\)$", "", layout_line.strip().removeprefix("layout: "))
    for part in body.split(" | "):
        key, sep, val = part.partition(": ")
        if not sep:
            continue
        log[key] = val
        if key in P6_PER_DEVICE:
            for dev, v in re.findall(r"((?:CUDA|HIP)\d+) (.+?)(?= / (?:CUDA|HIP)\d+ |\Z)", val):
                devices.setdefault(dev, {})[key] = v.strip()
    return {"log": log, "devices": devices}


def strict_tokens(**over):
    """A --bench-tokens file as maya.py writes it for a two-card run: the answers, the placement of its one round and
    the prompt tokens of every request - the three things a --strict check reads."""
    t = tokens(**over)
    t["input_tokens"] = {k: 2048 for k in t["inputs"]}
    t["placement"] = {"this": [placement_of(P6_A_LAYOUT)]}
    return t


class BenchParts(unittest.TestCase):
    def test_prompt_text_files_order(self):
        names = ["README.md", "docs/SETUP.md", "docs/AMD.md", "docs/media/x.md", "docs/logo.png",
                 "bench/results/b.md", "bench/results/a.md", "bench/micro/x.md"]
        self.assertEqual(MB.prompt_text_files(names),
                         ["README.md", "docs/AMD.md", "docs/SETUP.md", "bench/results/a.md", "bench/results/b.md"])

    def test_input_hashes_name_requests_as_the_session_does(self):
        h = MB.input_hashes([[1, 2], [3]], {2048: [[4], [5]], 8192: [[6], [7]]}, [8])
        self.assertEqual(sorted(h), sorted(["warm-up", "decode 1", "decode 2", "prompt 2K #1", "prompt 2K #2",
                                            "prompt 8K #1", "prompt 8K #2"]))
        self.assertNotEqual(h["decode 1"], h["decode 2"])
        self.assertEqual(h, MB.input_hashes([[1, 2], [3]], {2048: [[4], [5]], 8192: [[6], [7]]}, [8]))

    def test_input_counts_name_the_same_requests_as_the_hashes(self):
        """What a request is, is its ids and how many of them: the gate reads both, so the two readers have to agree
        on the names and on the arithmetic."""
        chats, prompts, warm = [[1, 2], [3]], {2048: [[4], [5, 6, 7]], 8192: [[8]]}, [9, 9]
        self.assertEqual(MB.input_counts(chats, prompts, warm),
                         {"warm-up": 2, "decode 1": 2, "decode 2": 1, "prompt 2K #1": 1, "prompt 2K #2": 3,
                          "prompt 8K #1": 1})
        self.assertEqual(sorted(MB.input_counts(chats, prompts, warm)), sorted(MB.input_hashes(chats, prompts, warm)))

    def test_saved_answers_are_not_learned_files(self):
        with tempfile.TemporaryDirectory() as d:
            r = Path(d)
            (r / "data" / "golden" / "box").mkdir(parents=True)
            (r / "data" / "golden" / "box" / "m.json").write_text("{}")
            (r / "data" / "expert-profile-x.bin").write_bytes(b"p")
            self.assertEqual([p.name for p in MB.learned_files(r, {})], ["expert-profile-x.bin"])
            c = MB.choice_files(r, {})
            self.assertEqual(list(c), ["data/expert-profile-x.bin"])
            (r / "data" / "expert-profile-x.bin").write_bytes(b"q")
            self.assertNotEqual(MB.choice_files(r, {}), c)

    def test_a_compare_runs_restore_keeps_the_saved_answers(self):
        """--compare puts the learned files back before every round and drops what a run wrote into data/: the
        saved answers are neither (the first real nightly swept them away)."""
        with tempfile.TemporaryDirectory() as d:
            r, other = Path(d) / "this", Path(d) / "other"
            gold = r / "data" / "golden" / "box" / "m.json"
            gold.parent.mkdir(parents=True)
            gold.write_text("{}")
            (r / "data" / "expert-profile-x.bin").write_bytes(b"p")
            (other / "data").mkdir(parents=True)
            st = MB.LearnedState(r, {}, Path(d) / "snap")
            (r / "data" / "written-by-the-run.txt").write_text("x")
            (r / "data" / "expert-profile-x.bin").write_bytes(b"changed")
            st.restore(other)
            self.assertTrue(gold.exists())
            self.assertFalse((r / "data" / "written-by-the-run.txt").exists())
            self.assertEqual((r / "data" / "expert-profile-x.bin").read_bytes(), b"p")
            self.assertFalse((other / "data" / "golden").exists())
            st.finish()
            self.assertTrue(gold.exists())


class Locks(unittest.TestCase):
    def test_two_runs_that_found_it_quiet_together_do_not_both_get_a_gpu(self):
        import os
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {"MAYA_GPU_LOCKS": d}), \
                patch.object(MB, "LOCK_DIRS", ()):
            a = MB.take_locks("cuda", [0, 1], "run A")
            self.assertEqual([p.name for p in a], ["gpu0", "gpu1"])
            with self.assertRaisesRegex(RuntimeError, r"another run took .*gpu1 \(run A\) first"):
                MB.take_locks("cuda", [1, 2], "run B")        # (gpu1 is A's: B backs off ...)
            self.assertEqual(sorted(os.listdir(d)), ["gpu0", "gpu1"])   # (... and gives gpu2 back)
            self.assertEqual((Path(d) / "gpu1").read_text(), "run A\n")
            self.assertEqual([p.name for p in MB.take_locks("cuda", [2], "run B")], ["gpu2"])
            MB.release_locks(a, "run A")
            self.assertEqual(os.listdir(d), ["gpu2"])


class Sets(unittest.TestCase):
    def test_same_run_passes(self):
        s = G.make_set(tokens(), CFG)
        res = G.compare(s, tokens(), G.config_hash(CFG))
        self.assertEqual((res["status"], res["compared"], res["diffs"], res["notes"]), ("PASS", 5, [], []))
        self.assertEqual(G.verdict_line(res), "PASS 5/5")

    def test_a_difference_names_the_request_and_the_token(self):
        s = G.make_set(tokens(), CFG)
        res = G.compare(s, changed(tokens(), "decode 2", 17, 999), G.config_hash(CFG))
        self.assertEqual(res["status"], "DIFF")
        self.assertEqual(res["diffs"], ["decode 2: differs from token 17 (saved 217, now 999; 40 vs 40 tokens)"])
        self.assertTrue(G.verdict_line(res).startswith("DIFF decode 2: differs from token 17"))

    def test_a_shorter_answer_differs_at_its_end(self):
        s = G.make_set(tokens(), CFG)
        t = tokens()
        t["runs"]["this"][0]["decode 1"] = t["runs"]["this"][0]["decode 1"][:30]
        self.assertIn("decode 1: differs from token 30 (saved 130, now end; 40 vs 30 tokens)",
                      G.compare(s, t, G.config_hash(CFG))["diffs"])

    def test_a_changed_prompt_is_not_a_difference(self):
        s = G.make_set(tokens(), CFG)
        t = changed(tokens(), "prompt 8K #1", 0, 77)
        t["inputs"]["prompt 8K #1"] = "other docs"
        res = G.compare(s, t, G.config_hash(CFG))
        self.assertEqual((res["status"], res["compared"], len(res["skipped"])), ("PASS", 4, 1))
        self.assertIn("--text-ref v1.1.76", res["skipped"][0])

    def test_changed_choices_are_named(self):
        s = G.make_set(tokens(), CFG)
        t = tokens(choices={"data/expert-profile-ik2mini.bin": "bbbb"})
        same = G.compare(s, t, G.config_hash(CFG))
        self.assertEqual(same["status"], "PASS")
        self.assertIn("expert-profile-ik2mini.bin", same["notes"][0])
        self.assertIn("still equal", same["notes"][0])
        diff = G.compare(s, changed(t, "decode 1", 3), G.config_hash(CFG))
        self.assertEqual(diff["status"], "DIFF")
        self.assertIn("a new measurement can explain", diff["notes"][0])

    def test_rounds_that_vary_between_starts_are_all_kept(self):
        t = tokens()
        t["runs"]["this"].append(dict(t["runs"]["this"][0], **{"decode 1": list(range(100, 120)) + [1] * 20}))
        s = G.make_set(t, CFG)
        self.assertEqual(len(s["answers"]["decode 1"]["also"]), 1)
        self.assertEqual(G.compare(s, t, G.config_hash(CFG))["status"], "PASS")       # both rounds are known answers
        res = G.compare(s, changed(t, "decode 1", 25, 4242, rounds=[1]), G.config_hash(CFG))
        self.assertEqual(res["diffs"], ["decode 1 (round 2): differs from token 25 (saved 1, now 4242; 40 vs 40 "
                                        "tokens)"])

    def test_pick_set_prefers_same_config_and_choices(self):
        a = G.make_set(tokens(), CFG)
        b = G.make_set(tokens(choices={"x": "1"}, version="1.1.77"), CFG)
        doc = G.add_set(G.add_set({}, a), b)
        self.assertEqual(len(doc["sets"]), 2)
        self.assertIs(G.pick_set(doc, a["config_hash"], a["choices_hash"]), a)
        self.assertIs(G.pick_set(doc, a["config_hash"], "unknown"), b)             # newest of the same config
        self.assertIs(G.pick_set(doc, "other config", "unknown"), b)
        self.assertIs(G.pick_set(doc, a["config_hash"], "unknown", release="v1.1.76"), a)
        self.assertIsNone(G.pick_set({}, "x", "y"))
        self.assertEqual(len(G.add_set(doc, G.make_set(tokens(), CFG))["sets"]), 2)  # same key: replaced

    def test_config_hash_ignores_port_and_keys(self):
        self.assertEqual(G.config_hash(CFG), G.config_hash(dict(CFG, port=9000, api_key="k")))
        self.assertNotEqual(G.config_hash(CFG), G.config_hash(dict(CFG, env={})))

    def test_file_name(self):
        self.assertEqual(G.golden_path(Path("g"), tokens()).name,
                         "inkling-2-mini-ud-q4.k.xl-tesla-v100-pcie-32gb-32k.json".replace("q4.k.xl", "q4-k-xl"))
        self.assertEqual(G.golden_path(Path("g"), tokens(), "1x V100 resident").name,
                         "inkling-2-mini-ud-q4-k-xl-1x-v100-resident.json")


class PlacementRead(unittest.TestCase):
    """MB.placement(): the engine log's placement lines read as data, the way the saved-answer gate needs them."""

    POOL0 = "glm fast: CUDA0 layers [0,24) expert pool 19.90 GB, 143-143 slots/layer (3003 total)"
    POOL1 = ("glm fast: CUDA1 layers [24,45) expert pool 19.94 GB, 135-135 slots/layer, the draft layer 135 "
             "(2970 total) - complete: every expert, 4 spares and 2 lendable slots a layer")

    def test_the_pool_line_with_and_without_a_draft_layer(self):
        p = MB.placement([self.POOL0, self.POOL1])
        self.assertEqual(p["devices"]["CUDA0"], {"layers": "[0,24)", "slots a layer": "143-143",
                                                 "expert pool GB": "19.90", "pool slots": "3003"})
        self.assertEqual(p["devices"]["CUDA1"]["draft layer"], "135")
        self.assertEqual(p["devices"]["CUDA1"]["pool slots"], "2970")
        self.assertEqual(p["devices"]["CUDA1"]["complete pool"], "every expert, 4 spares and 2 lendable slots a layer")
        self.assertEqual(p["log"]["GPUs"], "CUDA0,CUDA1")
        self.assertEqual(MB.layout_facts([self.POOL0, self.POOL1])["slots a layer"], "CUDA0 143-143 / CUDA1 135-135")

    def test_the_tier_the_warm_up_the_lane_and_the_free_vram_are_kept_apart(self):
        p = MB.placement(["glm fast: CUDA0 RAM tier 22.47 GB pinned, 1769 slots",
                          "glm fast: CUDA0 tiers warm: 3504 experts",
                          "glm fast: CUDA1 CPU lane off: no room for a second lane",
                          "maya serve: CUDA1: 80025 MiB of VRAM free"])
        self.assertEqual(p["devices"]["CUDA0"], {"RAM tier GB": "22.47", "RAM-tier slots": "1769",
                                                 "warmed experts": "3504"})
        self.assertEqual(p["devices"]["CUDA1"], {"lane": "off", "VRAM free MiB": "80025"})

    def test_a_changed_slots_a_layer_min_or_max_is_a_finding(self):
        base = MB.placement([self.POOL0])
        for slots in ("143-150", "140-143"):                   # the max moved, then the min
            other = MB.placement([self.POOL0.replace("143-143", slots)])
            self.assertEqual(G.placement_diff(base, other), ([f"placement CUDA0 slots a layer: 143-143 -> {slots}"],
                                                             []))

    def test_a_draft_layer_that_moved_part_is_a_finding(self):
        base = MB.placement([self.POOL0])
        moved = MB.placement([self.POOL0.replace("143-143 slots/layer", "143-143 slots/layer, the draft layer 143")])
        self.assertEqual(G.placement_diff(base, moved)[0], ["placement CUDA0 draft layer: - -> 143"])


class StrictGate(unittest.TestCase):
    """--check --strict: what a release is entitled to assume about the run behind the answers, and what stops it."""

    def test_a_complete_run_passes(self):
        res = G.compare_strict(G.make_set(strict_tokens(), CFG), strict_tokens(), CFG)
        self.assertEqual((res["status"], res["compared"], res["expected"]), ("PASS", 5, 5))
        self.assertEqual((res["problems"], res["inconclusive"], res["allowed"]), ([], [], []))
        self.assertEqual(G.verdict_line(res), "STRICT PASS 5/5")

    def test_equal_slot_totals_split_differently_over_the_cards_fails(self):
        """The archived A against the archived Cp: 3588 VRAM and 3598 RAM slots in both, the same 86-81 slots a
        layer, the same engine - and the RAM tier sitting 1769/1829 against 1809/1789.  Totals agreeing is precisely
        what must not read as the same layout, and the 4 MiB of VRAM left over must not be what it fails on."""
        s, t = G.make_set(strict_tokens(), CFG), strict_tokens()
        t["placement"]["this"] = [placement_of(P6_CP_LAYOUT)]
        res = G.compare_strict(s, t, CFG)
        self.assertEqual(res["status"], "DIFF")
        for want in ("placement CUDA0 RAM-tier slots: 1769 -> 1809", "placement CUDA1 RAM-tier slots: 1829 -> 1789",
                     "placement CUDA0 warmed experts: 3504 -> 3544", "placement CUDA1 warmed experts: 3533 -> 3493"):
            self.assertIn(want, res["problems"])
        ran = t["placement"]["this"][0]
        self.assertEqual(s["placement"][0]["log"]["engine"], ran["log"]["engine"])            # the aggregates: equal
        self.assertEqual(sum(int(d["RAM-tier slots"]) for d in s["placement"][0]["devices"].values()),
                         sum(int(d["RAM-tier slots"]) for d in ran["devices"].values()))
        self.assertIn("CUDA1 VRAM free MiB: 80025 -> 80029", res["telemetry"])
        self.assertFalse([p for p in res["problems"] if "VRAM free" in p])
        self.assertEqual(G.verdict_line(res),
                         "STRICT DIFF: placement CUDA0 RAM-tier slots: 1769 -> 1809 (+3 more)")
        self.assertEqual([G.placement_gaps(placement_of(x)) for x in (P6_A_LAYOUT, P6_CP_LAYOUT)], [[], []])
        self.assertIn("  STRICT DIFF: 5/5 request(s) compared, 0 differ, 0 not compared, 4 gate finding(s), "
                      "0 declared config difference(s)", G.report(res, Path("m-one.json")))

    def test_a_request_the_two_sides_disagree_about_fails(self):
        s = G.make_set(strict_tokens(), CFG)
        gone = strict_tokens()
        del gone["runs"]["this"][0]["prompt 8K #1"]
        self.assertIn("request prompt 8K #1: the saved set asks it, this run never did",
                      G.compare_strict(s, gone, CFG)["problems"])
        extra = strict_tokens()
        extra["runs"]["this"][0]["prompt 2K #2"] = [7, 7, 7]
        self.assertIn("request prompt 2K #2: this run asked it, the saved set has no answer for it",
                      G.compare_strict(s, extra, CFG)["problems"])

    def test_a_request_not_compared_fails_where_the_plain_check_passes(self):
        s = G.make_set(strict_tokens(), CFG)
        t = changed(strict_tokens(), "prompt 8K #1", 0, 77)
        t["inputs"]["prompt 8K #1"] = "the docs moved since the capture"
        self.assertEqual(G.compare(s, t, G.config_hash(CFG))["status"], "PASS")     # what --check does today
        res = G.compare_strict(s, t, CFG)
        self.assertEqual(res["status"], "DIFF")
        self.assertTrue(res["problems"][0].startswith("request prompt 8K #1: not compared - its prompt changed"))

    def test_the_number_of_prompt_tokens_is_part_of_the_request(self):
        s, t = G.make_set(strict_tokens(), CFG), strict_tokens()
        t["input_tokens"]["prompt 2K #1"] = 2047               # the ids' hash is untouched: only the count moved
        res = G.compare_strict(s, t, CFG)
        self.assertEqual(res["status"], "DIFF")
        self.assertIn("input prompt 2K #1: this run sent 2047 prompt tokens, the capture sent 2048", res["problems"])

    def test_a_device_one_side_loses_fails(self):
        t = strict_tokens()
        del t["placement"]["this"][0]["devices"]["CUDA1"]
        self.assertIn("placement CUDA1: named only by the capture's engine log (held -> -)",
                      G.compare_strict(G.make_set(strict_tokens(), CFG), t, CFG)["problems"])
        self.assertIn("placement CUDA1: named only by the run under check's engine log (- -> held)",
                      G.compare_strict(G.make_set(t, CFG), strict_tokens(), CFG)["problems"])

    def test_a_capture_whose_own_starts_disagree_about_placement_is_inconclusive(self):
        two = strict_tokens()
        two["placement"]["this"] = [placement_of(P6_A_LAYOUT), placement_of(P6_CP_LAYOUT)]
        res = G.compare_strict(G.make_set(two, CFG), strict_tokens(), CFG)      # the check itself lands on A's own
        self.assertEqual(res["status"], "INCONCLUSIVE")
        self.assertTrue(any("the capture's own starts disagree about placement" in x for x in res["inconclusive"]))

    def test_a_capture_without_the_new_metadata_is_inconclusive_never_equal(self):
        old = tokens()                                     # a --bench-tokens file before placement and counts were kept
        s = G.make_set(old, CFG)
        self.assertEqual(G.compare(s, old, G.config_hash(CFG))["status"], "PASS")   # the plain check, as today
        res = G.compare_strict(s, old, CFG)
        self.assertEqual((res["status"], res["problems"]), ("INCONCLUSIVE", []))
        self.assertEqual(len(res["inconclusive"]), 2)      # the prompt-token counts and the placement, both absent
        self.assertTrue(G.verdict_line(res).startswith("STRICT INCONCLUSIVE: no prompt-token counts on both sides"))
        s.pop("config_items")                              # a set as it was saved before named config items
        res = G.compare_strict(s, old, CFG)
        self.assertEqual(len(res["inconclusive"]), 3)
        self.assertIn("kept only the hash of its config", " ".join(res["inconclusive"]))
        self.assertEqual(G.compare_strict(G.make_set(strict_tokens(), CFG), old, CFG)["status"],
                         "INCONCLUSIVE")                   # metadata on one side alone is nothing to check against

    def test_an_undeclared_config_difference_fails_and_a_declared_one_passes(self):
        s = G.make_set(strict_tokens(), CFG)
        other = dict(CFG, env=dict(CFG["env"], MAYA_GLM_RAM_GB="23.99"))
        res = G.compare_strict(s, strict_tokens(), other)
        self.assertEqual(res["status"], "DIFF")
        self.assertIn("config env MAYA_GLM_RAM_GB: (absent) -> 23.99", res["problems"][0])
        self.assertIn("--allow-config-diff MAYA_GLM_RAM_GB", res["problems"][0])
        ok = G.compare_strict(s, strict_tokens(), other, allow=["MAYA_GLM_RAM_GB"])
        self.assertEqual(ok["status"], "PASS")
        self.assertEqual(ok["allowed"], ["config env MAYA_GLM_RAM_GB: (absent) -> 23.99"])
        self.assertTrue(any("MAYA_GLM_RAM_GB" in n and "still have to land" in n for n in ok["notes"]))
        self.assertIn("the config's settings changed since the capture",
                      G.compare(s, strict_tokens(), G.config_hash(other))["notes"])   # --check says it its own way

    def test_a_declared_ram_budget_still_has_to_land_on_the_measured_slots(self):
        other = dict(CFG, env=dict(CFG["env"], MAYA_GLM_RAM_GB="23.99"))
        t = strict_tokens()
        t["placement"]["this"][0]["devices"]["CUDA0"]["RAM-tier slots"] = "1768"
        res = G.compare_strict(G.make_set(strict_tokens(), CFG), t, other, allow=["MAYA_GLM_RAM_GB"])
        self.assertEqual(res["status"], "DIFF")
        self.assertIn("placement CUDA0 RAM-tier slots: 1769 -> 1768", res["problems"])

    def test_an_argument_change_is_named_by_its_flag_and_cannot_be_declared_away(self):
        """An argument is the request: --allow-config-diff excuses environment variables only, so a flag no run can
        be blamed for cannot become the licence under which an unrelated argv change passes."""
        s = G.make_set(strict_tokens(), CFG)
        other = dict(CFG, args=[x if x != "32768" else "16384" for x in CFG["args"]])
        res = G.compare_strict(s, strict_tokens(), other)
        self.assertEqual(res["status"], "DIFF")
        self.assertIn("config arg --max-context: 32768 -> 16384", res["problems"][0])
        self.assertIn("not declarable", res["problems"][0])
        res = G.compare_strict(s, strict_tokens(), other, allow=["--max-context"])
        self.assertEqual(res["status"], "DIFF")
        self.assertEqual(res["allowed"], [])
        self.assertIn("config arg --max-context: 32768 -> 16384", " ".join(res["problems"]))
        self.assertTrue(any("declared and not needed" in n and "--max-context" in n for n in res["notes"]))

    def test_an_argument_list_no_named_flag_covers_is_still_a_finding(self):
        one = dict(CFG, args=CFG["args"] + ["--gpus", "0", "1"])
        two = dict(CFG, args=CFG["args"] + ["--gpus", "0", "2"])
        self.assertEqual(G.config_items(one)["items"], G.config_items(two)["items"])      # a flag's second value
        res = G.compare_strict(G.make_set(strict_tokens(), one), strict_tokens(), two)
        self.assertEqual(res["status"], "DIFF")
        self.assertIn("config args:", " ".join(res["problems"]))
        res = G.compare_strict(G.make_set(strict_tokens(), one), strict_tokens(), two, allow=["args"])
        self.assertEqual(res["status"], "DIFF")                 # argv is not declarable, by name or wholesale
        self.assertIn("config args:", " ".join(res["problems"]))

    def test_an_allowed_environment_difference_cannot_hide_an_argument_change(self):
        """The difference the archived prefill pair really had (MAYA_GLM_RAM_GB) is declarable; the same check with a
        different --max-context beside it is a different request, and the declaration must not carry it."""
        s = G.make_set(strict_tokens(), CFG)
        other = dict(CFG, env=dict(CFG["env"], MAYA_GLM_RAM_GB="23.99"),
                     args=[x if x != "32768" else "16384" for x in CFG["args"]])
        res = G.compare_strict(s, strict_tokens(), other, allow=["MAYA_GLM_RAM_GB"])
        self.assertEqual(res["status"], "DIFF")
        self.assertEqual(res["allowed"], ["config env MAYA_GLM_RAM_GB: (absent) -> 23.99"])
        self.assertIn("config arg --max-context: 32768 -> 16384", " ".join(res["problems"]))

    def test_a_declaration_that_matches_nothing_is_said(self):
        res = G.compare_strict(G.make_set(strict_tokens(), CFG), strict_tokens(), CFG, allow=["MAYA_GLM_RAM_GB"])
        self.assertEqual((res["status"], res["allowed"]), ("PASS", []))
        self.assertTrue(any("declared and not needed" in n and "MAYA_GLM_RAM_GB" in n for n in res["notes"]),
                        res["notes"])

    # --- the passes that were not: an absent value on both sides is not an agreement ------------------------------

    def test_an_empty_prompt_hash_is_not_equality(self):
        """compare() treats a *changed* prompt as not-compared (strict fails that); an empty hash against an empty
        hash matched every request, so a --bench-tokens file that recorded no prompt at all passed as asked."""
        empty = {k: "" for k in strict_tokens()["inputs"]}
        res = G.compare_strict(G.make_set(strict_tokens(inputs=empty), CFG), strict_tokens(inputs=empty), CFG)
        self.assertEqual(res["status"], "INCONCLUSIVE")
        self.assertEqual(res["problems"], [])
        self.assertEqual(len(res["inconclusive"]), 5)                    # every request, one line each
        self.assertIn("no prompt hash on either side", " ".join(res["inconclusive"]))
        half = strict_tokens()
        half["inputs"]["decode 1"] = ""                        # one side has a hash: that prompt moved, so a finding
        res = G.compare_strict(G.make_set(strict_tokens(), CFG), half, CFG)
        self.assertEqual(res["status"], "DIFF")
        self.assertIn("request decode 1: not compared - its prompt changed", " ".join(res["problems"]))

    def test_a_prompt_token_count_of_nothing_is_not_a_count(self):
        """Same for the count: neither side recorded one is not the two runs having asked the same number of
        tokens, and a count that is not a positive number says as little as none."""
        for bad in (None, 0, "2048", -1):
            s, t = G.make_set(strict_tokens(), CFG), strict_tokens()
            s["input_tokens"]["decode 2"] = t["input_tokens"]["decode 2"] = bad
            res = G.compare_strict(s, t, CFG)
            self.assertEqual(res["status"], "INCONCLUSIVE", repr(bad))
            self.assertEqual(res["problems"], [], repr(bad))
            self.assertIn("input decode 2: no usable prompt-token count", " ".join(res["inconclusive"]))

    def test_a_core_split_field_missing_on_both_sides_is_inconclusive(self):
        """The three facts that say which experts sit on which card - the layers a part holds, its pool's min and max
        VRAM slots a layer, its RAM tier's slots - cannot be waved through because neither log stated them.  The
        archived --bench lines state no pool line at all, so the layer range legitimately comes from the split; with
        that gone too, the gate has to say it does not know."""
        self.assertEqual(G.placement_gaps(strict_tokens()["placement"]["this"][0]), [])   # the fixture: complete
        for cut, want in (
                (lambda p: [d.pop("RAM-tier slots") for d in p["devices"].values()], "no RAM-tier slot count"),
                (lambda p: [d.update({"slots a layer": "86"}) for d in p["devices"].values()],
                 "no min and max VRAM slots a layer"),
                (lambda p: p["log"].pop("split"), "no layer range")):
            s, t = G.make_set(strict_tokens(), CFG), strict_tokens()
            cut(s["placement"][0]), cut(t["placement"]["this"][0])
            res = G.compare_strict(s, t, CFG)
            self.assertEqual((res["status"], res["problems"]), ("INCONCLUSIVE", []), want)
            self.assertIn(want, " ".join(res["inconclusive"]))
            self.assertIn("CUDA0", " ".join(res["inconclusive"]))

    def test_a_device_that_stated_its_slots_and_a_device_that_stated_nothing_are_both_read(self):
        """Completeness is per device: an arm that put three cards in the log and only placed two of them has to be
        caught by the device rule, and a third card that stated no RAM tier by this one."""
        s = G.make_set(strict_tokens(), CFG)
        t = strict_tokens()
        t["placement"]["this"][0]["devices"]["CUDA2"] = {"slots a layer": "80-80", "RAM-tier slots": ""}
        res = G.compare_strict(s, t, CFG)
        self.assertEqual(res["status"], "DIFF")                       # CUDA2 is a placement finding first
        self.assertIn("placement CUDA2: named only by the run under check's engine log", " ".join(res["problems"]))

    def test_one_placement_record_per_answer_round(self):
        """The answers are compared over every round; the placement loop reads the same rounds, so a round with no
        record read is a round nobody knows the experts of - not a pass, and not compared against a neighbour."""
        s = G.make_set(strict_tokens(), CFG)
        two_rounds = strict_tokens()
        two_rounds["runs"]["this"].append(dict(two_rounds["runs"]["this"][0]))
        res = G.compare_strict(s, two_rounds, CFG)
        self.assertEqual(res["status"], "INCONCLUSIVE")
        self.assertIn("answered over 2 round(s) and placed 1", " ".join(res["inconclusive"]))
        double = strict_tokens()                            # one round answered, two placement records read
        double["placement"]["this"] = [placement_of(P6_A_LAYOUT), placement_of(P6_A_LAYOUT)]
        res = G.compare_strict(s, double, CFG)
        self.assertEqual(res["status"], "INCONCLUSIVE")
        self.assertIn("answered over 1 round(s) and placed 2", " ".join(res["inconclusive"]))
        edited = G.make_set(strict_tokens(), CFG)                      # a set whose own counts disagree
        edited["rounds"] = 3
        res = G.compare_strict(edited, strict_tokens(), CFG)
        self.assertEqual(res["status"], "INCONCLUSIVE")
        self.assertIn("the saved set counts 3 answer round(s) and kept 1", " ".join(res["inconclusive"]))
        self.assertEqual(G.make_set(two_rounds, CFG)["rounds"], 2)     # a real two-round capture: recorded, matches

    def test_a_device_named_by_the_split_must_have_a_placement_record(self):
        """A log that says the layers split over CUDA0 and CUDA1 and then states no fact about CUDA1 has not placed
        the second part.  The same omission on both sides is not agreement about placement: it is nobody having read
        one, so the gate has to say INCONCLUSIVE rather than compare the CUDA0 half and call it the layout."""
        for route in ("split", "GPUs"):                        # the two ways a log can name a device
            s, t = G.make_set(strict_tokens(), CFG), strict_tokens()
            for p in (s["placement"][0], t["placement"]["this"][0]):
                del p["devices"]["CUDA1"]                      # ... and then states no fact about it
                if route == "GPUs":                            # named only by the GPU list: the split says CUDA0
                    p["log"]["split"] = "[0, 24) on CUDA0"
            res = G.compare_strict(s, t, CFG)
            self.assertEqual((res["status"], res["problems"]), ("INCONCLUSIVE", []), route)
            self.assertIn("CUDA1", " ".join(res["inconclusive"]))
        self.assertEqual(G.placement_gaps(strict_tokens()["placement"]["this"][0]), [])   # both named, both placed
        s, t = G.make_set(strict_tokens(), CFG), strict_tokens()                           # one card, both sides
        for p in (s["placement"][0], t["placement"]["this"][0]):
            p["log"]["GPUs"], p["log"]["split"] = "CUDA0", "[0, 45) on CUDA0"
            p["devices"] = {"CUDA0": p["devices"]["CUDA0"]}
        res = G.compare_strict(s, t, CFG)
        self.assertEqual((res["status"], res["problems"], res["inconclusive"]), ("PASS", [], []))

    def test_a_repeated_flag_earlier_occurrence_is_compared_with_a_difference_declared(self):
        """Rigs pass a flag twice and --gpus takes a list, so what moved can be the *first* occurrence - which the
        named view never sees, because a flag's item holds one value.  With MAYA_GLM_RAM_GB declared the named items
        no longer all match either, and that is exactly when the ordered argument list has to be compared anyway."""
        one = dict(CFG, args=CFG["args"] + ["--gpus", "0", "1", "--gpus", "0", "1"])
        two = dict(CFG, args=CFG["args"] + ["--gpus", "1", "1", "--gpus", "0", "1"],
                   env=dict(CFG["env"], MAYA_GLM_RAM_GB="23.99"))
        def named(cfg):   # the named view without the one difference this run declared
            return {k: v for k, v in G.config_items(cfg)["items"].items() if "MAYA_GLM_RAM_GB" not in k}
        self.assertEqual(named(one), named(two))               # one item per flag name: the second occurrence won
        res = G.compare_strict(G.make_set(strict_tokens(), one), strict_tokens(), two, allow=["MAYA_GLM_RAM_GB"])
        self.assertEqual(res["status"], "DIFF")
        self.assertEqual(res["allowed"], ["config env MAYA_GLM_RAM_GB: (absent) -> 23.99"])
        self.assertIn("config args:", " ".join(res["problems"]))
        self.assertIn("--gpus 1 1 --gpus 0 1", " ".join(res["problems"]))
        self.assertEqual(G.compare_strict(G.make_set(strict_tokens(), one), strict_tokens(), one)["status"], "PASS")

    def test_the_arguments_are_compared_in_order_not_as_a_set_of_flags(self):
        s = G.make_set(strict_tokens(), dict(CFG, args=["--a", "1", "--b", "2"]))
        res = G.compare_strict(s, strict_tokens(), dict(CFG, args=["--b", "2", "--a", "1"]))
        self.assertEqual(res["status"], "DIFF")
        self.assertIn("config args:", " ".join(res["problems"]))   # no item moved: only the order did

    def test_the_gpus_the_run_was_given_are_compared_in_order(self):
        """The engine log names its devices sorted, so both arms say CUDA0,CUDA1 however the cards were chosen: the
        indices maya.py resolved are what shows a swapped or re-ordered selection."""
        res = G.compare_strict(G.make_set(strict_tokens(gpu_index=[1, 0]), CFG), strict_tokens(gpu_index=[0, 1]), CFG)
        self.assertEqual(res["status"], "DIFF")
        self.assertIn("GPUs used: index [1, 0] -> [0, 1]", res["problems"])
        res = G.compare_strict(G.make_set(strict_tokens(gpus="Strix Halo"), CFG),
                               strict_tokens(gpus="Radeon R9700"), CFG)
        self.assertEqual(res["status"], "DIFF")
        self.assertIn("GPUs used: gpus Strix Halo -> Radeon R9700", res["problems"])
        gone = strict_tokens(gpus="", gpu_index=[])
        res = G.compare_strict(G.make_set(gone, CFG), gone, CFG)
        self.assertEqual(res["status"], "INCONCLUSIVE")
        self.assertIn("neither side recorded which GPUs", " ".join(res["inconclusive"]))

    def test_a_confirmed_difference_is_reported_while_the_gaps_are_listed(self):
        """Inconclusive is a scope statement, never a softer verdict: the archived RAM redistribution stays a DIFF
        while the gate says what else it could not read (here: no named config in the saved set)."""
        s = G.make_set(strict_tokens(), CFG)
        t = strict_tokens()
        t["placement"]["this"] = [placement_of(P6_CP_LAYOUT)]
        t["input_tokens"] = {}                                         # this run recorded no prompt-token counts
        s.pop("config_items")                                          # a set saved before named config items
        res = G.compare_strict(s, t, CFG)
        self.assertEqual(res["status"], "DIFF")
        self.assertIn("placement CUDA0 RAM-tier slots: 1769 -> 1809", res["problems"])
        self.assertTrue(any("no prompt-token counts on both sides" in x for x in res["inconclusive"]))
        self.assertTrue(any("kept only the hash of its config" in x for x in res["inconclusive"]))
        text = G.report(res, Path("m-one.json"))
        self.assertIn("  FAIL  placement CUDA0 RAM-tier slots: 1769 -> 1809", text)
        self.assertTrue(any(line.strip().startswith("unc ") for line in text), text)   # gaps beside the findings
        self.assertTrue(G.verdict_line(res).startswith("STRICT DIFF: placement CUDA0 RAM-tier slots"))


class CredentialsInAConfig(unittest.TestCase):
    """maya.py takes --env and --arg of any name an operator writes down, so a config can carry an inference key or a
    download token.  A saved set is read out to a terminal and pasted into reports, so such a value has to arrive as
    something that still compares and says nothing."""

    KEY = "sk-dummy-abcdef0123456789"
    OTHER = "sk-dummy-zzzz0123456789abcdef"
    PLAIN = "hunter2corpusvalue4242"        # no vendor prefix, so nothing but the flag's own name marks this value
    TAKEN = "hunter2replacedvalue0000"

    def run_main(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = G.main(list(argv))
        return code, out.getvalue()

    def test_an_argument_is_rendered_by_its_flag_whichever_way_the_value_hangs_off_it(self):
        """--api-key=K holds the value inside the token; --api-key K holds it in the next one.  A report reads the list
        the way the engine does, so both name one item, take one value and print one mark - and a flag that took
        nothing stays a flag, with no borrowed value next to it."""
        mark = lambda v: G.MARK + hashlib.sha256(v.encode()).hexdigest()[:12]         # noqa: E731
        self.assertEqual(G.argv_shown([f"--api-key={self.PLAIN}"]), [f"--api-key", mark(self.PLAIN)])
        self.assertEqual(G.argv_shown(["--api-key", self.PLAIN]), [f"--api-key", mark(self.PLAIN)])
        self.assertEqual(G.argv_shown(["--api-key"]), ["--api-key"])
        self.assertEqual(G.argv_shown(["--max-context", "32768", "--temp", "0"]), ["--max-context", "32768",
                                                                                   "--temp", "0"])
        self.assertEqual(G.argv_shown(["--max-context=32768"]), ["--max-context", "32768"])
        self.assertEqual(G.argv_shown(["stray", f"--api-key={self.OTHER}"]),
                         ["stray", "--api-key", mark(self.OTHER)])                    # a bare value names no flag
        self.assertEqual(G.item_name(f"arg --api-key={self.PLAIN}"), "arg --api-key")
        self.assertEqual(G.item_name("env OPENAI_API_KEY"), "env OPENAI_API_KEY")     # names without a value in them
        self.assertEqual(G.item_name("backend"), "backend")

    def test_a_set_saved_with_the_key_in_either_spelling_reads_as_the_same_request(self):
        """A set an older harness saved keeps the key in two places a capture now marks: the argument list holds the
        token as it was given, and the item was *named* after that whole token.  Both are rendered by the flag, which
        is the name and the mark a check taken now gives them - so the key stays out of the report, the two spellings
        agree with each other, and a key that really did move is still a finding."""
        spellings = ({"items": {"backend": "cuda", "arg --api-key": self.PLAIN}, "args": ["--api-key", self.PLAIN]},
                     {"items": {"backend": "cuda", f"arg --api-key={self.PLAIN}": self.PLAIN},
                      "args": [f"--api-key={self.PLAIN}"]})
        for saved in spellings:
            with self.subTest(argument=saved["args"][0]):
                s = G.make_set(strict_tokens(), CFG)
                s["config_items"] = saved
                cfg = {"backend": "cuda", "args": ["--api-key", self.PLAIN]}           # the same run, hashed now
                self.assertEqual(G.compare_strict(s, strict_tokens(), cfg)["status"], "PASS",
                                 "one key, spelled either way, is the request the capture recorded")

                # the same set, one key replaced everywhere it appears: item name, item value, argument list
                moved = json.loads(json.dumps(s).replace(self.PLAIN, self.TAKEN))
                res = G.compare_strict(moved, strict_tokens(), cfg)
                text = " ".join(res["problems"] + G.report(res, Path("m.json")))
                self.assertEqual(res["status"], "DIFF", text)
                for secret in (self.PLAIN, self.TAKEN):
                    self.assertNotIn(secret, text)
                plain = G.redact("--api-key", self.PLAIN)
                taken = G.redact("--api-key", self.TAKEN)
                self.assertIn(f"config arg --api-key: {taken} -> {plain}", " ".join(res["problems"]))
                self.assertIn(f"--api-key {taken} -> --api-key {plain}", " ".join(res["problems"]))

    def test_a_credential_written_as_flag_equals_value_is_hashed_too(self):
        """--api-key sk-… is the form the first tests had; maya.py also takes --api-key=sk-…, which carries the key
        *inside the token*, where naming a flag after it would write the plaintext into the saved set as an item
        name - a place the value redaction never looked."""
        cfg = dict(CFG, args=CFG["args"] + [f"--api-key={self.KEY}", f"--header=Bearer {self.OTHER}"])
        named = G.config_items(cfg)
        self.assertNotIn(self.KEY, json.dumps(named))
        self.assertNotIn(self.OTHER, json.dumps(named))
        self.assertNotIn(f"--api-key={self.KEY}", json.dumps(named))
        self.assertTrue(named["items"]["arg --api-key"].startswith("#secret:"))
        self.assertTrue(named["items"]["arg --header"].startswith("#secret:"))
        spaced = dict(CFG, args=CFG["args"] + ["--api-key", self.KEY, "--header", f"Bearer {self.OTHER}"])
        self.assertEqual(G.config_items(cfg), G.config_items(spaced))        # the two forms ask the same thing
        moved = dict(CFG, args=CFG["args"] + [f"--api-key={self.OTHER}"])
        res = G.compare_strict(G.make_set(strict_tokens(), cfg), strict_tokens(), moved)
        self.assertEqual(res["status"], "DIFF")
        self.assertIn("config arg --api-key: #secret:", res["problems"][0])
        for secret in (self.KEY, self.OTHER):
            self.assertNotIn(secret, " ".join(G.report(res, Path("m-one.json"))))

    def test_a_credential_stored_by_an_older_harness_is_rendered_as_a_mark(self):
        """A set captured before values were hashed kept its key as written, and the saved file is what a report
        quotes.  Reading such an artifact out has to print a mark - for a finding, for a declared difference, and
        for the arguments the run was given, on either side of the comparison."""
        old = {"items": {"backend": "cuda", "arg --api-key": "sk-dummy-oldartifact0123456789",
                         "env OPENAI_API_KEY": self.KEY},
               "args": ["--api-key", "sk-dummy-oldartifact0123456789"]}
        now = {"backend": "cuda", "args": ["--api-key", self.OTHER], "env": {"OPENAI_API_KEY": self.OTHER}}
        s = G.make_set(strict_tokens(), CFG)
        s["config_items"] = old                                     # a set as an older harness wrote it
        res = G.compare_strict(s, strict_tokens(), now)
        self.assertEqual(res["status"], "DIFF")
        for secret in ("sk-dummy-oldartifact0123456789", self.KEY, self.OTHER):
            self.assertNotIn(secret, " ".join(G.report(res, Path("m-one.json")) + [G.verdict_line(res)]))
        self.assertIn("config arg --api-key: #secret:", " ".join(res["problems"]))
        ok = G.compare_strict(s, strict_tokens(), now, allow=["OPENAI_API_KEY"])
        self.assertEqual([x.split(":")[0] for x in ok["allowed"]], ["config env OPENAI_API_KEY"])
        self.assertTrue(all("#secret:" in x for x in ok["allowed"]), ok["allowed"])
        for secret in (self.KEY, self.OTHER):
            self.assertNotIn(secret, " ".join(ok["allowed"] + G.report(ok, Path("m-two.json"))))

    def test_a_mark_is_not_hashed_a_second_time(self):
        """The value in a saved set is a mark, and the report reads that mark again through the same redaction: a
        second hash would name one credential twice in one line, and a set captured before the redaction would
        disagree with the very same run captured after it."""
        once = G.redact("--api-key", self.KEY)
        self.assertEqual(once, G.MARK + hashlib.sha256(self.KEY.encode()).hexdigest()[:12])
        self.assertEqual(G.redact("--api-key", once), once)
        self.assertEqual(G.redact("env OPENAI_API_KEY", once), once)
        old = {"items": {"backend": "cuda", "arg --api-key": self.KEY}, "args": ["--api-key", self.KEY]}
        s = G.make_set(strict_tokens(), CFG)
        s["config_items"] = old                                        # a set as an older harness wrote it
        cfg = {"backend": "cuda", "args": ["--api-key", self.KEY]}      # the same request, hashed by this one
        self.assertEqual(G.compare_strict(s, strict_tokens(), cfg)["status"], "PASS")
        s2 = json.loads(json.dumps(s))
        stale = "sk-dummy-olderartifact00000000"
        s2["config_items"] = {"items": {"backend": "cuda", "arg --api-key": stale}, "args": ["--api-key", stale]}
        res = G.compare_strict(s2, strict_tokens(), cfg)               # a moved key: one name per side, both marks
        self.assertEqual(res["status"], "DIFF")
        self.assertIn(f"config arg --api-key: {G.redact('', stale)} -> {once}", " ".join(res["problems"]))
        self.assertIn(f"--api-key {G.redact('', stale)} -> --api-key {once}", " ".join(res["problems"]))

    def test_a_key_in_the_environment_or_the_arguments_is_kept_as_a_hash(self):
        cfg = dict(CFG, env=dict(CFG["env"], MAYA_OPENAI_API_KEY=self.KEY, MAYA_LORA_KEYDIR="/data/lora"),
                   args=CFG["args"] + ["--api-key", self.OTHER])
        named = G.config_items(cfg)
        self.assertTrue(named["items"]["env MAYA_OPENAI_API_KEY"].startswith("#secret:"))
        self.assertTrue(named["items"]["arg --api-key"].startswith("#secret:"))
        self.assertNotIn(self.KEY, json.dumps(named))
        self.assertNotIn(self.OTHER, json.dumps(named))
        self.assertEqual(named["items"]["env MAYA_LORA_KEYDIR"], "/data/lora")     # a directory is not a key
        self.assertEqual(named["items"]["env IK2_WARM"], "1")
        self.assertEqual(named["items"]["arg --max-context"], "32768")
        self.assertEqual(G.config_items(cfg), G.config_items(json.loads(json.dumps(cfg))))  # stable across runs

    def test_a_moved_credential_is_still_a_difference_nobody_can_read(self):
        one = dict(CFG, env={"OPENAI_API_KEY": self.KEY})
        two = dict(CFG, env={"OPENAI_API_KEY": self.OTHER})
        res = G.compare_strict(G.make_set(strict_tokens(), one), strict_tokens(), two)
        self.assertEqual(res["status"], "DIFF")
        self.assertIn("config env OPENAI_API_KEY: #secret:", res["problems"][0])
        self.assertNotIn(self.KEY, json.dumps([res["problems"], res["notes"], res["allowed"]]))
        self.assertNotIn(self.OTHER, G.report(res, Path("m-one.json")))
        self.assertEqual(G.config_hash(one) != G.config_hash(two), True)             # the plain check sees it moved
        self.assertEqual(G.compare_strict(G.make_set(strict_tokens(), one), strict_tokens(),
                                         json.loads(json.dumps(one)))["status"], "PASS")  # kept is kept

    def test_a_credential_never_reaches_the_saved_file_or_the_output(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            cfg, tf = d / "maya-x.json", d / "tokens.json"
            cfg.write_text(json.dumps(dict(CFG, env={"MAYA_OPENAI_API_KEY": self.KEY},
                                           args=CFG["args"] + ["--api-key", "ghp_dummy0123456789abcdef"])))
            tf.write_text(json.dumps(strict_tokens(config=str(cfg))))
            base = ["--from-tokens", str(tf), "--dir", str(d / "golden"), "--layout", "one"]
            self.assertEqual(self.run_main("--capture", *base)[0], 0)
            code, out = self.run_main("--check", "--strict", *base)
            self.assertEqual(code, 0, out)
            saved = (d / "golden" / "inkling-2-mini-ud-q4-k-xl-one.json").read_text()
            self.assertIn("#secret:", saved)
            for secret in (self.KEY, "ghp_dummy0123456789abcdef"):
                self.assertNotIn(secret, saved)
                self.assertNotIn(secret, out)


class CommandLine(unittest.TestCase):
    def run_main(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = G.main(list(argv))
        return code, out.getvalue()

    def test_capture_check_and_a_hand_edited_file(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            cfg = d / "maya-x.json"
            cfg.write_text(json.dumps(CFG))
            tf = d / "tokens.json"
            tf.write_text(json.dumps(tokens(config=str(cfg))))
            base = ["--from-tokens", str(tf), "--dir", str(d / "golden"), "--layout", "one"]
            code, out = self.run_main("--check", *base)
            self.assertEqual(code, 2)
            self.assertIn("no saved answers", out)
            code, out = self.run_main("--capture", *base)
            self.assertEqual(code, 0)
            path = d / "golden" / "inkling-2-mini-ud-q4-k-xl-one.json"
            self.assertTrue(path.exists())
            self.assertEqual(G.saved_text_ref(d / "golden", cfg, "one"), "v1.1.76")
            code, out = self.run_main("--check", *base)
            self.assertEqual(code, 0)
            self.assertIn("PASS: 5 request(s) compared, 0 differ", out)
            doc = json.loads(path.read_text())                 # (a saved answer edited by hand: caught, and where)
            doc["sets"][0]["answers"]["decode 1"]["ids"][12] = 31337
            path.write_text(json.dumps(doc))
            code, out = self.run_main("--check", *base)
            self.assertEqual(code, 1)
            self.assertIn("DIFF  decode 1: differs from token 12 (saved 31337, now 112", out)
            code, out = self.run_main("--list", "--dir", str(d / "golden"))
            self.assertIn("v1.1.76 8c618a59", out)

    def test_bench_command(self):
        cmd = G.bench_command(Path("/r"), Path("c.json"), Path("t.json"), "v1.1.76", "v1.1.76", 2, 2)
        self.assertEqual(cmd[2:], ["--config", "c.json", "--bench", "--bench-tokens", "t.json", "--bench-wait", "2",
                                   "--bench-text-ref", "v1.1.76", "--compare", "v1.1.76", "--bench-rounds", "2"])
        self.assertNotIn("--compare", G.bench_command(Path("/r"), Path("c.json"), Path("t.json")))

    def test_a_strict_check_exits_on_the_gate_and_reports_what_it_allowed(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            cfg, tf = d / "maya-x.json", d / "tokens.json"
            cfg_a = dict(CFG, env=dict(CFG["env"], MAYA_GLM_RAM_GB="24"))
            cfg.write_text(json.dumps(cfg_a))
            tf.write_text(json.dumps(strict_tokens(config=str(cfg))))
            base = ["--from-tokens", str(tf), "--dir", str(d / "golden"), "--layout", "one"]
            self.assertEqual(self.run_main("--capture", *base)[0], 0)
            cfg.write_text(json.dumps(dict(cfg_a, env=dict(cfg_a["env"], MAYA_GLM_RAM_GB="23.99"))))
            code, out = self.run_main("--check", "--strict", *base)
            self.assertEqual(code, 1)
            self.assertIn("FAIL  config env MAYA_GLM_RAM_GB: 24 -> 23.99 (undeclared", out)
            code, out = self.run_main("--check", "--strict", "--allow-config-diff", "MAYA_GLM_RAM_GB", *base)
            self.assertEqual(code, 0)
            self.assertIn("allow config env MAYA_GLM_RAM_GB: 24 -> 23.99", out)
            self.assertIn("STRICT PASS: 5/5 request(s) compared", out)
            cfg.write_text(json.dumps(cfg_a))                       # (the setting back where the capture had it)
            tf.write_text(json.dumps(tokens(config=str(cfg))))      # an artifact without placement or token counts
            code, out = self.run_main("--check", "--strict", *base)
            self.assertEqual(code, 2)                                # not a pass, not a difference
            self.assertIn("STRICT INCONCLUSIVE", out)
            self.assertIn("PASS: 5 request(s) compared", self.run_main("--check", *base)[1])   # --check as before
            with self.assertRaises(SystemExit):                      # the gate only means something on a check
                self.run_main("--capture", "--strict", *base)


class KeepTokensTests(unittest.TestCase):
    """--keep-tokens DIR: the raw token artifact of a start outlives the temporary folder it was written in."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.keep = self.tmp / "tokens"
        self.cfg = self.tmp / "cfg.json"
        self.cfg.write_text(json.dumps(CFG), encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def bench(self, payload=None, code=0):
        """A stand-in for the `maya.py --bench` subprocess: writes the file --bench-tokens names, exits with `code`."""
        def run(cmd, **kw):
            if payload is not None:
                Path(cmd[cmd.index("--bench-tokens") + 1]).write_text(json.dumps(payload), encoding="utf-8")
            return types.SimpleNamespace(returncode=code)
        return mock.patch.object(G.subprocess, "run", side_effect=run)

    def names(self):
        return sorted(p.name for p in self.keep.iterdir()) if self.keep.exists() else []

    def test_the_run_artifact_is_kept_before_the_temporary_folder_goes(self):
        t = tokens()
        with self.bench(t):
            got = G.run_bench(self.tmp, self.cfg, "", 0.0, keep_dir=self.keep)
        self.assertEqual(got["runs"], t["runs"])
        self.assertEqual(self.names(), ["tokens-1.json"])
        self.assertEqual(json.loads((self.keep / "tokens-1.json").read_text(encoding="utf-8")), t)

    def test_two_starts_of_one_investigation_do_not_overwrite_each_other(self):
        with self.bench(tokens()):
            G.run_bench(self.tmp, self.cfg, "", 0.0, keep_dir=self.keep)
            G.run_bench(self.tmp, self.cfg, "", 0.0, keep_dir=self.keep)
        self.assertEqual(self.names(), ["tokens-1.json", "tokens-2.json"], "and they sort in the order they ran")

    def test_a_run_that_asked_for_nothing_keeps_the_folder_untouched(self):
        with self.bench(tokens()):
            G.run_bench(self.tmp, self.cfg, "", 0.0)
        self.assertEqual(self.names(), [])

    def test_a_failed_run_keeps_the_artifact_it_did_write_and_names_it(self):
        """The engine dying halfway is exactly the start someone will want to read afterwards."""
        with self.bench(tokens(runs={"this": [{"warm-up": [5, 6]}]}), code=3):
            with self.assertRaises(RuntimeError) as e:
                G.run_bench(self.tmp, self.cfg, "", 0.0, keep_dir=self.keep)
        self.assertIn("exit 3", str(e.exception))
        self.assertIn("tokens kept in", str(e.exception))
        self.assertIn("tokens-1.json", str(e.exception))
        self.assertEqual(self.names(), ["tokens-1.json"])

    def test_a_failure_that_left_no_artifact_says_that_instead(self):
        with self.bench(None, code=1):
            with self.assertRaises(RuntimeError) as e:
                G.run_bench(self.tmp, self.cfg, "", 0.0, keep_dir=self.keep)
        self.assertIn("left no token artifact", str(e.exception))
        self.assertEqual(self.names(), [])

    def test_the_flag_is_wired_from_the_command_line_to_the_run(self):
        """Not just the helper: a capture and a strict check asked for their artifacts by name."""
        with self.bench(tokens()):
            self.assertEqual(G.main(["--capture", "--config", str(self.cfg), "--dir", str(self.tmp / "golden"),
                                     "--keep-tokens", str(self.keep)]), 0)
            self.assertEqual(self.names(), ["tokens-1.json"])
            with contextlib.redirect_stdout(io.StringIO()):
                code = G.main(["--check", "--strict", "--config", str(self.cfg), "--dir", str(self.tmp / "golden"),
                               "--keep-tokens", str(self.keep)])
        self.assertIn(code, (0, 1, 2), "the verdict is the tool's business; the artifact is kept either way")
        self.assertEqual(self.names(), ["tokens-1.json", "tokens-2.json"])


if __name__ == "__main__":
    unittest.main()
