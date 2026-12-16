#!/usr/bin/env python3
"""CPU regression tests for `tools/kestrel-route-profile.py`.

The tool decides whether production runs the accuracy-measured profile or the Turbo route, and it is the thing that has
to survive a Reset on the Models page and an operator's shell environment.  Each test pins a failure mode that would
leave a machine quietly running the other profile: the snapshot not moved, the process environment winning, a rollback
that loses bytes, a check that passes on an unpinned default.

    python3 tools/test_kestrel_route_profile.py
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = HERE / "kestrel-route-profile.py"


def run(*argv, **kwargs):
    proc = subprocess.run([sys.executable, str(TOOL)] + [str(a) for a in argv],
                          capture_output=True, text=True, **kwargs)
    return proc.returncode, proc.stdout + proc.stderr


def config(**over):
    cfg = {"model": "GLM-5.3-Flash", "context": 262144, "env": {"MAYA_GLM_EXPERT_HELPER": "1",
                                                                "MAYA_GLM_RESIDENT_TOPK": "4"},
           "installer": {"as_set_up": {"context": 262144, "env": {"MAYA_GLM_RESIDENT_TOPK": "4"}}}}
    cfg.update(over)
    return cfg


class RouteProfile(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="route-profile-"))
        self.cfg = self.dir / "maya-maya-s24-hip.json"
        self.write(config())

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def write(self, cfg):
        self.cfg.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    def read(self):
        return json.loads(self.cfg.read_text(encoding="utf-8"))

    def test_set_moves_live_and_snapshot_together(self):
        code, out = run("set", "--config", self.cfg, "--profile", "quality")
        self.assertEqual(code, 0, out)
        cfg = self.read()
        self.assertEqual(cfg["env"]["MAYA_GLM_RESIDENT_TOPK"], "0")
        self.assertEqual(cfg["installer"]["as_set_up"]["env"]["MAYA_GLM_RESIDENT_TOPK"], "0",
                         "the Models page's Reset would restore Turbo behind the change")
        self.assertEqual(cfg["context"], 262144, "an unrelated setting moved")
        self.assertEqual(cfg["env"]["MAYA_GLM_EXPERT_HELPER"], "1", "an unrelated env entry moved")
        self.assertTrue(list(self.cfg.parent.glob(self.cfg.name + ".bak-route-*")), "no backup was kept")
        self.assertIn("Quality", out)

    def test_dry_run_touches_nothing(self):
        before = self.cfg.read_bytes()
        code, out = run("set", "--config", self.cfg, "--profile", "quality", "--dry-run")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.cfg.read_bytes(), before, "a dry run wrote the config")
        self.assertFalse(list(self.cfg.parent.glob(self.cfg.name + ".bak-route-*")), "a dry run made a backup")
        self.assertIn("no file written", out)

    def test_rollback_restores_the_exact_previous_bytes(self):
        before = self.cfg.read_bytes()
        self.assertEqual(run("set", "--config", self.cfg, "--profile", "quality")[0], 0)
        code, out = run("rollback", "--config", self.cfg)
        self.assertEqual(code, 0, out)
        self.assertEqual(self.cfg.read_bytes(), before, "rollback did not restore the original bytes")
        code, out = run("check", "--config", self.cfg, "--profile", "turbo")
        self.assertEqual(code, 0, out)

    def test_rollback_refuses_a_name_that_is_not_a_backup(self):
        self.assertEqual(run("set", "--config", self.cfg, "--profile", "quality")[0], 0)
        other = self.dir / "maya-other.json"
        other.write_text(json.dumps(config()), encoding="utf-8")
        code, out = run("rollback", "--config", self.cfg, "--to", other.name)
        self.assertEqual(code, 2, out)

    def test_check_fails_on_the_wrong_profile(self):
        code, out = run("check", "--config", self.cfg, "--profile", "quality")
        self.assertEqual(code, 1, out)
        self.assertIn("effective MAYA_GLM_RESIDENT_TOPK=4", out)

    def test_check_fails_when_the_snapshot_still_offers_the_other_profile(self):
        cfg = config()
        cfg["env"]["MAYA_GLM_RESIDENT_TOPK"] = "0"          # live value right, snapshot left on Turbo
        self.write(cfg)
        code, out = run("check", "--config", self.cfg, "--profile", "quality")
        self.assertEqual(code, 1, out)
        self.assertIn("installer snapshot", out)

    def test_check_fails_when_nothing_pins_the_value(self):
        cfg = config(env={}, installer={})
        self.write(cfg)
        code, out = run("check", "--config", self.cfg, "--profile", "quality")
        self.assertEqual(code, 1, out)
        self.assertIn("set nowhere", out)

    def test_a_contradicting_process_export_is_reported_and_refused(self):
        sys.path.insert(0, str(HERE))
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("kestrel_route_profile", TOOL)
            tool = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(tool)
        finally:
            sys.path.pop(0)
        other = tool.effective(self.cfg, self.read(), process_env={"MAYA_GLM_RESIDENT_TOPK": "0"})
        self.assertTrue(other["conflict"], "a shell export contradicting the config went unnoticed")
        self.assertEqual(other["server_effective"], "4",
                         "serve overlays the config's env on os.environ, so the config must be what it reports")
        self.assertEqual(other["direct_effective"], "0", "an engine started from the shell reads the export")
        code, out = run("check", "--config", self.cfg, "--profile", "quality",
                        env={"MAYA_GLM_RESIDENT_TOPK": "0", "PATH": os.environ["PATH"]})
        self.assertEqual(code, 1, "an export contradicting the config was certified anyway\n" + out)
        self.assertIn("process environment", out)
        clean = tool.effective(self.cfg, self.read(), process_env={})
        self.assertFalse(clean["conflict"])
        self.assertEqual(clean["server_effective"], clean["direct_effective"])

    def test_an_alias_carries_the_route_and_set_clears_it(self):
        cfg = {"model": "GLM-5.3-Flash", "env": {"STRATA_GLM_RESIDENT_TOPK": "4"},
               "installer": {"as_set_up": {"env": {"KESTREL_GLM_RESIDENT_TOPK": "4"}}}}
        self.write(cfg)
        code, out = run("show", "--config", self.cfg)
        self.assertEqual(code, 0, out)
        self.assertIn("Turbo is on", out)  # a route switched on under the older name must be reported
        self.assertIn("older name STRATA_GLM_RESIDENT_TOPK", out)
        code, out = run("check", "--config", self.cfg, "--profile", "turbo")
        self.assertEqual(code, 1, "a value under a name the engine does not read was certified\n" + out)
        code, out = run("set", "--config", self.cfg, "--profile", "quality")
        self.assertEqual(code, 0, out)
        after = self.read()
        self.assertEqual(after["env"], {"MAYA_GLM_RESIDENT_TOPK": "0"}, "the stale alias survived")
        self.assertEqual(after["installer"]["as_set_up"]["env"], {"MAYA_GLM_RESIDENT_TOPK": "0"})
        code, out = run("check", "--config", self.cfg, "--profile", "quality")
        self.assertEqual(code, 0, out)

    def test_conflicting_names_in_one_config_are_refused(self):
        cfg = {"model": "GLM-5.3-Flash", "env": {"MAYA_GLM_RESIDENT_TOPK": "0",
                                                 "STRATA_GLM_RESIDENT_TOPK": "4"}}
        self.write(cfg)
        code, out = run("check", "--config", self.cfg, "--profile", "quality")
        self.assertEqual(code, 1, out)
        self.assertIn("named more than once", out)
        code, out = run("show", "--config", self.cfg)
        self.assertIn("more than once", out)
        self.assertEqual(run("set", "--config", self.cfg, "--profile", "quality")[0], 0)
        self.assertEqual(run("check", "--config", self.cfg, "--profile", "quality")[0], 0)

    def test_unparseable_and_non_config_files_are_refused(self):
        broken = self.dir / "broken.json"
        broken.write_text("{not json", encoding="utf-8")
        code, out = run("show", "--config", broken)
        self.assertEqual(code, 2, out)
        other = self.dir / "other.json"
        other.write_text(json.dumps({"unrelated": 1}), encoding="utf-8")
        code, out = run("set", "--config", other, "--profile", "quality")
        self.assertEqual(code, 2, out)
        self.assertIn("not a Kestrel config", out)
        code, out = run("show", "--config", self.dir / "missing.json")
        self.assertEqual(code, 2, out)

    def test_backup_pruning_keeps_the_newest(self):
        fakes = ["%s.bak-route-20201215T00000%dZ" % (self.cfg.name, n) for n in range(7)]
        for name in fakes:
            (self.dir / name).write_text("{}", encoding="utf-8")
        self.assertEqual(run("set", "--config", self.cfg, "--profile", "quality")[0], 0)
        found = {f.name for f in self.cfg.parent.glob(self.cfg.name + ".bak-route-*")}
        self.assertEqual(len(found), 5, sorted(found))
        for name in fakes[-4:]:
            self.assertIn(name, found, "a newer backup was pruned: %s" % sorted(found))
        for name in fakes[:3]:
            self.assertNotIn(name, found, "an older backup was kept instead")
        self.assertEqual(len(found - set(fakes)), 1, "this run's own backup is missing")

    def test_turbo_selection_says_what_it_costs(self):
        code, out = run("set", "--config", self.cfg, "--profile", "quality")
        self.assertEqual(code, 0, out)
        code, out = run("set", "--config", self.cfg, "--profile", "turbo")
        self.assertEqual(code, 0, out)
        self.assertIn("accuracy", out.lower(), "Turbo was offered without the measured cost")
        code, out = run("show", "--config", self.cfg)
        self.assertEqual(code, 0, out)
        self.assertIn("Turbo is on", out)


class RouteApproximations(unittest.TestCase):
    """Quality is the accuracy profile only while no route approximation is on.  The engine answers differently
    for seven settings besides the rank cap (glm_fast.cu:8275-8297, glm_fast_path.cu:2541-2558, glm_fast_path.cu:
    8143-8148), and the independent reproduction found a config with `MAYA_GLM_MISS_SKIP_W=0.16` and
    `MAYA_GLM_MISS_SKIP_FROM=23` beside `RESIDENT_TOPK=0` passing as Quality.  Each test pins one setting in one
    of the three scopes it can reach the engine from — config env, installer snapshot, process environment —
    and what `set`, `show` and `rollback` must do once the family is part of the verdict."""

    SKIP = {"MAYA_GLM_MISS_SKIP_W": "0.16", "MAYA_GLM_MISS_SKIP_FROM": "23"}

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="route-approx-"))
        self.cfg = self.dir / "maya-maya-s24-hip.json"
        self.write(self.config())

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def config(self, topk="0", env_extra=None, snap_extra=None):
        env = {"MAYA_GLM_EXPERT_HELPER": "1", "MAYA_GLM_RESIDENT_TOPK": topk}
        env.update(env_extra or {})
        snap = {"MAYA_GLM_RESIDENT_TOPK": topk}
        snap.update(snap_extra or {})
        return {"model": "GLM-5.3-Flash", "context": 262144, "env": env,
                "installer": {"as_set_up": {"context": 262144, "env": snap}}}

    def write(self, cfg):
        self.cfg.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    def read(self):
        return json.loads(self.cfg.read_text(encoding="utf-8"))

    def test_the_reproduction_no_longer_certifies_quality(self):
        # TOPK=0 beside the page's light-miss skip used to pass as Quality
        self.write(self.config(env_extra=self.SKIP))
        code, out = run("check", "--config", self.cfg, "--profile", "quality")
        self.assertEqual(code, 1, "a config with the light-miss skip on was certified Quality\n" + out)
        self.assertIn("MAYA_GLM_MISS_SKIP_W", out)
        self.assertNotIn("CHECK OK", out)

    def test_the_page_trio_is_neither_measured_profile(self):
        self.write(self.config(topk="4", env_extra=self.SKIP))
        code, out = run("check", "--config", self.cfg, "--profile", "quality")
        self.assertEqual(code, 1, out)
        code, out = run("check", "--config", self.cfg, "--profile", "turbo")
        self.assertEqual(code, 1, "the page's trio is unbenchmarked; it must not pass as the measured Turbo\n" + out)
        self.assertIn("RESIDENT_TOPK alone", out)

    def test_a_skip_in_the_installer_snapshot_refuses_quality(self):
        # the live env is clean; a Reset on the Models page would restore the skip
        self.write(self.config(snap_extra=self.SKIP))
        code, out = run("check", "--config", self.cfg, "--profile", "quality")
        self.assertEqual(code, 1, out)
        self.assertIn("installer snapshot", out)

    def test_a_skip_exported_in_the_shell_refuses_quality(self):
        # nothing in the config pins it off, so the export reaches both start paths
        code, out = run("check", "--config", self.cfg, "--profile", "quality",
                        env=dict(self.SKIP, PATH=os.environ["PATH"]))
        self.assertEqual(code, 1, out)
        self.assertIn("process environment", out)

    def test_a_pinned_off_beats_the_export_only_for_the_server_start(self):
        # config says 0 against an export of 0.16: the server-launched engine is clean, the shell start is not
        self.write(self.config(env_extra={"MAYA_GLM_MISS_SKIP_W": "0"}))
        code, out = run("check", "--config", self.cfg, "--profile", "quality",
                        env={"MAYA_GLM_MISS_SKIP_W": "0.16", "PATH": os.environ["PATH"]})
        self.assertEqual(code, 1, "an engine started straight from the shell would still read the export\n" + out)
        self.assertIn("process environment", out)

    def test_explicit_zeros_pass(self):
        self.write(self.config(env_extra={"MAYA_GLM_MISS_SKIP_W": "0", "MAYA_GLM_MISS_SKIP_FROM": "23",
                                           "MAYA_GLM_DISK_SKIP_FROM": "8", "MAYA_GLM_DEFER_CPU": "0"}))
        code, out = run("check", "--config", self.cfg, "--profile", "quality")
        self.assertEqual(code, 0, "the engine's own off values must not be refused\n" + out)

    def test_a_layer_bar_without_its_weight_bar_is_a_note(self):
        # _FROM only bites through _W; the engine never reaches it, so it is noted, not failed
        self.write(self.config(env_extra={"MAYA_GLM_MISS_SKIP_FROM": "23"}))
        code, out = run("check", "--config", self.cfg, "--profile", "quality")
        self.assertEqual(code, 0, "the engine never reaches _FROM while _W is off\n" + out)
        self.assertIn("MAYA_GLM_MISS_SKIP_FROM", out)

    def test_every_approximation_refuses_quality(self):
        for name, value in (("MAYA_GLM_RESIDENT_SKIP_W", "0.2"), ("MAYA_GLM_MISS_SKIP_W", "0.16"),
                            ("MAYA_GLM_DISK_SKIP_FROM", "4"), ("MAYA_GLM_DISK_SKIP_W", "0.1"),
                            ("MAYA_GLM_ROUTE_AFFINITY", "0.2"), ("MAYA_GLM_DEFER_CPU", "1")):
            with self.subTest(name):
                self.write(self.config(env_extra={name: value}))
                code, out = run("check", "--config", self.cfg, "--profile", "quality")
                self.assertEqual(code, 1, "%s=%s was certified as Quality\n%s" % (name, value, out))
                self.assertIn(name, out)

    def test_an_alias_of_a_skip_counts_like_the_name(self):
        self.write(self.config(env_extra={"KESTREL_GLM_MISS_SKIP_W": "0.16"}))
        code, out = run("check", "--config", self.cfg, "--profile", "quality")
        self.assertEqual(code, 1, "the skip reached the engine under the older name and went unnoticed\n" + out)

    def test_set_quality_clears_the_family_and_keeps_everything_else(self):
        cfg = self.config(topk="4", env_extra=dict(self.SKIP, MAYA_GLM_ROUTE_AFFINITY="0.2",
                                                   MAYA_GLM_DEFER_CPU="2"),
                          snap_extra={"MAYA_GLM_MISS_SKIP_W": "0.16"})
        cfg["env"]["MAYA_GLM_POOL"] = "20"          # unrelated settings must survive untouched
        cfg["gpu"] = [0, 1]
        self.write(cfg)
        code, out = run("set", "--config", self.cfg, "--profile", "quality")
        self.assertEqual(code, 0, out)
        after = self.read()
        self.assertEqual(after["env"]["MAYA_GLM_RESIDENT_TOPK"], "0")
        for name in list(self.SKIP) + ["MAYA_GLM_ROUTE_AFFINITY", "MAYA_GLM_DEFER_CPU"]:
            self.assertNotIn(name, after["env"], "%s survived `set --profile quality`" % name)
        self.assertNotIn("MAYA_GLM_MISS_SKIP_W", after["installer"]["as_set_up"]["env"])
        self.assertEqual(after["env"]["MAYA_GLM_POOL"], "20")
        self.assertEqual(after["env"]["MAYA_GLM_EXPERT_HELPER"], "1")
        self.assertEqual(after["gpu"], [0, 1])
        self.assertIn("MAYA_GLM_MISS_SKIP_W", out)
        code, out = run("check", "--config", self.cfg, "--profile", "quality")
        self.assertEqual(code, 0, out)

    def test_set_turbo_lands_on_the_measured_pair(self):
        self.write(self.config(topk="4", env_extra=self.SKIP))
        code, out = run("set", "--config", self.cfg, "--profile", "turbo")
        self.assertEqual(code, 0, out)
        after = self.read()
        self.assertEqual(after["env"]["MAYA_GLM_RESIDENT_TOPK"], "4")
        self.assertNotIn("MAYA_GLM_MISS_SKIP_W", after["env"],
                         "`set turbo` must write the measured TOPK-only state, not the page's trio")
        code, out = run("check", "--config", self.cfg, "--profile", "turbo")
        self.assertEqual(code, 0, out)

    def test_dry_run_clears_nothing_in_the_family(self):
        self.write(self.config(env_extra=self.SKIP))
        before = self.cfg.read_bytes()
        code, out = run("set", "--config", self.cfg, "--profile", "quality", "--dry-run")
        self.assertEqual(code, 0, out)
        self.assertIn("MAYA_GLM_MISS_SKIP_W", out)
        self.assertEqual(self.cfg.read_bytes(), before)
        self.assertEqual(list(self.dir.glob("*.bak-route-*")), [])

    def test_rollback_restores_the_family(self):
        self.write(self.config(topk="4", env_extra=self.SKIP))
        before = self.cfg.read_bytes()
        code, out = run("set", "--config", self.cfg, "--profile", "quality")
        self.assertEqual(code, 0, out)
        code, out = run("rollback", "--config", self.cfg)
        self.assertEqual(code, 0, out)
        self.assertEqual(self.cfg.read_bytes(), before, "rollback lost the skip settings the machine ran with")

    def test_show_lists_an_active_approximation(self):
        self.write(self.config(env_extra=self.SKIP))
        code, out = run("show", "--config", self.cfg)
        self.assertEqual(code, 0, out)
        self.assertIn("MAYA_GLM_MISS_SKIP_W", out)
        self.assertIn("uncertifiable", out)


class PersistentPinning(unittest.TestCase):
    """`check` certifies the file, `show` reports the moment.  The independently reproduced edge: a config with
    an empty env and MAYA_GLM_RESIDENT_TOPK=0 exported in the shell passed `check --profile quality` — a value
    that dies with the shell was certified as the machine's configuration."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="route-persist-"))
        self.cfg = self.dir / "maya.json"

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def write(self, cfg):
        self.cfg.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    def test_a_shell_only_value_no_longer_certifies_quality(self):
        self.write({"model": "GLM", "context": 262144, "env": {}})
        code, out = run("check", "--config", self.cfg, "--profile", "quality",
                        env={"MAYA_GLM_RESIDENT_TOPK": "0", "PATH": os.environ["PATH"]})
        self.assertEqual(code, 1, "a shell export alone certified the machine\n" + out)
        self.assertIn("does not pin", out)
        self.assertIn("shell environment", out)

    def test_a_shell_only_value_no_longer_certifies_turbo_either(self):
        self.write({"model": "GLM", "context": 262144, "env": {}})
        code, out = run("check", "--config", self.cfg, "--profile", "turbo",
                        env={"MAYA_GLM_RESIDENT_TOPK": "4", "PATH": os.environ["PATH"]})
        self.assertEqual(code, 1, out)
        self.assertIn("does not pin", out)

    def test_the_snapshot_alone_does_not_certify_either(self):
        # the installer snapshot is what a Reset restores INTO the config; it is not what the engine starts with
        self.write({"model": "GLM", "context": 262144, "env": {},
                    "installer": {"as_set_up": {"env": {"MAYA_GLM_RESIDENT_TOPK": "0"}}}})
        code, out = run("check", "--config", self.cfg, "--profile", "quality",
                        env={"MAYA_GLM_RESIDENT_TOPK": "0", "PATH": os.environ["PATH"]})
        self.assertEqual(code, 1, out)
        self.assertIn("does not pin", out)

    def test_a_pinned_config_with_a_matching_export_still_passes(self):
        # the fix must not over-tighten: the file pins it, the export merely agrees
        self.write({"model": "GLM", "context": 262144, "env": {"MAYA_GLM_RESIDENT_TOPK": "0"}})
        code, out = run("check", "--config", self.cfg, "--profile", "quality",
                        env={"MAYA_GLM_RESIDENT_TOPK": "0", "PATH": os.environ["PATH"]})
        self.assertEqual(code, 0, out)

    def test_nothing_set_anywhere_keeps_its_own_message(self):
        self.write({"model": "GLM", "context": 262144, "env": {}})
        code, out = run("check", "--config", self.cfg, "--profile", "quality",
                        env={"PATH": os.environ["PATH"]})
        self.assertEqual(code, 1, out)
        self.assertIn("set nowhere", out)

    def test_show_calls_a_shell_only_value_not_configured(self):
        self.write({"model": "GLM", "context": 262144, "env": {}})
        code, out = run("show", "--config", self.cfg,
                        env={"MAYA_GLM_RESIDENT_TOPK": "0", "PATH": os.environ["PATH"]})
        self.assertEqual(code, 0, out)
        self.assertIn("comes from the shell only", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
