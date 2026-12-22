# SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
"""tools/test_setup_nemochonk.py - NemoChonk-Nano-95B-A7B-Preview fallback wiring tests.

Checks download manifest sha256 pins, Mistral card defaults, serve/frontend.py Mistral v15
reasoning_effort rendering, serve/models.py built-in MTP detection, serve/model_pull.py catalog,
platform-specific setup args (1/2/3x V100 CUDA, AMD Halo/Mixed/XTX HIP, Intel Arc SYCL),
and nc_main.cpp attribution notice. No GPU, no network.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import maya  # noqa: E402
import maya_quants as Q  # noqa: E402
from serve import frontend, model_pull, models  # noqa: E402


MISTRAL_V15_TEMPLATE = """\
{{- bos_token }}
{%- if reasoning_effort is not defined or reasoning_effort is none %}
    {%- set reasoning_effort = 'high' %}
{%- endif %}
{%- if reasoning_effort not in ['low', 'high', 'max'] %}
    {{- raise_exception('reasoning_effort must be one of "low", "high", or "max"') }}
{%- endif %}
{%- set available_tools = '' %}
{%- if tools is defined and tools is not none and tools|length > 0 %}
    {%- set ns_t = namespace(tools=[]) %}
    {%- for tool in tools %}
        {%- set tf = tool['function'] %}
        {%- set ns_t.tools = ns_t.tools + [{'type': tool['type'] if 'type' in tool else 'function', 'function': {'name': tf['name'], 'description': tf.get('description', ''), 'parameters': tf.get('parameters', {})}}] %}
    {%- endfor %}
    {%- set available_tools = '[AVAILABLE_TOOLS]' ~ (ns_t.tools|tojson) ~ '[/AVAILABLE_TOOLS]' %}
{%- endif %}
{{- available_tools }}[MODEL_SETTINGS]{"reasoning_effort": "{{ reasoning_effort }}"}[/MODEL_SETTINGS]
{%- for m in messages %}
    {%- if m['role'] == 'user' %}[INST]{{ m['content'] }}[/INST]{% endif %}
{%- endfor %}
"""


class NemoChonkManifestAndDefaults(unittest.TestCase):
    def test_download_manifest_pins(self):
        self.assertTrue(maya.nemochonk_published("maya-l"))
        m = maya.nemochonk_entry("maya-l")
        self.assertEqual(m["repo"], "peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF")
        self.assertEqual(m["folder"], "Maya-L")
        self.assertEqual(len(m["files"]), 2)
        s1 = "NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-00001-of-00002.gguf"
        s2 = "NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-00002-of-00002.gguf"
        self.assertEqual(m["files"][s1], 44087605248)
        self.assertEqual(m["sha256"][s1], "5fe92c8eb2f4e664bfa79fd3c8befbe892fda778731b909708d7621f3c04080d")
        self.assertEqual(m["files"][s2], 15873604288)
        self.assertEqual(m["sha256"][s2], "6680ddce9491ef6bae06fd090137b524b89076b00cef831866d6c0553e2439d1")
        #  Kestrel publishes Maya-L alone.  The manifest upstream wrote still pins Maya-M and Maya-S - their
        #  sizes and sha256s, so a later measured decision needs no re-pinning - but nothing maps a setup key to
        #  them, and the installer refuses them rather than half-offering a size nobody has run here
        self.assertFalse(maya.nemochonk_published("maya-m"))
        self.assertFalse(maya.nemochonk_published("maya-s"))
        self.assertIsNone(maya.nemochonk_table("maya-m"))
        for not_offered in ("maya-m", "maya-s"):
            with self.assertRaises(SystemExit, msg=not_offered):
                maya.nemochonk_entry(not_offered)
        man = maya.read_json(maya.NEMOCHONK_MANIFEST)
        self.assertEqual(sorted(man["quants"]), ["NemoChonk-Nano-95B-A7B-Preview-Maya-L",
                                                 "NemoChonk-Nano-95B-A7B-Preview-Maya-M",
                                                 "NemoChonk-Nano-95B-A7B-Preview-Maya-S"])
        vm = maya.nemochonk_vision_model()
        self.assertIsNotNone(vm)
        self.assertEqual(vm["folder"], "vision")
        vf = "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"
        self.assertEqual(vm["files"][vf], 3339266208)
        self.assertEqual(vm["sha256"][vf], "6086fe4e1ac8693e1dcd1f702e3d61e35cddf2646f240ca47c24044270642f98")

    def test_mistral_card_defaults_and_aliases(self):
        self.assertEqual(Q.MODEL_DEFAULTS["nemochonk"],
                         ({"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}, "high"))
        for alias in ("nemochonk-maya-l", "nemochonk", "nemochonk-nano-95b", "mistral-5-nano",
                      "NemoChonk-Nano-95B-A7B-Preview-Maya-L"):
            self.assertEqual(Q.resolve(alias), ("nemochonk", "maya-l"), alias)
        for not_offered in ("nemochonk-maya-m", "nemochonk-maya-s", "NemoChonk-Nano-95B-A7B-Preview-Maya-M"):
            self.assertIsNone(Q.resolve(not_offered), not_offered)
        self.assertEqual(Q.config_stem("nemochonk", "maya-l"), "maya-nemochonk-maya-l")
        #  a size Kestrel does not publish has no setup id, so it would land on the unmarked stem: a reason the
        #  installer refuses it rather than writing a config that could be mistaken for the published one
        self.assertEqual(Q.config_stem("nemochonk", "maya-m"), "maya-nemochonk")
        self.assertEqual(Q.shown("nemochonk", "maya-l"), "NemoChonk Nano 95B-A7B · Maya-L")
        #  a size with no QUANTS row has no display name either: it falls back to the raw key, which is what a
        #  user would never see because nothing offers it
        self.assertEqual(Q.shown("nemochonk", "maya-m"), "NemoChonk Nano 95B-A7B · maya-m")

    def test_nc_main_attribution_notice(self):
        src = (ROOT / "src" / "nemochonk" / "nc_main.cpp").read_text(encoding="utf-8")
        notice = "Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya"
        self.assertIn(notice, src)
        qwen = (ROOT / "src/qwen4moe/LICENSE").read_bytes()
        expected = qwen.replace(b"Qwen4 engine by", b"Mistral 5 Nano engine by")
        self.assertIn(notice.encode(), expected)
        for folder in ("src", "tests", "tools"):
            self.assertEqual((ROOT / folder / "nemochonk/LICENSE").read_bytes(), expected)
        self.assertNotIn("Qwen4 engine by Peasant Smith", src)


class NemoChonkInThePicker(unittest.TestCase):
    """The setup's model picker: rows and keys are read together by index, so a family in maya.FAMILIES whose row
    this PC does not get has to drop its key - otherwise every row after it is one out, and picking Inkling 2 Small
    sets up Inkling 2 Mini.  That is what adding this family did before the row existed: three other models' picker
    tests failed, which is the only reason anyone noticed."""

    def rows(self, backend, published=True, prev=None):
        got = {}

        def pick(title, intro, opts, default, yes, *x):
            got.update(rows=[o[0] for o in opts], about={o[0]: o[2] for o in opts}, default=default)
            return got.get("want", default)
        a = SimpleNamespace(model=None, gguf_dir=None, draft=None, model_dir=None, yes=True, backend=backend)
        with mock.patch.object(maya, "choose", pick), mock.patch.object(maya.S, "gpus", return_value=[]), \
             mock.patch.object(maya, "nemochonk_published", lambda key=None: published):
            fam = maya.choose_family(a, prev or {})
        return got, fam

    def test_a_hip_build_gets_the_row_last(self):
        got, _ = self.rows("hip")
        self.assertEqual(got["rows"][-1], maya.NEMOCHONK_SHOWN)
        self.assertIn("EXPERIMENTAL", got["about"][maya.NEMOCHONK_SHOWN])
        self.assertIn("AMD only", got["about"][maya.NEMOCHONK_SHOWN])

    def test_the_row_answers_to_its_own_family(self):
        got = self.rows("hip")[0]
        want = {"want": len(got["rows"]) - 1}
        a = SimpleNamespace(model=None, gguf_dir=None, draft=None, model_dir=None, yes=True, backend="hip")
        with mock.patch.object(maya, "choose", lambda t, i, o, d, y, *x: want["want"]), \
             mock.patch.object(maya.S, "gpus", return_value=[]), \
             mock.patch.object(maya, "nemochonk_published", lambda key=None: True):
            self.assertEqual(maya.choose_family(a, {}), "nemochonk")

    def test_no_other_backend_is_offered_the_row(self):
        for backend in ("cuda", "intel", None):   # (metal never reaches the picker at all: GLM only, no question)
            got, _ = self.rows(backend)
            self.assertNotIn(maya.NEMOCHONK_SHOWN, got["rows"], backend)
            #  and nothing moved: Inkling 2 Mini is still the last row for a PC that gets no NemoChonk row
            self.assertEqual(got["rows"][-1], maya.IK2_SHOWN, backend)

    def test_a_pc_that_already_runs_it_keeps_the_row_off_amd(self):
        #  set up before on the card it was built for: the row is there so a re-setup can keep it, and picking it
        #  still says "nemochonk" - the row is not a promise that this PC can build it, which is check_pc's to say
        got, _ = self.rows("hip", published=False, prev={"exe": "/b/maya-nemochonk",
                                                          "installer": {"family": "nemochonk"}})
        self.assertEqual(got["rows"][-1], maya.NEMOCHONK_SHOWN)

    def test_unpublished_files_leave_it_out(self):
        got, _ = self.rows("hip", published=False)
        self.assertNotIn(maya.NEMOCHONK_SHOWN, got["rows"])


class NemoChonkFrontendTemplate(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tpl_path = Path(self._td.name) / "chat_template.jinja"
        self.tpl_path.write_text(MISTRAL_V15_TEMPLATE, encoding="utf-8")
        self.tpl = frontend.ChatTemplate(self.tpl_path)

    def tearDown(self):
        self._td.cleanup()

    def test_detection_levels_and_rendering(self):
        self.assertTrue(self.tpl.nemochonk)
        self.assertEqual(self.tpl.thinking_levels(), ["low", "high", "max"])
        self.assertEqual(self.tpl.effort_shown("low"), "low")
        self.assertEqual(self.tpl.effort_shown("high"), "high")
        self.assertEqual(self.tpl.effort_shown("max"), "max")
        self.assertEqual(self.tpl.effort_shown("auto"), "high")
        self.assertEqual(self.tpl.effort_shown("none"), "low")

        msgs = [{"role": "user", "content": "Hello"}]
        for level in ("low", "high", "max"):
            out = self.tpl.render(msgs, reasoning_effort=level)
            self.assertIn(f'"reasoning_effort": "{level}"', out)
            self.assertIn("[INST]Hello[/INST]", out)

        out_off = self.tpl.render(msgs, enable_thinking=False)
        self.assertIn('"reasoning_effort": "low"', out_off)

        tools = [{"name": "get_weather", "description": "Fetch weather", "parameters": {"type": "object"}}]
        out_tools = self.tpl.render(msgs, tools=tools, reasoning_effort="high")
        self.assertIn("[AVAILABLE_TOOLS]", out_tools)
        self.assertIn("get_weather", out_tools)


class NemoChonkModelsAndCatalog(unittest.TestCase):
    """What Kestrel's Models page and setup offer: Maya-L, on AMD.  The manifest still pins Maya-M and Maya-S
    (upstream's file, kept so a measured decision later needs no re-pinning); nothing here offers them."""

    def test_builtin_mtp_detected(self):
        cfg = {"exe": str(maya.NEMOCHONK_EXE), "backend": "hip",
               "args": ["--serve", "--backend", "hip", "--model", "/tmp/fake-00001-of-00002.gguf"],
               "installer": {"family": "nemochonk", "quant": "NemoChonk-Nano-95B-A7B-Preview-Maya-L",
                             "nemochonk_quant": "maya-l", "mtp": "builtin"}}
        self.assertTrue(models.nemochonk_has_mtp(cfg))
        self.assertEqual(models.choices(cfg)["draft"], ["auto", "mtp", "none"])

    def test_catalog_offers_maya_l_on_amd_only(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for backend, expect in (("hip", True), ("cuda", False), ("intel", False), ("metal", False)):
                rows = {m["id"]: m for m in model_pull.catalog(root, glm_sizes={}, cfg={"backend": backend},
                                                               ccs=(89,), other_sizes={})}
                if expect:
                    self.assertIn("nemochonk-maya-l", rows, backend)
                    self.assertAlmostEqual(rows["nemochonk-maya-l"]["size_gb"], 60.0, delta=0.2)
                else:
                    self.assertNotIn("nemochonk-maya-l", rows, backend)
                #  the other two sizes are pinned in the manifest and published by upstream: Kestrel has never run
                #  them on this hardware, so no backend offers them
                for other in ("nemochonk-maya-m", "nemochonk-maya-s"):
                    self.assertNotIn(other, rows, (backend, other))

    def test_kestrel_publishes_one_size(self):
        self.assertEqual(list(maya.NEMOCHONK_QUANTS), ["maya-l"])
        self.assertIsNone(Q.resolve("nemochonk-maya-m"))       # (not offered: no QUANTS row)
        self.assertEqual(Q.resolve("nemochonk-maya-l"), ("nemochonk", "maya-l"))
        self.assertEqual(maya.choose_nemochonk_quant(SimpleNamespace(), {}), "maya-l")


class NemoChonkOnAmd(unittest.TestCase):
    """The setup's AMD/HIP lane - the only one Kestrel builds this engine for, and the shape of the rig it is
    measured on: a Radeon AI PRO R9700 (gfx1201, 32 GB) leading, a Ryzen AI Max+ 395's 8060S (gfx1151) beside it
    as the expert helper, 128 GiB of RAM."""

    R9700 = {"index": 0, "name": "Radeon AI PRO R9700", "arch": "gfx1201", "vram_gb": 32.0, "integrated": False}
    R8060S = {"index": 1, "name": "Radeon 8060S", "arch": "gfx1151", "vram_gb": 96.0, "integrated": True}
    WEIGHTS_GIB = 55.8

    def pc(self, *gpus):
        return {"backend": "hip", "gpus": list(gpus), "archs": [g["arch"] for g in gpus]}

    def args(self, pc, ctx=32768, kv="auto", drafting="auto", mmproj=None, ram=None, flags=None):
        return maya.nemochonk_platform_args(pc, Path("/models/Maya-L/shard-00001-of-00002.gguf"), ctx, kv,
                                            drafting, mmproj=mmproj, engine_flags=flags, ram_gb=ram)

    def test_two_amd_cards_pass_runtime_ordinals_not_physical_ids(self):
        # child_env renumbers what the engine can see through HIP_VISIBLE_DEVICES, so a config that stored the
        # physical ids (--gpus 1,2) would point the engine at cards that are not there
        a = self.args(self.pc(self.R9700, self.R8060S))
        self.assertEqual(a[a.index("--gpus") + 1], "0,1")
        self.assertEqual(a[a.index("--backend") + 1], "hip")

    def test_one_card_passes_no_gpus_flag(self):
        self.assertNotIn("--gpus", self.args(self.pc(self.R9700)))

    def test_apu_in_the_pc_keeps_reserve_gb_out(self):
        # the APU's shared memory IS the experts' tier: reserving "compositor headroom" out of it starves the model
        self.assertNotIn("--reserve-gb", self.args(self.pc(self.R9700, self.R8060S)))

    def test_all_discrete_amd_keeps_compositor_headroom(self):
        a = self.args(self.pc(self.R9700))
        self.assertIn("--reserve-gb", a)
        self.assertGreaterEqual(float(a[a.index("--reserve-gb") + 1]), 2.0)

    def test_mmproj_only_when_the_built_engine_knows_it(self):
        m = Path("/models/vision/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf")
        self.assertEqual(self.args(self.pc(self.R9700), mmproj=m, flags={"--serve", "--model"})
                         .count("--mmproj"), 0)
        self.assertEqual(self.args(self.pc(self.R9700), mmproj=m,
                                   flags={"--serve", "--model", "--mmproj"}).count("--mmproj"), 1)

    def test_drafting_travels_and_unknown_values_fall_back_to_off(self):
        self.assertEqual(self.args(self.pc(self.R9700, self.R8060S), drafting="auto")["-1" and -1], "auto")
        self.assertIn("--drafting", self.args(self.pc(self.R9700), drafting="mtp"))
        self.assertEqual(self.args(self.pc(self.R9700), drafting="turbo")[-1], "off")

    def test_check_pc_refuses_this_model_off_amd(self):
        for backend in ("cuda", "intel", "metal", "cpu"):
            with self.assertRaises(SystemExit, msg=backend):
                maya.check_pc(SimpleNamespace(backend=backend, gpus=None), "nemochonk")


class NemoChonkRamTier(unittest.TestCase):
    """The reason Kestrel sizes the RAM tier itself.  The engine reads MemAvailable at its own start; on this rig
    that came back at 17 GiB on a 128 GiB machine straight after the 55.8 GiB model had gone through the page
    cache, and the tier it planned was a fifth of what the model needs: 8.6 tok/s with 55 GiB sitting unused
    (Phase 13B, found again in 13F).  A machine's free RAM at one instant is not its usable RAM."""

    R9700 = {"index": 0, "name": "Radeon AI PRO R9700", "arch": "gfx1201", "vram_gb": 32.0, "integrated": False}
    R8060S = {"index": 1, "name": "Radeon 8060S", "arch": "gfx1151", "vram_gb": 96.0, "integrated": True}
    W = 55.8

    def tier(self, total, gpus, ctx=32768, kv="auto"):
        with mock.patch.object(maya, "mem_gb", return_value=(total, total * 0.13)):
            return maya.nemochonk_ram_tier_gb({"backend": "hip", "gpus": gpus}, ctx, kv, self.W)

    def test_sizes_from_the_machine_not_from_what_is_momentarily_free(self):
        # the rig: 128 GiB, and "available" reads low - the tier must not follow it down
        t, note = self.tier(128.0, [self.R9700, self.R8060S])
        self.assertGreater(t, 24.0, note)
        self.assertLess(t, 128.0 - maya.NEMOCHONK_RAM_HEADROOM_GB, note)

    def test_the_model_ends_up_resident(self):
        # what the card can hold plus the tier has to cover the weights, or the experts spill to SSD
        t, _ = self.tier(128.0, [self.R9700, self.R8060S])
        vram = max(0.0, self.R9700["vram_gb"] - maya.NEMOCHONK_VRAM_KEEP_GB)
        self.assertAlmostEqual(t + vram, self.W, places=1)

    def test_not_one_number_for_every_machine(self):
        #  plenty of RAM: the tier stops at what the experts need, wherever the machine sits above that.  Below it,
        #  each machine gets its own number - which is the point: nothing here is a figure written down for one rig
        need = self.tier(128.0, [self.R9700, self.R8060S])[0]
        for total in (128.0, 96.0, 64.0):
            self.assertAlmostEqual(self.tier(total, [self.R9700, self.R8060S])[0], need, places=6)
        tight = {total: self.tier(total, [self.R9700])[0] for total in (40.0, 36.0, 32.0)}
        self.assertEqual(len(set(round(v, 2) for v in tight.values())), 3, tight)
        self.assertTrue(all(v < need for v in tight.values()), tight)

    def test_a_bigger_context_buys_its_cache_out_of_the_tier(self):
        # 40 GiB with one 32 GB card: the experts do not fit, so RAM is the limit and the cache is taken out of it
        small = self.tier(40.0, [self.R9700], ctx=8192)[0]
        big = self.tier(40.0, [self.R9700], ctx=262144)[0]
        self.assertGreater(small, big)
        self.assertGreater(small - big, 0.2, (small, big))

    def test_q8_cache_leaves_more_room_than_f16(self):
        tight = self.tier(40.0, [self.R9700], ctx=262144)
        self.assertGreater(self.tier(40.0, [self.R9700], ctx=262144, kv="q8")[0], tight[0])

    def test_an_apu_alone_puts_every_expert_in_ram(self):
        t, _ = self.tier(128.0, [self.R8060S])
        self.assertAlmostEqual(t, self.W, places=1)

    def test_never_over_the_machine(self):
        for total in (24.0, 16.0, 13.0):
            t, note = self.tier(total, [self.R9700])
            self.assertLessEqual(t, total - maya.NEMOCHONK_RAM_HEADROOM_GB + 1e-6, (total, note))
            self.assertGreater(t, 0.0, (total, note))

    def test_a_pc_that_cannot_hold_it_is_said_out_loud(self):
        with mock.patch.object(maya, "warn") as w:
            t, note = self.tier(32.0, [self.R9700])
        self.assertTrue(w.called, "a machine that cannot hold the model must be told before it starts")
        self.assertIn("spill", note.lower(), note)

    def test_a_pc_with_no_ram_figure_leaves_the_engines_own_plan_standing(self):
        with mock.patch.object(maya, "mem_gb", return_value=(0.0, 0.0)):
            t, note = maya.nemochonk_ram_tier_gb({"backend": "hip", "gpus": [self.R9700]}, 32768, "auto", self.W)
        self.assertIsNone(t)
        self.assertTrue(note)

    def test_the_tier_reaches_the_engine_as_whole_gib(self):
        #  the engine reads --ram-gb with strtoll over the whole string: "29.8" is not a number to it, and the
        #  engine stops before it loads anything.  Whole GiB, and down: a tier is a budget, not a rounding
        for given, want in ((29.8, "29"), (30.0, "30"), (30.99, "30"), (0.4, "1")):
            a = maya.nemochonk_platform_args({"backend": "hip", "gpus": [self.R9700, self.R8060S]},
                                             Path("/m/s-00001-of-00002.gguf"), 32768, "auto", "auto", ram_gb=given)
            self.assertEqual(a[a.index("--ram-gb") + 1], want, given)
            self.assertRegex(a[a.index("--ram-gb") + 1], r"^[0-9]+$", given)

    def test_the_launcher_adds_serve_not_the_config(self):
        #  Kestrel's launcher prepends --serve; a config that also carries it starts the engine as
        #  `--serve --serve ...`, which is what /proc/<pid>/cmdline then shows
        a = maya.nemochonk_platform_args({"backend": "hip", "gpus": [self.R9700]},
                                         Path("/m/s-00001-of-00002.gguf"), 32768, "auto", "auto")
        self.assertNotIn("--serve", a)
        self.assertEqual(a[:2], ["--backend", "hip"])

    def test_no_tier_no_flag(self):
        a = maya.nemochonk_platform_args({"backend": "hip", "gpus": [self.R9700]},
                                         Path("/m/s-00001-of-00002.gguf"), 32768, "auto", "auto", ram_gb=None)
        self.assertNotIn("--ram-gb", a)

    def test_a_number_the_user_gave_survives_a_re_setup(self):
        self.assertIn("--ram-gb", maya.NEMOCHONK_KEPT_FLAGS)


class NemoChonkContextPolicy(unittest.TestCase):
    """Trained to 1M is not the same as measured to 1M."""

    def test_offered_contexts_stop_where_the_measuring_stopped(self):
        self.assertNotIn(1048576, maya.NEMOCHONK_CONTEXTS)
        self.assertNotIn(524288, maya.NEMOCHONK_CONTEXTS)
        self.assertIn(maya.NEMOCHONK_EXPERIMENTAL_CONTEXT, maya.NEMOCHONK_CONTEXTS)

    def test_the_default_is_conservative(self):
        self.assertLessEqual(maya.NEMOCHONK_DEFAULT_CONTEXT, 32768)
        self.assertLess(maya.NEMOCHONK_DEFAULT_CONTEXT, maya.NEMOCHONK_EXPERIMENTAL_CONTEXT)

    def test_the_kv_planner_matches_the_caches_it_names(self):
        self.assertEqual(maya.nemochonk_normalize_kv("Q8_0"), "q8")
        self.assertEqual(maya.nemochonk_normalize_kv("fp16"), "f16")
        self.assertEqual(maya.nemochonk_normalize_kv(None), "auto")
        self.assertGreater(maya.nemochonk_kv_bytes(262144, "f16"), maya.nemochonk_kv_bytes(262144, "q8"))
        #  AUTO is F16 below the switch and never plans below what Q8 would cost at the same context
        self.assertEqual(maya.nemochonk_kv_bytes(32768, "auto"), maya.nemochonk_kv_bytes(32768, "f16"))
        self.assertEqual(maya.nemochonk_kv_bytes(1048576, "auto"),
                         maya.nemochonk_kv_bytes(1048576, "f16") - (1048576 * (maya.NEMOCHONK_KV_F16_ROW
                                                                               - maya.NEMOCHONK_KV_Q8_ROW) * 9))


class NemoChonkConfigWritten(unittest.TestCase):
    """What lands in maya-nemochonk-maya-l.json - and what must not move when a user re-runs the setup."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self._root, self._exe = maya.ROOT, maya.NEMOCHONK_EXE
        maya.ROOT = self.root

    def tearDown(self):
        maya.ROOT, maya.NEMOCHONK_EXE = self._root, self._exe
        self._td.cleanup()

    def write(self, prev=None, **kw):
        """The config before is read from disk, the way every other model's writer reads it: `prev` is put there
        first, so what these tests check is what a re-run of the setup actually keeps."""
        path = self.root / "maya-nemochonk-maya-l.json"
        if prev is not None:
            path.write_text(json.dumps(prev), encoding="utf-8")
        a = SimpleNamespace(**dict({"port": None, "host": None, "api_key": None, "env": None, "no_vision": True,
                                    "rebuild": False, "vram_reserve_mib": None, "ram_gb": None}, **kw))
        pc = {"backend": "hip", "gpus": [NemoChonkOnAmd.R9700, NemoChonkOnAmd.R8060S], "archs": ["gfx1201"]}
        with mock.patch.object(maya, "mem_gb", return_value=(128.0, 16.0)), \
             mock.patch.object(maya, "write_run_script", return_value=self.root / "start.sh"), \
             mock.patch.object(maya, "nemochonk_engine_flags", return_value={"--serve", "--ram-gb", "--mmproj"}):
            path = maya.write_config_nemochonk(a, pc, {"lib_dirs": ["/home/u/rocm-10.2/lib"]},
                                               self.root / "s-00001-of-00002.gguf", self.root / "tok",
                                               32768, "auto", "auto", self.root, self.root, None, prev or {})
            return json.loads((self.root / "maya-nemochonk-maya-l.json").read_text(encoding="utf-8"))

    def test_the_rocm_runtime_the_engine_was_built_against_travels_with_it(self):
        # per-model lib_dirs is how one install runs a ROCm 10.1 engine and a ROCm 10.2 engine side by side
        self.assertEqual(self.write()["lib_dirs"], ["/home/u/rocm-10.2/lib"])

    def test_the_port_a_user_set_is_not_moved_by_a_re_setup(self):
        first = self.write()
        self.assertEqual(first["port"], 8080)
        moved = json.loads(json.dumps(first)); moved["port"] = 9099
        self.assertEqual(self.write(prev=moved)["port"], 9099)
        self.assertEqual(self.write(prev=moved, port=9100)["port"], 9100)     # (--port now wins)

    def test_the_host_and_key_a_user_set_survive(self):
        first = self.write()
        was = json.loads(json.dumps(first)); was.update({"host": "127.0.0.1", "api_key": "kept-locally"})
        again = self.write(prev=was)
        self.assertEqual((again.get("host"), again.get("api_key")), ("127.0.0.1", "kept-locally"))

    def test_the_attribution_and_the_family_are_recorded(self):
        cfg = self.write()
        self.assertEqual(cfg["installer"]["family"], "nemochonk")
        self.assertEqual(cfg["installer"]["quant"], "NemoChonk-Nano-95B-A7B-Preview-Maya-L")
        self.assertEqual(Q.family_of(cfg), "nemochonk")
        self.assertEqual(Path(cfg["exe"]).name, "maya-nemochonk" if not maya.WIN else "maya-nemochonk.exe")

    def test_the_recommended_default_stays_deepseek(self):
        #  the setup's recommended model is chosen by the picker, not by this engine: a NemoChonk config carries
        #  nothing that could take the recommended mark, and the model listing still calls it experimental
        cfg = self.write()
        self.assertNotIn("recommended", json.dumps(cfg))
        self.assertIn("EXPERIMENTAL", maya.nemochonk_about())
        self.assertTrue(maya.nemochonk_default_drafting({"backend": "hip", "gpus": [{}]}) in ("auto", "off"))


class NemoChonkStartsFromItsConfig(unittest.TestCase):
    """./kestrel.sh starting from maya-nemochonk-maya-l.json: server_command's file check has to look for
    the GGUF maya-nemochonk reads in place (--model), not for a pack.  Before this test existed the check
    asked every family not named in it for --pack, so a NemoChonk config - which carries --model - was
    refused its own start with "the pack is missing (None)".  Phase 14A's runtime was launched through
    serve/server.py directly, so only this start path could catch that."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def config(self):
        tok = self.root / "tokenizer"
        tok.mkdir()
        (tok / "vocab.json").write_text("{}", encoding="utf-8")
        exe = self.root / "maya-nemochonk"
        exe.touch()
        gguf = self.root / "NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-00001-of-00002.gguf"
        gguf.write_text("shard", encoding="utf-8")
        cfg = {"exe": str(exe), "backend": "hip", "gpu": [0, 1], "tokenizer": str(tok),
               "model_name": "nemochonk-nano-95b",
               "installer": {"family": "nemochonk", "nemochonk_quant": "maya-l",
                             "quant": "NemoChonk-Nano-95B-A7B-Preview-Maya-L"},
               "args": ["--backend", "hip", "--model", str(gguf), "--max-context", "32768",
                        "--kv", "auto", "--gpus", "0,1", "--ram-gb", "29", "--drafting", "auto"]}
        path = self.root / "maya-nemochonk-maya-l.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        return path, gguf

    def start(self, path):
        #  the same four housekeeping steps server_command takes on every start are silenced here, the three
        #  calibrations it may want to run are refused (an unattended start runs none), and its own output is
        #  captured - a SystemExit from the file check is a result here, not a crash of the test
        a = SimpleNamespace(parallel=None, port=None, host=None, api_key=None, gpus=None, gpu=None, yes=True)
        buf = io.StringIO()
        with contextlib.ExitStack() as st, contextlib.redirect_stdout(buf):
            for n in ("select_build_backend", "refresh_engine", "rename_programs", "refresh_mixed_builds"):
                st.enter_context(mock.patch.object(maya, n, return_value=None))
            st.enter_context(mock.patch.dict(os.environ, {"INVOCATION_ID": "x"}))
            for n in ("speed_calibration", "prefill_calibration", "link_calibration"):        # must not run
                st.enter_context(mock.patch.object(maya, n, side_effect=AssertionError("no calibration")))
            try:
                return maya.server_command(path, a), buf.getvalue()
            except SystemExit as e:
                return e, buf.getvalue()

    def test_the_config_starts_and_its_file_is_named_as_a_gguf(self):
        path, _ = self.config()
        got, out = self.start(path)
        self.assertNotIsInstance(got, SystemExit, out)
        self.assertNotIn("the pack is missing", out)
        cmd, env, info = got
        self.assertEqual(cmd[1:3], [str(maya.ROOT / "serve" / "server.py"), "--engine"])
        self.assertEqual(cmd[cmd.index("--config") + 1], str(path))
        self.assertEqual(info["model"], "nemochonk-nano-95b")

    def test_a_missing_gguf_is_said_as_a_gguf(self):
        path, gguf = self.config()
        gguf.unlink()
        got, out = self.start(path)
        self.assertIsInstance(got, SystemExit)
        self.assertIn("the model's GGUF file is missing", out)       # (not "the pack is missing")


class NemoChonkEngineChoiceAndProbe(unittest.TestCase):
    """Phase 15A's rig defect, made regression-proof.  select_build_backend() resets BUILD and NEMOCHONK_EXE to
    build-hip mid-setup, so a driver that installed the engine in another folder silently lost both the config's
    exe and its --mmproj flag (the probe ran --help without the runtime's LD_LIBRARY_PATH, on a path the reset had
    just made nonexistent).  These drive the real writer and the real probe against a fake engine script that
    records the library path it was probed with.  No GPU, no network."""

    HELP_MM = ("--model FILE  the GGUF\n--mmproj FILE  a vision projector\n"
               "--ram-gb N  the RAM expert tier\n--drafting MODE  drafting\n")
    HELP_NO_MM = "--model FILE  the GGUF\n--ram-gb N  the RAM expert tier\n"

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self._root, self._exe = maya.ROOT, maya.NEMOCHONK_EXE
        maya.ROOT = self.root
        self.rocm = self.root / "rocm-10.2"          # (a TheRock-style user-space tree: not /usr)
        (self.rocm / "lib").mkdir(parents=True)
        self.meta = None                              # (the build stamp this run hands the writer)
        self.envlog = self.root / "probe-env.txt"

    def tearDown(self):
        maya.ROOT, maya.NEMOCHONK_EXE = self._root, self._exe
        self._td.cleanup()

    def engine(self, where, *, help_text=None, rc=0):
        """A maya-nemochonk that records the LD_LIBRARY_PATH it was run with and answers --help."""
        where.mkdir(parents=True, exist_ok=True)
        p = where / ("maya-nemochonk.exe" if maya.WIN else "maya-nemochonk")
        body = "#!/bin/sh\n"
        if not maya.WIN:
            body += f'printf "%s" "$LD_LIBRARY_PATH" > {str(self.envlog)!r}\n'
        body += f"printf %s {shlex.quote(help_text if help_text is not None else self.HELP_MM)}\nexit {rc}\n"
        p.write_text(body, encoding="utf-8")
        p.chmod(0o755)
        return p

    def probed_libs(self):
        return self.envlog.read_text(encoding="utf-8") if self.envlog.exists() else ""

    def write(self, prev=None, mmproj=None, **kw):
        """The real writer, the real probe: only the RAM figure and the start script are held."""
        path = self.root / "maya-nemochonk-maya-l.json"
        if prev is not None:
            path.write_text(json.dumps(prev), encoding="utf-8")
        a = SimpleNamespace(**dict({"port": None, "host": None, "api_key": None, "env": None, "no_vision": False,
                                    "rebuild": False, "vram_reserve_mib": None, "ram_gb": None,
                                    "engine_dir": None}, **kw))
        pc = {"backend": "hip", "gpus": [NemoChonkOnAmd.R9700, NemoChonkOnAmd.R8060S],
              "archs": ["gfx1201", "gfx1151"]}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), \
             mock.patch.object(maya, "mem_gb", return_value=(128.0, 16.0)), \
             mock.patch.object(maya, "write_run_script", return_value=self.root / "start.sh"):
            try:
                got = maya.write_config_nemochonk(a, pc, self.meta, self.root / "s-00001-of-00002.gguf",
                                                  self.root / "tok", 32768, "auto", "auto", self.root, self.root,
                                                  mmproj, prev or {})
            except SystemExit as e:
                return e, buf.getvalue()
        return json.loads(got.read_text(encoding="utf-8")), buf.getvalue()

    # --- the 15A defect: an engine outside the build folder ---

    def test_an_installed_engine_outside_the_build_folder_survives_the_setup_run(self):
        # the rig's shape: the engine was installed into its 10.2 folder and the config before names it; the
        # setup must keep that exe and still see --mmproj (probed with the runtime's library path)
        exe = self.engine(self.root / "kestrel-build-102")
        prev = {"exe": str(exe), "lib_dirs": [str(self.rocm / "lib")], "port": 8080}
        cfg, out = self.write(prev=prev, mmproj=self.root / "mmproj-BF16.gguf")
        self.assertEqual(cfg["exe"], str(exe), out)
        self.assertIn("--mmproj", cfg["args"])                     # (the defect: silently absent)
        self.assertIn(str(self.rocm / "lib"), self.probed_libs())  # (the defect: probed without the runtime)

    def test_engine_dir_flag_selects_the_engine_and_its_probe(self):
        exe = self.engine(self.root / "kestrel-build-102")
        self.meta = {"lib_dirs": [str(self.rocm / "lib")]}
        cfg, out = self.write(mmproj=self.root / "mmproj-BF16.gguf", engine_dir=str(self.root / "kestrel-build-102"))
        self.assertEqual(cfg["exe"], str(exe), out)
        self.assertIn("--mmproj", cfg["args"])
        self.assertIn(str(self.rocm / "lib"), self.probed_libs())

    def test_engine_dir_without_an_engine_is_refused_clearly(self):
        err, out = self.write(mmproj=self.root / "mmproj-BF16.gguf", engine_dir=str(self.root / "nowhere"))
        self.assertIsInstance(err, SystemExit)
        self.assertIn("nowhere", out)
        self.assertIn("maya-nemochonk", out)

    def test_paths_with_spaces_work_end_to_end(self):
        exe = self.engine(self.root / "engine dir with spaces")
        self.meta = {"lib_dirs": [str(self.rocm / "lib")]}
        cfg, out = self.write(mmproj=self.root / "proj dir" / "mmproj A.gguf",
                              engine_dir=str(self.root / "engine dir with spaces"))
        self.assertEqual(cfg["exe"], str(exe), out)
        self.assertEqual(cfg["args"][cfg["args"].index("--mmproj") + 1], str(self.root / "proj dir" / "mmproj A.gguf"))

    # --- the runtime the probe, and the config, must use ---

    def test_the_runtime_of_the_build_travels_into_the_probe_and_the_config(self):
        self.engine(self.root / "build-hip")
        maya.NEMOCHONK_EXE = self.root / "build-hip" / "maya-nemochonk"
        rocm101 = self.root / "opt-rocm-10.1" / "lib"          # (the fallback install, where it lives on the rig)
        rocm101.mkdir(parents=True)
        for lib in (str(self.rocm / "lib"), str(rocm101)):     # 10.2 native, then the 10.1 fallback
            self.envlog.unlink(missing_ok=True)
            self.meta = {"lib_dirs": [lib]}
            cfg, out = self.write(mmproj=self.root / "mmproj-BF16.gguf")
            self.assertEqual(cfg["lib_dirs"], [lib], out)
            self.assertIn(lib, self.probed_libs())
            self.assertIn("--mmproj", cfg["args"])              # (the probe answered on both runtimes)

    def test_the_probe_falls_back_to_the_rocm_check_pc_chose(self):
        # no stamp, no config before: check_pc's ROCm is the runtime Kestrel validated on this PC, and the
        # config gets it so the engine starts on the same libraries the probe used
        exe = self.engine(self.root / "kestrel-build-102")
        path = self.root / "maya-nemochonk-maya-l.json"
        a = SimpleNamespace(port=None, host=None, api_key=None, env=None, no_vision=False, rebuild=False,
                            vram_reserve_mib=None, ram_gb=None, engine_dir=str(self.root / "kestrel-build-102"))
        pc = {"backend": "hip", "gpus": [NemoChonkOnAmd.R9700, NemoChonkOnAmd.R8060S],
              "archs": ["gfx1201", "gfx1151"], "rocm": str(self.rocm)}
        with contextlib.redirect_stdout(io.StringIO()), \
             mock.patch.object(maya, "mem_gb", return_value=(128.0, 16.0)), \
             mock.patch.object(maya, "write_run_script", return_value=self.root / "start.sh"):
            got = maya.write_config_nemochonk(a, pc, None, self.root / "s-00001-of-00002.gguf", self.root / "tok",
                                              32768, "auto", "auto", self.root, self.root,
                                              self.root / "mmproj-BF16.gguf", {})
        cfg = json.loads(got.read_text(encoding="utf-8"))
        self.assertEqual(cfg["exe"], str(exe))
        self.assertEqual(cfg["lib_dirs"], [str(self.rocm / "lib")])
        self.assertIn(str(self.rocm / "lib"), self.probed_libs())
        self.assertIn("--mmproj", cfg["args"])

    # --- a failed probe is not an engine without vision ---

    def test_a_failed_probe_with_a_vision_file_is_an_actionable_error(self):
        exe = self.engine(self.root / "build-hip", rc=3, help_text="")     # (missing runtime libraries: rc 3)
        maya.NEMOCHONK_EXE = exe
        err, out = self.write(mmproj=self.root / "mmproj-BF16.gguf")
        self.assertIsInstance(err, SystemExit, "a silent text-only config was the defect: " + out)
        self.assertIn("--help", out)
        self.assertIn(str(exe), out)

    def test_a_failed_probe_without_a_vision_file_still_writes_a_text_config(self):
        exe = self.engine(self.root / "build-hip", rc=3, help_text="")
        maya.NEMOCHONK_EXE = exe
        cfg, out = self.write(mmproj=None)
        self.assertNotIsInstance(cfg, SystemExit, out)
        self.assertNotIn("--mmproj", cfg["args"])

    def test_an_engine_genuinely_without_mmproj_support_gets_a_text_config(self):
        exe = self.engine(self.root / "build-hip", help_text=self.HELP_NO_MM)
        maya.NEMOCHONK_EXE = exe
        cfg, out = self.write(mmproj=self.root / "mmproj-BF16.gguf")
        self.assertNotIsInstance(cfg, SystemExit, "no --mmproj in a real --help is not a failed probe: " + out)
        self.assertNotIn("--mmproj", cfg["args"])

    def test_the_projector_is_written_when_the_engine_advertises_it(self):
        exe = self.engine(self.root / "build-hip")
        maya.NEMOCHONK_EXE = exe
        cfg, out = self.write(mmproj=self.root / "mmproj-BF16.gguf")
        self.assertEqual(cfg["args"][cfg["args"].index("--mmproj") + 1], str(self.root / "mmproj-BF16.gguf"))

    # --- re-runs, fallbacks, and the stock path ---

    def test_a_re_setup_keeps_the_chosen_engine_and_its_runtime(self):
        exe = self.engine(self.root / "kestrel-build-102")
        self.meta = {"lib_dirs": [str(self.rocm / "lib")]}
        first, out = self.write(mmproj=self.root / "mmproj-BF16.gguf",
                                engine_dir=str(self.root / "kestrel-build-102"))
        again, out = self.write(prev=first, mmproj=self.root / "mmproj-BF16.gguf")   # (no flag the second time)
        self.assertEqual(again["exe"], str(exe), out)
        self.assertEqual(again["lib_dirs"], [str(self.rocm / "lib")], out)
        self.assertIn("--mmproj", again["args"])

    def test_a_vanished_previous_exe_falls_back_to_the_build_folder_saying_so(self):
        exe = self.engine(self.root / "build-hip")
        maya.NEMOCHONK_EXE = exe
        cfg, out = self.write(prev={"exe": str(self.root / "old-gone" / "maya-nemochonk")}, mmproj=None)
        self.assertEqual(cfg["exe"], str(exe), out)
        self.assertIn("old-gone", out)          # (the fallback is said, not silent)

    def test_the_stock_build_folder_flow_is_unchanged(self):
        exe = self.engine(self.root / "build-hip")
        maya.NEMOCHONK_EXE = exe
        self.meta = {"lib_dirs": [str(self.rocm / "lib")]}
        cfg, out = self.write(mmproj=self.root / "mmproj-BF16.gguf")
        self.assertEqual(cfg["exe"], str(exe), out)          # (the build folder's own engine, as always)
        self.assertIn("--mmproj", cfg["args"])

    def test_setup_model_names_reach_the_nemochonk_setup(self):
        # 0.3.2: --model nemochonk-maya-l normalized to the family's model name, and choose_family did not
        # know that name: the CLI setup fell into the GLM branch and died naming a NemoChonk quant as a GLM one
        a = SimpleNamespace(model="nemochonk-maya-l", gguf_dir=None, draft=None, mm3_quant=None, ds4_quant=None,
                            qwen_quant=None, hy4_quant=None, qwen4moe_quant=None, nemochonk_quant=None,
                            ik2_quant=None, ik2_small_auto=False)
        self.assertIsNone(maya.model_option(a))
        self.assertEqual(a.model, maya.NEMOCHONK)
        self.assertEqual(maya.choose_family(a, {}), "nemochonk")

    def test_the_ablation_step_survives_a_family_without_a_direction(self):
        # 0.3.2: the NemoChonk setup died at its last step - fetch_ablate_direction asked ABLATE_DIRECTIONS for
        # a family that publishes no direction (the engine takes --ablate; nothing is published for it yet)
        cfg = {"exe": str(self.root / "maya-nemochonk"), "args": ["--backend", "hip"],
               "installer": {"family": "nemochonk"}}
        path = self.root / "maya-nemochonk-maya-l.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            maya.ablate_step(path, "nemochonk", self.root / "models", SimpleNamespace(ablation=None))
        got = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(got["installer"]["ablate"], "none")     # (recorded: a setup again tries once more)
        self.assertNotIn("ablate", got)

    def test_the_probe_answers_none_when_the_binary_is_missing_or_silent(self):
        self.assertIsNone(maya.nemochonk_engine_flags(self.root / "no-such-engine"))
        quiet = self.engine(self.root / "quiet", help_text="")
        self.assertIsNone(maya.nemochonk_engine_flags(quiet))


class NemoChonkDeepSeekUntouched(unittest.TestCase):
    """Adding a model must not reach into the one that ships as the default.  These pin the DeepSeek settings
    Kestrel measured, so a future NemoChonk change that brushes the shared path shows up here."""

    def test_deepseek_still_resolves_to_its_own_family_and_engine(self):
        cfg = {"exe": "/opt/kestrel/build-hip/maya-ds4", "backend": "hip",
               "installer": {"family": "deepseek", "quant": "DeepSeek-V4.1-Flash-1214-Maya-XS"}}
        self.assertEqual(Q.family_of(cfg), "deepseek")
        self.assertNotEqual(Q.config_stem("nemochonk", "maya-l"), Q.config_stem("deepseek", "maya-xs"))

    def test_the_deepseek_config_writer_is_left_alone(self):
        src = (ROOT / "maya.py").read_text(encoding="utf-8")
        self.assertIn("def write_config_ds4", src)
        self.assertIn("def set_up_ds4", src)
        #  the nemochonk block is its own: from its own header to the dispatcher that follows every model's steps,
        #  and nothing of DeepSeek's writers is inside it.  (The end anchor matters: an earlier one that landed
        #  further down the file made the slice run through DeepSeek's own writer, and this then failed on code it
        #  was there to exonerate.)
        start = src.index("# NemoChonk-Nano-95B-A7B-Preview (the \"nemochonk\" family")
        end = src.index("def set_up_and_serve(", start)
        block = src[start:end]
        self.assertGreater(len(block), 1000, "the slice found no NemoChonk block to read")
        self.assertNotIn("write_config_ds4", block)
        self.assertNotIn("set_up_ds4", block)
        self.assertIn("def write_config_nemochonk", block)
        self.assertIn("def set_up_nemochonk", block)
