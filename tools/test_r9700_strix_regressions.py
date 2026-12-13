"""Targeted regressions for Strix Halo 8060S + R9700 helper layout, reserve, and opt-in defaults.

No GPU, network, or model downloads required.

    python3 -m unittest tools.test_r9700_strix_regressions -v
"""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import maya  # noqa: E402


def _ds4_args(**kw):
    base = dict(
        model=maya.DS4, model_dir=None, gguf_dir=None, draft=None, backend="hip", yes=True,
        port=8080, host=None, api_key=None, env=[], no_vision=True, vram_reserve_mib=None,
        parallel=None, gpus=None, gpu=None, ds4_quant="exl3-2.25", mmap_experts=None,
        fast_prefill=None, mixed_gpus=None,
    )
    base.update(kw)
    return SimpleNamespace(**base)


class R9700StrixRegressionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pack = self.root / "pack"
        (self.pack / "tokenizer").mkdir(parents=True)
        for ctx in (
            patch.object(maya, "ROOT", self.root),
            patch.object(maya, "BUILD", self.root / "build-hip"),
            patch.object(maya, "DS4_EXE", self.root / "build-hip/maya-ds4"),
            patch.object(maya, "WIN", False),
            patch.object(maya.sys, "platform", "linux"),
            patch.object(maya, "say", lambda *a, **k: None),
            patch.object(maya, "ok", lambda *a, **k: None),
            patch.object(maya, "step", lambda *a, **k: None),
            patch.object(maya, "write_run_script", lambda *a, **k: self.root / "run-maya-ds4.sh"),
            patch.object(maya, "saved_calibration", return_value=None),
            patch.object(maya, "nvidia_beside", return_value=False),
            patch.object(maya, "ds4_seed_profile", return_value=False),
            patch.object(maya.CDS, "has_drafter", return_value=False),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)

    def _write_glm(self, gpus, env=()):
        """write_config's HIP branch for a Flash pack, on the same fakes as _write_ds4 (a GLM-5.3 pack would need
        llama.cpp's gguf-py, which a checkout without third_party/llama.cpp does not have)."""
        a = SimpleNamespace(env=list(env), port=None, host=None, api_key=None, gguf_dir=None,
                            vram_reserve_mib=None, parallel=None, gpus=None, no_vision=True, yes=True)
        tables = self.root / "tools" / "hip"          # (ROOT is the temp tree: the measured hipBLASLt tables live there)
        tables.mkdir(parents=True, exist_ok=True)
        for name in ("gfx1201-glm-hipblaslt-100202.txt", "gfx1151-glm-hipblaslt-100500.txt"):
            (tables / name).write_text("# fake solution rows\n", encoding="utf-8")
        with patch.object(maya, "mem_gb", return_value=(128.0, 100.0)), \
             patch.object(maya, "profile_fits", return_value=True), \
             patch.object(maya.G53, "pack_is_glm_dsa", return_value=False):
            return json.loads(maya.write_config(a, {"backend": "hip", "gpus": gpus}, {}, self.pack, "Maya-M",
                                                32768, self.root / "models", None).read_text(encoding="utf-8"))

    def test_hip_glm_config_pins_the_switches_upstream_turns_on_itself(self):
        """U1: v1.2.14 turns the lead + integrated-helper layout, its F16 prompt wires, the F16 MoE prompt path and
        (for a card with no tuning table of its own) the built-in RDNA WMMA GEMMs on by itself.  None of them measured
        bit-equal to the plain path on gfx1151 + gfx1201, so a generated HIP config writes them off - and --env, which
        the setup merges after its own, turns one back on."""
        r9700 = {"index": 0, "arch": "gfx1201", "vendor": "amd", "name": "R9700", "vram_gb": 32}
        apu = {"index": 1, "arch": "gfx1151", "vendor": "amd", "name": "8060S", "vram_gb": 96, "integrated": True}
        for gpus in ([r9700], [r9700, apu]):
            env = self._write_glm(gpus)["env"]
            for key in ("MAYA_GLM_HIP_SPLIT_HELPER", "MAYA_GLM_PF_OUT_FP16", "MAYA_GLM_PF_X_QUANT",
                        "MAYA_GLM_PREFILL_F16_MOE", "MAYA_GLM_RDNA_GEMM"):
                self.assertEqual(env[key], "0", f"{key} written for {len(gpus)} GPU(s)")
        opt = self._write_glm([r9700], env=["MAYA_GLM_HIP_SPLIT_HELPER=1"])["env"]
        self.assertEqual(opt["MAYA_GLM_HIP_SPLIT_HELPER"], "1")   # (the opt-in beats the pin)
        # ... and a card with no tuning table of its own (the config before, written for the R9700, is on disk here):
        # the setup's own pin goes with the card it was written for, so the WMMA GEMMs stay the engine's choice there
        # (stock rocBLAS runs nothing else for that architecture, and a kept 0 would leave the engine with no GEMM)
        env = self._write_glm([{"index": 0, "arch": "gfx1030", "vendor": "amd", "name": "RX 6800", "vram_gb": 16}])["env"]
        self.assertNotIn("MAYA_GLM_RDNA_GEMM", env)

    def _write_ds4(self, gpus, ram_gb=128.0, amd_limit_gb=None, quant="exl3-2.25", a=None):
        pc = {"backend": "hip", "gpus": gpus}
        with patch.object(maya, "mem_gb", return_value=(ram_gb, ram_gb * 0.8)), \
             patch.object(maya, "amd_gpu_limit_gib", return_value=amd_limit_gb):
            cfg_path = maya.write_config_ds4(
                a or _ds4_args(ds4_quant=quant), pc, {}, self.pack, 65536, self.root / "models",
                self.root / "models/ds4", quant=quant, vision=False
            )
        return json.loads(cfg_path.read_text(encoding="utf-8"))

    def test_helper_env_includes_engine_required_gb_and_warm_cap(self):
        """BUG A: helper_parse rejects MAYA_DS4_HELPER without MAYA_DS4_HELPER_GB; warm cap must also be set."""
        gpus = [
            {"index": 0, "arch": "gfx1201", "vendor": "amd", "name": "Radeon AI PRO R9700", "vram_gb": 32},
            {"index": 1, "arch": "gfx1151", "vendor": "amd", "name": "Radeon 8060S", "vram_gb": 0.5, "integrated": True},
        ]
        cfg = self._write_ds4(gpus, ram_gb=128.0, amd_limit_gb=112.0)
        env = cfg["env"]
        self.assertEqual(env["MAYA_DS4_HELPER"], "1")
        helper_gb = int(env["MAYA_DS4_HELPER_GB"])
        warm_gb = int(env["MAYA_DS4_WARM_CAP_GB"])
        self.assertGreater(helper_gb, 0)
        self.assertLessEqual(helper_gb, 1024)
        self.assertGreaterEqual(warm_gb, 0)
        self.assertLessEqual(helper_gb + warm_gb, 112)
        self.assertIn("--tp", cfg["args"])
        self.assertEqual(cfg["args"][cfg["args"].index("--tp") + 1], "1")
        self.assertIn("--threads", cfg["args"])
        self.assertEqual(cfg["args"][cfg["args"].index("--threads") + 1], "on")

    def test_helper_gb_scales_with_smaller_ram_and_driver_limit(self):
        """BUG A: budgets derive from actual APU/host capacity, not hardcoded 100/14."""
        gpus = [
            {"index": 0, "arch": "gfx1201", "vendor": "amd", "name": "R9700", "vram_gb": 32},
            {"index": 1, "arch": "gfx1151", "vendor": "amd", "name": "8060S", "vram_gb": 0.5, "integrated": True},
        ]
        cfg = self._write_ds4(gpus, ram_gb=64.0, amd_limit_gb=48.0)
        env = cfg["env"]
        helper_gb = int(env["MAYA_DS4_HELPER_GB"])
        warm_gb = int(env["MAYA_DS4_WARM_CAP_GB"])
        self.assertLessEqual(helper_gb + warm_gb, 48)
        self.assertGreater(helper_gb, 30)
        self.assertLess(helper_gb, 100)

    def test_helper_index_matches_apu_position_on_3gpu_and_reordered_topologies(self):
        """BUG B: MAYA_DS4_HELPER must be the APU's visible index in pc['gpus'], not hardcoded '1'."""
        gpus_3 = [
            {"index": 0, "arch": "gfx1201", "vendor": "amd", "name": "R9700 #0", "vram_gb": 32},
            {"index": 1, "arch": "gfx1201", "vendor": "amd", "name": "R9700 #1", "vram_gb": 32},
            {"index": 2, "arch": "gfx1151", "vendor": "amd", "name": "8060S", "vram_gb": 0.5, "integrated": True},
        ]
        cfg3 = self._write_ds4(gpus_3, ram_gb=128.0, amd_limit_gb=112.0)
        self.assertEqual(cfg3["env"]["MAYA_DS4_HELPER"], "2")

        gpus_apu_first = [
            {"index": 0, "arch": "gfx1151", "vendor": "amd", "name": "8060S", "vram_gb": 0.5, "integrated": True},
            {"index": 1, "arch": "gfx1201", "vendor": "amd", "name": "R9700", "vram_gb": 32},
        ]
        cfg0 = self._write_ds4(gpus_apu_first, ram_gb=128.0, amd_limit_gb=112.0)
        self.assertEqual(cfg0["env"]["MAYA_DS4_HELPER"], "0")

    def test_helper_env_omits_non_exact_defaults(self):
        """Unvalidated / non-bit-identical flags (incl. EXL3_WMMA_GFX12) must not be auto-enabled by default."""
        gpus = [
            {"index": 0, "arch": "gfx1201", "vendor": "amd", "name": "R9700", "vram_gb": 32},
            {"index": 1, "arch": "gfx1151", "vendor": "amd", "name": "8060S", "vram_gb": 0.5, "integrated": True},
        ]
        cfg = self._write_ds4(gpus, ram_gb=128.0, amd_limit_gb=112.0)
        env = cfg["env"]
        for key in ("EXL3_WMMA_GFX12", "DS4_PROMPT_LIGHT", "DS4_PROMPT_LIGHT_FILES", "DS4_INDEX_TC_GFX12",
                    "KESTREL_DS4_RESIDENT_TOPK", "MAYA_DS4_RESIDENT_TOPK"):
            self.assertNotIn(key, env)
        self.assertEqual(env.get("EXL3_WMMA"), "1")

        # Explicit CLI opt-in still works when requested by the user.
        cfg_opt = self._write_ds4(
            gpus, ram_gb=128.0, amd_limit_gb=112.0, a=_ds4_args(env=["EXL3_WMMA_GFX12=1"])
        )
        self.assertEqual(cfg_opt["env"].get("EXL3_WMMA_GFX12"), "1")

    def test_hip_reserve_mib_uses_discrete_reserve_on_mixed_setup(self):
        """Mixed discrete + APU setup must keep 3072 MiB reserve, not flatten to 1024 MiB."""
        r9700 = {"index": 0, "arch": "gfx1201", "vendor": "amd", "name": "R9700", "vram_gb": 32}
        apu = {"index": 1, "arch": "gfx1151", "vendor": "amd", "name": "8060S", "vram_gb": 0.5, "integrated": True}
        self.assertEqual(maya.hip_reserve_mib([apu]), 1024)
        self.assertEqual(maya.hip_reserve_mib([r9700]), 3072)
        self.assertEqual(maya.hip_reserve_mib([r9700, apu]), 3072)
        self.assertEqual(maya.hip_reserve_mib([]), 3072)

    def test_example_config_is_valid_json_without_lossy_or_unvalidated_defaults(self):
        """S3/Codex #3: Example config must stay valid JSON and omit EXL3_WMMA_GFX12, RESIDENT_TOPK, INDEX_TC, PROMPT_LIGHT*."""
        example = json.loads((ROOT / "examples/kestrel-ds4-r9700-8060s.json").read_text(encoding="utf-8"))
        env = example["env"]
        for key in ("EXL3_WMMA_GFX12", "KESTREL_DS4_RESIDENT_TOPK", "MAYA_DS4_RESIDENT_TOPK",
                    "DS4_INDEX_TC_GFX12", "DS4_PROMPT_LIGHT", "DS4_PROMPT_LIGHT_FILES"):
            self.assertNotIn(key, env)
        self.assertEqual(env["KESTREL_DS4_HELPER"], "1")
        self.assertIn("KESTREL_DS4_HELPER_GB", env)
        self.assertIn("KESTREL_DS4_WARM_CAP_GB", env)

    def test_helper_to_single_gpu_migration_strips_all_stale_helper_keys(self):
        """S1: Migrating from helper layout to single discrete GPU must remove HELPER_GB/WARM_CAP/aliases."""
        r9700 = {"index": 0, "arch": "gfx1201", "vendor": "amd", "name": "R9700", "vram_gb": 32}
        apu = {"index": 1, "arch": "gfx1151", "vendor": "amd", "name": "8060S", "vram_gb": 0.5, "integrated": True}
        cfg_dual = self._write_ds4([r9700, apu], ram_gb=128.0, amd_limit_gb=112.0)
        self.assertIn("MAYA_DS4_HELPER_GB", cfg_dual["env"])

        # Simulate legacy KESTREL_/STRATA_ aliases on disk as well
        cfg_path = maya.ds4_config_path({"backend": "hip", "gpus": [r9700, apu]}, "exl3-2.25")
        disk = json.loads(cfg_path.read_text(encoding="utf-8"))
        disk["env"]["KESTREL_DS4_HELPER_GB"] = "100"
        disk["env"]["STRATA_DS4_HELPER_RECENT"] = "4"
        cfg_path.write_text(json.dumps(disk), encoding="utf-8")

        cfg_single = self._write_ds4([r9700], ram_gb=128.0, amd_limit_gb=112.0)
        env = cfg_single.get("env") or {}
        for k in env:
            self.assertNotIn("DS4_HELPER", k)
            self.assertNotIn("DS4_WARM_CAP_GB", k)

    def test_helper_to_helper_topology_or_capacity_change_recalculates_budgets(self):
        """S2: Changing GPU topology or shrinking APU capacity must recalculate HELPER_GB/WARM_CAP_GB."""
        r9700_0 = {"index": 0, "arch": "gfx1201", "vendor": "amd", "name": "R9700 #0", "vram_gb": 32}
        r9700_1 = {"index": 1, "arch": "gfx1201", "vendor": "amd", "name": "R9700 #1", "vram_gb": 32}
        apu = {"index": 2, "arch": "gfx1151", "vendor": "amd", "name": "8060S", "vram_gb": 0.5, "integrated": True}

        # Initial 2-GPU setup at 112 GiB driver limit
        cfg1 = self._write_ds4([r9700_0, apu], ram_gb=128.0, amd_limit_gb=112.0)
        self.assertEqual(int(cfg1["env"]["MAYA_DS4_HELPER_GB"]), 98)

        # Topology change (3-GPU) with smaller driver limit -> must recalculate, not keep stale 98
        cfg2 = self._write_ds4([r9700_0, r9700_1, apu], ram_gb=64.0, amd_limit_gb=48.0)
        self.assertEqual(cfg2["env"]["MAYA_DS4_HELPER"], "2")
        self.assertLessEqual(int(cfg2["env"]["MAYA_DS4_HELPER_GB"]) + int(cfg2["env"]["MAYA_DS4_WARM_CAP_GB"]), 48)

        # Same GPUs, but driver limit shrank from 48 -> 24 GiB -> stale 42 no longer fits, must recalculate
        cfg3 = self._write_ds4([r9700_0, r9700_1, apu], ram_gb=64.0, amd_limit_gb=24.0)
        self.assertLessEqual(int(cfg3["env"]["MAYA_DS4_HELPER_GB"]) + int(cfg3["env"]["MAYA_DS4_WARM_CAP_GB"]), 24)

    def test_low_apu_capacity_under_1gib_strips_stale_helper_keys(self):
        """When apu_gb < 1.0, helper_env is skipped and stale helper keys must not survive."""
        r9700 = {"index": 0, "arch": "gfx1201", "vendor": "amd", "name": "R9700", "vram_gb": 32}
        apu = {"index": 1, "arch": "gfx1151", "vendor": "amd", "name": "8060S", "vram_gb": 0.5, "integrated": True}
        self._write_ds4([r9700, apu], ram_gb=128.0, amd_limit_gb=112.0)
        cfg_low = self._write_ds4([r9700, apu], ram_gb=8.0, amd_limit_gb=0.5)
        env = cfg_low.get("env") or {}
        for k in env:
            self.assertNotIn("DS4_HELPER", k)
            self.assertNotIn("DS4_WARM_CAP_GB", k)

    def test_helper_layout_overrides_a_kept_tp_and_threads(self):
        """M1: keep_args keeps the config before's --tp / --threads for the same GPUs; on the lead + APU-helper
        layout that takes the helper's memory back for a tensor-parallel pair and loses the chunked prompt path."""
        r9700 = {"index": 0, "arch": "gfx1201", "vendor": "amd", "name": "R9700", "vram_gb": 32}
        apu = {"index": 1, "arch": "gfx1151", "vendor": "amd", "name": "8060S", "vram_gb": 0.5, "integrated": True}
        pc = {"backend": "hip", "gpus": [r9700, apu]}
        first = self._write_ds4([r9700, apu], ram_gb=128.0, amd_limit_gb=112.0)
        self.assertEqual(first["args"][first["args"].index("--tp") + 1], "1")

        # an operator's edit on disk, or the same layout written before the helper rule existed
        cfg_path = maya.ds4_config_path(pc, "exl3-2.25")
        disk = json.loads(cfg_path.read_text(encoding="utf-8"))
        disk["args"][disk["args"].index("--tp") + 1] = "2"
        disk["args"][disk["args"].index("--threads") + 1] = "off"
        cfg_path.write_text(json.dumps(disk), encoding="utf-8")

        again = self._write_ds4([r9700, apu], ram_gb=128.0, amd_limit_gb=112.0)
        self.assertEqual(again["args"][again["args"].index("--tp") + 1], "1")
        self.assertEqual(again["args"][again["args"].index("--threads") + 1], "on")

    def test_gguf_keeps_a_wider_tp_only_within_the_gpus_chosen_now(self):
        """M2: MAYA_DS4_TP_GGUF_UNEVEN lets a GGUF keep the config before's wider --tp for the same GPUs - but a
        width left from a bigger PC forms no group on the cards chosen now, and must be clamped to them."""
        a = {"index": 0, "arch": "gfx1201", "vendor": "amd", "name": "R9700 #0", "vram_gb": 32}
        b = {"index": 1, "arch": "gfx1201", "vendor": "amd", "name": "R9700 #1", "vram_gb": 32}
        pc = {"backend": "hip", "gpus": [a, b]}
        self._write_ds4([a, b], ram_gb=128.0, amd_limit_gb=112.0, quant="gguf-iq2_xxs")
        cfg_path = maya.ds4_config_path(pc, "gguf-iq2_xxs")
        disk = json.loads(cfg_path.read_text(encoding="utf-8"))
        disk.setdefault("env", {})["MAYA_DS4_TP_GGUF_UNEVEN"] = "1"
        disk["args"][disk["args"].index("--tp") + 1] = "4"   # (four cards before, two now)
        cfg_path.write_text(json.dumps(disk), encoding="utf-8")
        clamped = self._write_ds4([a, b], ram_gb=128.0, amd_limit_gb=112.0, quant="gguf-iq2_xxs")
        self.assertEqual(clamped["args"][clamped["args"].index("--tp") + 1], "2")

        # the width that actually runs beside these two cards stays as the config before had it
        disk = json.loads(cfg_path.read_text(encoding="utf-8"))
        disk["args"][disk["args"].index("--tp") + 1] = "2"
        cfg_path.write_text(json.dumps(disk), encoding="utf-8")
        kept = self._write_ds4([a, b], ram_gb=128.0, amd_limit_gb=112.0, quant="gguf-iq2_xxs")
        self.assertEqual(kept["args"][kept["args"].index("--tp") + 1], "2")

    def test_amd_gpu_limit_gib_prefers_apu_node_over_discrete_egpu(self):
        """Sysfs APU detection must return the APU's VRAM+GTT cap rather than a discrete card's larger cap."""
        drm = self.root / "sys_drm"
        # card0: discrete R9700 (32 GiB VRAM + 64 GiB GTT = 96 GiB)
        c0 = drm / "card0" / "device"
        c0.mkdir(parents=True)
        (c0 / "vendor").write_text("0x1002\n", encoding="utf-8")
        (c0 / "mem_info_vram_total").write_text(str(32 << 30), encoding="utf-8")
        (c0 / "mem_info_gtt_total").write_text(str(64 << 30), encoding="utf-8")
        # card1: Strix Halo APU (0.5 GiB VRAM + 64 GiB GTT = 64.5 GiB)
        c1 = drm / "card1" / "device"
        c1.mkdir(parents=True)
        (c1 / "vendor").write_text("0x1002\n", encoding="utf-8")
        (c1 / "mem_info_vram_total").write_text(str(512 << 20), encoding="utf-8")
        (c1 / "mem_info_gtt_total").write_text(str(64 << 30), encoding="utf-8")
        # card2: non-AMD GPU (must be ignored)
        c2 = drm / "card2" / "device"
        c2.mkdir(parents=True)
        (c2 / "vendor").write_text("0x10de\n", encoding="utf-8")
        (c2 / "mem_info_vram_total").write_text(str(1 << 30), encoding="utf-8")
        (c2 / "mem_info_gtt_total").write_text(str(128 << 30), encoding="utf-8")

        self.assertAlmostEqual(maya.amd_gpu_limit_gib(drm), 64.5, places=3)

        # Discrete-only fallback when no APU node is present
        (c1 / "mem_info_vram_total").write_text(str(16 << 30), encoding="utf-8")
        (c1 / "mem_info_gtt_total").write_text(str(16 << 30), encoding="utf-8")
        self.assertAlmostEqual(maya.amd_gpu_limit_gib(drm), 96.0, places=3)


if __name__ == "__main__":
    unittest.main()
