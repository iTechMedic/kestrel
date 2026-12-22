"""tools/test_setup_ds4.py - the setup's two models: GLM-5.3-Flash or DeepSeek-V4.1-Flash-1017 (maya.py; DeepSeek at 2.9 or
3.5 bits) - which one the options pick, the DeepSeek downloads' manifests and URLs, the Engram tables shared between the
quants, its config (what a setup again keeps) and its start command.
No GPU, no network.

    python -m unittest tools.test_setup_ds4 -v
"""
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import maya  # noqa: E402


def args(**kw):
    base = dict(model=None, model_dir=None, gguf_dir=None, draft=None, backend="cuda", yes=True, port=None, host=None,
                api_key=None, env=[], no_vision=False, vram_reserve_mib=None, parallel=None, gpus=None, gpu=None,
                context=None, ds4_quant=None)
    base.update(kw)
    return SimpleNamespace(**base)


class Contexts(unittest.TestCase):
    def test_up_to_the_models_own(self):
        """The setup offers DeepSeek's contexts up to the model's own 1M (its max_position_embeddings), the menu in K or M."""
        self.assertEqual(maya.DS4_CONTEXTS, [32768, 65536, 131072, 262144, 524288, 1048576])
        self.assertEqual([maya.context_label(c) for c in (8192, 262144, 524288, 1048576)], ["8K", "256K", "512K", "1M"])
        rows = []
        def pick(title, intro, opts, default, yes, *x):
            rows.extend(o[0] for o in opts)
            return len(opts) - 1
        with patch.object(maya, "choose", pick):
            self.assertEqual(maya.choose_context(args(context=None), None, maya.DS4_CONTEXTS, maya.DS4_DEFAULT_CONTEXT),
                             1048576)
        self.assertEqual(rows[-2:], ["512K tokens", "1M tokens"])
        self.assertEqual(maya.choose_context(args(context=524288), None, maya.DS4_CONTEXTS), 524288)


class Family(unittest.TestCase):
    def test_vram_reserve_flag_per_engine(self):   # (#1026: --vram-reserve-mib as each engine takes it)
        cases = (("glm", None, "--vram-reserve-mib", "4096"), ("qwen", None, "--vram-reserve-mib", "4096"),
                 ("deepseek", None, "--reserve-mib", "4096"), ("minimax", None, "--reserve-gb", "4"),
                 ("hy4", None, "--reserve-gb", "4.295"))
        for fam, backend, flag, value in cases:
            a = ["--x", "1", flag, "7"]
            self.assertEqual(maya.set_vram_reserve(a, fam, 4096, backend), f"{flag} {value}")
            self.assertEqual(a, ["--x", "1", flag, value])
        for fam, backend in (("glm", "metal"), ("ik2", None)):
            a = ["--x", "1"]
            self.assertIsNone(maya.set_vram_reserve(a, fam, 4096, backend))
            self.assertEqual(a, ["--x", "1"])

    def test_options_pick_the_model(self):
        self.assertEqual(maya.choose_family(args(model=maya.DS4), {}), "deepseek")
        self.assertEqual(maya.choose_family(args(model="Maya-L"), {}), "glm")
        self.assertEqual(maya.choose_family(args(model_dir="/x"), {}), "deepseek")
        self.assertEqual(maya.choose_family(args(gguf_dir="/x"), {}), "glm")
        self.assertEqual(maya.choose_family(args(draft="dflash2"), {}), "glm")
        with patch.object(maya, "qwen4_fitq_runs_here", return_value=True):
            self.assertEqual(maya.choose_family(args(backend="hip"), {}), "qwen4moe")   # (FITQ live: recommended first)
        with patch.object(maya, "qwen4_fitq_runs_here", return_value=False):
            self.assertEqual(maya.choose_family(args(backend="hip"), {}), "glm")        # (FITQ does not fit: GLM)

    def test_default_is_the_model_before(self):
        ds4 = {"exe": "/m/build/maya-ds4", "args": ["--pack", "/m/maya-ds4", "--max-context", "65536"]}
        glm = {"exe": "/m/build/maya", "args": ["--glm-pack", "/m/pack"]}
        with patch.object(maya.S, "gpus", return_value=[]), patch.object(maya, "say", lambda *a: None):
            self.assertEqual(maya.choose_family(args(), ds4), "deepseek")
            self.assertEqual(maya.choose_family(args(), glm), "glm")
            with patch.object(maya, "qwen4_fitq_runs_here", return_value=True):
                self.assertEqual(maya.choose_family(args(), {}), "qwen4moe")
            with patch.object(maya, "qwen4_fitq_runs_here", return_value=False):
                self.assertEqual(maya.choose_family(args(), {}), "glm")
        self.assertEqual(maya.config_family(ds4), "deepseek")
        self.assertEqual(maya.config_family(glm), "glm")
        self.assertEqual(maya.config_family({"installer": {"family": "deepseek"}}), "deepseek")


class Manifest(unittest.TestCase):
    def test_every_file_pinned(self):
        m = maya.ds4_model()
        self.assertGreater(len(m["files"]), 45)
        for n in ["config.json", "model.safetensors.index.json", "tokenizer.json"] + \
                 [f"model-{i:05d}-of-00043.safetensors" for i in range(1, 44)] + \
                 ["model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"]:
            self.assertIn(n, m["files"])
        for n, size in m["files"].items():
            self.assertNotIn("/", n)                      # (the downloads are flat: no subfolders)
            self.assertGreater(size, 0)
            self.assertRegex(m["sha256"][n], r"^[0-9a-f]{64}$")
        self.assertAlmostEqual(m["download_gb"], 413.9, delta=0.5)

    def test_urls(self):
        m = maya.ds4_model()
        rev = re.compile(r"/resolve/[0-9a-f]{40}/")
        u = maya.file_url(m, "model-00001-of-00043.safetensors")
        self.assertTrue(u.startswith("https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw/"))
        self.assertRegex(u, rev)
        u = maya.file_url(m, "model-00047-of-00048.safetensors")   # the Engram tables: DeepSeek's own files, re-hosted in Maya's repo
        self.assertTrue(u.startswith("https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF/"))
        self.assertIn("/Engram-BF16/", u)
        self.assertRegex(u, rev)
        self.assertTrue(u.endswith("/model-00047-of-00048.safetensors"))


class Quant35(unittest.TestCase):
    """LibertAIDAI's 3.5-bit quant: its own pinned manifest, the Engram tables linked from the 2.9-bit folder rather
    than downloaded again."""

    def test_every_file_pinned(self):
        m = maya.ds4_model("exl3-3.5")
        for n in ["config.json", "model.safetensors.index.json", "tokenizer.json"] + \
                 [f"model-{i:05d}-of-00044.safetensors" for i in range(1, 45)] + \
                 ["model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"]:
            self.assertIn(n, m["files"])
        for n, size in m["files"].items():
            self.assertNotIn("/", n)
            self.assertGreater(size, 0)
            self.assertRegex(m["sha256"][n], r"^[0-9a-f]{64}$")
        self.assertAlmostEqual(m["download_gb"], 460.7, delta=0.5)
        self.assertIn("3.5 bits", m["about"])
        rev = re.compile(r"/resolve/[0-9a-f]{40}/")
        u = maya.file_url(m, "model-00001-of-00044.safetensors")
        self.assertTrue(u.startswith("https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw/"))
        self.assertRegex(u, rev)
        u = maya.file_url(m, "model-00048-of-00048.safetensors")
        self.assertTrue(u.startswith("https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF/"))
        self.assertIn("/Engram-BF16/", u)
        e29 = maya.ds4_model("exl3")   # (the same Engram tables as the 2.9-bit quant's, pinned alike)
        for n in m["sources"]:
            self.assertEqual((m["files"][n], m["sha256"][n], m["sources"][n]),
                             (e29["files"][n], e29["sha256"][n], e29["sources"][n]))

    def test_offered_only_where_exl3_runs(self):
        """--ds4-quant exl3-3.5, or the menu's row - on NVIDIA compute capability 7.0+ (not a PC whose GPUs are all
        older) and on AMD, unmarked there (as GLM's EXL3 quants; v1.1.53)."""
        self.assertIn("exl3-3.5", maya.DS4_QUANTS)
        def offered(gpus, backend="cuda", tags=None):
            rows = []
            def pick(title, intro, opts, default, yes, *x):
                rows.extend(o for o in opts)
                return default
            with patch.object(maya.S, "gpus", return_value=gpus), patch.object(maya, "choose", pick), \
                    patch.object(maya.S, "UI", None):
                maya.choose_ds4_quant(args(backend=backend), {})
            ex = [r for r in rows if r[0].startswith("DeepSeek V4.1 · EXL3")]   # (the model first: maya_quants)
            if tags is not None:
                tags.extend(r[1] for r in ex)
            return [r[0] for r in ex]
        # (three EXL3 quants: turboderp's 2.25, LibertAIDAI's 2.9 and 3.5 - v1.1.60)
        self.assertEqual(len(offered([{"arch": 86}, {"arch": 70}])), 3)
        self.assertEqual(len(offered([{"arch": 70}, {"arch": 70}])), 3)       # (Volta: since v1.1.20)
        self.assertEqual(offered([{"arch": 61}, {"arch": 61}]), [])            # (Pascal: the GGUFs only)
        nv, amd = [], []
        offered([{"arch": 89}], tags=nv)
        self.assertEqual(len(offered([], backend="hip", tags=amd)), 3)          # (AMD: since v1.1.30)
        self.assertEqual(amd, [None] * 3)                                       # (no longer marked: v1.1.53)
        self.assertEqual(nv, [None] * 3)
        self.assertRegex(offered([{"arch": 89}])[2], r"^DeepSeek V4\.1 · EXL3 3\.5 bpw \(461 GB\)$")
        self.assertEqual(maya.choose_ds4_quant(args(ds4_quant="exl3-3.5"), {}), "exl3-3.5")

    def test_exl3_on_amd(self):
        """AMD: the EXL3 quants and the GGUFs go on to the AMD PC check without a warning (as GLM's and MiniMax's
        EXL3 there; v1.1.53); neither is refused."""
        def fail(*a, **kw):
            raise AssertionError(f"refused: {a}")
        for gguf in (False, True):
            said, hip = [], []
            with patch.object(maya, "fail", fail), patch.object(maya, "step", lambda *a: None), \
                    patch.object(maya, "warn", said.append), \
                    patch.object(maya, "check_hip_pc", lambda a, **kw: hip.append(kw) or {"backend": "hip"}):
                self.assertEqual(maya.check_pc(args(backend="hip"), "deepseek", gguf=gguf), {"backend": "hip"})
            self.assertEqual(len(hip), 1)
            self.assertEqual(said, [])

    def test_own_folder_and_config(self):
        models = Path("/models")
        self.assertEqual(maya.ds4_dir(args(), models, {}, "exl3-3.5"), models / "DeepSeek-V4.1-Flash-1017-3.5bpw")
        self.assertEqual(maya.ds4_dir(args(), models, {}, "exl3"), models / "DeepSeek-V4.1-Flash-1017")
        d = Path(tempfile.mkdtemp())
        quiet = [patch.object(maya, "ROOT", d), patch.object(maya, "say", lambda *a: None),
                 patch.object(maya, "ok", lambda *a: None), patch.object(maya, "step", lambda *a: None)]
        for q in quiet:
            q.start()
        try:
            p = maya.write_config_ds4(args(), {"gpus": [{"index": 0}]}, {}, d / "maya-ds4", 65536, models, d, "exl3-3.5")
        finally:
            for q in quiet:
                q.stop()
        c = json.loads(p.read_text())
        self.assertEqual(c["installer"]["ds4_quant"], "exl3-3.5")
        self.assertNotIn("--vision", c["args"])                # (its own vision tower, as the 2.9-bit quant's)

    def test_engram_linked(self):
        tmp = Path(tempfile.mkdtemp())
        man = json.loads(maya.DS4_EXL3["exl3-3.5"]["manifest"].read_text(encoding="utf-8"))
        for i, k in enumerate(sorted(man["engram"]["files"])):      # (tiny stand-ins for the 101 GB tables, the manifest
            man["engram"]["files"][k] = [3 + i, hashlib.sha256(b"x" * (3 + i)).hexdigest()]   #  pinned to what their
        p = tmp / "download-3.5bpw.json"                             #  few bytes actually are)
        p.write_text(json.dumps(man), encoding="utf-8")
        models = tmp / "models"
        with patch.dict(maya.DS4_EXL3, {"exl3-3.5": dict(maya.DS4_EXL3["exl3-3.5"], manifest=p)}):
            m = maya.ds4_model("exl3-3.5")
            have = models / maya.DS4
            have.mkdir(parents=True)
            for n in m["sources"]:
                (have / n).write_bytes(b"x" * m["files"][n])         # (no record there: the link reads the bytes itself)
            d = models / maya.DS4_35
            with patch.object(maya, "ok", lambda *x: None), patch.object(maya, "say", lambda *x: None), \
                    patch.object(maya, "warn", lambda *x: None), patch.object(maya, "configs", return_value=[]):
                maya.ds4_link_engram(d, m, models, {})
            for n in m["sources"]:
                self.assertTrue(Path.samefile(d / n, have / n))   # (a hard link, not a copy)
                self.assertIsNone(maya.file_incomplete(m, d / n))
                # (both folders now record the file as the digest that was accepted - the link's check holds in both)
                self.assertEqual(json.loads((d / maya.VERIFIED).read_text())[n]["sha256"], m["sha256"][n])
                self.assertEqual(json.loads((have / maya.VERIFIED).read_text())[n]["sha256"], m["sha256"][n])


class Quant225(unittest.TestCase):
    """turboderp's 2.25-bit quant (v1.1.60): its own manifest pinned to the 2.25bpw branch's commit, every file's size
    and sha256; the n-gram (Engram) tables from Maya's own repo, the same pinned files as the other EXL3 quants' (its
    repo's own copy, ngram_embedding.safetensors, not downloaded); DeepSeek's BF16 vision tower packed in place of its
    EXL3 one; listed where the EXL3 quants run, never the recommended pick."""

    def test_every_file_pinned(self):
        m = maya.ds4_model("exl3-2.25")
        man = json.loads(maya.DS4_EXL3["exl3-2.25"]["manifest"].read_text(encoding="utf-8"))
        self.assertEqual(man["repo"], "turboderp/DeepSeek-V4.1-Flash-1017-exl3")
        self.assertEqual(man["revision"], "9183eaaeb6f08dff6ee5b6e34b852911cf6733c9")   # (the 2.25bpw branch, #871's)
        for n in ["config.json", "model.safetensors.index.json", "tokenizer.json", "quantization_config.json",
                  "chat_template.jinja"] + [f"model-{i:05d}-of-00026.safetensors" for i in range(1, 27)] + \
                 ["model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"]:
            self.assertIn(n, m["files"])
        self.assertNotIn("ngram_embedding.safetensors", m["files"])   # (Maya's copy of the same tables instead)
        for n, size in m["files"].items():
            self.assertNotIn("/", n)
            self.assertGreater(size, 0)
            self.assertRegex(m["sha256"][n], r"^[0-9a-f]{64}$")
        weights = sum(v for n, v in m["files"].items() if n not in m["sources"]) / 1e9
        self.assertAlmostEqual(weights, 158.6, delta=0.1)
        self.assertEqual(round(weights), maya.DS4_EXL3["exl3-2.25"]["weights_gb"])
        self.assertAlmostEqual(m["download_gb"], 361.7, delta=0.5)
        self.assertIn("turboderp's EXL3 quant at 2.25 bits", m["about"])
        u = maya.file_url(m, "model-00001-of-00026.safetensors")
        self.assertTrue(u.startswith("https://huggingface.co/turboderp/DeepSeek-V4.1-Flash-1017-exl3/resolve/"
                                     "9183eaaeb6f08dff6ee5b6e34b852911cf6733c9/"))
        u = maya.file_url(m, "model-00047-of-00048.safetensors")
        self.assertTrue(u.startswith("https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF/"))
        self.assertIn("/Engram-BF16/", u)
        e29 = maya.ds4_model("exl3")
        for n in m["sources"]:
            self.assertEqual((m["files"][n], m["sha256"][n], m["sources"][n]),
                             (e29["files"][n], e29["sha256"][n], e29["sources"][n]))

    def test_memory_and_folder(self):
        q = maya.DS4_EXL3["exl3-2.25"]
        self.assertEqual((q["bits"], q["by"], q["tower"]), ("2.25", "turboderp", "deepseek"))
        self.assertGreater(q["memory_gb"], q["weights_gb"])
        self.assertLess(q["memory_gb"], maya.DS4_EXL3["exl3"]["memory_gb"])
        self.assertEqual(maya.ds4_memory_gb("exl3-2.25"), float(q["memory_gb"]))
        models = Path("/models")
        self.assertEqual(maya.ds4_dir(args(), models, {}, "exl3-2.25"), models / "DeepSeek-V4.1-Flash-1017-EXL3-2.25bpw")
        self.assertEqual(maya.Q.OTHERS[("deepseek", "exl3-2.25")], "EXL3 2.25 bpw")

    def test_listed_not_recommended(self):
        """Listed first of the EXL3 rows (fewest bits); the recommendation stays the fit rule's among Maya's quants,
        also on a PC whose memory holds the 2.25 and not Maya-S."""
        for vram, ram in ((24.0, 160.0), (160.0, 32.0), (96.0, 512.0)):
            rows = []

            def pick(title, intro, opts, default, yes, *x):
                rows.extend(opts)
                return default
            gpus = [{"arch": 86, "vram_gb": vram, "index": 0}]
            with patch.object(maya.S, "gpus", return_value=gpus), patch.object(maya, "choose", pick), \
                    patch.object(maya.S, "UI", None), patch.object(maya, "mem_gb", return_value=(ram, ram)):
                maya.choose_ds4_quant(args(), {})
            ex = [r for r in rows if r[0].startswith("DeepSeek V4.1 · EXL3")]
            self.assertRegex(ex[0][0], r"^DeepSeek V4\.1 · EXL3 2\.25 bpw \(362 GB\)$")
            self.assertIsNone(ex[0][1])                                   # (not "recommended")
            self.assertIn("turboderp", ex[0][2])
            self.assertEqual(sum(r[1] == "recommended" for r in rows), 1)
            rec = next(r for r in rows if r[1] == "recommended")
            self.assertIn("Maya-", rec[0])
        self.assertEqual(maya.choose_ds4_quant(args(ds4_quant="exl3-2.25"), {}), "exl3-2.25")

    def test_vision_from_deepseeks_tower(self):
        """The pack takes the shared vision folder's BF16 tower (pack.py --vision): a GGUF install's folder when one
        is there, else Maya's GGUF folder's (the setup makes it there)."""
        models = Path(tempfile.mkdtemp())
        self.assertEqual(maya.ds4_exl3_vision_dir(models), models / f"{maya.DS4}-Maya-GGUF" / "vision")
        v = models / f"{maya.DS4}-GGUF" / "vision"
        v.mkdir(parents=True)
        (v / "vision.bin").write_bytes(b"x")
        (v / "vision.json").write_text("{}")
        self.assertEqual(maya.ds4_exl3_vision_dir(models), v)
        pack = models / "pack"
        pack.mkdir()
        (pack / "tensors.txt").write_text("file 0 model-00001-of-00026.safetensors\nt x BF16 0 0 2 1\n")
        self.assertFalse(maya.ds4_pack_tower(pack))
        (pack / "tensors.txt").write_text("file 0 model-00001-of-00026.safetensors\n"
                                          "file 1 ../DeepSeek-V4.1-Flash-1017-GGUF/vision/vision.bin\nt x BF16 0 0 2 1\n")
        self.assertTrue(maya.ds4_pack_tower(pack))
        self.assertFalse(maya.ds4_pack_tower(models / "none"))
        for k in ("exl3", "exl3-3.5"):                                   # (their own towers are BF16)
            self.assertIsNone(maya.DS4_EXL3[k].get("tower"))

    def test_config(self):
        """DeepSeek's own sampling and effort, the vision tower on, drafting as the other EXL3 quants (no --dspark
        until the speed calibration or the user's choice)."""
        models = Path("/models")
        d = Path(tempfile.mkdtemp())
        quiet = [patch.object(maya, "ROOT", d), patch.object(maya, "say", lambda *a: None),
                 patch.object(maya, "ok", lambda *a: None), patch.object(maya, "step", lambda *a: None)]
        for q in quiet:
            q.start()
        try:
            p = maya.write_config_ds4(args(), {"gpus": [{"index": 0}]}, {}, d / "maya-ds4", 65536, models, d,
                                      "exl3-2.25", vision=True)
            c = json.loads(p.read_text())
            off = maya.write_config_ds4(args(), {"gpus": [{"index": 0}]}, {}, d / "maya-ds4", 65536, models, d,
                                        "exl3-2.25", vision=False)
            c_off = json.loads(off.read_text())
        finally:
            for q in quiet:
                q.stop()
        self.assertEqual(c["installer"]["ds4_quant"], "exl3-2.25")
        self.assertEqual((c["sampling"], c["reasoning_effort"]), (dict(maya.DS4_SAMPLING), maya.DS4_EFFORT))
        self.assertEqual(c["model_name"], maya.DS4_MODEL_NAME)
        self.assertNotIn("--vision", c["args"])
        self.assertIn("--vision", c_off["args"])                          # (no tower packed: text only, said)


GPUS3 = [{"index": i, "name": "RTX 5060 Ti", "vram_gb": 15.9} for i in range(3)]


def fake_pc(root: Path) -> list:
    """The patches of a PC with GPUS3 and a calibration store of its own (root / calibration.json)."""
    return [patch.object(maya.S, "gpus", return_value=GPUS3), patch.object(maya.S, "cpu_info", return_value=("Xeon",)),
            patch.object(maya.S, "ram_gb", return_value=183.0), patch.object(maya, "CAL_STORE", root / "cal.json")]


class Config(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.patches = [patch.object(maya, "ROOT", self.root), patch.object(maya, "say", lambda *a: None),
                        patch.object(maya, "ok", lambda *a: None), patch.object(maya, "step", lambda *a: None)] + \
            fake_pc(self.root)
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def write(self, a, old=None, n_gpus=3):
        if old is not None:
            (self.root / "maya-ds4.json").write_text(json.dumps(old))
        pc = {"gpus": [{"index": i} for i in range(n_gpus)]}
        p = maya.write_config_ds4(a, pc, {"lib_dirs": ["/cuda/lib64"]}, Path("/m/DS/maya-ds4"), 131072,
                                  Path("/models"), Path("/m/DS"))
        return p, json.loads(p.read_text())

    def test_fresh(self):
        p, c = self.write(args())
        self.assertEqual(p.name, "maya-ds4.json")
        self.assertEqual(c["args"], ["--pack", str(Path("/m/DS/maya-ds4")), "--max-context", "131072", "--tp", "2"])
        self.assertEqual(c["exe"], str(maya.DS4_EXE))
        self.assertEqual(c["tokenizer"], str(Path("/m/DS/maya-ds4/tokenizer")))
        self.assertEqual((c["sampling"], c["reasoning_effort"]), (maya.DS4_SAMPLING, maya.DS4_EFFORT))
        self.assertEqual(c["gpu"], [0, 1, 2])
        self.assertEqual(c["installer"]["family"], "deepseek")
        self.assertEqual(maya.config_family(c), "deepseek")
        self.assertIn("maya.py", (self.root / ("run-maya-ds4" + (".bat" if maya.WIN else ".sh"))).read_text())

    def test_exl3_pictures_on_v100(self):
        """The EXL3 quant's vision tower is the GGUF's (the same BF16 cuBLAS GEMMs): pictures on V100s too, and a setup
        again after a config with --vision off turns them on; --no-vision keeps them off."""
        pc = {"gpus": [{"index": i, "arch": "70"} for i in range(3)]}
        old = {"args": ["--pack", "/old", "--max-context", "65536", "--vision", "off"]}
        (self.root / "maya-ds4.json").write_text(json.dumps(old))
        for no_vision in (False, True):
            p = maya.write_config_ds4(args(no_vision=no_vision), pc, {"lib_dirs": []}, Path("/m/DS/maya-ds4"), 131072,
                                      Path("/models"), Path("/m/DS"), "exl3")
            a = json.loads(p.read_text())["args"]
            self.assertEqual("--vision" in a, no_vision)

    def test_again_keeps_what_it_does_not_ask(self):
        old = {"args": ["--pack", "/old/maya-ds4", "--max-context", "262144", "--tp", "1", "--prefill-chunk", "4096"],
               "gpu": [0, 1, 2], "reasoning_effort": "max", "sampling": {"temperature": 0.6}, "host": "0.0.0.0", "api_key": "k",
               "env": {"DS4_RING_MB": "800"}}
        _, c = self.write(args(no_vision=True, vram_reserve_mib=900, env=["DS4_CHUNK_MIN=256"]), old)
        a = c["args"]
        self.assertEqual(a[a.index("--max-context") + 1], "131072")    # (asked now)
        self.assertEqual(a[a.index("--tp") + 1], "1")
        self.assertEqual(a[a.index("--prefill-chunk") + 1], "4096")
        self.assertEqual(a[a.index("--reserve-mib") + 1], "900")
        self.assertEqual(a[a.index("--vision") + 1], "off")
        # (the model's own sampling and level every setup - the owner, 2026-10-27: no exceptions; a user's own are the
        #  page's, per browser)
        self.assertEqual((c["reasoning_effort"], c["sampling"], c["host"], c["api_key"]),
                         (maya.DS4_EFFORT, maya.DS4_SAMPLING, "0.0.0.0", "k"))
        self.assertEqual(c["env"], {"DS4_RING_MB": "800", "DS4_CHUNK_MIN": "256"})

    def test_again_keeps_the_servers_own_settings(self):
        # #1089: "model_management": false (and the port, the idle unload, ...) came back as the defaults after a setup
        own = {"host": "0.0.0.0", "port": 9001, "api_key": "k", "cors_origins": ["*"], "mcp_servers": {"a": 1},
               "model_management": False, "web_ui": False, "idle_unload_s": 900, "loop_guard": False,
               "fit_max_tokens": True}
        ports = []
        with patch.object(maya, "write_run_script", lambda p, port: ports.append(port) or self.root / "run.sh"):
            _, c = self.write(args(), {"args": ["--pack", "/old/maya-ds4"], **own})
            self.assertEqual({k: c.get(k) for k in own}, own)
            _, c = self.write(args(port=9002), {"args": ["--pack", "/old/maya-ds4"], **own})
        self.assertEqual((c["port"], c["model_management"], ports), (9002, False, [9001, 9002]))

    def tuned(self, tp=8, threads=33):
        key = maya.hardware_key({"gpu": [0, 1, 2], "args": ["--max-context", "131072"], "installer": {"quant": maya.DS4, "ds4_quant": "exl3"}})
        maya.CAL_STORE.write_text(json.dumps({key: {"args": {"--tp": tp, "--cpu-threads": threads},
                                                    "date": "2026-10-19"}}))

    def test_tuned_before_is_used(self):
        self.tuned()
        _, c = self.write(args())
        self.assertEqual(c["args"][-4:], ["--tp", "8", "--cpu-threads", "33"])
        self.tuned(threads=None)                       # (the engine's own threads: no flag)
        (self.root / "maya-ds4.json").unlink()         # (a fresh setup: no config before)
        _, c = self.write(args())
        self.assertNotIn("--cpu-threads", c["args"])

    def test_the_config_befores_own_wins(self):
        self.tuned()
        _, c = self.write(args(), {"args": ["--pack", "/old/maya-ds4", "--max-context", "131072", "--tp", "3"],
                                   "gpu": [0, 1, 2]})   # (its GPUs: as chosen now)
        a = c["args"]
        self.assertEqual((a[a.index("--tp") + 1], a[a.index("--cpu-threads") + 1]), ("3", "33"))

    def test_tp_follows_the_gpus_chosen_now(self):
        """#436: a config for two GPUs set up again for one - --tp 2 kept made the engine fail later"""
        two = {"args": ["--pack", "/old/maya-ds4", "--max-context", "131072", "--tp", "2", "--prefill-chunk", "4096"],
               "gpu": [0, 1]}
        _, c = self.write(args(), two, n_gpus=1)
        a = c["args"]
        self.assertEqual((a[a.index("--tp") + 1], c["gpu"]), ("1", [0]))
        self.assertEqual(a[a.index("--threads") + 1], "on")           # (one GPU: the chunked prompt path)
        self.assertEqual(a[a.index("--prefill-chunk") + 1], "4096")   # (the rest kept as before)
        one = {"args": ["--pack", "/old/maya-ds4", "--max-context", "131072", "--tp", "1", "--threads", "on"],
               "gpu": [0]}
        _, c = self.write(args(), one, n_gpus=3)                       # (one GPU -> three)
        self.assertEqual(c["args"][c["args"].index("--tp") + 1], "2")
        _, c = self.write(args(), {"args": ["--tp", "4"], "gpu": [0, 1]}, n_gpus=3)   # (other GPUs, even as many)
        self.assertEqual(c["args"][c["args"].index("--tp") + 1], "2")
        _, c = self.write(args(), {"args": ["--tp", "4"], "gpu": [0, 1, 2]}, n_gpus=3)   # (more than the GPUs)
        self.assertEqual(c["args"][c["args"].index("--tp") + 1], "2")
        self.assertFalse(maya.tp_keepable({"args": ["--tp", "1"]}, {"gpus": [{"index": 0}]}))   # (no GPU list)
        self.assertTrue(maya.tp_keepable({"args": [], "gpu": [0]}, {"gpus": [{"index": 0}]}))

    def test_a_tuning_for_other_gpus_does_not_hold_the_tp(self):
        self.tuned()                                                    # (tuned for GPUs 0-2: --tp 8)
        _, c = self.write(args(), {"args": ["--tp", "1"], "gpu": [0]})  # (the config before: one GPU)
        self.assertEqual(c["args"][c["args"].index("--tp") + 1], "8")

    def test_gguf_config(self):
        pc = {"gpus": [{"index": 0}]}
        p = maya.write_config_ds4(args(), pc, {}, Path("/m/G/maya-ds4"), 65536, Path("/models"), Path("/m/G"),
                                  "gguf-q8")
        c = json.loads(p.read_text())
        self.assertEqual(c["args"][c["args"].index("--vision") + 1], "off")   # (no vision tower in a GGUF)
        self.assertEqual(c["installer"]["ds4_quant"], "gguf-q8")
        self.assertEqual(maya.config_family(c), "deepseek")

    def test_gguf_tp_is_the_layer_split_it_ran(self):
        """A GGUF's experts split only in whole blocks of their type, so --tp 2 forms no group on them: the config
        asks for the layer split it always fell back to, --tp 1 - and a --tp the shapes do not split in is an engine
        error now, not that quiet fall-back.  Where the config before had UNEVEN in its env (a width made to work),
        its --tp stays."""
        pc = {"gpus": [{"index": i} for i in range(2)]}
        p = maya.write_config_ds4(args(), pc, {}, Path("/m/G/maya-ds4"), 65536, Path("/models"), Path("/m/G"),
                                  "gguf-q8")
        c = json.loads(p.read_text())
        self.assertEqual(c["args"][c["args"].index("--tp") + 1], "1")        # (was 2, the fall-back to 1 silent)
        (self.root / "maya-ds4.json").write_text(json.dumps(                 # (a config before with --tp 2, no env)
            {"args": ["--pack", "/old/maya-ds4", "--max-context", "65536", "--tp", "2"], "gpu": [0, 1]}))
        p = maya.write_config_ds4(args(), pc, {}, Path("/m/G/maya-ds4"), 65536, Path("/models"), Path("/m/G"),
                                  "gguf-q8")
        c = json.loads(p.read_text())
        self.assertEqual(c["args"][c["args"].index("--tp") + 1], "1")        # (rewritten, not kept)
        for key in ("MAYA_DS4_TP_GGUF_UNEVEN", "DS4_TP_GGUF_UNEVEN"):       # (a width the config before made work)
            (self.root / "maya-ds4.json").write_text(json.dumps(
                {"args": ["--pack", "/old/maya-ds4", "--max-context", "65536", "--tp", "2"], "gpu": [0, 1],
                 "env": {key: "1"}}))
            p = maya.write_config_ds4(args(), pc, {}, Path("/m/G/maya-ds4"), 65536, Path("/models"), Path("/m/G"),
                                      "gguf-q8")
            c = json.loads(p.read_text())
            a = c["args"]
            self.assertEqual((a[a.index("--tp") + 1], c["env"][key]), ("2", "1"))

    def test_hip_reserve(self):
        def reserve(gpu, old=None, **kw):
            (self.root / "maya-ds4-hip.json").unlink(missing_ok=True)   # (a fresh setup, or the one before: `old`)
            if old is not None:
                (self.root / "maya-ds4-hip.json").write_text(json.dumps(old))
            pc = {"backend": "hip", "gpus": [dict(gpu, index=0)]}
            p = maya.write_config_ds4(args(**kw), pc, {}, Path("/m/G/maya-ds4"), 65536, Path("/models"), Path("/m/G"),
                                      "maya-s")
            a = json.loads(p.read_text())["args"]
            return a[a.index("--reserve-mib") + 1] if "--reserve-mib" in a else None
        card = {"arch": "gfx1100", "name": "Radeon RX 7900 XTX", "vram_gb": 24}
        apu = {"arch": "gfx1151", "name": "Radeon 8060S", "vram_gb": 96}
        self.assertEqual(reserve(card), "3072")                       # (the desktop allocates beside the engine)
        with patch.object(maya, "WIN", False):
            self.assertEqual(reserve(apu), "1024")
        with patch.object(maya, "WIN", True):
            self.assertEqual(reserve(apu), "3072")
        self.assertEqual(reserve(card, vram_reserve_mib=500), "500")  # (asked for)
        self.assertEqual(reserve(card, {"args": ["--reserve-mib", "2000"]}), "2000")   # (kept)
        p, c = self.write(args())                                     # (NVIDIA: the engine's own 600)
        self.assertNotIn("--reserve-mib", c["args"])

    def test_hip_reserve_marked_as_the_setups(self):   # (#1156: the engine keeps the default rule beside the setup's own)
        def env(old=None, **kw):
            (self.root / "maya-ds4-hip.json").unlink(missing_ok=True)
            if old is not None:
                (self.root / "maya-ds4-hip.json").write_text(json.dumps(old))
            pc = {"backend": "hip", "gpus": [{"arch": "gfx1100", "name": "Radeon RX 7900 XTX", "vram_gb": 24, "index": 0}]}
            p = maya.write_config_ds4(args(**kw), pc, {}, Path("/m/G/maya-ds4"), 65536, Path("/models"), Path("/m/G"),
                                      "maya-s")
            return (json.loads(p.read_text()).get("env") or {}).get("MAYA_VRAM_RESERVE_SETUP_MB")
        self.assertEqual(env(), "3072")                                            # (written by the setup: marked)
        self.assertEqual(env(vram_reserve_mib=3072), "0")                          # (the user's, even the same figure)
        self.assertEqual(env({"args": ["--reserve-mib", "3072"]}), "3072")         # (a v1.1.75 config: the setup's)
        self.assertIsNone(env({"args": ["--reserve-mib", "1024"]}))                # (set by hand: the user's)
        self.assertEqual(env({"args": ["--reserve-mib", "3072"], "env": {"MAYA_VRAM_RESERVE_SETUP_MB": "0"}}), "0")
        p, c = self.write(args(vram_reserve_mib=900))                              # (NVIDIA: no line)
        self.assertNotIn("MAYA_VRAM_RESERVE_SETUP_MB", c.get("env") or {})


class Calibrate(unittest.TestCase):
    """./maya.sh --calibrate on a DeepSeek config: tools/calibrate_ds4_tp.py's result into the config and the store."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.cfg = self.root / "maya-ds4.json"
        self.cfg.write_text(json.dumps({"exe": str(maya.DS4_EXE), "gpu": [0, 1, 2], "installer": {"family": "deepseek",
                                        "quant": maya.DS4}, "args": ["--pack", "/m/maya-ds4", "--max-context",
                                                                     "65536", "--tp", "2", "--cpu-threads", "40"]}))
        self.patches = [patch.object(maya, "say", lambda *a: None), patch.object(maya, "ok", lambda *a: None),
                        patch.object(maya, "warn", lambda *a: None)] + fake_pc(self.root)
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_result_saved(self):
        res = {"args": {"--tp": 8, "--cpu-threads": None},
               "report": {"tok_s": 151.0, "own_tok_s": 103.0, "prompt_tok_s": 607}}
        with patch.object(maya, "busy_gpus", return_value=[]), \
                patch.object(maya.CAL4, "run", return_value=res) as run:
            self.assertTrue(maya.calibrate_config(self.cfg))   # (a DeepSeek config: calibrate_ds4_tp's tuning)
        self.assertEqual(run.call_args.args[1], [15.9, 15.9, 15.9])   # (the config's GPUs' memory)
        c = json.loads(self.cfg.read_text())
        self.assertEqual(c["args"], ["--pack", "/m/maya-ds4", "--max-context", "65536", "--tp", "8"])
        self.assertEqual(c["installer"]["calibration"]["tok_s"], 151.0)
        store = json.loads(maya.CAL_STORE.read_text())
        self.assertEqual(store[maya.hardware_key(c)]["args"], {"--tp": 8, "--cpu-threads": None})

    def test_fallback_grouping_saved_and_shown_in_summary(self):
        res = {"args": {"--tp": 2, "--cpu-threads": None},
               "report": {"tok_s": 15.1, "own_tok_s": 15.1, "prompt_tok_s": 502,
                          "effective_tp": [1, 1, 1], "tp_groups": {"2": [1, 1, 1], "3": [1, 1, 1]},
                          "tp_skipped": {"3": "same effective grouping as --tp 2: not compared"}}}
        with patch.object(maya, "busy_gpus", return_value=[]), \
                patch.object(maya.CAL4, "run", return_value=res), patch.object(maya, "ok") as output:
            self.assertTrue(maya.calibrate_config(self.cfg))
        saved = json.loads(self.cfg.read_text())["installer"]["calibration"]
        self.assertEqual(saved["effective_tp"], [1, 1, 1])
        self.assertEqual(saved["tp_skipped"], res["report"]["tp_skipped"])
        self.assertIn("effective TP per GPU: 1/1/1", output.call_args.args[0])

    def test_busy_gpus(self):
        with patch.object(maya, "busy_gpus", return_value=[(0, 15000)]), \
                patch.object(maya, "maya_engines_on", return_value=[]), patch.object(maya.CAL4, "run") as run:
            self.assertFalse(maya.calibrate_config(self.cfg))
        run.assert_not_called()

    def test_another_maya_model_loaded_refuses(self):
        with patch.object(maya, "busy_gpus", return_value=[(0, 1200)]), \
                patch.object(maya, "maya_engines_on", return_value=[(0, "maya-ds4", "4242")]), \
                patch.object(maya.CAL4, "run") as run, patch.object(maya, "warn") as warn:
            self.assertFalse(maya.calibrate_config(self.cfg))
        run.assert_not_called()
        self.assertIn("another Kestrel model is loaded there (maya-ds4 on GPU 0, PID 4242)", warn.call_args.args[0])

    def test_a_display_does_not_hold_it_back(self):
        # (#794: --calibrate is always asked for - a GPU that drives a display holds some memory; the tuning runs
        #  anyway, and says how much is in use)
        res = {"args": {"--tp": 8, "--cpu-threads": None},
               "report": {"tok_s": 151.0, "own_tok_s": 103.0, "prompt_tok_s": 607}}
        with patch.object(maya, "busy_gpus", return_value=[(0, 1500)]), \
                patch.object(maya, "maya_engines_on", return_value=[]), \
                patch.object(maya.CAL4, "run", return_value=res) as run, patch.object(maya, "warn") as warn:
            self.assertTrue(maya.calibrate_config(self.cfg))
        run.assert_called_once()
        self.assertIn("GPU 0 has 1500 MiB in use", warn.call_args_list[0].args[0])
        self.assertIn("measures anyway, as asked", warn.call_args_list[0].args[0])

    def test_failed_keeps_the_config(self):
        before = self.cfg.read_text()
        with patch.object(maya, "busy_gpus", return_value=[]), \
                patch.object(maya.CAL4, "run", side_effect=RuntimeError("engine exited")):
            self.assertFalse(maya.calibrate_config(self.cfg))
        self.assertEqual(self.cfg.read_text(), before)
        self.assertFalse(maya.CAL_STORE.exists())


class ModelStepChecksTheBytes(unittest.TestCase):
    """`ds4_model_step` reads back the bytes the manifest pins - the GGUF routes included. Until Phase 7 measured a
    fresh install they were not: the 1214 Maya-XS branch returned on presence and size alone, a shard copied in with its
    size kept and its body damaged became a pack, and the pack keeps only name, size and mtime (sources.json), so
    nothing in the install ever compared those bytes with the publisher's digests."""

    NAMES = sorted(maya.ds4_gguf_model("1214-maya-xs")["files"])[:2]

    def entry(self) -> tuple[dict, dict]:
        """The real pinned entry with two of its shards shrunk to bytes this test can hold, their pinned size and
        digest rewritten to match those bytes (so the entry stays a pinned one)."""
        good = {n: bytes([7 + i]) * (11 + i) for i, n in enumerate(self.NAMES)}
        m = maya.ds4_gguf_model("1214-maya-xs")
        return dict(m, files={n: len(good[n]) for n in self.NAMES},
                    sha256={n: hashlib.sha256(good[n]).hexdigest() for n in self.NAMES}), good

    def folder(self, tmp: Path, good: dict, damage: bool) -> Path:
        d = tmp / "Maya-XS"
        d.mkdir(parents=True, exist_ok=True)
        for i, (n, b) in enumerate(good.items()):
            (d / n).write_bytes(b"a" * len(b) if (damage and i == 0) else b)
        return d

    def step(self, d: Path, m: dict, heard: list | None = None):
        sink = heard if heard is not None else []
        with patch.object(maya, "ok", lambda *x: None), patch.object(maya, "say", sink.append), \
                patch.object(maya, "warn", lambda *x: None), patch.object(maya, "rotational", lambda p: False), \
                patch.object(maya, "fail", lambda msg, hint=None: (_ for _ in ()).throw(SystemExit(msg))):
            return maya.ds4_model_step(args(), d, m, announce=False)

    def test_a_shard_of_the_wrong_bytes_is_named(self):
        """Phase 7's hole, on the recommended route: the file whose size is right and whose bytes are not is stopped
        here, named, before a pack is built from it - and only it is accused."""
        tmp = Path(tempfile.mkdtemp())
        m, good = self.entry()
        d = self.folder(tmp, good, damage=True)
        with self.assertRaises(SystemExit) as got:
            self.step(d, m)
        text = str(got.exception)
        self.assertIn("not the bytes", text)
        self.assertIn(self.NAMES[0], text)
        self.assertNotIn(self.NAMES[1], text)

    def test_the_bytes_are_read_once_then_believed(self):
        """A set that matches is read once, remembered in VERIFIED with the digest accepted, and not read again by the
        next setup - the cost the EXL3 route has always paid for the same guarantee."""
        tmp = Path(tempfile.mkdtemp())
        m, good = self.entry()
        d = self.folder(tmp, good, damage=False)
        heard: list = []
        files = self.step(d, m, heard)
        self.assertEqual([p.name for p in files], self.NAMES)
        rec = json.loads((d / maya.VERIFIED).read_text(encoding="utf-8"))
        self.assertEqual({n: rec[n]["sha256"] for n in self.NAMES}, m["sha256"])
        self.assertEqual(sum(1 for line in heard if "sha256" in line), len(self.NAMES))
        heard.clear()
        self.step(d, m, heard)
        self.assertEqual([line for line in heard if "sha256" in line], [])


class AVerificationIsOfBytesNotOfAName(unittest.TestCase):
    """What `.maya-verified.json` may never do: let a file pass because a file of that *name* was once believed. Phase 7
    put the 1214 shards - 278 GB on the route the documentation recommends - behind this pass, so the memory guards
    something now, and `record_believes` (maya.py:5117) is the whole of the argument: the record must still answer to
    size, mtime_ns, ctime_ns, inode and device, and name a digest somebody is asking for today. Each of those fields is
    there for one way a weaker memory gave a false pass (tools/maya_import.py:25), and every file below has the pinned
    name and the pinned length: what differs is the bytes, and the record's right to speak for them."""

    NAME = sorted(maya.ds4_gguf_model("1214-maya-xs")["files"])[0]
    BYTES = b"the publisher's own bytes, exactly forty of these"

    def install(self) -> tuple[Path, dict]:
        """A model folder holding the pinned file - its pinned size and digest rewritten to these bytes, so the entry
        stays a pinned one - verified once, which is the state every case below then makes stale."""
        m = maya.ds4_gguf_model("1214-maya-xs")
        m = dict(m, files={self.NAME: len(self.BYTES)}, sha256={self.NAME: hashlib.sha256(self.BYTES).hexdigest()})
        d = Path(tempfile.mkdtemp()) / "Maya-XS"
        d.mkdir(parents=True)
        (d / self.NAME).write_bytes(self.BYTES)
        with patch.object(maya, "say", lambda *a: None):
            self.assertEqual(maya.ds4_verify_pinned(d, m), [])
        return d, m

    def record(self, d: Path) -> dict:
        return json.loads((d / maya.VERIFIED).read_text(encoding="utf-8"))[self.NAME]

    def check(self, d: Path, m: dict, heard: list) -> list:
        with patch.object(maya, "say", heard.append):
            return maya.ds4_verify_pinned(d, m)

    def test_bytes_swapped_in_at_the_same_length_are_read_again(self):
        """The file of the pinned name and the pinned length, with its modification time put back to what the record
        holds - a copy that keeps its stamps, `rsync -a`, a `touch -r` - and none of the bytes the pin names. Size and
        mtime are what a replacement can present; its inode and change time are what it cannot."""
        d, m = self.install()
        seen = self.record(d)
        (d / self.NAME).write_bytes(b"z" * len(self.BYTES))
        os.utime(d / self.NAME, ns=(os.stat(d / self.NAME).st_atime_ns, seen["mtime_ns"]))
        heard: list = []
        bad = self.check(d, m, heard)
        self.assertEqual(sum(1 for line in heard if "checking" in line), 1)         # (read, once, because it had to be)
        self.assertEqual(len(bad), 1)
        self.assertIn(self.NAME, bad[0])
        self.assertIn("is pinned", bad[0])

    def test_written_over_in_place_at_the_same_length_is_read_again(self):
        """Same name, same inode, same length, its modification time pushed back to what the record holds: an edit, or
        damage, written into the file leaves its change time behind and nothing in user space can put that back."""
        d, m = self.install()
        seen = self.record(d)
        with open(d / self.NAME, "r+b") as f:
            f.write(b"y" * len(self.BYTES))
        os.utime(d / self.NAME, ns=(os.stat(d / self.NAME).st_atime_ns, seen["mtime_ns"]))
        self.assertNotEqual((d / self.NAME).stat().st_ctime_ns, seen["ctime_ns"],
                            "this filesystem does not record a change time finely enough to tell an edit from no edit")
        heard: list = []
        self.assertEqual(len(self.check(d, m, heard)), 1)
        self.assertTrue(any("checking" in line for line in heard), "believed the record without reading")

    def test_a_pin_that_changed_is_read_again(self):
        """The publisher cut the file again and the manifest asks for other bytes: what was believed about these bytes
        answers nothing about a different question, so they are read and measured against the new pin."""
        d, m = self.install()
        m = dict(m, sha256={self.NAME: "0" * 64})
        heard: list = []
        bad = self.check(d, m, heard)
        self.assertTrue(any("checking" in line for line in heard), "believed the record against a pin nobody asked")
        self.assertEqual(len(bad), 1)
        self.assertIn("000000000000…", bad[0])

    def test_no_field_of_the_identity_is_decorative(self):
        """One case per field a record is read on, presented the way a restored backup or a re-linked file presents it:
        the file answering to something other than what the record says about it. Each must cost a read - and a record
        written back true - rather than a pass. inode and device are in the list because they were earned that way, not
        because a test can move them by writing the file: DeepSeek's 1017 and 1214 n-gram tables are two files of one
        name and one size to the byte, and one folder's table arrived in the other's as a link."""
        fields = {"size": "st_size", "mtime_ns": "st_mtime_ns", "ctime_ns": "st_ctime_ns",
                  "inode": "st_ino", "device": "st_dev"}
        for field, stat_field in fields.items():
            d, m = self.install()
            book = json.loads((d / maya.VERIFIED).read_text(encoding="utf-8"))
            book[self.NAME][field] += 1
            (d / maya.VERIFIED).write_text(json.dumps(book), encoding="utf-8")
            heard: list = []
            self.assertEqual(self.check(d, m, heard), [], field)      # (the bytes are right; the read says so)
            self.assertTrue(any("checking" in line for line in heard), f"{field}: believed without reading")
            self.assertEqual(self.record(d)[field], getattr((d / self.NAME).stat(), stat_field), field)

    def test_a_record_of_older_bytes_is_not_inherited_by_a_new_file(self):
        """The shape of the false pass these fields were written for: another file's record, complete in every field it
        names, landing on a folder that now holds a file of the same name and the same length - DeepSeek's other table,
        hard-linked in. Nothing about it may be believed, and the bytes here are the wrong ones."""
        d, m = self.install()
        (d / self.NAME).write_bytes(b"another model's file, same length, wrong bytes!!!")
        os.utime(d / self.NAME, ns=(os.stat(d / self.NAME).st_atime_ns, self.record(d)["mtime_ns"]))
        heard: list = []
        self.assertEqual(len(self.check(d, m, heard)), 1)


class TheAmdContextCeiling(unittest.TestCase):
    """The 1214 pack on AMD is recommended no more context than has been measured, and a context that is asked for
    stays the user's, with a warning that says what it costs and how far it was measured. The 32 GiB card and 124 GB
    of RAM this route was validated on (rig-01): a stock install asks 3072 MiB there, and no start of this pack - at
    32768 or at 65536 - has left that much free on the layer card (PHASE7_FRESH_INSTALL_PLAN.md §16 and §18 measured
    2516-2729 MiB at 32768; PHASE8A_1214_LONG_CONTEXT.md §3 measured 2511.6 MiB at 65536, six starts). The 590-629
    MiB figures belong to starts at `--vram-reserve-mib 1024`, at 32768 and on both quants
    (DEEPSEEK_1214_EXL3_VALIDATION.md §12); the eight starts at 65536 with that reserve planned 966-986 MiB and
    printed three reserve warnings each (DEEPSEEK_1214_65K_VALIDATION.md §4, §6)."""

    VRAM, RAM = 32.0, 124.0

    def test_only_the_1214_pack_on_amd_has_a_ceiling(self):
        self.assertEqual(maya.ds4_context_ceiling("hip", "1214-maya-xs"), maya.DS4_HIP_SAFE_CONTEXT["1214-maya-xs"])
        for quant in ("exl3-2.9", "maya-xs", "maya-s", "gguf-iq3_s"):
            self.assertIsNone(maya.ds4_context_ceiling("hip", quant), quant)
        for backend in ("cuda", "metal", "intel", None):
            self.assertIsNone(maya.ds4_context_ceiling(backend, "1214-maya-xs"), backend)

    def test_the_recommendation_is_held_and_nothing_else_is(self):
        """What the memory's own arithmetic wants here is 262144; on AMD the setup takes 32768 because that is the
        longest the reserve was measured at, and every other backend, and this pack's EXL3 route, keep the number the
        memory says."""
        need = maya.ds4_memory_gb("1214-maya-xs")
        self.assertEqual(maya.ds4_recommended_context(self.VRAM, self.RAM, need, 1, 1), 262144)
        self.assertEqual(maya.ds4_setup_context(self.VRAM, self.RAM, need, 1, 1, "hip", "1214-maya-xs"), 32768)
        self.assertEqual(maya.ds4_setup_context(self.VRAM, self.RAM, need, 1, 1, "cuda", "1214-maya-xs"), 262144)
        self.assertEqual(maya.ds4_setup_context(self.VRAM, self.RAM, maya.ds4_memory_gb("exl3-2.9"), 1, 1,
                                                "hip", "exl3-2.9"), 65536)

    def setUp(self):
        self.models = Path(tempfile.mkdtemp()).resolve()
        self.shard = self.models / "DeepSeek-V4.1-Flash-1214-Maya-GGUF" / "Maya-XS" / "shard.gguf"
        self.shard.parent.mkdir(parents=True)
        self.shard.write_bytes(b"g")

    def context_the_setup_writes(self, pc: dict | None = None, **over) -> tuple[int, list, list]:
        """set_up_ds4 on the PC `pc` (default: the AMD card this route was measured on), with everything after the
        context decision standing in, and the context the config is handed plus what the setup said on the way.
        `choose` stands in for the menu's --yes answer (the longest offered), which is what a scripted install gets."""
        ctx, warns, oks = [], [], []
        pc = pc or {"backend": "hip", "gpus": [{"index": 0, "vram_gb": self.VRAM}]}
        with patch.object(maya, "check_pc", return_value=pc), \
                patch.object(maya, "mem_gb", return_value=(self.RAM, self.RAM)), \
                patch.object(maya, "choose", lambda title, intro, opts, default, yes, *x: default), \
                patch.object(maya, "preflight_download", return_value=True), \
                patch.object(maya, "tools_step", return_value=None), \
                patch.object(maya, "build_step", return_value={}), \
                patch.object(maya, "ds4_earlier", return_value=None), \
                patch.object(maya, "ds4_upgrade_from", return_value=None), \
                patch.object(maya, "ds4_shared_tables", return_value=None), \
                patch.object(maya, "ds4_model_step", return_value=[self.shard]), \
                patch.object(maya, "ds4_drafter_step", return_value=False), \
                patch.object(maya, "ds4_vision_step", return_value=False), \
                patch.object(maya, "ds4_pack_step", return_value=self.shard.parent / "maya-ds4"), \
                patch.object(maya, "write_config_ds4",
                             lambda *x, **k: ctx.append(x[4]) or self.models / "maya-ds4.json"), \
                patch.object(maya, "warn", lambda msg, hint=None: warns.append(msg)), \
                patch.object(maya, "ok", lambda *x: oks.append(" ".join(map(str, x)))), \
                patch.object(maya.CDS, "has_drafter", return_value=False):
            maya.set_up_ds4(args(ds4_quant="1214-maya-xs", backend="hip", models_dir=str(self.models), no_vision=True,
                                 yes=True, **over), {})
        return (ctx[0] if ctx else None), warns, oks

    def test_a_setup_with_no_saying_takes_the_measured_context(self):
        """--yes on the card whose reserve was measured: 32768, and the line the user reads says why that number and
        not the memory's 262144."""
        ctx, _, oks = self.context_the_setup_writes()
        self.assertEqual(ctx, 32768)
        self.assertTrue(any(o == "context: 32768 tokens (what this pack has been measured at on these AMD cards)"
                            for o in oks), oks)

    def test_a_context_asked_for_is_kept_and_named_as_costing_the_reserve(self):
        """The cap is on the recommendation, never on an instruction: --context 65536 goes into the config as 65536,
        and the setup says so - what the reserve costs at either context, what the longer context costs, the scope its
        measurement carries, and that the longer one is the user's call."""
        ctx, warns, oks = self.context_the_setup_writes(context=65536)
        self.assertEqual(ctx, 65536)
        said = " ".join(warns)
        self.assertIn(maya.context_label(65536), said)
        self.assertIn(maya.context_label(32768), said)
        self.assertIn("reserve", said)
        self.assertIn("Your context, your call", said)
        self.assertFalse(any("what this pack has been measured at" in o for o in oks))   # (that label is for the
        self.assertEqual([o for o in oks if o.startswith("context:")], ["context: 65536 tokens"])    # recommendation)
        for scope in ("GGUF", "ROCm 10.1", "R9700", "8060S", "3072 MiB reserve", "P2P off", "one conversation"):
            self.assertIn(scope, said, f"the 65536 warning does not scope itself: {scope}")
        self.assertIn("PHASE8A_1214_LONG_CONTEXT.md", said)

    def test_the_other_backends_ask_for_no_warning_of_a_reserve(self):
        """The same install on CUDA, same card memory, same request: 65536 as asked, and nothing said about a VRAM
        reserve, because nothing was measured there to cap it - the ceiling is a measurement of one pack on one
        backend, not a general nervousness about long contexts."""
        ctx, warns, oks = self.context_the_setup_writes(
            {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": self.VRAM}]}, context=65536)
        self.assertEqual(ctx, 65536)                                    # (kept, as everywhere: it was asked for)
        self.assertEqual([w for w in warns if "reserve" in w.lower()], [], warns)

    def test_every_capped_pack_has_a_measured_line_and_it_is_the_longer_one(self):
        """The warning a long --context gets turns on which side of `ds4_context_measured` it falls, so the two tables
        cannot drift: every pack with a recommendation cap has a measured line, never a shorter one, and the same
        pack-and-backend rule picks it (only the 1214 pack on AMD, exactly as the cap)."""
        self.assertEqual(set(maya.DS4_HIP_SAFE_CONTEXT), set(maya.DS4_HIP_MEASURED_CONTEXT))
        for quant, cap in maya.DS4_HIP_SAFE_CONTEXT.items():
            self.assertGreaterEqual(maya.DS4_HIP_MEASURED_CONTEXT[quant], cap, quant)
        self.assertEqual(maya.ds4_context_measured("hip", "1214-maya-xs"),
                         maya.DS4_HIP_MEASURED_CONTEXT["1214-maya-xs"])
        for quant in ("exl3", "1214-exl3", "maya-s", "gguf-q8"):
            self.assertIsNone(maya.ds4_context_measured("hip", quant), quant)
        for backend in ("cuda", "metal", "intel", None):
            self.assertIsNone(maya.ds4_context_measured(backend, "1214-maya-xs"), backend)

    def test_the_context_the_setup_takes_on_its_own_says_nothing_about_a_longer_one(self):
        """The recommendation itself is not a warning: --yes on this card takes 32768 and the setup says why it is
        that number, and says nothing about a reserve - there is nothing to warn about at what it measured."""
        ctx, warns, oks = self.context_the_setup_writes()
        self.assertEqual(ctx, maya.DS4_HIP_SAFE_CONTEXT["1214-maya-xs"])
        self.assertEqual([w for w in warns if "reserve" in w.lower()], [], warns)

    def test_a_context_inside_the_measured_line_is_not_called_unmeasured(self):
        """--context 65536 on the AMD pack: kept, and what it says is what was read - six starts to the top of that
        window - with its scope attached. It must not borrow the wording of the warning for a context nobody has run,
        and it must not charge the longer prompt's reading time to the bigger window: the window costs 4 MiB of the
        plan, the ~20 s belongs to a prompt twice as long (PHASE8A_1214_LONG_CONTEXT.md §5)."""
        ctx, warns, oks = self.context_the_setup_writes(context=65536)
        self.assertEqual(ctx, 65536)
        said = " ".join(warns)
        self.assertIn("kept, because you asked for it", said)
        self.assertIn(f"{maya.context_label(65536)} is what this pack has been read to", said)
        self.assertIn("4 MiB of the plan and 7 of 15744 experts off the layer card", said)
        self.assertIn("the prompt's own read", said)
        self.assertIn("2.0x the tokens in 1.8x the time", said)
        self.assertIn("not the bigger window spending", said)
        for never in ("has ever run", "unknown here", "not scaled up"):
            self.assertNotIn(never, said, f"the measured context borrowed the unmeasured warning: {never}")
        for reserve in ("2516-2729 MiB", "3072 asked", "1024 was asked", "2511.6 MiB"):
            self.assertIn(reserve, said, f"the reserve's figures are missing one: {reserve}")

    def test_a_context_past_the_measured_line_is_named_as_never_run(self):
        """--context 128K on the AMD pack: kept, because it was asked for, and called what it is - nothing has run
        this pack there, at any reserve, so what it spends is unknown rather than scaled up from 65536. The scoped
        measurement stays quoted at its own two windows, and none of it is offered as this context's cost."""
        over = next(c for c in maya.DS4_CONTEXTS if c > maya.DS4_HIP_MEASURED_CONTEXT["1214-maya-xs"])
        ctx, warns, oks = self.context_the_setup_writes(context=over)
        self.assertEqual(ctx, over)
        said = " ".join(warns)
        self.assertIn("kept, because you asked for it", said)
        self.assertIn("past anything this pack has ever run there", said)
        self.assertIn(f"Nothing measured at {maya.context_label(65536)} carries up to {maya.context_label(over)}",
                      said)
        self.assertIn("not scaled up", said)
        self.assertIn("Your context, your call", said)
        for scope in ("GGUF", "ROCm 10.1", "R9700", "8060S", "3072 MiB reserve", "P2P off", "one conversation"):
            self.assertIn(scope, said, f"the warning does not scope what it does know: {scope}")
        self.assertIn("PHASE8A_1214_LONG_CONTEXT.md", said)
        self.assertNotIn("has been read to", said)              # (the measured claim belongs to 65536, not here)
        self.assertEqual([o for o in oks if o.startswith("context:")],
                         [f"context: {over} tokens"])           # (no "measured at" label on an unmeasured one)

    def test_the_two_warnings_change_exactly_at_the_measured_context(self):
        """Every context the setup offers, through the same install: at or inside 65536 the cost is a measurement,
        above it nothing is. One step across the line is the only difference between the two wordings."""
        measured = maya.DS4_HIP_MEASURED_CONTEXT["1214-maya-xs"]
        for ctx in maya.DS4_CONTEXTS:
            if ctx <= maya.DS4_HIP_SAFE_CONTEXT["1214-maya-xs"]:
                continue                                        # (at or below the cap: the setup just takes it)
            _, warns, _ = self.context_the_setup_writes(context=ctx)
            said = " ".join(warns)
            self.assertTrue(said, ctx)
            self.assertEqual("has ever run" in said, ctx > measured,
                             f"context {ctx}: measured={ctx <= measured} warning={said[:120]}")
            self.assertEqual("has been read to" in said, ctx <= measured, f"context {ctx}")


class Gguf(unittest.TestCase):
    def test_q4_is_chosen_by_hand_not_listed(self):
        """v1.1.34: unsloth's UD-Q4_K_XL is not in the setup's list (maya.DS4_BY_HAND); --ds4-quant gguf-q4 takes it as
        before, and a PC that has it set up lists it as its default (a setup again, --yes included, keeps the model)."""
        self.assertEqual(maya.DS4_BY_HAND, ("gguf-q4",))
        self.assertIn("gguf-q4", maya.DS4_QUANTS)
        rows = []

        def pick(title, intro, opts, default, yes, *x):
            rows.extend(o[0] for o in opts)
            return default
        with patch.object(maya.S, "gpus", return_value=[{"arch": 86}]), patch.object(maya, "choose", pick), \
                patch.object(maya.S, "UI", None):
            self.assertNotEqual(maya.choose_ds4_quant(args(), {}), "gguf-q4")
            self.assertTrue(any(r.startswith("DeepSeek V4.1 · UD-Q8_K_XL (467 GB)") for r in rows), rows)
            self.assertFalse(any("UD-Q4_K_XL" in r for r in rows), rows)
            self.assertEqual(maya.DS4_DEFAULT_QUANT, "gguf-q8")                  # (the default stays a listed one)
            rows.clear()
            self.assertEqual(maya.choose_ds4_quant(args(), {"installer": {"ds4_quant": "gguf-q4"}}), "gguf-q4")
            self.assertTrue(any(r.startswith("DeepSeek V4.1 · UD-Q4_K_XL (459 GB)") for r in rows), rows)
            rows.clear()
            self.assertEqual(maya.choose_ds4_quant(args(ds4_quant="gguf-q4"), {}), "gguf-q4")   # (by hand: no menu)
            self.assertEqual(rows, [])
        m = maya.ds4_gguf_model("gguf-q4")
        self.assertEqual((m["format"], m["folder"]), ("ds4-gguf", "UD-Q4_K_XL"))   # (it downloads and packs as before)

    def test_manifest_and_urls(self):
        rev = re.compile(r"/resolve/[0-9a-f]{40}/")
        for q, gb in (("gguf-q8", 508.4), ("gguf-q4", 500.7)):
            m = maya.ds4_gguf_model(q)
            self.assertEqual((m["format"], m["folder"]), ("ds4-gguf", maya.DS4_QUANTS[q]))
            self.assertEqual(len(m["files"]), 9)
            for n, size in m["files"].items():
                self.assertNotIn("/", n)
                self.assertTrue(n.endswith(".gguf"))
                self.assertGreater(size, 0)
                self.assertRegex(m["sha256"][n], r"^[0-9a-f]{64}$")
            self.assertAlmostEqual(m["download_gb"], gb, delta=0.5)
            u = maya.file_url(m, sorted(m["files"])[0])
            self.assertTrue(u.startswith("https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/"))
            self.assertRegex(u, rev)
            self.assertIn("/%s/" % maya.DS4_QUANTS[q], u)

    def test_ud_quants(self):
        """unsloth's smaller UD quants (its re-upload of 2026-10-28): each pinned to that revision with every shard's size
        and sha256; the VRAM + RAM that hold one are its files but the last shard (the Engram tables, read from the
        SSD); chosen by hand, as UD-Q4_K_XL - not in the setup's list unless installed; shown under unsloth's names."""
        want = {"gguf-iq1_s": (5, 233.0, 123), "gguf-iq1_m": (5, 250.4, 140), "gguf-iq2_xxs": (6, 300.5, 166),
                "gguf-q2_k_xl": (7, 334.8, 200), "gguf-iq3_xxs": (7, 394.7, 234), "gguf-iq3_s": (8, 423.6, 263),
                "gguf-q3_k_xl": (8, 485.1, 283)}
        self.assertEqual(sorted(maya.DS4_UD), sorted(want))
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        for q, (n, gb, mem) in want.items():
            m = maya.ds4_gguf_model(q)
            self.assertEqual((m["format"], m["folder"], len(m["files"])), ("ds4-gguf", maya.DS4_QUANTS[q], n))
            self.assertEqual(m["revision"], "8a6ec9cf118e785a362ea94ee123c61c70553be6")
            self.assertTrue(all(re.match(r"^[0-9a-f]{64}$", s) for s in m["sha256"].values()))
            self.assertAlmostEqual(m["download_gb"], gb, delta=0.1)
            e = man["quants"][maya.DS4_QUANTS[q]]
            self.assertEqual(e["bytes"], sum(v[0] for v in e["files"].values()))
            self.assertRegex(e["table"], r"-%05d-of-%05d\.gguf$" % (n, n))   # (the tables: the last shard)
            self.assertEqual(maya.ds4_memory_gb(q), mem)
            self.assertIn("/resolve/8a6ec9cf118e785a362ea94ee123c61c70553be6/%s/" % maya.DS4_QUANTS[q],
                          maya.file_url(m, sorted(m["files"])[0]))
            self.assertEqual(maya.Q.shown("deepseek", q), "DeepSeek V4.1 · " + maya.DS4_QUANTS[q])
        rows = []

        def pick(title, intro, opts, default, yes, *x):
            rows.extend(o[0] for o in opts)
            return default
        with patch.object(maya.S, "gpus", return_value=[{"arch": 86}]), patch.object(maya, "choose", pick), \
                patch.object(maya.S, "UI", None):
            maya.choose_ds4_quant(args(), {})
            self.assertFalse(any(x in r for r in rows for x in ("UD-IQ1_S", "UD-IQ2", "UD-IQ3_XXS", "UD-Q2", "UD-Q3")), rows)
            self.assertEqual(sum("UD-IQ3_S" in r for r in rows), 1)   # (UD-IQ3_S and UD-IQ1_M: the listed ones)
            self.assertEqual(sum("UD-IQ1_M" in r for r in rows), 1)
            rows.clear()
            self.assertEqual(maya.choose_ds4_quant(args(), {"installer": {"ds4_quant": "gguf-iq1_s"}}), "gguf-iq1_s")
            self.assertTrue(any(r.startswith("DeepSeek V4.1 · UD-IQ1_S (284 GB)") for r in rows), rows)
            rows.clear()
            self.assertEqual(maya.choose_ds4_quant(args(ds4_quant="gguf-iq2_xxs"), {}), "gguf-iq2_xxs")
            self.assertEqual(rows, [])

    def test_iq1_m_listed(self):
        """UD-IQ1_M is a listed choice before UD-IQ3_S, on its own facts (no comparison with Maya-XS)."""
        rows = []

        def pick(title, intro, opts, default, yes, *x):
            rows.extend((o[0], o[2]) for o in opts)
            return default
        pub = lambda k: k in ("maya-s", "maya-xs")  # noqa: E731
        with patch.object(maya.S, "gpus", return_value=[{"arch": 86}]), patch.object(maya, "choose", pick), \
                patch.object(maya.S, "UI", None), patch.object(maya, "ds4_maya_published", pub):
            maya.choose_ds4_quant(args(), {})
        names = [r[0] for r in rows]
        i = next(j for j, n in enumerate(names) if "UD-IQ1_M" in n)
        self.assertIn("UD-IQ3_S", names[i + 1])
        self.assertIn("(301 GB)", names[i])
        for part in ("KLD 0.198", "90.3%", "140 GB", "110 GB", "150 GB"):
            self.assertIn(part, rows[i][1])
        self.assertNotIn("better", rows[i][1])


    def test_iq3_s_listed(self):
        """UD-IQ3_S is a listed choice, between Maya-S and the Q8, with its quality and the memory it wants; the other six
        UD quants stay by hand."""
        rows = []

        def pick(title, intro, opts, default, yes, *x):
            rows.extend((o[0], o[2]) for o in opts)
            return default
        with patch.object(maya.S, "gpus", return_value=[{"arch": 86}]), patch.object(maya, "choose", pick), \
                patch.object(maya.S, "UI", None), patch.object(maya, "ds4_maya_published", lambda k: k == "maya-s"):
            maya.choose_ds4_quant(args(), {})
        names = [r[0] for r in rows]
        i = next(j for j, n in enumerate(names) if "UD-IQ3_S" in n)
        self.assertTrue(names[0].startswith("DeepSeek V4.1 · Maya-S"))
        self.assertIn("UD-Q8_K_XL", names[i + 1])
        self.assertIn("(424 GB)", names[i])
        for part in ("KLD 0.061 vs Q8's 0.047", "Maya-S 0.119", "262 GB", "161 GB", "270 GB or more"):
            self.assertIn(part, rows[i][1])
        self.assertEqual(maya.ds4_memory_gb("gguf-iq3_s"), 263)

    def test_free_space_per_disk(self):
        """A shard that is a link to another disk is counted against that disk, not the model folder's."""
        m = {"about": "x", "repo": "r", "folder": "f", "revision": "v", "download_gb": 30.0,
             "files": {"a.gguf": int(10e9), "b.gguf": int(20e9)}, "sha256": {"a.gguf": "0", "b.gguf": "0"}}
        root = Path(tempfile.mkdtemp())
        d, other = root / "m", root / "other"
        d.mkdir()
        other.mkdir()
        (d / "b.gguf").symlink_to(other / "b.gguf")
        shards = [d / "a.gguf", d / "b.gguf"]
        #  the disks are named by canonical path, both here and in the two lookups below. linked_downloads follows a
        # shard's link with os.path.realpath - that is the whole of what it does - so the folder it reports is the
        # canonical one, and on macOS mkdtemp hands out folders under /var, a link to /private/var: two spellings of one
        # folder, which read as two disks. Asked either way, the question is the same - which disk a linked shard is
        # charged to - and on Linux, where the spellings already agree, nothing here changes.
        d, other = d.resolve(), other.resolve()
        disks = {str(d): 1, str(other): 2}
        free = {1: 15e9, 2: 100e9}

        def usage(p):
            return SimpleNamespace(free=free[disks[str(maya.existing(Path(p)).resolve())]])
        with patch.object(maya, "disk_of", lambda p: disks[str(Path(p).resolve())]), \
                patch.object(maya.shutil, "disk_usage", usage), patch.object(maya, "say", lambda *a: None), \
                patch.object(maya, "hf_token", return_value="t"), patch.object(maya, "ask", return_value="n"), \
                patch.object(maya, "rotational", return_value=False):
            self.assertEqual(maya.linked_downloads(m, d, shards), {str(other): (100.0, 20.0)})
            # 30 GB do not fit the folder's 15 GB free, but only 10 GB land there (20 GB go to the other disk's 100)
            self.assertFalse(maya.offer_download(args(download_model=False), "x", d, shards, m))
            free[2] = 21e9
            with self.assertRaises(SystemExit):            # (20 + 3 GB wanted on the other disk, 21 free)
                maya.offer_download(args(download_model=False), "x", d, shards, m)
            free.update({1: 11e9, 2: 100e9})
            with self.assertRaises(SystemExit):            # (10 + 3 GB wanted in the folder, 11 free)
                maya.offer_download(args(download_model=False), "x", d, shards, m)

    def _tables(self):
        """Small stand-ins for the table files, and the manifest that names them."""
        models = Path(tempfile.mkdtemp()) / "models"
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        pair = man["abliterated"]["engram"]["from"]["Maya-XS"]

        def mk(path, data):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            return [len(data), hashlib.sha256(data).hexdigest()]
        return models, man, pair, man["quants"]["UD-IQ3_S"]["table"], mk

    def test_shared_tables_unsloth_after_maya(self):
        """UD-IQ3_S set up where Maya's Q6_K pair is whole (size and sha256): its table shard is left out and the pair is
        read, linked (one copy); a damaged pair, or another UD quant, shares nothing."""
        models, man, pair, table, mk = self._tables()
        src = models / "DeepSeek-V4.1-Flash-1017-Maya-GGUF" / "Maya-XS"
        for n in pair:
            man["maya"]["quants"]["Maya-XS"]["tables"][n] = mk(src / Path(n).name, Path(n).name.encode() * 3)
        d = models / "DeepSeek-V4.1-Flash-1017-GGUF" / "UD-IQ3_S"
        d.mkdir(parents=True)
        real = maya.read_json
        full = maya.ds4_gguf_model("gguf-iq3_s")
        said = []
        with patch.object(maya, "read_json", lambda p: man if Path(p) == maya.DS4_GGUF_MANIFEST else real(p)), \
                patch.object(maya, "say", lambda *a: said.append(" ".join(map(str, a)))), \
                patch.object(maya, "ok", lambda *a: None):
            plan = maya.ds4_shared_tables("gguf-iq3_s", d, models, full)
            self.assertEqual(sum("are the same bytes" in x for x in said), 1)         # (told once, before the sha256 reads)
            self.assertEqual(plan["without"], [Path(table).name])
            self.assertNotIn(Path(table).name, plan["model"]["files"])
            self.assertEqual(len(plan["model"]["files"]), len(full["files"]) - 1)
            self.assertAlmostEqual(plan["model"]["download_gb"], full["download_gb"] - 161.28, delta=0.05)
            e = maya.ds4_share_step(plan)
            self.assertEqual(e, d.parent / "Engram-Q6_K")
            for n in pair:
                self.assertEqual((e / Path(n).name).stat().st_ino, (src / Path(n).name).stat().st_ino)
            self.assertIsNone(maya.ds4_shared_tables("gguf-iq3_xxs", d, models, maya.ds4_gguf_model("gguf-iq3_xxs")))
            (src / Path(pair[0]).name).write_bytes(b"damaged")                    # (the pair no longer matches)
            for x in e.iterdir():
                x.unlink()
            self.assertIsNone(maya.ds4_shared_tables("gguf-iq3_s", d, models, full))

    def test_shared_tables_maya_after_unsloth(self):
        """Maya-S set up where UD-IQ3_S's table shard is whole (size and sha256): its pair of shards is left out and
        unsloth's shard is read; its own pair there already, or unsloth's shard damaged: nothing to share."""
        models, man, _, table, mk = self._tables()
        pair = man["abliterated"]["engram"]["from"]["Maya-S"]
        ud = models / "DeepSeek-V4.1-Flash-1017-GGUF" / "UD-IQ3_S" / Path(table).name
        man["quants"]["UD-IQ3_S"]["files"][table] = mk(ud, b"unsloth table")
        d = models / "DeepSeek-V4.1-Flash-1017-Maya-GGUF" / "Maya-S"
        d.mkdir(parents=True)
        real = maya.read_json
        full = maya.ds4_gguf_model("maya-s")
        with patch.object(maya, "read_json", lambda p: man if Path(p) == maya.DS4_GGUF_MANIFEST else real(p)), \
                patch.object(maya, "say", lambda *a: None), patch.object(maya, "ok", lambda *a: None):
            plan = maya.ds4_shared_tables("maya-s", d, models, full)
            self.assertEqual(plan["without"], [Path(n).name for n in pair])
            self.assertEqual(len(plan["model"]["files"]), len(full["files"]) - 2)
            self.assertEqual(list(plan["src"]), [ud.name])
            e = maya.ds4_share_step(plan)
            self.assertEqual(e, d.parent / "Engram-UD-Q6_K")
            self.assertEqual([x.name for x in e.glob("*.gguf")], [ud.name])
            self.assertEqual((e / ud.name).stat().st_ino, ud.stat().st_ino)
            ud.write_bytes(b"x")
            self.assertIsNone(maya.ds4_shared_tables("maya-s", d, models, full))     # (unsloth's shard damaged)
            ud.write_bytes(b"unsloth table")
            for n in pair:                                                              # (Maya's own pair is there)
                man["maya"]["quants"]["Maya-S"]["files"][n] = mk(d / Path(n).name, b"mine" + n.encode())
            self.assertIsNone(maya.ds4_shared_tables("maya-s", d, models, maya.ds4_gguf_model("maya-s")))

    def test_shared_tables_maya_s_after_maya_xs(self):
        """#776: Maya-S set up where Maya-XS's Q6_K pair is whole (or in Engram-Q6_K) does not download its own pair: it is
        left out and the XS pair is read, linked; a damaged XS pair shares nothing."""
        models, man, xs, _, mk = self._tables()
        spair = man["abliterated"]["engram"]["from"]["Maya-S"]
        src = models / "DeepSeek-V4.1-Flash-1017-Maya-GGUF" / "Maya-XS"
        for n in xs:
            man["maya"]["quants"]["Maya-XS"]["tables"][n] = mk(src / Path(n).name, Path(n).name.encode() * 3)
        d = models / "DeepSeek-V4.1-Flash-1017-Maya-GGUF" / "Maya-S"
        d.mkdir(parents=True)
        real = maya.read_json
        full = maya.ds4_gguf_model("maya-s")
        with patch.object(maya, "read_json", lambda p: man if Path(p) == maya.DS4_GGUF_MANIFEST else real(p)), \
                patch.object(maya, "say", lambda *a: None), patch.object(maya, "ok", lambda *a: None):
            plan = maya.ds4_shared_tables("maya-s", d, models, full)
            self.assertEqual(plan["without"], [Path(n).name for n in spair])
            self.assertEqual(len(plan["model"]["files"]), len(full["files"]) - 2)
            e = maya.ds4_share_step(plan)
            self.assertEqual(e, d.parent / "Engram-Q6_K")
            for n in xs:
                self.assertEqual((e / Path(n).name).stat().st_ino, (src / Path(n).name).stat().st_ino)
            shutil.rmtree(src.parent / "Maya-XS")             # (only the shared copy is left: still found)
            self.assertIsNotNone(maya.ds4_shared_tables("maya-s", d, models, full))
            (e / Path(xs[0]).name).write_bytes(b"damaged")
            self.assertIsNone(maya.ds4_shared_tables("maya-s", d, models, full))

    def test_every_quant_takes_maya_tables(self):
        """Every unsloth GGUF names its table-only shard (left out: Maya's Q6_K tables are read), Maya-XS's tables are the
        pair beside its model shards, and its model shards are all the quant downloads itself."""
        for k in ("gguf-q8", "gguf-q4") + maya.DS4_UD:
            t = maya.ds4_own_table(k)
            self.assertTrue(t and t.endswith(".gguf"), k)
            self.assertIn(t, maya.ds4_gguf_model(k)["files"])
            self.assertEqual(maya.ds4_trim_files(maya.ds4_gguf_model(k), [t])["files"].keys() & {t}, set())
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        names = man["abliterated"]["engram"]["from"]["Maya-XS"]
        self.assertTrue(set(names) <= set(maya.ds4_tier_files(man["maya"], "Maya-XS")))
        self.assertFalse(any(Path(n).name in maya.ds4_gguf_model("maya-xs")["files"] for n in names))

    def test_share_file_fallbacks(self):
        """The one copy: a hard link, else a symbolic link, else a copy (with room for it); a file there already stays."""
        root = Path(tempfile.mkdtemp())
        src = root / "s" / "t.gguf"
        src.parent.mkdir()
        src.write_bytes(b"0123456789")
        with patch.object(maya, "fail", side_effect=SystemExit):
            self.assertEqual(maya.share_file(src, root / "a" / "t.gguf"), "hard link")
            self.assertEqual(maya.share_file(src, root / "a" / "t.gguf"), "there")
            with patch.object(maya.os, "link", side_effect=OSError):
                self.assertEqual(maya.share_file(src, root / "b" / "t.gguf"), "symbolic link")
                with patch.object(maya.os, "symlink", side_effect=OSError):
                    self.assertEqual(maya.share_file(src, root / "c" / "t.gguf"), "copy")
                    self.assertEqual((root / "c" / "t.gguf").read_bytes(), b"0123456789")
                    with patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=1e9)), \
                            self.assertRaises(SystemExit):
                        maya.share_file(src, root / "d" / "t.gguf")

    def test_q8_q4_on_the_current_revision_unchanged(self):
        """UD-Q8_K_XL and UD-Q4_K_XL are pinned to the same revision as the other UD quants (8a6ec9cf); every file's
        name, size and sha256 is the one pinned before at c991b28e (checked against the Hub), and a folder that holds
        them whole is valid under either revision - an install made earlier downloads nothing again."""
        want = {"gguf-q8": "530007912f9637438fff4e34791c9a792ae2436b5a16913f5837e6e63e356573",
                "gguf-q4": "f339e525a29bd127db40eddb2d215a7d7d1ce10fdc8793eb90c20d4821b8f299"}
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        for q, digest in want.items():
            m = maya.ds4_gguf_model(q)
            self.assertEqual(m["revision"], "8a6ec9cf118e785a362ea94ee123c61c70553be6")
            files = man["quants"][maya.DS4_QUANTS[q]]["files"]
            self.assertEqual(hashlib.sha256("\n".join("%s %d %s" % (k, v[0], v[1]) for k, v in sorted(files.items()))
                                            .encode()).hexdigest(), digest)
            tmp = Path(tempfile.mkdtemp())
            d = tmp / maya.DS4_QUANTS[q]
            d.mkdir()
            small = json.loads(json.dumps(man))
            for i, k in enumerate(sorted(small["quants"][maya.DS4_QUANTS[q]]["files"])):
                small["quants"][maya.DS4_QUANTS[q]]["files"][k][0] = i + 1
            for rev in ("c991b28e7c109eed10a55075ddb46f830b5b3059", "8a6ec9cf118e785a362ea94ee123c61c70553be6"):
                small["revision"] = rev                       # (the folder was filled under the old revision)
                p = tmp / "download_gguf.json"
                p.write_text(json.dumps(small), encoding="utf-8")
                with patch.object(maya, "DS4_GGUF_MANIFEST", p):
                    mm = maya.ds4_gguf_model(q)
                    self.assertEqual(mm["revision"], rev)
                    for i, n in enumerate(sorted(mm["files"])):
                        (d / n).write_bytes(b"x" * (i + 1))
                    self.assertEqual([n for n in mm["files"] if maya.file_incomplete(mm, d / n)], [])
                    self.assertIsNone(maya.ds4_earlier(mm, d))

    def test_earlier_layout_pinned(self):
        """unsloth's layout before its 2026-10-19 re-shard: 10 shards at dc788bdb, each with its size and sha256."""
        for q, gb in (("gguf-q8", 508.4), ("gguf-q4", 500.7)):
            m = maya.ds4_gguf_model(q)
            (e,) = m["earlier"]
            self.assertEqual(e["revision"], "dc788bdb683b0af7a6e5315a7d98e9d082faf5e5")
            self.assertEqual(sorted(e["files"]), ["DeepSeek-V4.1-Flash-1017-%s-%05d-of-00010.gguf" %
                                                  (maya.DS4_QUANTS[q], i) for i in range(1, 11)])
            self.assertTrue(all(re.match(r"^[0-9a-f]{64}$", s) for s in e["sha256"].values()))
            self.assertAlmostEqual(e["download_gb"], gb, delta=0.5)
            self.assertEqual((e["folder"], e["engram"]), (maya.DS4_QUANTS[q], []))

    def test_earlier_layout_used_when_whole(self):
        """A folder that holds unsloth's earlier layout whole is used as it is (nothing downloaded again); not whole,
        or the current layout whole: the current one."""
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        q8 = man["quants"]["UD-Q8_K_XL"]
        for files in [q8["files"]] + [e["files"] for e in q8["earlier"]]:
            for i, k in enumerate(sorted(files)):
                files[k][0] = i + 1
        tmp = Path(tempfile.mkdtemp())
        p = tmp / "download_gguf.json"
        p.write_text(json.dumps(man), encoding="utf-8")
        d = tmp / "UD-Q8_K_XL"
        d.mkdir()
        with patch.object(maya, "DS4_GGUF_MANIFEST", p):
            m = maya.ds4_gguf_model("gguf-q8")
            self.assertIsNone(maya.ds4_earlier(m, d))  # (nothing there: the current layout is downloaded)
            old = sorted(m["earlier"][0]["files"])
            for i, n in enumerate(old):
                (d / n).write_bytes(b"x" * (i + 1))
            e = maya.ds4_earlier(m, d)
            self.assertEqual((sorted(e["files"]), e["revision"], e["engram"], e["layout"]),
                             (old, "dc788bdb683b0af7a6e5315a7d98e9d082faf5e5", None, "earlier"))
            (d / old[-1]).write_bytes(b"x")            # (one cut short)
            self.assertIsNone(maya.ds4_earlier(m, d))
            (d / old[-1]).write_bytes(b"x" * len(old))
            for i, n in enumerate(sorted(m["files"])):   # (the current layout too, whole: that one)
                (d / n).write_bytes(b"x" * (i + 1))
            self.assertIsNone(maya.ds4_earlier(m, d))
            warned = []
            with patch.object(maya, "warn", warned.append):
                maya.ds4_unused(m, d)
            self.assertIn("10 files of an earlier layout of the model, not used", warned[0])

    def _small_manifest(self):
        """The real manifest with every Maya file's size shrunk to a few bytes (sizes differ per file), patched in."""
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        n = 0
        for q in man["maya"]["quants"].values():
            for files in ([q.get("files") or {}, q.get("tables") or {}] + [e["files"] for e in q.get("earlier") or []]
                          + [s for e in q.get("earlier") or [] for s in e.get("engram") or []]):
                for k in sorted(files):
                    n += 1
                    files[k][0] = n
        tmp = Path(tempfile.mkdtemp())
        p = tmp / "download_gguf.json"
        p.write_text(json.dumps(man), encoding="utf-8")
        d = tmp / "Maya-XS"
        d.mkdir()
        return p, d

    def _fill(self, d, files):
        for n, v in files.items():
            (d / n).write_bytes(b"x" * v)

    def test_maya_xs_v1_is_upgraded_to_v2(self):
        """Maya-XS v1 whole: not used as it is - v2's 3 model shards are the download, the table shards 4-5 are kept
        (not re-downloaded), and the old model shards 1-3 of 00005 go only once v2 is whole."""
        p, d = self._small_manifest()
        with patch.object(maya, "DS4_GGUF_MANIFEST", p):
            m = maya.ds4_gguf_model("maya-xs")
            (e,) = m["earlier"]
            self.assertTrue(e["upgrade"])
            self.assertEqual(len(m["files"]), 3)
            self.assertTrue(all("-v2-" in n and n.endswith("-of-00003.gguf") for n in m["files"]))
            self.assertEqual(sorted(m["tables"]), sorted(n for n in e["files"] if n.endswith(("4-of-00005.gguf", "5-of-00005.gguf"))))
            self._fill(d, e["files"])                          # the old layout, whole
            self.assertIsNone(maya.ds4_earlier(m, d))          # (not "used as it is")
            self.assertIs(maya.ds4_upgrade_from(m, d)["revision"] == e["revision"] and True, True)
            # the user is asked first: --yes keeps the current version (no large download nobody asked for)
            with patch.object(maya, "say", lambda *a: None):
                self.assertFalse(maya.ds4_upgrade_wanted(SimpleNamespace(yes=True), m, d))
            with patch.object(maya, "choose", lambda *a, **k: 0):
                self.assertTrue(maya.ds4_upgrade_wanted(SimpleNamespace(yes=False), m, d))
            said = []
            with patch.object(maya, "say", said.append):
                maya.ds4_upgrade_note(m, d)
            self.assertEqual(len(said), 1)
            self.assertIn("Updating Maya-XS", said[0])
            self.assertIn("3 model files", said[0])
            # the v2 shards are not there yet: nothing is deleted
            self.assertEqual(maya.ds4_upgrade_drop(e, m, d), [])
            self.assertTrue(all((d / n).exists() for n in e["files"]))
            self._fill(d, m["files"])                          # v2 whole
            with patch.object(maya, "ok", lambda *a: None):
                gone = maya.ds4_upgrade_drop(e, m, d)
            self.assertEqual(sorted(gone), sorted(n for n in e["files"] if n not in m["tables"]))
            self.assertEqual(len(gone), 3)
            self.assertTrue(all((d / n).exists() for n in m["tables"] + list(m["files"])))
            self.assertFalse(any((d / n).exists() for n in gone))
            self.assertIsNone(maya.ds4_upgrade_from(m, d))     # (v2 whole: nothing to upgrade)
            self.assertIsNone(maya.ds4_earlier(m, d))

    def dupes(self, root: Path, left: bytes, right: bytes) -> tuple:
        """Maya-XS's folder with its old table shards (left), the shared Engram-Q6_K folder the v2 pack reads (right),
        and that pack; each folder records the files it holds as the digest its own bytes have."""
        import os
        d, e, pack = root / "Maya-XS", root / "Engram-Q6_K", root / "Maya-XS" / "maya-ds4"
        for x in (d, e, pack):
            x.mkdir(parents=True, exist_ok=True)
        names = ["T-00004-of-00005.gguf", "T-00005-of-00005.gguf"]
        for n in names:
            (d / n).write_bytes(left)
            (e / n).write_bytes(right)
        (pack / "tensors.txt").write_text("file 0 V2-00001-of-00003.gguf\n" + "".join(
            f"file {i + 1} ../Engram-Q6_K/{n}\n" for i, n in enumerate(names)), encoding="utf-8")
        for where, what in ((d, left), (e, right)):     # (records as the setup writes them, of these very bytes)
            for n in names:
                maya.remember_verified(where / n, hashlib.sha256(what).hexdigest())
        return d, e, names

    def test_table_dupes_share_one_copy(self):
        """#777: Maya-XS v1's table shards left in its folder beside the shared Engram-Q6_K copy the v2 pack reads: a
        hard link replaces the old copy when both were checked; an unchecked or different one is left alone."""
        import os, tempfile
        with tempfile.TemporaryDirectory() as t:
            d, e, names = self.dupes(Path(t), b"x" * 64, b"x" * 64)
            (d / maya.VERIFIED).write_text(json.dumps({        # (the second old copy never checked: kept)
                n: json.loads((d / maya.VERIFIED).read_text())[n] for n in names[:1]}), encoding="utf-8")
            with patch.object(maya, "ok", lambda *a: None), patch.object(maya, "warn", lambda *a: None):
                got = maya.ds4_table_dupes(d.parent / "Maya-XS" / "maya-ds4", d)
            self.assertEqual(got, names[:1])
            self.assertTrue(os.path.samefile(d / names[0], e / names[0]))
            self.assertFalse(os.path.samefile(d / names[1], e / names[1]))
            self.assertTrue((e / names[0]).is_file() and (d / names[0]).is_file())
            with patch.object(maya, "ok", lambda *a: None):
                self.assertEqual(maya.ds4_table_dupes(d.parent / "Maya-XS" / "maya-ds4", d), [])  # (one copy already)

    def test_a_dupe_whose_record_names_no_file_is_not_linked(self):
        """v1.2.19's record - the digest with its size and modification time, nothing naming the file it was taken of -
        is no promise that these bytes were checked, so #777's link is not made and both copies stay: the disk back is
        worth less here than a link made on a record another file could take over (the 1017 and 1214 n-gram tables
        again: one name, one size, other bytes).  The next setup reads them once, records them anew, and the copy goes
        then."""
        import os, tempfile
        with tempfile.TemporaryDirectory() as t:
            d, e, names = self.dupes(Path(t), b"x" * 64, b"x" * 64)
            for where in (d, e):                        # (the same digests, stripped of the file they name)
                book = json.loads((where / maya.VERIFIED).read_text())
                (where / maya.VERIFIED).write_text(json.dumps({n: {k: v for k, v in book[n].items()
                    if k in ("size", "mtime_ns", "sha256")} for n in names}), encoding="utf-8")
            with patch.object(maya, "ok", lambda *a: None), patch.object(maya, "warn", lambda *a: None):
                self.assertEqual(maya.ds4_table_dupes(d.parent / "Maya-XS" / "maya-ds4", d), [])
            for n in names:
                self.assertFalse(os.path.samefile(d / n, e / n))
                self.assertEqual((d / n).read_bytes(), b"x" * 64)

    def test_a_dupe_of_other_bytes_is_not_linked(self):
        """Two files of one name and the same length, each folder's record binding its own digest: they were never
        checked as one file, so the second copy stays.  This is the DeepSeek case exactly - the 1017 and the 1214 n-gram
        tables are the same size to the byte, 101,535,150,936 and 101,537,926,640 - and linking on the name and the size
        gave a model the other model's tables."""
        import os, tempfile
        with tempfile.TemporaryDirectory() as t:
            d, e, names = self.dupes(Path(t), b"x" * 64, b"y" * 64)
            with patch.object(maya, "ok", lambda *a: None), patch.object(maya, "warn", lambda *a: None):
                self.assertEqual(maya.ds4_table_dupes(d.parent / "Maya-XS" / "maya-ds4", d), [])
            for n in names:
                self.assertFalse(os.path.samefile(d / n, e / n))
                self.assertEqual((d / n).read_bytes(), b"x" * 64)      # (both copies as they were)
                self.assertEqual((e / n).read_bytes(), b"y" * 64)

    def test_maya_xs_interrupted_upgrade_keeps_the_old_shards(self):
        """A v2 download cut short (one shard partial) leaves the old Maya-XS whole and in use; the upgrade resumes."""
        p, d = self._small_manifest()
        with patch.object(maya, "DS4_GGUF_MANIFEST", p):
            m = maya.ds4_gguf_model("maya-xs")
            (e,) = m["earlier"]
            self._fill(d, e["files"])
            names = sorted(m["files"])
            self._fill(d, {n: m["files"][n] for n in names[:2]})
            (d / names[2]).write_bytes(b"x")                   # cut short
            self.assertEqual(maya.ds4_upgrade_drop(e, m, d), [])
            self.assertTrue(all((d / n).exists() for n in e["files"]))
            self.assertIsNotNone(maya.ds4_upgrade_from(m, d))  # (still the old layout: the upgrade goes on)

    def test_other_earlier_layouts_unchanged(self):
        """Layouts without "upgrade" (Maya-S's v1.1.16, unsloth's re-shard) keep ds4_earlier's behaviour: used as they
        are, never an upgrade."""
        p, d = self._small_manifest()
        with patch.object(maya, "DS4_GGUF_MANIFEST", p):
            man = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual([e.get("upgrade") for q, v in man["maya"]["quants"].items() for e in v.get("earlier") or []],
                             [None, True])
            m = maya.ds4_gguf_model("maya-s")
            (e,) = m["earlier"]
            self.assertFalse(e["upgrade"])
            ds = d.parent / "Maya-S"
            ds.mkdir()
            self._fill(ds, e["files"])
            for s in e["engram"][:1]:
                eg = d.parent / "Engram"
                eg.mkdir()
                self._fill(eg, s["files"])
            got = maya.ds4_earlier(m, ds)
            self.assertEqual((sorted(got["files"]), got["layout"]), (sorted(e["files"]), "earlier"))
            self.assertIsNone(maya.ds4_upgrade_from(m, ds))
            for quant in ("gguf-q8", "gguf-q4"):
                um = maya.ds4_gguf_model(quant)
                self.assertFalse(any(x["upgrade"] for x in um["earlier"]))

    def test_gguf_config_with_the_vision_tower(self):
        pc = {"gpus": [{"index": 0}]}
        d = Path(tempfile.mkdtemp())
        (d / "maya-ds4").mkdir()
        (d / "maya-ds4" / "ds4.txt").write_text("hidden_size 4096\nvision.num_hidden_layers 32\nimage_token_id 1\n")
        quiet = [patch.object(maya, "ROOT", d), patch.object(maya, "say", lambda *a: None),
                 patch.object(maya, "ok", lambda *a: None), patch.object(maya, "step", lambda *a: None)]
        for q in quiet:
            q.start()
        try:
            for a, vision, off in ((args(), None, False), (args(), False, True), (args(no_vision=True), True, True)):
                p = maya.write_config_ds4(a, pc, {}, d / "maya-ds4", 65536, Path("/models"), d, "gguf-q8", vision)
                self.assertEqual("--vision" in json.loads(p.read_text())["args"], off, (a, vision))
        finally:
            for q in quiet:
                q.stop()

    def test_choice_and_folder(self):
        with patch.object(maya, "say", lambda *a: None), patch.object(maya.S, "UI", None), \
                patch.object(maya.S, "gpus", return_value=[{"arch": 86}]):   # (EXL3 offered: an RTX 30)
            self.assertEqual(maya.choose_ds4_quant(args(ds4_quant="gguf-q4"), {}), "gguf-q4")
            self.assertEqual(maya.choose_ds4_quant(args(ds4_quant=None), {"installer": {"ds4_quant": "exl3"}}), "exl3")
            with patch.object(maya, "mem_gb", return_value=(512.0, 500.0)):   # (a PC that holds it: Maya-S)
                self.assertEqual(maya.choose_ds4_quant(args(ds4_quant=None), {}), "maya-s")   # (published: the default)
        self.assertEqual(maya.ds4_dir(args(), Path("/models"), {}, "gguf-q8"),
                         Path("/models") / "DeepSeek-V4.1-Flash-1017-GGUF" / "UD-Q8_K_XL")
        self.assertEqual(maya.ds4_dir(args(), Path("/models"), {}, "exl3"), Path("/models") / maya.DS4)


class Abliterated(unittest.TestCase):
    """orcarouter's abliterated model as GGUFs (--ds4-quant abliterated-128g / abliterated-256g, abliterated: the one this
    PC holds): both versions pinned in download_gguf.json at one revision, each in
    <models>/DeepSeek-V4.1-Flash-1017-abliterated-GGUF/<version>, served under a name of its own; each one's shard 2 (the
    n-gram table alone) listed but never fetched - Maya's Q6_K tables are read instead; the repo is gated, so the
    download sends the user's Hugging Face token (never on a command line)."""
    REPO = "orcarouter/DeepSeek-V4.1-Flash-1017-abliterated-GGUF"

    def test_manifest_and_urls(self):
        rev = maya.read_json(maya.DS4_GGUF_MANIFEST)["abliterated"]["revision"]
        self.assertTrue(rev.startswith("349470a09c1f"))
        for q, n, gb in (("abliterated-128g", 5, 113.98), ("abliterated-256g", 7, 235.78)):
            m = maya.ds4_gguf_model(q)
            v = maya.DS4_QUANTS[q]
            name = "DeepSeek-V4.1-Flash-1017-abliterated-%s-%%05d-of-%05d.gguf" % (v, n)
            self.assertEqual((m["format"], m["folder"], m["repo"], m["revision"], m.get("gated")),
                             ("ds4-gguf", v, self.REPO, rev, True))
            self.assertEqual(m["table"], name % 2)                     # (listed, left out)
            self.assertEqual(sorted(m["files"]), [name % i for i in range(1, n + 1) if i != 2])
            for f in m["files"]:
                self.assertRegex(m["sha256"][f], r"^[0-9a-f]{64}$")
            self.assertAlmostEqual(m["download_gb"], gb, delta=0.01)
            self.assertEqual(maya.file_url(m, name % 1), f"https://huggingface.co/{self.REPO}/resolve/{rev}/{v}/" + name % 1)
        man = maya.read_json(maya.DS4_GGUF_MANIFEST)["abliterated"]
        for v in ("Mix-128G", "Mix-256G"):   # (the table shard keeps its size and sha256 in the manifest)
            q = man["quants"][v]
            self.assertEqual(q["files"][q["table"]][0], 110595290592)
        self.assertNotIn("gated", maya.ds4_gguf_model("gguf-q8"))

    def test_choice_folder_and_name(self):
        rows, tags = [], []
        def pick(title, intro, opts, default, yes, *x):
            rows.extend(o[0] for o in opts)
            tags.extend(o[1] for o in opts)
            return default
        with patch.object(maya, "say", lambda *a: None), patch.object(maya.S, "UI", None), \
                patch.object(maya.S, "gpus", return_value=[{"arch": 86, "vram_gb": 24}]), patch.object(maya, "choose", pick):
            for ram, want in ((128, "abliterated-128g"), (256, "abliterated-256g")):   # (VRAM + RAM: the one that fits)
                with patch.object(maya, "mem_gb", return_value=(ram, ram)):
                    self.assertEqual(maya.choose_ds4_quant(args(ds4_quant="abliterated"), {}), want)
            with patch.object(maya, "mem_gb", return_value=(128, 128)):   # (24 + 128 GB: Maya-S's 186 GB would read
                self.assertEqual(maya.choose_ds4_quant(args(ds4_quant=None), {}), "maya-xs")   # from the SSD; offered, not the default)
            maya_rows = [r for r in rows if "Maya-" in r]
            i = rows.index("DeepSeek V4.1 · orcarouter Abliterated Mix-128G (275 GB)")   # (the n-gram tables included)
            self.assertEqual(rows[i + 1], "DeepSeek V4.1 · orcarouter Abliterated Mix-256G (397 GB)")
            self.assertEqual(rows[:i], maya_rows)                                   # (right below the Maya quants)
            self.assertEqual(tags[i], "abliterated: fits this PC")
            self.assertEqual(maya.choose_ds4_quant(args(ds4_quant=None), {"installer": {"ds4_quant": "abliterated-256g"}}),
                             "abliterated-256g")
        self.assertEqual(maya.ds4_dir(args(), Path("/models"), {}, "abliterated-256g"),
                         Path("/models") / "DeepSeek-V4.1-Flash-1017-abliterated-GGUF" / "Mix-256G")
        root = Path(tempfile.mkdtemp())
        with patch.object(maya, "ROOT", root), patch.object(maya, "say", lambda *a: None), \
                patch.object(maya, "ok", lambda *a: None), patch.object(maya, "step", lambda *a: None):
            for q, name in (("abliterated-128g", "deepseek-v4.1-flash-abliterated"), ("gguf-q8", maya.DS4_MODEL_NAME)):
                p = maya.write_config_ds4(args(), {"gpus": [{"index": 0}]}, {}, Path("/m/A/maya-ds4"), 65536,
                                          Path("/models"), Path("/m/A"), q)
                c = json.loads(p.read_text())
                self.assertEqual((c["model_name"], c["installer"]["ds4_quant"]), (name, q))

    def test_engram_linked_from_a_maya_quant(self):
        """Maya's Q6_K tables for an orcarouter version: hard-linked from a Maya quant beside it (no second copy), the
        sha256 its own folder checked once taken over; else downloaded."""
        models = Path(tempfile.mkdtemp())
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        pair = man["abliterated"]["engram"]["from"]["Maya-XS"]
        src = models / "DeepSeek-V4.1-Flash-1017-Maya-GGUF" / "Maya-XS"
        src.mkdir(parents=True)
        small = {}
        for n in pair:   # (small files standing in for the 80 GB shards: the manifest's sizes patched to theirs)
            f = src / Path(n).name
            f.write_bytes(Path(n).name.encode() * 3)
            small[n] = [f.stat().st_size, hashlib.sha256(f.read_bytes()).hexdigest()]
        man["maya"]["quants"]["Maya-XS"]["tables"].update(small)
        d = models / "DeepSeek-V4.1-Flash-1017-abliterated-GGUF" / "Mix-128G"
        d.mkdir(parents=True)
        real = maya.read_json
        with patch.object(maya, "read_json", lambda p: man if Path(p) == maya.DS4_GGUF_MANIFEST else real(p)), \
                patch.object(maya, "say", lambda *a: None), patch.object(maya, "ok", lambda *a: None), \
                patch.object(maya, "offer_download") as dl:
            e = maya.ds4_abl_engram_step(args(), d, models)
        dl.assert_not_called()
        self.assertEqual(e, d.parent / "Engram-Q6_K")
        for n in pair:
            self.assertEqual((e / Path(n).name).stat().st_ino, (src / Path(n).name).stat().st_ino)   # (one file)
        with patch.object(maya, "read_json", lambda p: man if Path(p) == maya.DS4_GGUF_MANIFEST else real(p)):
            self.assertTrue(maya.ds4_abl_engram_there(d, models))
            self.assertFalse(maya.ds4_abl_engram_there(Path(tempfile.mkdtemp()) / "A" / "Mix-128G", Path(tempfile.mkdtemp())))

    def test_engram_link_never_vouches_for_a_shard_it_did_not_link(self):
        """The Engram folder holding one shard already (other bytes, the size published to the byte: the 1017 and 1214
        n-gram tables are such a pair) and missing its other: the missing one is linked, and the check the source
        folder made of ITS file must not be taken over for the shard that was here already.  The setup stops on it."""
        models = Path(tempfile.mkdtemp())
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        pair = man["abliterated"]["engram"]["from"]["Maya-XS"]
        src = models / "DeepSeek-V4.1-Flash-1017-Maya-GGUF" / "Maya-XS"
        src.mkdir(parents=True)
        small = {}
        for n in pair:   # (the source's pair, whole and checked there once: VERIFIED carries both digests)
            f = src / Path(n).name
            f.write_bytes(Path(n).name.encode() * 3)
            small[n] = [f.stat().st_size, hashlib.sha256(f.read_bytes()).hexdigest()]
            maya.remember_verified(f, small[n][1])
        man["maya"]["quants"]["Maya-XS"]["tables"].update(small)
        d = models / "DeepSeek-V4.1-Flash-1017-abliterated-GGUF" / "Mix-128G"
        d.mkdir(parents=True)
        e = d.parent / "Engram-Q6_K"
        e.mkdir(parents=True)
        wrong = e / Path(pair[0]).name                       # (its size to the byte: nothing else about it agrees)
        wrong.write_bytes(b"\0" * small[pair[0]][0])
        real, lines = maya.read_json, []      # (fail speaks through setup.say, not through maya's)
        with patch.object(maya, "read_json", lambda p: man if Path(p) == maya.DS4_GGUF_MANIFEST else real(p)), \
                patch.object(maya, "say", lambda *a: None), patch.object(maya.S, "say", lines.append), \
                patch.object(maya, "ok", lambda *a: None), patch.object(maya, "offer_download") as dl:
            with self.assertRaises(SystemExit):
                maya.ds4_abl_engram_step(args(), d, models)
        self.assertIn("do not match their published sha256", "\n".join(lines))
        dl.assert_not_called()                               # (whole by size: nothing was offered to download)
        self.assertIsNone(maya.verified_digest(wrong))       # (its bytes were never accepted as the pinned ones)
        self.assertEqual(wrong.read_bytes(), b"\0" * small[pair[0]][0])   # (and it stays where it was, untouched)

    def test_free_space_counts_the_tables_when_needed(self):
        """The model step's free-space check adds the n-gram tables the setup downloads after it (also_gb) - only when
        no copy is there to use."""
        m = dict(maya.ds4_gguf_model("abliterated-128g"))
        d = Path(tempfile.mkdtemp()) / "Mix-128G"
        shards = [d / n for n in m["files"]]
        free = (m["download_gb"] + 10) * 1e9
        with patch.object(maya, "say", lambda *a: None), patch.object(maya, "hf_token", return_value="t"), \
                patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=free)), \
                patch.object(maya, "ask", return_value="n"):
            self.assertFalse(maya.offer_download(args(download_model=False), "x", d, shards, m))   # (room: asked, no)
            with self.assertRaises(SystemExit):
                maya.offer_download(args(download_model=False), "x", d, shards,
                                    dict(m, also_gb=maya.ds4_abl_engram_gb(), also_what="the tables"))
        self.assertAlmostEqual(maya.ds4_abl_engram_gb(), 161.28, delta=0.01)

    def test_token(self):
        home = Path(tempfile.mkdtemp())
        clean = {k: "" for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
        with patch.dict(maya.os.environ, dict(clean, HF_HOME=str(home))):
            self.assertIsNone(maya.hf_token())
            (home / "token").write_text("hf_saved\n")
            self.assertEqual(maya.hf_token(), "hf_saved")
            with patch.dict(maya.os.environ, {"HF_TOKEN": "hf_env"}):
                self.assertEqual(maya.hf_token(), "hf_env")

    def test_download_sends_the_token(self):
        """curl gets the token as a header read from a file (-H @file) only the user can read, removed after."""
        src, dst = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        (src / "m-00001.gguf").write_bytes(b"x" * 1000)
        m = {"files": {"m-00001.gguf": 1000}, "download_gb": 1e-6, "gated": True}
        s = dst / "m-00001.gguf"
        seen = []
        real = maya.subprocess.Popen
        def popen(cmd, *x, **k):
            h = cmd[cmd.index("-H") + 1]
            self.assertTrue(h.startswith("@"))
            f = Path(h[1:])
            seen.append((f, f.read_text(), f.stat().st_mode & 0o777))
            self.assertNotIn("hf_secret", " ".join(cmd))
            return real(cmd, *x, **k)
        with patch.object(maya, "hf_token", return_value="hf_secret"), patch.object(maya, "hf_name", lambda mm, x: x.name), \
                patch.object(maya.subprocess, "Popen", popen):
            maya.fetch_files(m, [s], [s], {s: (src / s.name).as_uri()})
        self.assertEqual(s.read_bytes(), b"x" * 1000)
        ((f, text, mode),) = seen
        self.assertEqual(text, "Authorization: Bearer hf_secret\n")
        if not maya.WIN:
            self.assertEqual(mode, 0o600)
        self.assertFalse(f.exists() or f.parent.exists())

    def test_no_token_stops_before_downloading(self):
        m = dict(maya.ds4_gguf_model("abliterated-256g"))
        d = Path(tempfile.mkdtemp()) / "Mix-256G"
        shards = [d / n for n in m["files"]]
        said = []
        with patch.object(maya, "hf_token", return_value=None), patch.object(maya, "say", said.append), \
                patch.object(maya, "fetch_files") as fetch, patch.object(maya.shutil, "disk_usage",
                                                                         return_value=SimpleNamespace(free=10 ** 13)), \
                self.assertRaises(SystemExit):
            maya.offer_download(args(download_model=True), "abliterated-256g", d, shards, m)
        fetch.assert_not_called()
        self.assertTrue(any("gated" in str(x) for x in said))
        self.assertTrue(any("Authorization: Bearer $HF_TOKEN" in str(x) or "%HF_TOKEN%" in str(x) for x in said))


class Vision(unittest.TestCase):
    """A GGUF's vision tower (step 7): DeepSeek's shard 1 and config.json pinned in download_gguf.json, the picture
    markers' 30 KB of shard 2 pinned row by row, and the step's paths - skipped, already there, made, failed."""

    def test_manifest(self):
        m = maya.ds4_vision_model()
        self.assertEqual(m["repo"], "deepseek-ai/DeepSeek-V4.1-Flash-1017")
        self.assertEqual(m["files"], {"model-00001-of-00048.safetensors": 970533624, "config.json": 3311})
        self.assertEqual(m["sha256"]["model-00001-of-00048.safetensors"],
                         "13bd121075f0b68cb7e8e8021a1011d42a81a83f557a2602fd9c07d52fddb0ec")
        for n in m["files"]:
            self.assertRegex(m["sha256"][n], r"^[0-9a-f]{64}$")
            u = maya.file_url(m, n)
            self.assertTrue(u.startswith("https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/"
                                         "1bae0e1088993b9b82de08f59de5be5a34e42170/"), u)
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text())
        self.assertEqual(man["vision"]["revision"], man["drafter"]["revision"])   # (one checkpoint)
        mk = man["vision"]["marks"]
        rows = mk["rows"]
        self.assertEqual(sorted(rows), ["image_end", "image_newline", "image_start"])
        spans = sorted((o, o + nb) for o, nb, _ in rows.values())
        self.assertTrue(all(nb == 5120 * 2 for _, nb, _ in rows.values()))
        self.assertEqual([a for a, _ in spans[1:]], [b for _, b in spans[:-1]])   # (back to back: one range)
        self.assertEqual(spans[-1][1], mk["bytes"])                               # (the file's last 30 KB)
        self.assertLess(spans[-1][1] - spans[0][0], 1 << 20)

    def setUp(self):
        #  --models-dir reached through a link, on purpose: a setup that canonicalizes one of the paths it is handed
        # and not the next cannot be seen at all when there is only one spelling to choose between. macOS hands out
        # temp folders under /var, which is a link to /private/var, and any user's models folder may be a link
        # (~/models -> /Volumes/NVMe/models). One of these tests fails on any system if that consistency goes.
        real = Path(tempfile.mkdtemp()) / "models-real"
        real.mkdir()
        self.models = real.parent / "models"
        self.models.symlink_to(real.name)
        self.d = self.models / "DeepSeek-V4.1-Flash-1017-GGUF" / "UD-Q8_K_XL"
        self.d.mkdir(parents=True)
        self.v = maya.ds4_vision_dir(self.d)
        self.quiet = [patch.object(maya, "say", lambda *a: None), patch.object(maya, "ok", lambda *a: None),
                      patch.object(maya, "warn", lambda *a: None), patch.object(maya, "step", lambda *a: None),
                      patch.object(maya, "mem_gb", lambda: (64.0, 50.0))]
        for q in self.quiet:
            q.start()

    def tearDown(self):
        for q in self.quiet:
            q.stop()

    def test_folder_is_shared_by_the_quants(self):
        self.assertEqual(self.v, self.models / "DeepSeek-V4.1-Flash-1017-GGUF" / "vision")
        self.assertEqual(maya.ds4_vision_dir(self.d.parent / "UD-Q4_K_XL"), self.v)

    def test_setup_keeps_flat_model_vision_inside_models_dir(self):
        """A retained pack directly in --models-dir must not download vision on its parent disk."""
        shard = self.models / "model.gguf"
        shard.write_bytes(b"g")
        pack = self.models / "maya-ds4"
        previous = {"args": ["--pack", str(pack)], "installer": {"ds4_quant": "maya-s"}}
        with patch.object(maya, "check_pc", return_value={"gpus": [{"index": 0}]}), \
                patch.object(maya, "choose_context", return_value=65536), \
                patch.object(maya, "tools_step", return_value=None), patch.object(maya, "build_step", return_value={}), \
                patch.object(maya, "ds4_earlier", return_value=None), \
                patch.object(maya, "ds4_upgrade_from", return_value=None), \
                patch.object(maya, "ds4_shared_tables", return_value=None), \
                patch.object(maya, "ds4_model_step", return_value=[shard]), \
                patch.object(maya, "ds4_unused"), patch.object(maya, "ds4_drafter_step", return_value=False), \
                patch.object(maya, "ds4_vision_step", return_value=True) as vision, \
                patch.object(maya, "ds4_pack_step", return_value=pack) as packs, \
                patch.object(maya, "ds4_pack_has_vision", return_value=False), \
                patch.object(maya, "write_config_ds4", return_value=self.models / "maya-ds4.json"), \
                patch.object(maya.CDS, "has_drafter", return_value=False):
            maya.set_up_ds4(args(ds4_quant="maya-s", models_dir=str(self.models)), previous)
        #  inside the models folder, and the same folder the pack is in: the paths the setup returns are canonical,
        # these expectations came in through a link, and comparing the two spellings is not the question - the question
        # is whether the tower landed where the other quants will look for it. d.parent (which is what it was before
        # maya.py:10976 was made canonical) is outside it, and fails here on any system.
        inside = self.models.resolve()
        v = Path(vision.call_args.kwargs.get("v"))
        self.assertEqual(v.resolve(), inside / "vision")
        self.assertEqual(len(packs.call_args_list), 2)
        for call in packs.call_args_list:
            self.assertEqual(Path(call.kwargs.get("vision_dir")).resolve(), inside / "vision")

    def test_explicit_vision_dir_is_passed_to_gguf_pack(self):
        pack = self.d / "maya-ds4"
        (pack / "tokenizer").mkdir(parents=True)
        for f in ("ds4.txt", "tensors.txt", "engram.bin", "tokenizer/vocab.json", "tokenizer/chat_template.jinja"):
            (pack / f).write_text("hidden_size 4096\n")
        target = self.d / "vision"
        with patch.object(maya, "run") as run:
            maya.ds4_pack_step(args(repack=True), self.d, gguf=True, vision_dir=target)
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("--vision") + 1], str(target))

    def test_no_vision_downloads_nothing(self):
        with patch.object(maya, "offer_download", side_effect=AssertionError("asked")):
            self.assertFalse(maya.ds4_vision_step(args(no_vision=True), {}, self.d))
        self.assertFalse(self.v.exists())

    def test_already_there(self):
        self.v.mkdir()
        (self.v / "vision.bin").write_bytes(b"x")
        (self.v / "vision.json").write_text("{}")
        with patch.object(maya, "offer_download", side_effect=AssertionError("asked")):
            self.assertTrue(maya.ds4_vision_step(args(), {}, self.d))

    def fake_download(self, a, what, d, files, m):
        d.mkdir(parents=True, exist_ok=True)
        for f in files:
            f.write_bytes(b"s" * 8)
        return True

    def test_ud_quants_take_the_mmproj(self):
        """unsloth's UD quants: its mmproj-BF16.gguf (pinned in "vision" / "mmproj"), packed by vision_pack.py --mmproj
        into the same vision.bin, the download removed after; the other GGUFs keep DeepSeek's checkpoint shard."""
        m = maya.ds4_vision_model(True)
        self.assertEqual((m["repo"], m["revision"], list(m["files"])), ("unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
                         "8a6ec9cf118e785a362ea94ee123c61c70553be6", ["mmproj-BF16.gguf"]))
        self.assertEqual(m["files"]["mmproj-BF16.gguf"], 972208288)
        self.assertIn("model-00001-of-00048.safetensors", maya.ds4_vision_model()["files"])

        def fake(mmproj=False):
            return dict(self.fake_model(), files={"mmproj-BF16.gguf": 8}, mmproj=True,
                        sha256={"mmproj-BF16.gguf": hashlib.sha256(b"s" * 8).hexdigest()})

        def pack(cmd, check=True):
            self.assertEqual(cmd[cmd.index("--mmproj") + 1], str(self.v / "mmproj-BF16.gguf"))
            (self.v / "vision.bin").write_bytes(b"v")
            (self.v / "vision.json").write_text("{}")
            return SimpleNamespace(returncode=0)
        with patch.object(maya, "ds4_vision_model", fake), \
                patch.object(maya, "offer_download", self.fake_download), patch.object(maya, "run", pack):
            self.assertTrue(maya.ds4_vision_step(args(), {}, self.d, mmproj=True))
        self.assertFalse((self.v / "mmproj-BF16.gguf").exists())

    def fake_model(self, mmproj=False):
        import hashlib
        return {"files": {"model-00001-of-00048.safetensors": 8, "config.json": 8},
                "sha256": {n: hashlib.sha256(b"s" * 8).hexdigest() for n in ("model-00001-of-00048.safetensors",
                                                                              "config.json")},
                "repo": "r", "revision": "v", "folder": "", "download_gb": 0.0, "about": "x"}

    def test_made_then_the_shard_is_removed(self):
        def pack(cmd, check=True):
            self.assertIn("vision_pack.py", str(cmd[1]))
            self.assertEqual(cmd[cmd.index("--dir") + 1], str(self.v))
            (self.v / "vision.bin").write_bytes(b"v")
            (self.v / "vision.json").write_text("{}")
            return SimpleNamespace(returncode=0)
        with patch.object(maya, "ds4_vision_model", self.fake_model), \
                patch.object(maya, "offer_download", self.fake_download), patch.object(maya, "run", pack):
            self.assertTrue(maya.ds4_vision_step(args(), {}, self.d))
        self.assertFalse((self.v / "model-00001-of-00048.safetensors").exists())
        self.assertTrue((self.v / "vision.bin").exists())

    def test_failed_markers_keep_the_shard_and_read_text(self):
        with patch.object(maya, "ds4_vision_model", self.fake_model), \
                patch.object(maya, "offer_download", self.fake_download), \
                patch.object(maya, "run", lambda cmd, check=True: SimpleNamespace(returncode=1)):
            self.assertFalse(maya.ds4_vision_step(args(), {}, self.d))
        self.assertTrue((self.v / "model-00001-of-00048.safetensors").exists())   # (not downloaded again next time)

    def test_not_downloaded(self):
        with patch.object(maya, "offer_download", lambda *a: False):
            self.assertFalse(maya.ds4_vision_step(args(), {}, self.d))

    def test_pack_rebuilt_when_the_tower_arrives(self):
        pack = self.d / "maya-ds4"
        (pack / "tokenizer").mkdir(parents=True)
        (self.d / "m-00001-of-00001.gguf").write_bytes(b"g")
        for f in ("ds4.txt", "tensors.txt", "engram.bin", "tokenizer/vocab.json", "tokenizer/chat_template.jinja"):
            (pack / f).write_text("hidden_size 4096\n")
        maya.stamp_pack(pack, maya.ds4_shards(self.d))
        rec = json.loads((pack / maya.PACK_SOURCES).read_text())
        rec["tools"] = maya.S.source_hash(maya.DS4_GGUF_PACK_TOOLS)
        (pack / maya.PACK_SOURCES).write_text(json.dumps(rec))
        calls = []
        with patch.object(maya, "run", lambda cmd, **k: calls.append(cmd)):
            maya.ds4_pack_step(args(repack=False), self.d, gguf=True)
        self.assertEqual(calls, [])                    # (built, and no tower to add)
        self.assertFalse(maya.ds4_pack_has_vision(pack))
        self.v.mkdir()
        (self.v / "vision.json").write_text("{}")
        with patch.object(maya, "run", lambda cmd, **k: calls.append(cmd)):
            maya.ds4_pack_step(args(repack=False), self.d, gguf=True, announce=False)
        self.assertEqual(len(calls), 1)                # (built again: the tower arrived after it)
        self.assertEqual(calls[0][calls[0].index("--vision") + 1], str(self.v))


class MayaQuants(unittest.TestCase):
    """Maya's quants of DeepSeek: offered once download_gguf.json lists their files, downloaded into
    <...-GGUF>/Maya-S, their Engram tables Maya's own in Q6_K from the same repo into <...-GGUF>/Engram-Q6_K - or
    unsloth's MXFP8 shard of them in <...-GGUF>/Engram, kept while it is whole (a setup before v1.1.17 put it there)."""

    def setUp(self):
        #  canonical, because the setup canonicalizes the folders it is given (--model-dir and --models-dir are both
        # resolved, and a pack read back from a config is too): on macOS mkdtemp answers under /var, which is a link to
        # /private/var, so an expectation spelled as mkdtemp wrote it differs in spelling - not in meaning - from what
        # the code returns. Resolving here asks the same question on every system, and on Linux both spellings agree.
        self.tmp = Path(tempfile.mkdtemp()).resolve()
        self.quiet = [patch.object(maya, n, lambda *a, **k: None) for n in ("say", "ok", "warn", "step")]
        for q in self.quiet:
            q.start()

    def tearDown(self):
        for q in self.quiet:
            q.stop()

    def unpublished(self):
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        man["maya"]["revision"] = ""
        for q in man["maya"]["quants"].values():
            q["files"] = {}
        p = self.tmp / "download_gguf_unpublished.json"
        p.write_text(json.dumps(man), encoding="utf-8")
        return patch.object(maya, "DS4_GGUF_MANIFEST", p)

    def test_pinned_maya_s(self):
        m = maya.ds4_gguf_model("maya-s")
        self.assertEqual((m["folder"], len(m["files"])), ("Maya-S", 6))
        self.assertRegex(m["revision"], r"^[0-9a-f]{40}$")
        self.assertAlmostEqual(m["download_gb"], 339.48, delta=0.01)
        for n in m["files"]:
            self.assertRegex(n, r"^DeepSeek-V4\.1-Flash-1017-Maya-S-IQ2_XXS-0000[1-6]-of-00006\.gguf$")
            self.assertRegex(m["sha256"][n], r"^[0-9a-f]{64}$")
        self.assertFalse(maya.ds4_maya_published("maya-m"))
        d = maya.ds4_maya_drafter_model()
        self.assertEqual((d["revision"], sorted(d["files"])), (m["revision"], ["dspark.bin", "dspark.json"]))

    def published(self):
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        man["maya"]["revision"] = "0123456789abcdef0123456789abcdef01234567"
        man["maya"]["quants"]["Maya-S"]["files"] = {
            "Maya-S/DeepSeek-V4.1-Flash-1017-Maya-S-IQ2_XXS-00001-of-00002.gguf": [48_000_000_000, "a" * 64],
            "Maya-S/DeepSeek-V4.1-Flash-1017-Maya-S-IQ2_XXS-00002-of-00002.gguf": [30_000_000_000, "b" * 64]}
        p = self.tmp / "download_gguf.json"
        p.write_text(json.dumps(man), encoding="utf-8")
        return patch.object(maya, "DS4_GGUF_MANIFEST", p)

    def test_not_offered_before_they_are_published(self):
        with self.unpublished(), patch.object(maya.S, "UI", None):
            self.assertFalse(maya.ds4_maya_published("maya-s"))
            self.assertEqual(maya.choose_ds4_quant(args(ds4_quant=None), {}), maya.DS4_DEFAULT_QUANT)
            with self.assertRaises(SystemExit):
                maya.ds4_gguf_model("maya-s")

    def test_published(self):
        # (a PC that holds Maya-S: its RAM and its GPU both set here - the test host's own GPUs picked Maya-XS on a
        # 32 GB card, where Maya-S has under FIT_MIN_VRAM_SHARE of it in VRAM)
        with self.published(), patch.object(maya.S, "UI", None), \
                patch.object(maya, "mem_gb", return_value=(512.0, 500.0)), \
                patch.object(maya.S, "gpus", return_value=[{"index": 0, "arch": 90, "name": "test GPU", "vram_gb": 80.0}]):
            self.assertTrue(maya.ds4_maya_published("maya-s"))
            self.assertFalse(maya.ds4_maya_published("maya-m"))
            self.assertEqual(maya.choose_ds4_quant(args(ds4_quant=None), {}), "maya-s")   # (recommended)
            self.assertEqual(maya.choose_ds4_quant(args(ds4_quant=None), {"installer": {"ds4_quant": "gguf-q8"}}),
                             "gguf-q8")
            m = maya.ds4_gguf_model("maya-s")
            self.assertEqual((m["format"], m["folder"], len(m["files"])), ("ds4-gguf", "Maya-S", 2))
            self.assertAlmostEqual(m["download_gb"], 78.0, delta=0.01)
            u = maya.file_url(m, sorted(m["files"])[0])
            self.assertEqual(u, "https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF/resolve/"
                                "0123456789abcdef0123456789abcdef01234567/Maya-S/"
                                "DeepSeek-V4.1-Flash-1017-Maya-S-IQ2_XXS-00001-of-00002.gguf")
        self.assertEqual(maya.ds4_dir(args(), Path("/models"), {}, "maya-s"),
                         Path("/models") / "DeepSeek-V4.1-Flash-1017-GGUF" / "Maya-S")

    def test_drafter_from_mayas_repo_once_pinned(self):
        with self.unpublished():
            self.assertIsNone(maya.ds4_maya_drafter_model())   # (no revision pinned: DeepSeek's shards instead)
        with self.published():
            m = maya.ds4_maya_drafter_model()
            self.assertEqual(sorted(m["files"]), ["dspark.bin", "dspark.json"])
            self.assertEqual(m["folder"], "dspark")
            self.assertTrue(maya.file_url(m, "dspark.bin").endswith("/dspark/dspark.bin"))
            d = self.tmp / "dspark"
            with patch.object(maya, "offer_download", return_value=True) as dl, \
                    patch.object(maya, "run", side_effect=AssertionError("converted")):
                self.assertTrue(maya.ds4_drafter_step(args(), d))
            self.assertEqual(dl.call_count, 1)

    def test_maya_s_one_split(self):
        """Maya-S is one GGUF split of 6 shards with its Engram tables (Q6_K, shards 5 and 6), from Maya's repo."""
        m = maya.ds4_gguf_model("maya-s")
        self.assertEqual(sorted(m["files"]), ["DeepSeek-V4.1-Flash-1017-Maya-S-IQ2_XXS-%05d-of-00006.gguf" % i
                                              for i in range(1, 7)])
        self.assertAlmostEqual(m["download_gb"], 339.5, delta=0.1)
        self.assertEqual(m["repo"], "peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF")
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        self.assertNotIn("engram", man["maya"])        # (nothing apart: the tables are in the quant's own shards)

    def test_v1116_layout_pinned(self):
        """v1.1.16's Maya-S (4 shards at 26c6aea) and unsloth's MXFP8 Engram shard beside it, in either of its
        layouts, are the earlier layout the setup keeps."""
        (e,) = maya.ds4_gguf_model("maya-s")["earlier"]
        self.assertEqual(e["revision"], "26c6aeaf5ecce88fe47103f780279bcc6f1f0d9b")
        self.assertEqual(sorted(e["files"]), ["DeepSeek-V4.1-Flash-1017-Maya-S-IQ2_XXS-%05d-of-00004.gguf" % i
                                              for i in range(1, 5)])
        self.assertAlmostEqual(e["download_gb"], 178.19, delta=0.01)
        self.assertEqual([sorted(s["files"]) for s in e["engram"]],
                         [["DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00008-of-00009.gguf"],
                          ["DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00008-of-00010.gguf",
                           "DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00009-of-00010.gguf"]])
        self.assertEqual([round(s["download_gb"], 1) for s in e["engram"]], [202.8, 202.8])

    def tiny(self):
        """download_gguf.json with tiny files (a file's size: its place in its list + 1)."""
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        q = man["maya"]["quants"]["Maya-S"]
        e = q["earlier"][0]
        for files in [q["files"], e["files"]] + e["engram"]:
            for i, k in enumerate(sorted(files)):
                files[k][0] = i + 1
        p = self.tmp / "download_gguf_tiny.json"
        p.write_text(json.dumps(man), encoding="utf-8")
        self.base = self.tmp / "DeepSeek-V4.1-Flash-1017-GGUF"
        self.d = self.base / "Maya-S"
        self.d.mkdir(parents=True)
        return patch.object(maya, "DS4_GGUF_MANIFEST", p)

    def put(self, d: Path, names):
        d.mkdir(parents=True, exist_ok=True)
        for i, n in enumerate(sorted(names)):
            (d / n).write_bytes(b"x" * (i + 1))

    def test_v1116_install_kept(self):
        """v1.1.16's Maya-S with its Engram shard whole: used as it is, nothing downloaded again - whichever layout of
        unsloth's shard it has."""
        with self.tiny():
            m = maya.ds4_gguf_model("maya-s")
            e = m["earlier"][0]
            self.put(self.d, e["files"])
            self.assertIsNone(maya.ds4_earlier(m, self.d))   # (no Engram tables beside it: the 6-shard set)
            for s in e["engram"]:
                eg = self.base / "Engram"
                if eg.exists():
                    for f in eg.iterdir():
                        f.unlink()
                self.put(eg, s["files"])
                old = maya.ds4_earlier(m, self.d)
                self.assertEqual((sorted(old["files"]), old["engram"], old["revision"]),
                                 (sorted(e["files"]), eg, "26c6aeaf5ecce88fe47103f780279bcc6f1f0d9b"))
            first = sorted(e["engram"][1]["files"])[0]
            (eg / first).write_bytes(b"")              # (the Engram shard cut short: the 6-shard set)
            self.assertIsNone(maya.ds4_earlier(m, self.d))
            (eg / first).write_bytes(b"x")
            self.put(self.d, m["files"])               # (the 6-shard set whole too: that one)
            self.assertIsNone(maya.ds4_earlier(m, self.d))
            warned = []
            with patch.object(maya, "warn", warned.append):
                maya.ds4_unused(m, self.d)             # (the earlier files: the user's to delete)
            self.assertEqual(len(warned), 2)
            self.assertTrue(warned[0].startswith("%s: 4 files of an earlier layout" % self.d))
            self.assertTrue(warned[1].startswith("%s: 2 files of an earlier layout" % eg))

    def test_v1116_install_kept_by_the_setup(self):
        """set_up_ds4 with v1.1.16's Maya-S whole: no download, the pack indexes its 4 shards and Engram/ (--shards,
        --engram)."""
        # (the stand-in shards are junk of the right size, so the digest pass is patched: ModelStepChecksTheBytes covers it)
        with self.tiny():
            m = maya.ds4_gguf_model("maya-s")
            e = m["earlier"][0]
            self.put(self.d, e["files"])
            self.put(self.base / "Engram", e["engram"][0]["files"])
            packs = []
            with patch.object(maya, "check_pc", return_value={"gpus": [{"index": 0}]}), \
                    patch.object(maya, "choose_context", return_value=65536), \
                    patch.object(maya, "tools_step", return_value=None), patch.object(maya, "build_step", return_value={}), \
                    patch.object(maya, "ds4_verify_pinned", lambda d, m: []), \
                    patch.object(maya, "offer_download", side_effect=AssertionError("asked to download")), \
                    patch.object(maya, "ds4_drafter_step", return_value=False), \
                    patch.object(maya, "ds4_vision_step", return_value=False), \
                    patch.object(maya, "ds4_pack_step", lambda *a, **k: packs.append((a, k)) or self.d / "maya-ds4"), \
                    patch.object(maya, "write_config_ds4", return_value=self.tmp / "maya-ds4.json"), \
                    patch.object(maya.CDS, "has_drafter", return_value=False):
                maya.set_up_ds4(args(ds4_quant="maya-s", model_dir=str(self.d), models_dir=str(self.tmp)), {})
            (a, k), = packs
            self.assertEqual(sorted(f.name for f in k["files"]), sorted(e["files"]))
            self.assertEqual(k["engram"], self.base / "Engram")

    def test_pack_follows_the_engram_folder(self):
        """The pack indexes the files and the Engram folder the setup picked (--shards, --engram), and is built again
        when they change (v1.1.16's 4 shards + Engram/ -> the 6-shard set)."""
        old = ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"]
        new = ["m-00001-of-00001.gguf"]
        base = self.tmp / "DeepSeek-V4.1-Flash-1017-GGUF"
        d = base / "Maya-S"
        for n in old + new:
            self.put(d, [n])
        self.put(base / "Engram", ["u-00008-of-00009.gguf"])
        pack = d / "maya-ds4"
        (pack / "tokenizer").mkdir(parents=True)
        for f in ("ds4.txt", "tensors.txt", "engram.bin", "tokenizer/vocab.json", "tokenizer/chat_template.jinja"):
            (pack / f).write_text("hidden_size 4096\n")
        maya.stamp_pack(pack, [d / n for n in old] + sorted((base / "Engram").glob("*.gguf")))
        rec = json.loads((pack / maya.PACK_SOURCES).read_text())
        rec["tools"] = maya.S.source_hash(maya.DS4_GGUF_PACK_TOOLS)
        (pack / maya.PACK_SOURCES).write_text(json.dumps(rec))
        calls = []
        with patch.object(maya, "run", lambda cmd, **k: calls.append(cmd)):
            maya.ds4_pack_step(args(repack=False), d, gguf=True, engram=base / "Engram", files=[d / n for n in old])
            self.assertEqual(calls, [])                # (built with these files)
            maya.ds4_pack_step(args(repack=False), d, gguf=True, files=[d / n for n in new])
        self.assertEqual(len(calls), 1)                # (built again: the 6-shard set now)
        self.assertNotIn("--engram", calls[0])
        self.assertEqual(calls[0][calls[0].index("--shards") + 1:], new)


class Rename(unittest.TestCase):
    """v1.1.16's program names: an earlier version's programs renamed in place, the stamps and configs follow."""

    def test_programs_and_stamp(self):
        root = Path(tempfile.mkdtemp())
        ext = ".exe" if maya.WIN else ""
        (root / "build").mkdir()
        (root / "build-vision" / "bin").mkdir(parents=True)
        (root / "build" / ("strata" + ext)).write_text("glm")
        (root / "build" / ("strata-ds4" + ext)).write_text("ds4")
        (root / "build-vision" / "bin" / ("strata-vision" + ext)).write_text("vision")
        (root / "build" / "MAYA-BUILD.json").write_text(json.dumps({"src": "s", "targets": ["strata", "strata-ds4"]}))
        with patch.object(maya, "ROOT", root), patch.object(maya, "VBUILD", root / "build-vision"):
            maya.rename_programs()
            maya.rename_programs()   # (again: nothing left to do)
        self.assertEqual((root / "build" / ("maya" + ext)).read_text(), "glm")
        self.assertEqual((root / "build" / ("maya-ds4" + ext)).read_text(), "ds4")
        self.assertEqual((root / "build-vision" / "bin" / ("maya-vision" + ext)).read_text(), "vision")
        self.assertFalse((root / "build" / ("strata" + ext)).exists())
        self.assertEqual(json.loads((root / "build" / "MAYA-BUILD.json").read_text())["targets"], ["maya", "maya-ds4"])

    def test_config(self):
        m = Path(tempfile.mkdtemp())
        (m / "build").mkdir()
        (m / "build-vision" / "bin").mkdir(parents=True)
        for p in ("build/maya.exe", "build/maya-ds4", "build-vision/bin/maya-vision"):
            (m / p).write_text("")
        cfg = {"exe": str(m / "build" / "strata.exe"), "vision": {"exe": str(m / "build-vision/bin/strata-vision")}}
        self.assertTrue(maya.fix_config_names(cfg))
        self.assertEqual(Path(cfg["exe"]).name, "maya.exe")
        self.assertEqual(Path(cfg["vision"]["exe"]).name, "maya-vision")
        self.assertFalse(maya.fix_config_names(cfg))
        ds4 = {"exe": str(m / "build" / "strata-ds4")}
        self.assertEqual(maya.config_family(ds4), "deepseek")   # (read before it is fixed too)
        self.assertTrue(maya.fix_config_names(ds4))
        self.assertEqual(Path(ds4["exe"]).name, "maya-ds4")
        other = {"exe": str(m / "elsewhere" / "strata")}   # (no program under the new name there: kept)
        self.assertFalse(maya.fix_config_names(other))
        self.assertEqual(Path(other["exe"]).name, "strata")


@unittest.skipUnless(maya.shutil.which("curl"), "no curl")
class Download(unittest.TestCase):
    """The model download (fetch_files): files fetched side by side, each resumed from its size on disk, and a file
    that keeps stopping without progress ends the setup (it continues on the next run)."""

    def files(self, n=3, size=300_000):
        src, dst = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        data = {f"m-{i:05d}.gguf": bytes((i * 7 + k) % 251 for k in range(size + i)) for i in range(n)}
        for name, b in data.items():
            (src / name).write_bytes(b)
        m = {"files": {name: len(b) for name, b in data.items()}, "download_gb": 0.001}
        return src, dst, data, m

    def test_resumes_each_file_from_its_size(self):
        src, dst, data, m = self.files()
        first = sorted(data)[0]
        (dst / first).write_bytes(data[first][:100_000])   # (half way: an earlier run stopped there)
        shards = [dst / name for name in sorted(data)]
        urls = {s: (src / s.name).as_uri() for s in shards}
        with patch.object(maya, "hf_name", lambda mm, s: s.name):
            maya.fetch_files(m, shards, shards, urls)
        for s in shards:
            self.assertEqual(s.read_bytes(), data[s.name])

    def test_a_file_that_never_arrives_stops_the_setup(self):
        src, dst, data, m = self.files(n=1)
        s = dst / sorted(data)[0]
        with patch.object(maya, "hf_name", lambda mm, x: x.name), patch.object(maya, "DL_STUCK", 1), \
                self.assertRaises(SystemExit):
            maya.fetch_files(m, [s], [s], {s: (src / "nothing-here.gguf").as_uri()})


class Start(unittest.TestCase):
    def test_server_command(self):
        d = Path(tempfile.mkdtemp())
        pack = d / "maya-ds4"
        (pack / "tokenizer").mkdir(parents=True)
        (pack / "tokenizer" / "vocab.json").write_text("{}")
        exe = d / "build" / "maya-ds4"
        exe.parent.mkdir()
        exe.write_text("")
        cfg = {"exe": str(exe), "args": ["--pack", str(pack), "--max-context", "65536", "--tp", "2"],
               "tokenizer": str(pack / "tokenizer"), "model_name": maya.DS4_MODEL_NAME, "gpu": [0, 1], "port": 8099}
        p = d / "maya-ds4.json"
        p.write_text(json.dumps(cfg))
        quiet = [patch.object(maya, "say", lambda *a: None), patch.object(maya, "ok", lambda *a: None),
                 patch.object(maya, "refresh_engine", lambda c: None), patch.object(maya.S, "UI", None)]
        for q in quiet:
            q.start()
        try:
            cmd, env, info = maya.server_command(p, args())
        finally:
            for q in quiet:
                q.stop()
        self.assertIn("--config", cmd)
        self.assertEqual(cmd[cmd.index("--port") + 1], "8099")
        self.assertEqual(info["context"], "65536")
        self.assertNotIn("--expert-profile", json.loads(p.read_text())["args"])   # (GLM's profile is not DeepSeek's)


class StartingProfile(unittest.TestCase):
    """DeepSeek's shipped expert profile: copied into a pack that has none (maya.ds4_seed_profile), and how
    tools/ds4/profile.py makes it."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.pack = self.root / "maya-ds4"
        self.pack.mkdir()
        (self.pack / "ds4.txt").write_text("num_hidden_layers 2\nn_routed_experts 4\nnum_experts_per_tok 2\n")
        self.shipped = self.root / "expert-profile-ds4.bin"
        self.shipped.write_bytes(bytes(range(32)))
        self.p = patch.object(maya, "DS4_PROFILE", self.shipped)
        self.p.start()

    def tearDown(self):
        self.p.stop()
        self.tmp.cleanup()

    def cfg(self, *extra):
        return {"args": ["--pack", str(self.pack), "--max-context", "65536", *extra]}

    def test_seeds_a_pack_without_one(self):
        self.assertEqual(maya.ds4_seed_profile(self.cfg()), self.pack / "expert-profile.bin")
        self.assertEqual((self.pack / "expert-profile.bin").read_bytes(), bytes(range(32)))

    def test_leaves_a_learned_one_and_an_explicit_one(self):
        (self.pack / "expert-profile.bin").write_bytes(b"\1" * 32)
        self.assertIsNone(maya.ds4_seed_profile(self.cfg()))           # (what this PC learned stays)
        self.assertEqual((self.pack / "expert-profile.bin").read_bytes(), b"\1" * 32)
        (self.pack / "expert-profile.bin").unlink()
        self.assertIsNone(maya.ds4_seed_profile(self.cfg("--expert-profile", "none")))
        self.assertFalse((self.pack / "expert-profile.bin").exists())

    def test_only_the_packs_geometry(self):
        self.shipped.write_bytes(bytes(40))
        self.assertIsNone(maya.ds4_seed_profile(self.cfg()))
        self.assertFalse((self.pack / "expert-profile.bin").exists())

    def test_make_and_compare(self):
        import importlib
        prof = importlib.import_module("ds4.profile")
        a = [[10, 0, 30, 60], [1, 1, 1, 1]]
        b = [[1, 0, 3, 6], [0, 0, 0, 4]]
        out = prof.make([a, b], 2, 4, 2, tokens=100)
        self.assertEqual(out[0], [20, 0, 60, 120])                     # (equal weights: the same shares; k x tokens)
        self.assertEqual(sum(out[1]), 200)
        self.assertEqual(out[1].index(max(out[1])), 3)
        self.assertEqual(prof.agree(a, b, 2), [1.0, 0.5])


class Drafting(unittest.TestCase):
    """The drafter chosen by the user instead of the speed calibration: --drafting, the question, and the config."""
    def setUp(self):
        self.quiet = [patch.object(maya, n, lambda *a, **k: None) for n in ("say", "ok")]
        for p in self.quiet:
            p.start()
        self.dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        for p in self.quiet:
            p.stop()

    def test_choice(self):
        choice = lambda **kw: maya.drafting_choice(args(**kw), "The DSpark drafter", "10-30")   # noqa: E731
        self.assertEqual(choice(drafting="off"), "off")
        self.assertEqual(choice(drafting="on", no_speed_calibration=False), "on")
        self.assertEqual(choice(no_speed_calibration=True), "on")
        self.assertEqual(choice(), "measure")                             # (--yes: measured)
        for answer, how in (("m", "measure"), ("y", "on"), ("n", "off")):
            with patch.object(maya, "ask", return_value=answer) as asked:
                self.assertEqual(choice(yes=False), how)
            self.assertEqual(asked.call_args[0][2], "m")                  # (measuring is the default answer)

    def write(self, cfg: dict) -> Path:
        p = self.dir / "c.json"
        p.write_text(json.dumps(cfg), encoding="utf-8")
        return p

    def test_deepseek_kept_as_chosen(self):
        pack = self.dir / "maya-ds4"
        pack.mkdir()
        (pack / "tensors.txt").write_text("t mtp.0.attn.wq_a.weight BF16 0 0 2 1\n")
        for on, mode in ((True, "on"), (False, "none")):
            p = self.write({"exe": "/m/build/maya-ds4", "args": ["--pack", str(pack), "--dspark", "none"],
                            "installer": {"family": "deepseek"}})
            self.assertTrue(maya.needs_speed_calibration(json.loads(p.read_text())))
            maya.keep_drafting(p, on)
            c = json.loads(p.read_text())
            self.assertEqual(c["args"][-2:], ["--dspark", mode])
            self.assertEqual(c["args"].count("--dspark"), 1)
            self.assertEqual(c["installer"]["speed_calibration"]["kept"], "dspark" if on else "none")
            self.assertFalse(maya.needs_speed_calibration(c))             # (a start does not measure by itself)

    def test_glm_kept_as_chosen(self):
        cfg = {"exe": "/m/build/maya", "args": ["--glm-pack", "/m/pack", "--dflash", "/m/d.bin"], "gpu": [0, 1]}
        p = self.write(cfg)
        maya.keep_drafting(p, False)
        c = json.loads(p.read_text())
        self.assertNotIn("--dflash", c["args"])
        self.assertEqual((c["installer"]["draft"], c["installer"]["speed_calibration"]["kept"]), ("mtp", "mtp"))
        p = self.write(cfg)
        maya.keep_drafting(p, True)
        c = json.loads(p.read_text())
        self.assertEqual(c["args"][-2:], ["--dflash", "/m/d.bin"])
        self.assertEqual(c["installer"]["draft"], "dflash2")
        self.assertFalse(maya.needs_speed_calibration(c))


class FastPrefill(unittest.TestCase):
    def test_on_off_and_unchanged(self):
        c = {"args": []}
        with patch.object(maya, "ok", lambda *a: None):
            maya.set_fast_prefill(c, None)
            self.assertNotIn("fast_prefill", c)                 # (not given: unchanged, off by default)
            maya.set_fast_prefill(c, "on")
            self.assertIs(c["fast_prefill"], True)
            maya.set_fast_prefill(c, None)
            self.assertIs(c["fast_prefill"], True)              # (kept)
            maya.set_fast_prefill(c, "off")
            self.assertNotIn("fast_prefill", c)

    def test_the_flag_and_the_setup_keep_it(self):
        src = Path(maya.__file__).read_text(encoding="utf-8")
        self.assertIn('ap.add_argument("--fast-prefill", choices=["on", "off"]', src)
        self.assertEqual(src.count('keep_server_settings(cfg, old, a, ("fast_prefill"'), 1)   # (DeepSeek's keeps it; no other)
        self.assertNotIn("fast_prefill", maya.SERVER_KEYS)


class TwoSizes(unittest.TestCase):
    """Two DeepSeek quants side by side (Maya-XS and Maya-S in DeepSeek-V4.1-Flash-1017-GGUF/): each a config of its
    own, so the Models page lists both, neither one's files are "files no model uses", and one is removed without the
    files the other reads.  Fake small files; the setup's last step (write_config_ds4) against the page's own listing."""

    def setUp(self):
        from serve import models as M, model_pull as P
        self.M, self.P = M, P
        self.root = Path(tempfile.mkdtemp()).resolve()
        self.addCleanup(shutil.rmtree, self.root, True)
        self.models = self.root / "models"
        self.base = self.models / "DeepSeek-V4.1-Flash-1017-GGUF"
        for name in ("dspark/dspark.gguf", "vision/vision.bin", "Engram/tables-q6_k.gguf"):   # (what the quants share)
            (self.base / name).parent.mkdir(parents=True, exist_ok=True)
            (self.base / name).write_bytes(b"s" * 2000)
        for p in [patch.object(maya, "ROOT", self.root), patch.object(M, "LEFTOVER_MIN", 500)] + \
                [patch.object(maya, k, lambda *a, **kw: None) for k in ("ok", "say", "step", "warn")]:
            p.start()
            self.addCleanup(p.stop)

    def quant(self, key: str) -> Path:
        """The quant's folder as the setup leaves it: its shard and its pack (which reads the shared files too)."""
        d = self.base / maya.DS4_QUANTS[key]
        pack = d / "maya-ds4"
        (pack / "tokenizer").mkdir(parents=True, exist_ok=True)
        (d / f"{key}-00001-of-00001.gguf").write_bytes(b"x" * 3000)
        (pack / "ds4.txt").write_text(f"model_dir {d}\nhidden 4096\n")
        (pack / "tensors.txt").write_text(f"file 0 {key}-00001-of-00001.gguf\nfile 1 ../Engram/tables-q6_k.gguf\n"
                                          "file 2 ../dspark/dspark.gguf\nfile 3 ../vision/vision.bin\nt blk.0.x\n")
        return d

    def setup(self, key: str, **kw) -> Path:
        d = self.quant(key)
        return maya.write_config_ds4(args(**kw), {"gpus": [{"index": 0}]}, {}, d / "maya-ds4", 65536, self.models, d, key)

    def listed(self) -> dict:
        return {m["quant"]: m["file"] for m in self.M.listing(self.root, None)["models"]}

    def installed(self) -> set:
        cat = self.P.catalog(self.root, {}, {"backend": "cuda"}, [86], other_sizes={})
        return {m["id"] for m in cat if m["installed"]}

    def test_one_size_keeps_the_name_it_always_had(self):
        p = self.setup("maya-xs")
        self.assertEqual(p.name, "maya-ds4.json")
        self.assertEqual(self.setup("maya-xs").name, "maya-ds4.json")      # (a setup again: the same config)
        self.assertEqual(self.listed(), {"Maya-XS": "maya-ds4.json"})

    def test_the_second_size_does_not_displace_the_first(self):
        xs = self.setup("maya-xs", host="0.0.0.0", api_key="k")
        before = xs.read_text()
        s = self.setup("maya-s")
        self.assertNotEqual(s, xs)
        self.assertEqual(xs.read_text(), before)                           # (the first one's config as it was)
        self.assertEqual(set(self.listed()), {"Maya-XS", "Maya-S"})
        self.assertEqual(self.installed() & {"deepseek-maya-xs", "deepseek-maya-s", "deepseek-maya-m"},
                         {"deepseek-maya-xs", "deepseek-maya-s"})
        self.assertEqual(self.M.leftovers(self.root)["items"], [])         # (no "files no model uses")
        c = json.loads(s.read_text())
        self.assertEqual((c["host"], c["api_key"]), ("0.0.0.0", "k"))      # (where the server listens, its key: kept)
        self.assertEqual(c["installer"]["ds4_quant"], "maya-s")
        self.assertIn(str(self.base / "Maya-S" / "maya-ds4"), c["args"])
        self.assertTrue(c["log"].endswith(s.stem + ".log"))                # (a log of its own)
        # each set up again: its own config, never a third and never the other's
        self.assertEqual(self.setup("maya-s"), s)
        self.assertEqual(self.setup("maya-xs"), xs)
        self.assertEqual(len(self.M.config_paths(self.root)), 2)
        self.assertEqual(json.loads(xs.read_text())["installer"]["ds4_quant"], "maya-xs")

    def test_after_the_displacement_both_come_back_without_a_download(self):
        """An install the bug already hit: maya-ds4.json is Maya-S's, Maya-XS's files are still on the disk."""
        self.setup("maya-s")
        self.quant("maya-xs")
        self.assertEqual([Path(i["path"]).name for i in self.M.leftovers(self.root)["items"]], ["Maya-XS"])
        p = self.setup("maya-xs")                                          # (the page's Download: its files are whole)
        self.assertNotEqual(p.name, "maya-ds4.json")
        self.assertEqual(self.listed()["Maya-S"], "maya-ds4.json")
        self.assertEqual(set(self.listed()), {"Maya-XS", "Maya-S"})
        self.assertEqual(self.M.leftovers(self.root)["items"], [])

    def test_amd_configs_side_by_side(self):
        hip = {"gpus": [{"index": 0}], "backend": "hip"}
        got = []
        with patch.object(maya, "hip_reserve_mib", return_value=1024), patch.object(maya, "nvidia_beside", return_value=False):
            for key in ("maya-xs", "maya-s"):
                d = self.quant(key)
                got.append(maya.write_config_ds4(args(backend="hip"), hip, {}, d / "maya-ds4", 65536, self.models, d, key))
        self.assertEqual(got[0].name, "maya-ds4-hip.json")
        self.assertTrue(got[1].name.endswith("-hip.json") and got[1] != got[0])
        self.assertEqual(set(self.listed()), {"Maya-XS", "Maya-S"})

    def test_removing_one_keeps_what_the_other_reads(self):
        xs, s = self.setup("maya-xs"), self.setup("maya-s")
        plan = self.M.delete_plan(self.root, s)
        self.assertTrue(plan["ok"], plan["why"])
        going = [Path(i["path"]) for i in plan["items"]]
        for g in going:                                                    # (nothing of Maya-XS's, nothing shared)
            self.assertTrue(self.M._within(g, self.base / "Maya-S"), g)
        self.M.delete(self.root, s, files=True)
        self.assertFalse((self.base / "Maya-S" / "maya-s-00001-of-00001.gguf").exists())
        for keep in ("Maya-XS/maya-xs-00001-of-00001.gguf", "Maya-XS/maya-ds4/tensors.txt", "dspark/dspark.gguf",
                     "vision/vision.bin", "Engram/tables-q6_k.gguf"):
            self.assertTrue((self.base / keep).exists(), keep)
        self.assertEqual(self.listed(), {"Maya-XS": xs.name})
        self.assertEqual(self.M.leftovers(self.root)["items"], [])
        # ... and the one in maya-ds4.json removed instead: the other stays, under its own name
        s = self.setup("maya-s")
        self.M.delete(self.root, xs, files=True)
        self.assertEqual(self.listed(), {"Maya-S": s.name})
        for keep in ("Maya-S/maya-s-00001-of-00001.gguf", "dspark/dspark.gguf", "vision/vision.bin",
                     "Engram/tables-q6_k.gguf"):
            self.assertTrue((self.base / keep).exists(), keep)
        self.assertEqual(self.setup("maya-s"), s)                          # (set up again: still its own config)


class SetupNamesTheDeepSeekVersion(unittest.TestCase):
    """The setup screen's header names the DeepSeek version this setup actually takes.  Reported on
    Discord (Kestrel 0.3.1): with 1214 Maya-XS chosen the files, the config and the dashboard were all
    1214, while the header kept saying "Set up DeepSeek-V4.1-Flash-1017 on your own GPUs." - the
    family's title was the 1017's own name (Q.MODEL).  These tests walk the real notification path
    (set_up -> set_up_ds4 -> S.model_named, serve_on_screen -> setup_title), not the splash renderer."""

    def names(self, fn):
        with patch.object(maya.S, "model_named") as named:
            try:
                fn()
            except KeyboardInterrupt:               # (the setup stops wherever the test puts the brake)
                pass
        return [c.args[0] for c in named.call_args_list]

    def setup_names(self, **a_kw):
        a = args(**a_kw)

        def run():
            with patch.object(maya, "choose_family", return_value="deepseek"), \
                 patch.object(maya, "configs", return_value=[]), \
                 patch.object(maya, "check_pc", side_effect=KeyboardInterrupt):
                maya.set_up(a, {})
        return self.names(run)

    def test_1214_names_1214_after_the_choice(self):
        got = self.setup_names(ds4_quant="1214-maya-xs")
        self.assertEqual(got[0], maya.DS4_FAMILY)                # (neutral while the version is unknown)
        self.assertEqual(got[-1], maya.DS4_1214)                 # (1214 from the choice on, through every step)
        self.assertNotIn(maya.DS4, got)                          # (a 1214 setup never says 1017)

    def test_a_legitimate_1017_still_names_1017(self):
        self.assertEqual(self.setup_names(ds4_quant="exl3")[-1], maya.DS4)

    def test_a_generic_deepseek_selection_claims_no_version_yet(self):
        # the header's first name is the family's own: it must not claim 1017 before the version is known
        def run():
            with patch.object(maya, "choose_family", return_value="deepseek"), \
                 patch.object(maya, "configs", return_value=[]), \
                 patch.object(maya, "choose_ds4_quant", side_effect=KeyboardInterrupt):
                maya.set_up(args(), {})
        self.assertEqual(self.names(run), [maya.DS4_FAMILY])

    def test_switching_versions_updates_the_name(self):
        self.assertEqual(self.setup_names(ds4_quant="1214-maya-xs")[-1], maya.DS4_1214)
        self.assertEqual(self.setup_names(ds4_quant="exl3")[-1], maya.DS4)
        self.assertEqual(self.setup_names(ds4_quant="1214-maya-xs")[-1], maya.DS4_1214)

    def test_a_1214_config_names_1214_on_the_start_screen(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "maya-deepseek-1214-maya-xs-hip.json"
            cfg.write_text(json.dumps({"exe": "maya-ds4", "args": [], "backend": "hip",
                                       "installer": {"family": "deepseek", "ds4_quant": "1214-maya-xs"}}),
                           encoding="utf-8")
            self.assertEqual(maya.setup_title(maya.read_json(cfg)), maya.DS4_1214)
            with patch.object(maya, "server_command", side_effect=KeyboardInterrupt), \
                 patch.object(maya.S, "model_named") as named:
                with self.assertRaises(KeyboardInterrupt):
                    maya.serve_on_screen(cfg, SimpleNamespace())
            named.assert_called_once_with(maya.DS4_1214)

    def test_an_older_deepseek_config_keeps_1017(self):
        # a config written before the 1214 existed is a 1017 config (config_key: no record -> its exl3)
        self.assertEqual(maya.setup_title({"exe": "maya-ds4", "args": [], "installer": {}}), maya.DS4)
        # and one the setup never wrote carries no version: the family's name, not a claimed 1017
        self.assertEqual(maya.setup_title({"exe": "maya-ds4", "args": []}), maya.DS4_FAMILY)

    def test_the_model_step_header_names_the_selected_version(self):
        # step 5 (the files, the pack) said "(DeepSeek-V4.1-Flash-1017)" for every quant, 1214 included
        src = Path(maya.__file__).read_text(encoding="utf-8")
        start = src.index("def set_up_ds4")
        end = src.index("\ndef ", start + 10)
        block = src[start:end]
        self.assertIn('step(5, f"the model ({ds4_named(quant)})")', block)
        self.assertNotIn('step(5, f"the model ({DS4})")', block)


if __name__ == "__main__":
    unittest.main()
