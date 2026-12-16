"""Regressions for the production stability driver: tools/hardware-validation/khv-prod-stability.sh, run on CPU
against stub engine runs.  The driver exists because a production measurement must not inherit the pinned driver's
harness (its tree, its tier pins, its continue-after-failure check loop), so what these tests hold it to is exactly
that: which binary and which configuration it runs, what it refuses to add to either, and where it stops.

No GPU, network or model download is required: the stubs answer for the tree's golden tool and (in GOLDEN=legacy) for
its bench, and the process table the engine's identity is read from is fabricated for the test and taken away again.

    python3 -m unittest tools.test_khv_prod_stability -v
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

# The settings the production config carries on the rig: Turbo, the split, the draft layer, the RAM headroom the
# automatic tiers read, and a sampling temperature the greedy fixture will override (declared, never hidden).
LIVE_ENV = {"MAYA_GLM_RESIDENT_TOPK": "4", "MAYA_GLM_SPLIT": "0", "MAYA_GLM_MTP_DECODE": "1",
            "MAYA_GLM_RAM_HEADROOM_GB": "16"}


# The fabricated process table both stubs stand their engine in.  A CPU-only regression has no /proc, so PROC names a
# directory to build one in: `STUB_ENGINE_EXE` stands in for a tree whose build symlink points at a different binary
# (the case the identity gate exists for), and STUB_NO_PROCESS for an engine that was never seen at all.
STUB_PROC = '''"""The fabricated /proc table the stubs put their engine in, and take out again on the way out."""
import atexit
import os
import shutil


def install_and_register(engine_dir=None, cfg_env=None):
    root = os.environ.get("PROC", "")
    if not root:
        return
    pid = 900000 + (os.getpid() % 90000)
    cwd = engine_dir or os.getcwd()
    image = os.environ.get("STUB_ENGINE_EXE") or os.path.join(cwd, "build-hip", "maya")
    d = os.path.join(root, str(pid))
    os.makedirs(d, exist_ok=True)
    os.symlink(image, os.path.join(d, "exe"))
    # the environment the kernel would report for the engine: what the bench passes down, plus what it puts in the
    # engine's environment from the config (what maya.py does - the real engine's settings line proves the config's
    # env reaches the process).  STUB_ENV_DROP names one the engine does not carry, for the case where a launcher
    # believes it set something the process never got.
    env = dict(os.environ)
    env.update({k: str(v) for k, v in (cfg_env or {}).items()})
    drop = os.environ.get("STUB_ENV_DROP")
    if drop:
        env.pop(drop, None)
    lie = os.environ.get("STUB_ENV_LIE")
    if lie and "=" in lie:
        n, _, v = lie.partition("=")
        env[n] = v
    with open(os.path.join(d, "environ"), "wb") as f:
        f.write(b"".join(("%s=%s" % kv).encode() + b"\\0" for kv in env.items()))
    with open(os.path.join(d, "cmdline"), "wb") as f:
        f.write(b"".join(x.encode() + b"\\0" for x in
                         (os.path.join(cwd, "build-hip", "maya"), "--serve", "--glm-pack", "pack")))
    with open(os.path.join(d, "ppid"), "w", encoding="utf-8") as f:
        print(os.getpid(), file=f)
    running, depth = os.getpid(), 0
    while running and depth < 6:
        p = os.path.join(root, str(running))
        os.makedirs(p, exist_ok=True)
        with open(os.path.join(p, "ppid"), "w", encoding="utf-8") as f:
            print(real_parent(running) or 1, file=f)
        running, depth = real_parent(running), depth + 1
    atexit.register(shutil.rmtree, d, True)


def real_parent(pid):
    import subprocess
    try:
        out = subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        return int(out) if out.isdigit() else 0
    except OSError:
        return 0
'''

# The tree's own bench, which is what GOLDEN=legacy runs: the engine answers its GEN line, and it is the one binary
# under test that does not answer this branch's.  It writes the tokens file the driver named, keeps the engine log
# maya_bench keeps only the newest of, and answers with different ids on the start STUB_BENCH_DIFF_AT numbers.
STUB_BENCH = '''#!/usr/bin/env python3
"""A stand-in for the production tree's `maya.py --bench --bench-tokens <file>`."""
import json
import os
import sys

argv = sys.argv[1:]
conf = argv[argv.index("--config") + 1]
tok = argv[argv.index("--bench-tokens") + 1]
log = os.environ["STUB_LOG"]
done = 0
if os.path.exists(log):
    for line in open(log, encoding="utf-8"):
        if line.strip() and json.loads(line).get("mode") == "bench":
            done += 1
raw = open(conf, "rb").read()
cfg = json.loads(raw.decode("utf-8"))
ids = [1, 2, 4] if os.environ.get("STUB_BENCH_DIFF_AT") == str(done) else [1, 2, 3]
names = ["decode %d" % i for i in range(1, int(os.environ.get("STUB_ANSWERS", "10")) + 1)]
os.makedirs(os.path.dirname(os.path.abspath(tok)), exist_ok=True)
json.dump({"model": "glm-5.3-flash", "version": "v0.2.4", "commit": "c4834081", "date": "2026-12-15",
           "gpus": "CUDA0,CUDA1", "context": cfg.get("context"), "choices": {}, "inputs": {}, "heads": {},
           "runs": {"this": [{n: list(ids) for n in names}]}},
          open(tok, "w", encoding="utf-8"))
print("  loaded in %s s" % os.environ.get("STUB_LOAD", "312"))
for _ in range(3):
    print("  decode    12.4 tokens/s  (256 tokens)")
for _ in range(6):
    print("  prompt    1030 tokens/s  (2048 tokens)")
slots = os.environ.get("STUB_BENCH_VRAM_SLOTS", "4701")
os.makedirs(".bench-logs", exist_ok=True)
with open(".bench-logs/this-r1.log", "w", encoding="utf-8") as f:
    _set = {k: v for k, v in (cfg.get("env") or {}).items() if "GLM" in k}
    if "=" in (os.environ.get("STUB_SETTINGS_LIE") or ""):
        _n, _, _v = os.environ["STUB_SETTINGS_LIE"].partition("=")
        _set[_n] = _v
    if not os.environ.get("STUB_NO_SETTINGS_LINE"):
        print("glm settings from the environment: " + ", ".join("%s=%s" % kv for kv in sorted(_set.items())), file=f)
    print("glm fast: CUDA0 layers [0,30) expert pool 24.0 GB, 64-107 slots/layer, tiers warm: 7176 experts", file=f)
    print("glm prefill: CUDA0 chunk 1/1, 2047 tokens | experts: staged 358, resident 2730", file=f)
    print("glm helper: CUDA1 computed 106451 experts in 40347 routes, 6929.4 ms, 18 cache swaps", file=f)
    print("glm fast: CUDA0 RAM tier 65.74 GB pinned", file=f)
    print("INFO decode_speed=12.4 vram_slots=%s ram_slots=4598 ctx=262144 layers=0-30 mtp=1 kv=870776832"
          " expert_slots=3568" % slots, file=f)
    print("VRAM dev=0 pci=0000:67:00.0 total=34208743424 slots=%s ctx=262144 layers=0-30" % slots, file=f)
    print("MemAvailable 91.2 GB free at load", file=f)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
import khv_stub_proc
if not os.environ.get("STUB_NO_PROCESS"):
    khv_stub_proc.install_and_register(cfg_env=cfg.get("env"))
with open(log, "a", encoding="utf-8") as f:
    print(json.dumps({"mode": "bench", "config": os.path.realpath(conf), "tokens": tok,
                      "config_sha256": __import__("hashlib").sha256(raw).hexdigest(),
                      "cwd": os.getcwd(), "ids": ids[0],
                      "engine_env": {k: v for k, v in os.environ.items() if k.startswith("MAYA_")}}), file=f)
import time
time.sleep(float(os.environ.get("STUB_HOLD", "0") or 0))
sys.exit(int(os.environ.get("STUB_BENCH_RC", "0")))
'''


class ProductionStabilityDriverTests(unittest.TestCase):
    DRIVER = ROOT / "tools" / "hardware-validation" / "khv-prod-stability.sh"

    STUB = '''#!/usr/bin/env python3
"""A stand-in for the production tree's tools/maya_golden.py: it does what STUB_PLAN says for this stage, records
everything the driver was asked to run with, and leaves behind the artifacts a real stage leaves - the saved set a
later --check reads, the raw token artifact, the engine log maya_bench keeps only the newest of."""
import hashlib, json, os, sys
argv = sys.argv[1:]


def flag(name, default=""):
    return argv[argv.index(name) + 1] if name in argv else default


conf = flag("--config")
scratch = flag("--dir").endswith("prime-scratch")
mode = "prime" if scratch else ("capture" if "--capture" in argv else "check")


def slug(s):
    import re
    return re.sub(r"[^a-z0-9]+", "-", (s or "model").lower()).strip("-") or "model"


def ids_hash(ids):
    import hashlib
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


# The pre-strict gate (GOLDEN=legacy): this tree's golden tool, asked over a tokens file somebody else's run wrote.
# It has no STRICT verdict and says nothing about placement - it compares the answers, and exits 0 the same, 1
# different, 2 nothing compared.  Its exit code is the stage's, so it is computed from the data, never replayed.
from_tokens = flag("--from-tokens")
if from_tokens:
    doc_t = json.loads(open(from_tokens, encoding="utf-8").read())
    now = {n: {"n": len(ids), "hash": ids_hash(ids), "tokens": list(ids)}
           for rnd in (doc_t.get("runs") or {}).get("this") or [] for n, ids in rnd.items()}
    set_path = os.path.join(flag("--dir"), "glm-5.3-flash-maya-s24-%s.json" % flag("--layout"))
    record = {"mode": mode, "gate": True, "strict": False, "dir": flag("--dir"), "layout": flag("--layout"),
              "from_tokens": from_tokens, "cwd": os.getcwd(), "config": os.path.realpath(conf),
              "answers": sorted(now), "rc": None}
    if "--capture" in argv:
        os.makedirs(flag("--dir"), exist_ok=True)
        json.dump({"model": "glm-5.3-flash", "machine": "stub", "layout": flag("--layout"),
                   "sets": [{"answers": {n: v for n, v in now.items()}, "inputs": {}, "rounds": 1}]},
                  open(set_path, "w", encoding="utf-8"))
        print("saved: %s - v0.2.4 c4834081, %d answers" % (flag("--dir"), len(now)))
        rc = 0
    else:
        saved = {}
        if os.path.exists(set_path):
            sets = json.load(open(set_path, encoding="utf-8")).get("sets") or []
            saved = (sets[-1] if sets else {}).get("answers") or {}
        both = [n for n in sorted(saved) if n in now]
        if not both:
            print("NOTHING compared: no request in the saved set was answered again")
            rc = 2
        else:
            diffs = [n for n in both if saved[n].get("hash") != now[n]["hash"]]
            for n in diffs:
                was, off = saved[n].get("tokens") or [], 0
                while off < min(len(was), len(now[n]["tokens"])) and was[off] == now[n]["tokens"][off]:
                    off += 1
                print("  DIFF  %s: differs from token %d (saved %s, now %s)"
                      % (n, off, was[off] if off < len(was) else "end",
                         now[n]["tokens"][off] if off < len(now[n]["tokens"]) else "end"))
            print("  %s: %d request(s) compared, %d differ, %d not compared"
                  % ("DIFF" if diffs else "PASS", len(both), len(diffs), len(now) + len(saved) - 2 * len(both)))
            rc = 1 if diffs else 0
    record["rc"] = rc
    with open(os.environ["STUB_LOG"], "a", encoding="utf-8") as f:
        print(json.dumps(record), file=f)
    sys.exit(rc)

plan = json.loads(os.environ.get("STUB_PLAN", "{}"))
log = os.environ["STUB_LOG"]
seen = 0
if os.path.exists(log):
    for line in open(log, encoding="utf-8"):
        if line.strip() and json.loads(line)["mode"] == mode:
            seen += 1
spec = plan.get(mode, 0)
rc = int(spec[min(seen, len(spec) - 1)] if isinstance(spec, list) else spec)
raw = open(conf, "rb").read()
cfg = json.loads(raw.decode("utf-8"))
record = {"mode": mode, "strict": "--strict" in argv, "dir": flag("--dir"), "layout": flag("--layout"),
          "cwd": os.getcwd(), "config": os.path.realpath(conf), "config_sha256": hashlib.sha256(raw).hexdigest(),
          "config_env": cfg.get("env") or {}, "context": cfg.get("context"), "gpu": cfg.get("gpu"),
          "exe_named_by_config": cfg.get("exe"), "keep": flag("--keep-tokens"), "rc": rc,
          "engine_env": {k: v for k, v in os.environ.items()
                         if k.startswith(("MAYA_", "GLM_CB", "PROBE_", "LD_PRE", "HIP_", "CUDA_", "ROCR_"))}}

# what the start was: the layout line the report reads, the phase throughputs, the STRICT verdict.  A check's failure
# is named by what differs (tokens, placement, config) or is not known at all (unc), which is the split the driver
# reports, so the stub has to produce the same lines the real gate produces.
kind = os.environ.get("STUB_KIND", "answers")
print("  loaded in %s s" % os.environ.get("STUB_LOAD", "312"))
for _ in range(3):
    print("  decode    12.4 tokens/s  (256 tokens)")
for _ in range(6):
    print("  prompt    1030 tokens/s  (2048 tokens)")
print("  layout: GPUs: CUDA0,CUDA1 | engine: engine_kind=glm-fast vram_slots=4701 ram_slots=4598")
if "--capture" in argv:
    answers = {"decode%d" % i: {"tokens": [i]} for i in range(int(os.environ.get("STUB_ANSWERS", "10")))}
    where = os.path.join(flag("--dir"), "glm-5.3-flash-maya-s24-%s.json" % flag("--layout"))
    os.makedirs(os.path.dirname(where), exist_ok=True)
    json.dump({"model": "glm-5.3-flash", "machine": "stub", "layout": flag("--layout"),
               "config": os.path.basename(conf), "sets": [{"answers": answers, "inputs": {}, "placement": [],
                                                           "rounds": 1}]}, open(where, "w", encoding="utf-8"))
    print("saved: %s - v1.2.14 deadbeef, %d answers" % (flag("--dir"), len(answers)))
elif "--check" in argv:
    if rc == 1 and kind == "answers":
        print("  DIFF  decode 2: differs from token 49 (saved 14615, now 50838)")
        print("  FAIL  answer decode 2: differs from token 49 (saved 14615, now 50838)")
    elif rc == 1 and kind == "placement":
        print("  FAIL  placement CUDA0 slots a layer: 4701 -> 4663")
    elif rc == 1 and kind == "config":
        print("  FAIL  config env MAYA_GLM_POOL_GB: (absent) -> 12")
    if rc == 2:
        print("  unc   no per-device placement on both sides (the artifact predates it)")
    print("  STRICT %s: 10/10 request(s) compared, %d differ, 0 not compared, %d gate finding(s)"
          % ({0: "PASS", 1: "DIFF"}.get(rc, "INCONCLUSIVE"), 1 if rc == 1 and kind == "answers" else 0,
             1 if rc == 1 else 0))

# where the experts sat, as the token artifact states it - and drifted by one tier on the first check when asked to
devices = {"CUDA0": {"layers": "[0,30)", "slots a layer": "4701", "pool slots": "141030", "RAM-tier slots": "1769",
                     "expert pool GB": "24.0"},
           "CUDA1": {"layers": "[30,78)", "slots a layer": "4701", "pool slots": "225648", "RAM-tier slots": "2829",
                     "expert pool GB": "12.0"}}
if os.environ.get("STUB_DRIFT") and mode == "check":
    devices["CUDA0"]["slots a layer"] = "4663"
keep = flag("--keep-tokens")
if keep:
    os.makedirs(keep, exist_ok=True)
    n = 1
    while os.path.exists(os.path.join(keep, "tokens-%d.json" % n)):
        n += 1
    json.dump({"runs": {"this": [{"decode 1": [1, 2, 3]}]},
               "placement": {"this": [{"log": {"GPUs": "CUDA0,CUDA1", "split": "0-29,30-77"},
                                      "devices": devices}]}},
              open(os.path.join(keep, "tokens-%d.json" % n), "w", encoding="utf-8"))

# the engine log: maya_bench keeps only the newest start's, which is why the driver copies it per stage.  What the
# start says about its own tiers is the record of where it placed (and, for the legacy gate, the only one there is),
# so it carries the same numbers the token artifact does - and drifts with STUB_DRIFT, which is what the driver's
# placement comparison has to catch.
os.makedirs(".bench-logs", exist_ok=True)
slots = "4663" if (os.environ.get("STUB_DRIFT") and mode == "check") else "4701"
with open(".bench-logs/this-r1.log", "w", encoding="utf-8") as f:
    _set = {k: v for k, v in (cfg.get("env") or {}).items() if "GLM" in k}
    if "=" in (os.environ.get("STUB_SETTINGS_LIE") or ""):
        _n, _, _v = os.environ["STUB_SETTINGS_LIE"].partition("=")
        _set[_n] = _v
    if not os.environ.get("STUB_NO_SETTINGS_LINE"):
        print("glm settings from the environment: " + ", ".join("%s=%s" % kv for kv in sorted(_set.items())), file=f)
    print("glm fast: CUDA0 expert pool [0,30) 4701 slots a layer - experts: staged %s"
          % os.environ.get("STUB_STAGED", "7176"), file=f)
    print("INFO decode_speed=12.4 vram_slots=%s ram_slots=4598 ctx=262144 layers=0-30 mtp=1 kv=870776832"
          " expert_slots=3568" % slots, file=f)
    print("VRAM dev=0 pci=0000:67:00.0 total=34208743424 slots=%s ctx=262144 layers=0-30" % slots, file=f)
    print("MemAvailable 91.2 GB free at load", file=f)

# --- the process table this stage's engine appears in (see khv_stub_proc) ---------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import khv_stub_proc
if not os.environ.get("STUB_NO_PROCESS"):
    khv_stub_proc.install_and_register(cfg_env=cfg.get("env"))

with open(log, "a", encoding="utf-8") as f:
    print(json.dumps(record), file=f)
# a real engine lives for the whole stage; the stub answers instantly, so STUB_HOLD keeps it alive long enough for
# the verifier running beside the stage to read the table
hold = float(os.environ.get("STUB_HOLD", "0") or 0)
if hold:
    import time
    time.sleep(hold)
sys.exit(rc)
'''

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.tree = self.tmp / "kestrel"                     # the installed tree: production's, in miniature
        self.cfg_path = self.tree / "maya-maya-s24-hip.json"
        for d in ("build-hip", "tools"):
            (self.tree / d).mkdir(parents=True)
        self.exe = self.tree / "build-hip" / "maya"
        self.exe.write_text("#!/bin/sh\n# the installed production build\nexit 0\n", encoding="utf-8")
        self.exe.chmod(0o755)
        (self.tree / "tools" / "khv_stub_proc.py").write_text(STUB_PROC, encoding="utf-8")
        bench = self.tree / "tools" / "maya_bench.py"
        bench.write_text('# bench: --bench-tokens <file> writes the token artifact\n', encoding="utf-8")
        self.bench = bench
        maya = self.tree / "maya.py"
        maya.write_text(STUB_BENCH, encoding="utf-8")
        maya.chmod(0o755)
        # what --bench cuts its prompts from (maya.py's bench_prompt_text): a tree without these asks for nothing
        (self.tree / "README.md").write_text("# the product\n", encoding="utf-8")
        (self.tree / "docs").mkdir()
        (self.tree / "docs" / "SETTINGS.md").write_text("settings\n", encoding="utf-8")
        (self.tree / "bench" / "results").mkdir(parents=True)
        (self.tree / "bench" / "results" / "2026-12-11.md").write_text("results\n", encoding="utf-8")
        (self.tree / "tools" / "maya_golden.py").write_text(self.STUB, encoding="utf-8")
        self.calls = self.tmp / "calls.jsonl"
        self.fake_proc = self.tmp / "proc"
        self.fake_proc.mkdir()
        self.n = 0
        self.live_config()

    def live_config(self, env=None, **over):
        """The live installed config: what production actually runs, with Turbo and automatic tiers."""
        cfg = {"backend": "hip", "model": "maya-s24", "context": 262144, "gpu": [0, 1],
               "args": ["--model", "/models/glm-5.3.gguf"], "sampling": {"temperature": 1.0, "top_p": 0.95},
               "env": dict(LIVE_ENV if env is None else env)}
        cfg.update(over)
        self.cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        return cfg

    def sha(self, path=None):
        return hashlib.sha256((path or self.exe).read_bytes()).hexdigest()

    def driver_env(self, plan=None, expect=True, **over):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("MAYA_", "GLM_CB", "PROBE_", "STUB_", "EXPECT_", "LD_PRE"))
               and k not in ("G", "HV", "LAY", "PRIME", "CHECKS", "SAMPLE", "FIXED", "PROC", "PY",
                             "PROD_TREE", "PROD_CFG", "ARTIFICIAL")}
        self.n += 1
        env.update(HOME=str(self.tmp), STUB_PLAN=json.dumps(plan or {}), STUB_LOG=str(self.calls),
                   PROC=str(self.fake_proc), G=str(self.tmp / ("prod-%d" % self.n)),
                   PROD_TREE=str(self.tree), PROD_CFG=str(self.cfg_path),
                   EXEV_TRIES="10", EXEV_DELAY="0.1", STUB_HOLD="0.6")
        if expect:
            env["EXPECT_PROD_SHA"] = self.sha()
        env.update(over)
        return env

    def run_driver(self, plan=None, expect=True, **over):
        env = self.driver_env(plan, expect, **over)
        r = subprocess.run(["bash", str(self.DRIVER)], capture_output=True, env=env, text=True, timeout=240)
        return r.returncode, r.stdout + r.stderr

    def asked(self):
        if not self.calls.exists():
            return []
        return [json.loads(line) for line in self.calls.read_text(encoding="utf-8").splitlines() if line.strip()]

    def modes(self):
        return [c["mode"] for c in self.asked()]

    def g(self, out):
        """The evidence directory the driver named - it is timestamped when the caller does not say.  A rehearsal
        names no manifest, so the resolved-configuration line is the other place the directory appears."""
        for line in out.splitlines():
            if "manifest:" in line and "/" in line:
                return Path(line.split("manifest:", 1)[1].strip().split(" (")[0]).parent
        for line in out.splitlines():
            if line.startswith("@@prod-resolved "):
                return Path(line.split(None, 2)[1]).parent
        raise AssertionError("the driver never named its evidence directory:\n" + out)

    def manifest(self, out):
        return json.loads((self.g(out) / "prod-manifest.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ the run's shape
    def test_a_production_run_primes_once_then_captures_then_checks_that_capture_six_times(self):
        code, out = self.run_driver()
        self.assertEqual(code, 0, out)
        self.assertEqual(self.modes(), ["prime"] + ["capture"] + ["check"] * 6, out)
        self.assertIn("@@PROD-VERDICT prime=0 capture=0 AA1=0 AA2=0 AA3=0 AA4=0 AA5=0 AA6=0", out)
        self.assertIn("@@PROD-DONE rc=0 (6 strict production checks)", out)
        strict = [c["strict"] for c in self.asked()]
        self.assertEqual(strict, [False, False] + [True] * 6,
                         "the two runs that write answers are not checks; every re-check is strict")
        self.assertIn("@@prod-throughput decode t/s [12.4, 12.4, 12.4]", out)

    def test_the_prime_is_discarded_as_an_answer_and_kept_as_evidence(self):
        """A first start and every later one have been measured to differ, so the prime is neither counted with the
        capture's saved set nor thrown away."""
        code, out = self.run_driver()
        self.assertEqual(code, 0, out)
        g = self.g(out)
        self.assertFalse((g / "prime-scratch").exists(), "the discarded answers must not sit where a --check looks")
        self.assertTrue((g / "prime" / "stage.log").exists())
        self.assertEqual(json.loads((g / "prime" / "identity.json").read_text(encoding="utf-8"))["verdict"], "MATCH")
        self.assertTrue(list((g / "prime" / "tokens").glob("tokens-*.json")))
        self.assertTrue(list((g / "prime" / "discarded-answers").glob("*prod.json")),
                        "the answers the prime gave are kept as evidence, out of the comparison's sight")
        saved = next(g.glob("*prod.json"))
        doc = json.loads(saved.read_text(encoding="utf-8"))
        self.assertEqual(len(doc["sets"]), 1, "the capture is one run, not the prime and the capture")
        man = self.manifest(out)
        self.assertTrue([s for s in man["stages"] if s["stage"] == "prime"][0]["prime"])
        self.assertEqual(man["summary"]["primed"], 1)
        self.assertEqual(man["summary"]["starts"], 7, "capture and six checks, the prime kept apart")

    def test_a_failing_prime_starts_no_capture(self):
        code, out = self.run_driver({"prime": 1})
        self.assertEqual(code, 1, out)
        self.assertEqual(self.modes(), ["prime"])
        self.assertEqual(self.manifest(out)["stopped_at"], "prime")
        self.assertTrue((self.g(out) / "prime" / "stage.log").exists(),
                        "a first start that cannot answer is a finding, and its evidence has to survive")

    def test_a_capture_that_answered_less_than_the_fixture_starts_no_check(self):
        """A strict check of four saved answers calls that four of four; the fixture is ten."""
        code, out = self.run_driver({}, STUB_ANSWERS="4")
        self.assertEqual(code, 2, out)
        self.assertEqual(self.modes(), ["prime", "capture"])
        self.assertIn("capture answered 4", self.manifest(out)["stopped_at"])

    # ------------------------------------------------------------------ stopping, not continuing
    def test_the_first_check_that_does_not_pass_ends_the_run(self):
        code, out = self.run_driver({"check": [1, 0, 0, 0, 0, 0]})
        self.assertEqual(code, 1, out)
        self.assertEqual(self.modes(), ["prime", "capture", "check"],
                         "a run that continued after a difference would measure a box that has already diverged")
        man = self.manifest(out)
        self.assertEqual(man["verdict"]["AA1"], "1")
        self.assertNotIn("AA2", man["verdict"])
        self.assertIn("check 1", man["stopped_at"])

    def test_a_check_the_gate_cannot_answer_ends_the_run_too(self):
        code, out = self.run_driver({"check": [2]})
        self.assertEqual(code, 2, out)
        self.assertEqual(self.modes(), ["prime", "capture", "check"])
        self.assertIn("cannot-say", self.manifest(out)["stopped_at"])

    def test_a_token_difference_and_a_tier_difference_are_reported_as_different_findings(self):
        """The strict gate exits 1 for both, and they mean different things: one is arithmetic, the other is the run
        not being the run it is compared against."""
        for kind, expect in (("answers", "answers"), ("placement", "placement"), ("config", "config")):
            with self.subTest(kind=kind):
                self.calls.unlink(missing_ok=True)
                code, out = self.run_driver({"check": [1]}, STUB_KIND=kind, STUB_DRIFT=kind or "")
                self.assertEqual(code, 1, out)
                line = [l for l in out.splitlines() if l.startswith("@@prod-kind AA1")]
                self.assertEqual(len(line), 1, out)
                self.assertIn("kind=%s" % expect, line[0], out)
                if kind == "placement":
                    self.assertIn("answers=0", line[0], "a moved tier says nothing about the arithmetic")
                    self.assertIn("@@prod-placement AA1 differs from the capture", out)
                if kind == "answers":
                    self.assertIn("answers=1", line[0], out)

    # ------------------------------------------------------------------ what it runs, and refuses to add
    def test_the_run_uses_the_live_config_except_for_the_stated_peer_hop(self):
        code, out = self.run_driver()
        self.assertEqual(code, 0, out)
        g = self.g(out)
        live = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        used = json.loads((g / "prod-config.json").read_text(encoding="utf-8"))
        self.assertEqual(used["env"].get("MAYA_GLM_P2P"), "0", "the peer hop is stated, not assumed off")
        self.assertEqual({k: v for k, v in used.items() if k != "env"}, {k: v for k, v in live.items() if k != "env"},
                         "the copy must be the live config: context, gpu, args, sampling and everything else")
        self.assertEqual({k: v for k, v in used["env"].items() if k != "MAYA_GLM_P2P"}, live["env"],
                         "and no other environment key changed")
        self.assertEqual((g / "production-config.snapshot.json").read_bytes(),
                         self.cfg_path.read_bytes(), "what production asked is snapshotted before anything runs")
        called = self.asked()[0]
        self.assertEqual(called["config_sha256"], hashlib.sha256((g / "prod-config.json").read_bytes()).hexdigest())
        self.assertEqual(called["context"], 262144)
        self.assertEqual(called["gpu"], [0, 1])
        self.assertIn("@@prod-deviation MAYA_GLM_P2P stated as 0", out)

    def test_production_turbo_and_sampling_deviation_are_stated_not_assumed(self):
        code, out = self.run_driver()
        self.assertEqual(code, 0, out)
        self.assertIn("@@prod-turbo MAYA_GLM_RESIDENT_TOPK=4 MAYA_GLM_RESIDENT_SKIP_W=(unset)", out)
        self.assertIn("(il != mtp_il_)", out)
        self.assertIn('"temperature": 1.0', out, "the deviation from production sampling is named by value")
        # what the values mean is said from the code, and what would prove them is named: no line of this driver's own
        # prose is allowed to read as evidence that an approximation was on or off in the process that answered
        self.assertIn("src/kernels/cuda/glm_fast.cu:8287-8297", out)
        self.assertIn("Proof is per stage: @@engine-env", out)
        self.assertIn("@@prod-approx unchanged by this run", out)
        self.assertNotIn("effective:", out)
        stage = [s for s in self.manifest(out)["stages"] if s["stage"] == "AA1"][0]
        self.assertIn("@@prod-engine-env AA1 OK MAYA_GLM_P2P=0", out)
        self.assertEqual(stage["engine_settings"].split()[0], "OK")
        self.assertEqual(stage["engine_identity"]["proc_env_status"], "OK")
        self.assertEqual(stage["env"]["MAYA_GLM_RESIDENT_TOPK"], "4", "the config's Turbo reaches the engine record")
        self.assertEqual(stage["env"]["MAYA_GLM_SPLIT"], "0")
        self.assertEqual(stage["env"]["MAYA_GLM_P2P"], "0")
        self.assertEqual(stage["env"]["MAYA_BENCH_LOCK_OK"], "1")
        for name in stage["env"]:
            self.assertFalse(name.startswith(("MAYA_GLM_POOL_GB", "MAYA_GLM_RAM_GB", "MAYA_GLM_VRAM_GB")),
                             "nothing pinned a tier: %s is in the record" % name)

    def test_a_pinned_tier_in_the_callers_environment_refuses_before_anything_starts(self):
        for name in ("MAYA_GLM_POOL_GB", "MAYA_GLM_RAM_GB", "GLM_CB_DIR"):
            with self.subTest(name=name):
                code, out = self.run_driver({}, **{name: "12"})
                self.assertEqual(code, 2, out)
                self.assertIn(name, out)
                self.assertFalse(self.calls.exists(),
                                 "no stage started: a pinned or instrumented engine is not production")

    def test_a_pinned_tier_in_the_production_config_refuses(self):
        self.live_config(env=dict(LIVE_ENV, MAYA_GLM_RAM_GB="24"))
        code, out = self.run_driver()
        self.assertEqual(code, 2, out)
        self.assertIn("MAYA_GLM_RAM_GB", out)
        self.assertEqual(self.modes(), [])

    def test_p2p_on_in_the_environment_refuses(self):
        code, out = self.run_driver({}, MAYA_GLM_P2P="1")
        self.assertEqual(code, 2, out)
        self.assertIn("MAYA_GLM_P2P=1", out)
        self.assertEqual(self.modes(), [])

    def test_the_binary_has_to_be_the_one_this_run_named(self):
        code, out = self.run_driver({}, EXPECT_PROD_SHA="0" * 64)
        self.assertEqual(code, 2, out)
        self.assertIn("this run was told to expect", out)
        self.assertEqual(self.modes(), [])
        self.calls.unlink(missing_ok=True)
        code, out = self.run_driver(expect=False)
        self.assertEqual(code, 2, out)
        self.assertIn("EXPECT_PROD_SHA is empty", out)
        self.assertEqual(self.modes(), [])

    def test_a_config_naming_another_binary_refuses_because_nobody_would_know_what_answered(self):
        """maya.py execs the tree's build symlink, not the config's `exe`; when they name different files the answer
        of a production run belongs to a binary this run cannot name (that is what 2026-12-14 was)."""
        other = self.tmp / "somewhere-else" / "maya"
        other.parent.mkdir()
        other.write_text("#!/bin/sh\n# a different build\n", encoding="utf-8")
        self.live_config(exe=str(other))
        code, out = self.run_driver()
        self.assertEqual(code, 2, out)
        self.assertIn("maya.py execs the tree", out)
        self.assertEqual(self.modes(), [])

    def test_an_engine_that_is_not_the_production_binary_stops_the_run_after_its_evidence(self):
        """The gate reads the running image, not the config: a tree whose symlink was repointed at a diagnostic build
        must not be reported as a production answer."""
        stranger = self.tmp / "diagnostic" / "maya-kda-fp4"
        stranger.parent.mkdir()
        stranger.write_text("#!/bin/sh\n# the instrumented build\n", encoding="utf-8")
        code, out = self.run_driver({}, STUB_ENGINE_EXE=str(stranger))
        self.assertEqual(code, 1, out)
        self.assertEqual(self.modes(), ["prime"], "nothing continues after an unidentifiable engine")
        man = self.manifest(out)
        self.assertEqual(man["stopped_at"], "engine identity (prime)")
        self.assertTrue((self.g(out) / "prime" / "stage.log").exists(),
                        "the stage that stopped the run keeps its evidence, wherever it stopped")
        self.assertTrue((self.g(out) / "prime" / "identity.json").exists())

    def test_a_stranger_engine_on_the_box_refuses_to_share_the_run(self):
        """Two engines on the card and the automatic tiers size themselves from both: the run refuses rather than
        measuring two processes at once, and never kills the stranger."""
        pid = "987654"
        d = self.fake_proc / pid
        d.mkdir()
        (d / "exe").symlink_to(self.exe)
        (d / "cmdline").write_bytes(b"".join(x.encode() + b"\0" for x in ("/some/maya", "--serve")))
        (d / "ppid").write_text("1\n", encoding="utf-8")
        code, out = self.run_driver()
        self.assertEqual(code, 2, out)
        self.assertIn("@@foreign-engine", out)
        self.assertIn("stop that run first", out)
        self.assertEqual(self.modes(), [])

    def test_a_shared_evidence_directory_refuses(self):
        env = self.driver_env()
        g = Path(env["G"])
        g.mkdir(parents=True)
        (g / "somebody-else.json").write_text("{}", encoding="utf-8")
        r = subprocess.run(["bash", str(self.DRIVER)], capture_output=True, env=env, text=True, timeout=120)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("not empty", r.stdout + r.stderr)
        self.assertEqual(self.modes(), [])

    def test_a_tree_whose_golden_tool_lacks_the_flags_refuses_before_the_engine_starts(self):
        """The tree's own tool is what answers, so the gate has to be in it: an arm that died on an unknown flag after
        the engine loaded would leave no raw token artifact, which is the one thing an unreproducible answer is read
        from.  The pre-gate tool is emulated by taking the flag out of the stub."""
        original = (self.tree / "tools" / "maya_golden.py").read_text(encoding="utf-8")
        for flag, without in (("--strict", '"--strict" in argv'), ("--keep-tokens", 'flag("--keep-tokens")')):
            with self.subTest(flag=flag):
                text = original.replace(without, '"--absent" in argv' if flag == "--strict" else 'flag("--absent")')
                self.assertNotIn(flag, text, "the emulation actually removed the flag")
                (self.tree / "tools" / "maya_golden.py").write_text(text, encoding="utf-8")
                self.calls.unlink(missing_ok=True)
                code, out = self.run_driver()
                self.assertEqual(code, 2, out)
                self.assertIn(flag, out)
                self.assertEqual(self.modes(), [])
                (self.tree / "tools" / "maya_golden.py").write_text(original, encoding="utf-8")

    def test_declared_isolation_rewrites_are_applied_and_everything_else_stays_the_live_config(self):
        """Production names its expert profile and its server log by absolute path inside the tree it serves from, so
        running its config untouched means this run rewrites production's learned state.  The way out is to say so and
        rewrite the paths into an isolated tree - which is only honest if nothing else changed."""
        self.live_config(cwd="/srv/kestrel",
                         args=["--glm-pack", "/models/pack", "--max-context", "262144",
                               "--expert-profile", "/srv/kestrel/data/expert-profile-glm.bin"],
                         log="/srv/kestrel/maya-maya-s24-hip.log")
        iso = self.tmp / "iso"
        code, out = self.run_driver(DEV_CWD=str(iso), DEV_PATH="/srv/kestrel/data>%s/data;"
                                                                       "/srv/kestrel/maya-maya-s24-hip.log>"
                                                                       "%s/engine.log" % (iso, iso))
        self.assertEqual(code, 0, out)
        used = json.loads((self.g(out) / "prod-config.json").read_text(encoding="utf-8"))
        self.assertEqual(used["cwd"], str(iso))
        self.assertEqual(used["args"], ["--glm-pack", "/models/pack", "--max-context", "262144",
                                        "--expert-profile", str(iso / "data/expert-profile-glm.bin")])
        self.assertEqual(used["log"], str(iso / "engine.log"))
        self.assertEqual({k: v for k, v in used["env"].items() if k != "MAYA_GLM_P2P"}, LIVE_ENV,
                         "Turbo and the rest of the environment survive a declared rewrite untouched")
        self.assertEqual(used["gpu"], [0, 1])
        self.assertIn("@@prod-verified the copy reduces to the live config when the declared deviations are undone",
                      out)
        self.assertIn("@@prod-deviation cwd /srv/kestrel ->", out)
        dev = json.loads((self.g(out) / "prod-resolved.json").read_text(encoding="utf-8"))["declared_deviations"]
        self.assertEqual(dev["cwd"], {"live": "/srv/kestrel", "run": str(iso)})
        self.assertEqual([d["from"] for d in dev["path_rewrites"]],
                         ["/srv/kestrel/data", "/srv/kestrel/maya-maya-s24-hip.log"])

    def test_a_rewrite_that_could_not_be_taken_back_refuses_because_the_run_no_longer_knows_its_config(self):
        """Two names mapping to one string is the case a one-way transform hides: undoing it does not give the live
        config back, and a run that cannot state what it ran cannot report what reproduced."""
        self.live_config(cwd="/srv/kestrel", log="/alias/data/profile.bin")
        code, out = self.run_driver(DEV_PATH="/srv/kestrel>/alias/data")
        self.assertEqual(code, 2, out)
        self.assertIn("did not declare", out)
        self.assertEqual(self.modes(), [])

    def test_a_config_that_names_the_same_build_by_another_path_is_accepted_and_recorded(self):
        """What has to agree is the build, not the spelling: maya.py execs the tree's binary, and a config that names a
        second path to the same bytes says the same thing about it."""
        twin = self.tmp / "installed" / "maya"
        twin.parent.mkdir()
        shutil.copy2(self.exe, twin)
        self.live_config(exe=str(twin))
        code, out = self.run_driver()
        self.assertEqual(code, 0, out)
        res = json.loads((self.g(out) / "prod-resolved.json").read_text(encoding="utf-8"))
        self.assertEqual(res["config_exe"], str(twin.resolve()))
        self.assertEqual(res["config_exe_sha256"], self.sha())
        self.assertEqual(res["sha256"], self.sha())

    def test_preflight_rehearses_the_run_and_starts_no_engine(self):
        """A production start costs ten minutes of loading: every check that costs nothing runs first, and saying so
        out loud is what lets a rig be checked before an engine is paid for."""
        code, out = self.run_driver({}, PREFLIGHT="1")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.modes(), [], "no stage, so no engine")
        self.assertIn("@@prod-preflight OK", out)
        self.assertIn("prompt text: 3 of README.md / docs/*.md / bench/results/*.md present", out)
        self.assertIn("@@prod-verified the copy reduces to the live config", out)
        self.assertTrue((self.g(out) / "prod-resolved.json").exists())

    def test_a_tree_with_no_prompt_text_refuses_before_the_engine_starts(self):
        """--bench cuts its prompts out of the tree's own docs.  An isolated harness tree built from the .py files
        alone sends a request with no tokens, and the engine's answer to that - after a full load, with its identity
        matching - is `ERR malformed GEN line`: measured twice on 2026-12-15, with each instrument, for want of this
        check.  The prompt text costs nothing to look for."""
        (self.tree / "README.md").unlink()
        shutil.rmtree(self.tree / "docs")
        shutil.rmtree(self.tree / "bench")
        code, out = self.run_driver()
        self.assertEqual(code, 2, out)
        self.assertIn("no README.md, docs/*.md or bench/results/*.md", out)
        self.assertIn("malformed GEN line", out)
        self.assertEqual(self.modes(), [], "an engine that would only be refused was never started")

    def test_the_manifest_records_which_engine_answered_and_what_it_was_doing(self):
        code, out = self.run_driver({"check": [0, 1]}, CHECKS="2")
        self.assertEqual(code, 1, out)
        man = self.manifest(out)
        stage = [s for s in man["stages"] if s["stage"] == "capture"][0]
        self.assertEqual(stage["exe"], str(self.exe.resolve()))
        self.assertEqual(stage["sha256"], self.sha())
        self.assertEqual(stage["config_sha256"],
                         hashlib.sha256((self.g(out) / "prod-config.json").read_bytes()).hexdigest())
        self.assertEqual(stage["production_config_sha256"], self.sha(self.cfg_path))
        self.assertEqual(stage["tier_state"], 7176, "which expert state the start took, from its own engine log")
        self.assertEqual(stage["mem_avail_gb"], 91.2)
        self.assertEqual(stage["decode_tps"], [12.4] * 3)
        self.assertEqual(stage["prompt_tps"], [1030.0] * 6)
        self.assertEqual(stage["load_s"], 312.0)
        self.assertEqual(sorted(stage["placement"][0]), ["CUDA0", "CUDA1"])
        self.assertEqual(stage["forbidden_env_present"], [])
        self.assertEqual(stage["engine_identity"]["verdict"], "MATCH", out)
        self.assertTrue(Path(stage["tokens"]).exists())

    # ------------------------------------------------- the legacy instrument: an engine this branch's harness cannot drive
    def test_legacy_mode_runs_the_trees_own_bench_and_gates_the_tokens_it_wrote(self):
        """The installed engine of 2026-12-11 answers this branch's GEN line with `ERR malformed GEN line`, so an
        installed build is measured with its own bench - and the gate then reads the tokens file that very start
        wrote, which is only honest if the driver names that file and keeps it."""
        code, out = self.run_driver({}, GOLDEN="legacy")
        self.assertEqual(code, 0, out)
        asked = self.asked()
        self.assertEqual([c["mode"] for c in asked if not c.get("gate")], ["bench"] * 8,
                         "every start is the tree's own bench: no gate touching the engine")
        self.assertEqual([c["mode"] for c in asked if c.get("gate")], ["prime", "capture"] + ["check"] * 6)
        self.assertEqual([c["strict"] for c in asked if c.get("gate")], [False] * 8,
                         "the tree's tool has no strict gate to pass")
        g = self.g(out)
        for c in [c for c in asked if c.get("gate")]:
            self.assertTrue(Path(c["from_tokens"]).exists(), c["from_tokens"])
            self.assertTrue(c["from_tokens"].startswith(str(g)),
                            "the raw artifact of a gated start is in this run's evidence dir: %s" % c)
        self.assertIn("@@PROD-DONE rc=0 (6 legacy production checks)", out)
        stage = [s for s in self.manifest(out)["stages"] if s["stage"] == "AA1"][0]
        self.assertEqual(stage["instrument"], "legacy")
        # the tiers the start warmed to, not what one prompt chunk staged; and the RAM tier read as itself, not as the
        # VRAM tier whose spelling contains it
        self.assertEqual(stage["tier_state"], 7176, "read from the bench's engine log, not from a gate")
        self.assertEqual(stage["placement_facts"]["prefill_staged"], "358")
        self.assertEqual(stage["placement_facts"]["vram_slots"], "4701")
        self.assertEqual(stage["placement_facts"]["ram_slots"], "4598")
        # the share of the MoE work the helper card took, and the ring the start warmed: placement alone said two runs
        # were alike while the experts they computed differed by a factor of two
        self.assertEqual(stage["placement_facts"]["warmed_experts"], "7176")
        self.assertEqual(stage["placement_facts"]["helper_experts"], "106451")
        self.assertEqual(stage["placement_facts"]["helper_routes"], "40347")
        first = [l for l in out.splitlines() if l.startswith("@@prod-kind ")][0]
        self.assertIn("saved=1", first, out)
        self.assertIn("kind=not-a-check", first,
                      "a start that wrote answers and compared none is not an engine that failed to answer")
        self.assertEqual(sorted(stage["placement_facts"]["vram_devices"]), ["0"])
        self.assertIn("@@prod-placement all 6 checked start(s) placed as the capture did", out,
                      "with no strict gate, the engine's own facts are what say the starts were the same run")
        self.assertEqual([s for s in self.manifest(out)["stages"] if s["stage"] == "prime"][0]
                         ["placement_facts"]["vram_slots"], "4701")

    def test_legacy_mode_stops_at_the_first_start_that_answered_differently(self):
        """The gate's own exit code drives the stop, and the difference is found in the data, not replayed to it."""
        code, out = self.run_driver({}, GOLDEN="legacy", STUB_BENCH_DIFF_AT="3")   # prime, capture, AA1 alike
        self.assertEqual(code, 1, out)
        self.assertEqual([c["mode"] for c in self.asked() if c.get("gate")],
                         ["prime", "capture", "check", "check"], "nothing starts after a difference")
        kinds = [l for l in out.splitlines() if l.startswith("@@prod-kind AA")]
        self.assertIn("kind=same", kinds[0], out)
        self.assertIn("kind=answers", kinds[1], out)
        man = self.manifest(out)
        self.assertEqual(man["verdict"]["AA2"], "1")
        self.assertNotIn("AA3", man["verdict"])
        self.assertIn("differs from token 2", (self.g(out) / "stage-AA2.log").read_text(encoding="utf-8"))

    def test_legacy_mode_calls_a_bench_that_never_answered_no_verdict(self):
        """The bench failing is not a passing gate: with no tokens file there is nothing compared, and the prime's
        failure has to stop the run the same way the strict instrument's would."""
        code, out = self.run_driver({}, GOLDEN="legacy", STUB_BENCH_RC="1")
        self.assertEqual(code, 1, out)
        self.assertEqual([c["mode"] for c in self.asked() if c.get("gate")], [],
                         "a failed bench is not gated: there is nothing to compare")
        self.assertIn("priming failed", out)
        self.assertTrue((self.g(out) / "prime" / "stage.log").exists())

    def test_legacy_mode_refuses_a_tree_whose_bench_writes_no_tokens(self):
        self.bench.write_text("# bench\n", encoding="utf-8")
        code, out = self.run_driver({}, GOLDEN="legacy")
        self.assertEqual(code, 2, out)
        self.assertIn("--bench-tokens", out)
        self.assertEqual(self.asked(), [])

    def test_an_unknown_instrument_refuses_rather_than_quietly_picking_one(self):
        code, out = self.run_driver({}, GOLDEN="probably-not")
        self.assertEqual(code, 2, out)
        self.assertIn("GOLDEN=probably-not", out)
        self.assertEqual(self.asked(), [])

    # ------------------------------------------------------ a reference run: one declared setting, proved three ways
    def test_a_reference_run_changes_one_declared_setting_in_the_copy_and_in_nothing_else(self):
        code, out = self.run_driver(PREFLIGHT="1", SET_ENV="MAYA_GLM_RESIDENT_TOPK=0")
        self.assertEqual(code, 0, out)
        self.assertIn("@@prod-deviation env MAYA_GLM_RESIDENT_TOPK: live=4 run=0", out)
        self.assertIn("@@prod-verified the copy reduces to the live config", out)
        g = self.g(out)
        copy = json.loads((g / "prod-config.json").read_text(encoding="utf-8"))["env"]
        live = json.loads(self.cfg_path.read_text(encoding="utf-8"))["env"]
        self.assertEqual(copy["MAYA_GLM_RESIDENT_TOPK"], "0")
        self.assertEqual(live["MAYA_GLM_RESIDENT_TOPK"], "4", "production's own config is what production runs")
        self.assertEqual({k: v for k, v in copy.items() if k != "MAYA_GLM_RESIDENT_TOPK"},
                         {k: v for k, v in live.items() if k != "MAYA_GLM_RESIDENT_TOPK"} | {"MAYA_GLM_P2P": "0"},
                         "the declared setting and the peer hop are the only changes")
        self.assertEqual(json.loads((g / "prod-resolved.json").read_text(encoding="utf-8"))["set_env"],
                         {"MAYA_GLM_RESIDENT_TOPK": "0"})

    def test_the_settings_the_engine_will_be_held_to_are_named_in_one_file(self):
        code, out = self.run_driver(PREFLIGHT="1", SET_ENV="MAYA_GLM_RESIDENT_TOPK=0")
        self.assertEqual(code, 0, out)
        f = self.g(out) / "prod-expected-env.txt"
        self.assertEqual(dict(l.split("=", 1) for l in f.read_text(encoding="utf-8").split()),
                         {"MAYA_GLM_P2P": "0", "MAYA_GLM_RESIDENT_TOPK": "0"})

    def test_a_reference_run_proves_its_setting_in_the_process_and_in_the_engines_own_report(self):
        code, out = self.run_driver({}, GOLDEN="legacy", PRIME="0", CHECKS="1", SET_ENV="MAYA_GLM_RESIDENT_TOPK=0")
        self.assertEqual(code, 0, out)
        env_lines = [l for l in out.splitlines() if l.strip().startswith("@@engine-env")]
        self.assertEqual(len(env_lines), 2, out)      # one per stage, read off /proc while the engine was alive
        for line in env_lines:
            self.assertIn("MAYA_GLM_RESIDENT_TOPK=0", line)
            self.assertIn("-> OK", line)
        self.assertIn("@@prod-engine-env capture OK MAYA_GLM_P2P=0 MAYA_GLM_RESIDENT_TOPK=0", out)
        self.assertIn("@@prod-engine-env AA1 OK MAYA_GLM_P2P=0 MAYA_GLM_RESIDENT_TOPK=0", out)
        stages = self.manifest(out)["stages"]
        self.assertEqual(len(stages), 2, out)
        self.assertEqual({s["engine_settings"].split()[0] for s in stages}, {"OK"})
        self.assertEqual({s["engine_identity"]["proc_env_status"] for s in stages}, {"OK"})
        # the live config the run was read from still says Turbo is on: the reference is the copy, production is not it
        self.assertEqual(json.loads(self.cfg_path.read_text(encoding="utf-8"))["env"]["MAYA_GLM_RESIDENT_TOPK"], "4")

    def test_an_engine_that_reports_another_value_for_the_changed_setting_stops_the_run(self):
        # the config copy says Turbo is off; the engine that answers says it read 4.  That is the whole reason the
        # setting is checked in the engine's own report: a launcher's line would have said 0.
        code, out = self.run_driver({}, GOLDEN="legacy", PRIME="0", CHECKS="1",
                                    SET_ENV="MAYA_GLM_RESIDENT_TOPK=0", STUB_SETTINGS_LIE="MAYA_GLM_RESIDENT_TOPK=4")
        self.assertEqual(code, 2, out)
        self.assertIn("MISMATCH MAYA_GLM_RESIDENT_TOPK=4, expected 0", out)
        self.assertIn("@@PROD-DONE rc=2 (engine settings (capture))", out)
        self.assertEqual([c for c in self.asked() if c["mode"] == "check"], [],
                         "nothing was checked against an answer the reference setting did not produce:\n" + out)

    def test_a_run_that_declared_a_setting_refuses_an_engine_that_said_nothing_about_its_settings(self):
        code, out = self.run_driver({}, GOLDEN="legacy", PRIME="0", CHECKS="1", SET_ENV="MAYA_GLM_RESIDENT_TOPK=0",
                                    STUB_NO_SETTINGS_LINE="1")
        self.assertEqual(code, 2, out)
        self.assertIn("ABSENT the engine log holds no `glm settings from the environment` line", out)
        self.assertEqual(self.manifest(out)["stopped_at"], "engine settings (capture)")

    def test_a_setting_the_engine_process_does_not_carry_stops_the_stage(self):
        # the config asks for it, the launcher believes it passed it, the process was exec'd without it: the answers
        # came from the engine's default, which is a different model of the world than the one being reported.
        code, out = self.run_driver({}, GOLDEN="legacy", PRIME="0", CHECKS="1",
                                    SET_ENV="MAYA_GLM_RESIDENT_TOPK=0", STUB_ENV_DROP="MAYA_GLM_RESIDENT_TOPK")
        self.assertEqual(code, 1, out)
        self.assertIn("ENV MISMATCH", out)
        self.assertIn("@@PROD-DONE rc=1 (engine identity (capture))", out)

    def test_set_env_refuses_a_pinned_tier_or_an_instrumented_build(self):
        for bad in ("MAYA_GLM_POOL_GB=20", "MAYA_GLM_DET_TRACE=1"):
            code, out = self.run_driver(PREFLIGHT="1", SET_ENV=bad)
            self.assertEqual(code, 2, out)
            self.assertIn("pinned tier or an instrumented engine", out)

    def test_set_env_refuses_the_peer_hop_because_the_run_states_it_itself(self):
        code, out = self.run_driver(PREFLIGHT="1", SET_ENV="MAYA_GLM_P2P=0")
        self.assertEqual(code, 2, out)
        self.assertIn("must not set MAYA_GLM_P2P", out)

    def test_set_env_refuses_a_name_that_looks_like_a_credential(self):
        code, out = self.run_driver(PREFLIGHT="1", SET_ENV="MAYA_API_KEY=zzz")
        self.assertEqual(code, 2, out)
        self.assertIn("names like a credential", out)
        self.assertNotIn("zzz", out)

    def test_set_env_refuses_an_entry_with_no_value(self):
        code, out = self.run_driver(PREFLIGHT="1", SET_ENV="MAYA_GLM_RESIDENT_TOPK=")
        self.assertEqual(code, 2, out)
        self.assertIn("has no value", out)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class EngineEnvironmentVerificationTests(unittest.TestCase):
    """`khv-exe-verify --expect-env`: the settings of the thing that answered, read off the kernel rather than off the
    launcher that set them - which is the difference between "the reference run had Turbo off" and a script that said so.
    """

    @classmethod
    def setUpClass(cls):
        import importlib.util
        cls.script = ROOT / "tools" / "hardware-validation" / "khv-exe-verify.py"
        spec = importlib.util.spec_from_file_location("khv_exe_verify", cls.script)
        cls.ev = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.ev)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="khv-env-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def one_engine_table(self, env=None, write_environ=True):
        """A process table with exactly one engine in it, as the kernel would report it."""
        exe = self.tmp / "build-hip" / "maya"
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_text("#!/bin/sh\n# the declared build\n", encoding="utf-8")
        pid = self.tmp / "proc" / "4242"
        pid.mkdir(parents=True)
        os.symlink(str(exe), str(pid / "exe"))
        (pid / "cmdline").write_bytes(b"".join(x.encode() + b"\0" for x in (str(exe), "--serve", "--glm-pack", "p")))
        (pid / "ppid").write_text("1\n", encoding="utf-8")
        if write_environ:
            (pid / "environ").write_bytes(b"".join(("%s=%s" % kv).encode() + b"\0" for kv in (env or {}).items()))
        return exe

    def verify(self, exe, *extra):
        out = self.tmp / "identity.json"
        r = subprocess.run([sys.executable, str(self.script), "--proc", str(self.tmp / "proc"), "--arm", "ref",
                            "--tree", str(self.tmp), "--expected-sha", hashlib.sha256(exe.read_bytes()).hexdigest(),
                            "--tries", "2", "--delay", "0.05", "--out", str(out), *extra],
                           capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr, json.loads(out.read_text(encoding="utf-8"))

    def test_a_process_carrying_the_declared_setting_passes_and_records_what_it_carries(self):
        exe = self.one_engine_table({"MAYA_GLM_RESIDENT_TOPK": "0", "MAYA_GLM_SPLIT": "0"})
        code, out, facts = self.verify(exe, "--expect-env", "MAYA_GLM_RESIDENT_TOPK=0 MAYA_GLM_P2P=(unset)",
                                       "--env-record", "MAYA_GLM_SPLIT,MAYA_GLM_ROUTE_AFFINITY")
        self.assertEqual(code, 0, out)
        self.assertIn("-> OK", out)
        self.assertEqual(facts["proc_env_status"], "OK")
        self.assertEqual(facts["proc_env"]["actual"]["MAYA_GLM_SPLIT"], "0")
        # a setting the run never passed is recorded as absent, not as off: "not in the environment" is what was seen
        self.assertEqual(facts["proc_env"]["actual"]["MAYA_GLM_ROUTE_AFFINITY"], "(unset)")

    def test_an_engine_that_ran_with_another_value_is_a_failed_stage_not_a_note(self):
        exe = self.one_engine_table({"MAYA_GLM_RESIDENT_TOPK": "4"})
        code, out, facts = self.verify(exe, "--expect-env", "MAYA_GLM_RESIDENT_TOPK=0")
        self.assertEqual(code, 1, out)
        self.assertIn("ENV MISMATCH", out)
        self.assertIn("MAYA_GLM_RESIDENT_TOPK=4, expected 0", out)
        self.assertEqual(facts["verdict"], "ENV MISMATCH")

    def test_a_setting_the_launcher_believes_it_set_but_the_process_does_not_carry(self):
        exe = self.one_engine_table({"MAYA_GLM_SPLIT": "0"})
        code, out, _ = self.verify(exe, "--expect-env", "MAYA_GLM_RESIDENT_TOPK=0")
        self.assertEqual(code, 1, out)
        self.assertIn("MAYA_GLM_RESIDENT_TOPK=(unset), expected 0", out)

    def test_a_name_that_must_be_absent_is_checked_as_hardly_as_one_that_must_match(self):
        exe = self.one_engine_table({"MAYA_GLM_P2P": "1"})
        code, out, _ = self.verify(exe, "--expect-env", "MAYA_GLM_P2P=(unset)")
        self.assertEqual(code, 1, out)
        self.assertIn("MAYA_GLM_P2P=1, expected unset", out)

    def test_an_unreadable_environment_cannot_say_the_setting_was_off(self):
        exe = self.one_engine_table(write_environ=False)
        code, out, facts = self.verify(exe, "--expect-env", "MAYA_GLM_RESIDENT_TOPK=0")
        self.assertEqual(code, 2, out)
        self.assertEqual(facts["verdict"], "ENV UNVERIFIED")
        self.assertIn("environ was unreadable", out)

    def test_a_setting_named_like_a_credential_is_recorded_as_checked_and_never_as_itself(self):
        exe = self.one_engine_table({"MAYA_API_KEY": "hunter2"})
        code, out, facts = self.verify(exe, "--expect-env", "MAYA_API_KEY=hunter2")
        self.assertEqual(code, 0, out)
        self.assertNotIn("hunter2", out)
        self.assertEqual(facts["proc_env"]["actual"]["MAYA_API_KEY"], "#credential")

    def test_two_engine_processes_of_one_stage_holding_different_settings_are_one_mismatch(self):
        ev = self.ev
        running = [{"env": {"MAYA_GLM_RESIDENT_TOPK": "0"}}, {"env": {"MAYA_GLM_RESIDENT_TOPK": "4"}}]
        status, facts = ev.env_findings(running, "MAYA_GLM_RESIDENT_TOPK=0")
        self.assertEqual(status, "MISMATCH")
        self.assertIn("0!=4", facts["why"])
        self.assertEqual(ev.env_findings([{"env": {"A": "1"}}], "A=1")[0], "OK")
        self.assertEqual(ev.env_findings([], "A=1")[0], "UNVERIFIED")
        self.assertEqual(ev.env_findings([{"env": {}}], "")[0], "off")
        self.assertEqual(ev.proc_environ(self.tmp / "nope"), {})


class RunComparisonTests(unittest.TestCase):
    """`cmp-run-tokens.py`: the table that says whether two runs of two settings computed the same answers.

    It decides a claim about production accuracy, so the tests hold it to the two ways it could lie: a difference it
    walks past (a shorter answer hiding behind a longer one) and a side it cannot read reported as agreement.
    """

    CMP = ROOT / "tools" / "hardware-validation" / "cmp-run-tokens.py"

    def side(self, root, topk, ids, from_proc=True, speeds=True):
        """One run's evidence directory, shaped as the driver writes it."""
        root = Path(root)
        (root / "engine-logs").mkdir(parents=True, exist_ok=True)
        tok = root / "tokens" / "bench-tokens.json"
        tok.parent.mkdir(parents=True, exist_ok=True)
        tok.write_text(json.dumps({"runs": {"this": [{"decode 1": ids, "prompt 2K #1": [7]}]}}))
        rec = {"stage": "capture", "sha256": "c4834081b95a2459" + "0" * 48, "config_sha256": "9f68" + "0" * 60,
               "placement_facts": {"vram_slots": "3568", "expert_pool_gb": "23.78", "helper_experts": "106451",
                                   "helper_routes": "40347", "warmed_experts": "12384", "kv": "int8"},
               "tokens": str(tok)}
        if from_proc:
            rec["engine_settings"] = "OK MAYA_GLM_RESIDENT_TOPK=%s" % topk
            rec["engine_identity"] = {"proc_env_status": "OK",
                                      "proc_env": {"actual": {"MAYA_GLM_RESIDENT_TOPK": topk, "MAYA_GLM_P2P": "0"}}}
        (root / "prod-manifest.json").write_text(json.dumps({"verdict": {"capture": "0"}, "stages": [rec]}))
        # the engine's own line, which is all a run from before the /proc record carries
        (root / "engine-logs" / "capture.log").write_text(
            "glm settings from the environment: MAYA_GLM_RESIDENT_TOPK=%s, MAYA_GLM_P2P=0, noise=1\n" % topk)
        if speeds:
            (root / "stage-capture.log").write_text(
                "setup: prod-config.json, context 262144, GPUs [0, 1], drafting: MTP, 73% of drafts accepted\n"
                "decode (writing the answer): median 46.2 (43.9-51.4) tokens/s over 3 answers of 256 tokens\n"
                "prompt reading: 2K tokens, median 273 (261-273) tokens/s\n"
                "prompt reading: 8K tokens, median 673 (638-691) tokens/s\n"
                "layout: GPUs: CUDA0 | engine: engine_kind=glm-fast vram_slots=3568 ram_slots=9853 mtp=1\n"
                "lane: CUDA0 16 threads, takes 0 1 2 3 4 5 6 7 8 | VRAM free MiB: CUDA0 1312\n"
                "wall time: quiet check 3 s, load 52 s, warm-up 7 s, decode 24 s, prompts 12 s, stop 1 s (total 144 s)\n")
        return root

    def run_cmp(self, a, b):
        p = subprocess.run([sys.executable, str(self.CMP), str(a), str(b), "--label-a", "turbo", "--label-b",
                            "non-turbo"], capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr

    def test_a_difference_after_the_shorter_answer_still_shows_where_it_starts(self):
        # the trap: one side stops at 3 tokens, the other keeps going.  Truncation is a difference, not agreement.
        with tempfile.TemporaryDirectory() as td:
            a = self.side(Path(td) / "a", "4", [10, 11, 12])
            b = self.side(Path(td) / "b", "0", [10, 11, 12, 13])
            code, out = self.run_cmp(a, b)
            self.assertEqual(code, 1, out)
            self.assertIn("differs from token 3 (end vs 13)", out)
            self.assertIn("1 of 2 comparable request(s) differ", out)

    def test_two_runs_of_one_setting_agree_and_say_so_with_exit_zero(self):
        with tempfile.TemporaryDirectory() as td:
            a = self.side(Path(td) / "a", "4", [10, 11, 12])
            b = self.side(Path(td) / "b", "4", [10, 11, 12])
            code, out = self.run_cmp(a, b)
            self.assertEqual(code, 0, out)
            self.assertIn("nothing differs", out)

    def test_a_side_that_cannot_be_read_is_refused_not_counted_as_agreement(self):
        with tempfile.TemporaryDirectory() as td:
            a = self.side(Path(td) / "a", "4", [10, 11])
            b = Path(td) / "b"
            b.mkdir()
            code, out = self.run_cmp(a, b)
            self.assertEqual(code, 2, out)
            self.assertIn("REFUSED", out)
            self.assertIn("no prod-manifest.json", out)

    def test_the_settings_of_a_run_without_the_proc_record_are_named_and_marked_weaker(self):
        # the older run of record has no engine_identity: the comparison still has to say which setting it ran, and
        # that the evidence is the engine's own line rather than its process
        with tempfile.TemporaryDirectory() as td:
            a = self.side(Path(td) / "a", "4", [10, 11])
            b = self.side(Path(td) / "b", "0", [10, 11], from_proc=False)
            code, out = self.run_cmp(a, b)
            self.assertEqual(code, 0, out)
            self.assertIn("MAYA_GLM_RESIDENT_TOPK=0", out)
            self.assertIn("predates the /proc record", out)
            self.assertIn("/proc of the live engine", out)

    def test_the_speed_lines_of_the_production_bench_are_read_in_the_words_it_writes(self):
        # a regex that silently stops matching reports nothing, and an absent number reads as "no change"
        with tempfile.TemporaryDirectory() as td:
            a = self.side(Path(td) / "a", "4", [10, 11])
            b = self.side(Path(td) / "b", "4", [10, 11])
            code, out = self.run_cmp(a, b)
            self.assertEqual(code, 0, out)
            speed = [l for l in out.splitlines() if "speed:" in l][0]
            for fact, value in (("decode_med", "46.2"), ("decode_min", "43.9"), ("decode_max", "51.4"),
                                ("prompt_2k", "273"), ("prompt_8k", "673"), ("accept_pct", "73"),
                                ("vram_free_mib", "1312"), ("load_s", "52"), ("total_s", "144")):
                self.assertIn("%s=%s" % (fact, value), speed)
            self.assertIn("16 threads (0 1 2 3 4 5 6 7 8)", speed)
            placement = [l for l in out.splitlines() if "placement:" in l][0]
            for fact, value in (("helper_experts", "106451"), ("helper_routes", "40347"),
                                ("warmed_experts", "12384"), ("kv", "int8")):
                self.assertIn("%s=%s" % (fact, value), placement)


if __name__ == "__main__":
    unittest.main(verbosity=2)
