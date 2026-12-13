#!/usr/bin/env python3
"""Kestrel hardware validation driver (rig-01: R9700 gfx1201 + Radeon 8060S gfx1151, OCuLink x4).

Subcommands
  cfg     write a test config for one arm from the host's production GLM config
  run     start serve/server.py with a config, drive requests, record per-request metrics
  cycles  start/stop cycles with VRAM+GTT residuals after each stop (teardown / quarantine check)
  sigint  interrupt the engine mid-generation and check recovery on the next start
Everything writes JSON + a plain-text log under --out; nothing outside --out is written.
"""
from __future__ import annotations

import argparse
import re
import hashlib
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

PROD = Path(os.environ.get("KESTREL_PROD_CONFIG", str(Path.home() / "kestrel/maya-maya-s24-hip.json")))
CARDS = {"r9700": "/sys/class/drm/card0/device", "strix": "/sys/class/drm/card1/device"}
CORPUS_FILES = ["README.md", "docs/AMD_MAYA.md", "docs/AMD_EXPERT_KERNELS.md", "docs/SETTINGS.md"]


# --------------------------------------------------------------------------- config
def base_env(prod: dict, tree_split: str, p2p: str, preload: str) -> dict:
    env = {k: v for k, v in (prod.get("env") or {}).items()}
    # the split test needs a real layer split: no helper mode, no single-GPU pin, and no
    # unvalidated resident-topk default (all three come from the host's tuned helper layout)
    for drop in ("MAYA_GLM_SPLIT", "MAYA_GLM_EXPERT_HELPER", "MAYA_GLM_RESIDENT_TOPK"):
        env.pop(drop, None)
    if tree_split and tree_split != "0":
        env["MAYA_GLM_SPLIT"] = tree_split
    env["MAYA_GLM_P2P"] = p2p
    if preload:
        env["LD_PRELOAD"] = preload
    return env


def cmd_cfg(a) -> int:
    prod = json.loads(PROD.read_text())
    cfg = dict(prod)
    cfg["exe"] = a.exe
    cfg["cwd"] = str(a.tree)
    cfg["port"] = a.port
    cfg["host"] = "127.0.0.1"                      # test server: loopback only
    cfg["api_key"] = a.api_key
    cfg["gpu"] = [int(x) for x in a.gpus.split(",") if x.strip()]
    cfg["layer_split"] = a.split if a.split != "0" else None
    cfg["log"] = str(Path(a.out) / f"engine-{a.tag}.log")
    cfg["lib_dirs"] = [x for x in a.lib_dirs.split(",") if x]   # runtime must match the compile toolchain
    cfg["sampling"] = {"temperature": 0.0, "top_p": 1.0}
    cfg.pop("vision", None)                        # text only: no image encoder in these stages
    cfg["env"] = base_env(prod, a.split, a.p2p, a.preload)
    args = list(cfg["args"])

    def setarg(name: str, val: str):
        if name in args:
            args[args.index(name) + 1] = val
        else:
            args.extend([name, val])

    # a smaller context than the installed 262144: the same number for every arm, and a load that
    # lets the start/stop-cycle stage run at all
    setarg("--max-context", str(a.context))
    if "--expert-profile" in args:                      # learned for the production helper layout
        i = args.index("--expert-profile")
        del args[i:i + 2]
    # a 32 GB lead card with --expert-cache auto and the installed 1024 MiB reserve leaves ~1.2 GB free,
    # and loading a kernel module the second request needs then fails; keep 3 GiB free
    if a.reserve:
        setarg("--vram-reserve-mib", str(a.reserve))
        cfg["env"]["MAYA_GLM_RESERVE_MB"] = str(a.reserve)
    if a.no_prompt_cache:
        setarg("--prompt-cache", "0")
    cfg["args"] = args
    if a.ds4:                                      # DS4 helper arm: the model's own config, patched
        cfg = json.loads(Path(a.ds4).read_text())
        cfg["exe"] = a.exe
        cfg["cwd"] = str(a.tree)
        cfg["port"] = a.port
        cfg["host"] = "127.0.0.1"
        cfg["api_key"] = a.api_key
        cfg["log"] = str(Path(a.out) / f"engine-{a.tag}.log")
        cfg["lib_dirs"] = ["/usr/lib64", "/usr/lib64/rocm/lib"]
        cfg["args"] = [x for x in cfg["args"]]
        if a.drop_helper:
            for k in list(cfg.get("env") or {}):
                if "DS4_HELPER" in k or "DS4_WARM" in k:
                    cfg["env"].pop(k)
    out = Path(a.out) / f"cfg-{a.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, indent=1))
    print(f"wrote {out}")
    print("env:", json.dumps(cfg["env"], sort_keys=True)[:400])
    print("args:", " ".join(cfg["args"]))
    return 0


# --------------------------------------------------------------------------- engine process
class Engine:
    """serve/server.py with one config: the engine runs as its child, exactly as the launcher starts it."""

    # the tree's own dependencies (jinja2) live in the launcher's private .venv; reusing that
    # interpreter read-only keeps the system python untouched and needs no install
    PY = str(Path.home() / "kestrel/.venv/bin/python")

    def __init__(self, cfg_path: Path, tree: Path, out: Path, tag: str):
        self.cfg_path, self.tree, self.out = cfg_path, tree, out
        self.cfg = json.loads(cfg_path.read_text())
        self.log_path = out / f"server-{tag}.log"
        self.log = open(self.log_path, "w", encoding="utf-8", buffering=1)
        env = dict(os.environ)
        py = self.PY if Path(self.PY).exists() else sys.executable
        self.p = subprocess.Popen(          # (serve.server puts cfg["lib_dirs"] into the engine's LD_LIBRARY_PATH)
            [py, "-m", "serve.server", "--engine", "maya", "--config", str(cfg_path),
             "--port", str(self.cfg["port"]), "--api-key", self.cfg["api_key"]],
            cwd=str(tree), env=env, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        self.t_start = time.time()

    def wait_ready(self, timeout_s: float) -> bool:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.p.poll() is not None:
                self.log.write(f"\n[drv] server exited early rc={self.p.returncode}\n")
                return False
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.cfg['port']}/health", timeout=5) as r:
                    j = json.loads(r.read().decode())
                    if j.get("status") == "ok":
                        print(f"[drv] ready in {time.time() - self.t_start:.0f} s: {j.get('model_label')}")
                        return True
            except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError, OSError):
                pass
            time.sleep(5)
        return False

    def stop(self, sig=signal.SIGINT, wait_s: float = 180.0) -> dict:
        t0 = time.time()
        try:
            pgid = os.getpgid(self.p.pid)
        except (ProcessLookupError, PermissionError):
            pgid = None
        if self.p.poll() is None:
            try:
                os.killpg(pgid, sig)
            except (ProcessLookupError, PermissionError):
                self.p.send_signal(sig)
            try:
                self.p.wait(timeout=wait_s)
            except subprocess.TimeoutExpired:
                os.killpg(pgid, signal.SIGKILL)
                self.p.wait()
        # The wrapper can leave while the engine it started is still up (its SIGINT handler waits for the
        # request in flight). That engine holds ~30 GB of VRAM and the port, and the next arm then fails as
        # "never became ready" instead of as what it is - so finish the job: wait for the group to empty,
        # then kill it.
        if pgid is not None:
            for _ in range(int(wait_s * 2)):
                try:
                    os.killpg(pgid, 0)
                except ProcessLookupError:
                    break
                if _ == 39:      # ~20 s of a politely shutting-down engine is enough
                    os.killpg(pgid, signal.SIGKILL)
                time.sleep(0.5)
        rc = self.p.returncode
        self.log.close()
        return {"exit_code": rc, "stop_s": round(time.time() - t0, 1), "signal": int(sig)}


# --------------------------------------------------------------------------- metrics
def sysfs_read() -> dict:
    out = {}
    for name, d in CARDS.items():
        for f in ("mem_info_vram_used", "mem_info_gtt_used", "gpu_busy_percent"):
            try:
                out[f"{name}.{f.split('_')[-1] if f != 'mem_info_gtt_used' else 'gtt_used'}"] = \
                    int(Path(d, f).read_text().strip())
            except OSError:
                pass
    return out


def hwmon() -> dict:
    """Power and temperature of both cards, whatever sensor names this kernel exposes."""
    out = {}
    for name, d in CARDS.items():
        base = Path(d) / "hwmon"
        for h in sorted(base.glob("hwmon*")) if base.is_dir() else []:
            for f in sorted(h.iterdir()):
                if f.name.split("_")[0] in ("power1", "power2", "temp1", "freq1"):
                    try:
                        out[f"{name}.{f.name}"] = int(f.read_text().strip())
                    except (OSError, ValueError):
                        pass
    return out


class Sampler(threading.Thread):
    def __init__(self, path: Path, every: float = 2.0):
        super().__init__(daemon=True)
        self.path, self.every, self._stop = path, every, threading.Event()

    def run(self):
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("t_ms," + ",".join(k for k in sysfs_read()) + "\n")
            while not self._stop.wait(self.every):
                r = sysfs_read()
                f.write(f"{int(time.time() * 1000)}," + ",".join(str(r.get(k, 0)) for k in r) + "\n")

    def halt(self):
        self._stop.set()


# --------------------------------------------------------------------------- requests
def prompts(tree: Path, n_long: int, n_short: int) -> list:
    """Deterministic prompts cut from the tree's own docs: same bytes for every arm."""
    text = "\n".join((tree / p).read_text(encoding="utf-8", errors="replace")
                     for p in CORPUS_FILES if (tree / p).exists())
    long_chars, short_chars = n_long * 4, n_short * 4          # ~4 chars/token for English docs
    out = []
    for i in range(8):                                          # eight distinct long slices
        s = (i * long_chars + 1000) % max(1, len(text) - long_chars)
        out.append(("long", text[s:s + long_chars]))
    for i in range(n_short):
        out.append(("short", f"Question {i}: summarise in two sentences what this project's HIP port supports: "
                             + text[2000 + 137 * i: 2000 + 137 * i + short_chars]))
    return out


TINY = [
    "Reply with exactly this word and nothing else: HELIX",
    "Reply with exactly this word and nothing else: CINDER",
    "Name the capital of Mongolia in one word.",
    "Name the capital of Peru in one word.",
    "What is 17 multiplied by 23? Reply with the number only.",
    "What is 91 minus 47? Reply with the number only.",
    "Translate into French, one word only: library",
    "List the first four prime numbers, comma separated, nothing else.",
]


def ask(port: int, key: str, prompt: str, max_new: int, stream: bool = False, extra: dict | None = None) -> dict:
    payload = {"model": "glm-5.3-flash", "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_new, "temperature": 0.0, "stream": stream}
    payload.update(extra or {})
    body = json.dumps(payload).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    t0 = time.time()
    try:
        return _ask(req, t0, stream)
    except urllib.error.HTTPError as e:            # a refused or failed request is a result, not a crash
        body = e.read().decode(errors="replace")[:400]
        return {"wall_s": round(time.time() - t0, 2), "ttft_s": None, "completion_tokens": 0,
                "prompt_tokens": None, "tok_s": None, "error": f"HTTP {e.code}", "body": body,
                "sha256": hashlib.sha256(body.encode()).hexdigest(), "text": ""}


def _ask(req, t0: float, stream: bool) -> dict:
    with urllib.request.urlopen(req, timeout=3600) as r:
        if not stream:
            j = json.loads(r.read().decode())
            wall = time.time() - t0
            ch = j["choices"][0]
            msg = ch.get("message") or {}
            ans = ch.get("text") or msg.get("content") or ""
            if isinstance(ans, list):                                   # (some dialects return content parts)
                ans = "".join(p.get("text", "") for p in ans if isinstance(p, dict))
            usage = j.get("usage") or {}
            ctok = usage.get("completion_tokens") or 0
            return {"wall_s": round(wall, 2), "ttft_s": None, "completion_tokens": ctok,
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "tok_s": round(ctok / wall, 2) if wall > 0 and ctok else None,
                    "finish": ch.get("finish_reason"),
                    "sha256": hashlib.sha256(ans.encode()).hexdigest(), "text": ans[:400]}
        first, size, buf = None, 0, b""
        while True:
            chunk = r.read(1024)
            if not chunk:
                break
            if first is None and b"data:" in chunk:
                first = time.time() - t0
            buf += chunk
            size += len(chunk)
        wall = time.time() - t0
        # the server's own counts when it streams them; otherwise SSE events carrying a delta
        m = re.search(rb'"usage"\s*:\s*(\{[^{}]*\})', buf)
        usage = json.loads(m.group(1)) if m else {}
        events = buf.count(b"data:") - (1 if buf.rstrip().endswith(b"[DONE]") else 0)
        toks = usage.get("completion_tokens") or events
        return {"wall_s": round(wall, 2), "ttft_s": round(first, 3) if first else None, "bytes": size,
                "tokens": toks, "prompt_tokens": usage.get("prompt_tokens"),
                "sha256": hashlib.sha256(re.sub(rb'^[^{]*data:\s*', b"", buf)[:200000]).hexdigest()}


# --------------------------------------------------------------------------- run
def cmd_run(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    eng = Engine(Path(a.cfg), a.tree, out, a.tag)
    if not eng.wait_ready(a.ready_timeout):
        print(f"[{a.tag}] FAIL: engine never reached /health ok (log {eng.log_path})")
        eng.stop(signal.SIGKILL, 60)
        return 1
    smp = Sampler(out / f"sysfs-{a.tag}.csv")
    smp.start()
    res = {"tag": a.tag, "cfg": str(a.cfg), "ready_s": round(eng.t_ready - eng.t_start, 1) if hasattr(eng, "t_ready") else None,
           "requests": [], "sysfs_before": sysfs_read()}
    plist = (list(zip(["answer"] * len(TINY), TINY)) if a.tiny
             else prompts(a.tree, a.prompt_tokens, a.short_requests))
    # (the tiny arms silence thinking through the config's thinking_budget, not a request field:
    #  GLM-5.3's template knows only low/high, serve/frontend.py:63)
    extra = None
    for i, (kind, text) in enumerate(plist):
        r = ask(eng.cfg["port"], eng.cfg["api_key"], text, a.max_new, extra=extra)
        r.update({"i": i, "kind": kind, "prompt_chars": len(text), "sysfs": sysfs_read()})
        res["requests"].append(r)
        print(f"[{a.tag}] req {i} {kind} wall {r['wall_s']}s tok {r['completion_tokens']} "
              f"{r['tok_s']} tok/s sha {r['sha256'][:12]} {str(r.get('text', ''))[:56]!r}")
    st = ask(eng.cfg["port"], eng.cfg["api_key"], plist[0][1], a.max_new, stream=True)
    res["stream_ttft"] = st
    print(f"[{a.tag}] stream ttft {st['ttft_s']}s wall {st['wall_s']}s")
    smp.halt()
    res["sysfs_after"] = sysfs_read()
    eng.stop()
    res["sysfs_after_stop"] = sysfs_read()
    res["stop"] = {"exit_code": eng.p.returncode}
    (out / f"run-{a.tag}.json").write_text(json.dumps(res, indent=1))
    toks = [r["tok_s"] for r in res["requests"] if r["tok_s"]]
    if toks:
        print(f"[{a.tag}] median decode {statistics.median(toks):.2f} tok/s over {len(toks)} requests")
    return 0


def cmd_bench(a) -> int:
    """Repeated warm measurements: streaming TTFT and decode rate per prompt size, medians and spread."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    eng = Engine(Path(a.cfg), a.tree, out, a.tag)
    if not eng.wait_ready(a.ready_timeout):
        print(f"[{a.tag}] FAIL: engine never became ready")
        eng.stop(signal.SIGKILL, 60)
        return 1
    smp = Sampler(out / f"sysfs-{a.tag}.csv")
    smp.start()
    # /health answers as soon as the wrapper is listening, so server-up time is not model load. The honest
    # figure is the cold request: model load + first prompt + its decode, recorded below as load_s.
    res = {"tag": a.tag, "cfg": str(a.cfg), "server_up_s": round(time.time() - eng.t_start, 1),
           "reps": a.reps, "max_new": a.max_new, "sizes": []}
    try:
        return bench_sizes(a, eng, res, out)
    finally:      # never leave an engine holding 30 GB of VRAM for the next arm
        smp.halt()
        eng.stop()


def bench_sizes(a, eng, res, out) -> int:
    bad = 0
    for psize in [int(s) for s in a.sizes.split(",")]:
        text = prompts(a.tree, psize, 1)[0][1]
        # Prompt throughput measured, not inferred from TTFT. "Time to first token" is a property of the
        # stream here: with the MTP drafter the first SSE event lands 0.2 s after submit whatever the
        # prompt length (8 192 tokens nominal -> a nominal 38 000 tok/s, which no prefill does), while the
        # same probe on the DFlash window reports 6.5 s for 1 024. So: one greedy max_tokens=1 request on
        # a *different* slice of the corpus - different, so the engine's prompt cache cannot answer it -
        # whose wall time is the prefill, with the engine's own token count as the numerator.
        probe = ask(eng.cfg["port"], eng.cfg["api_key"], prompts(a.tree, psize, 1)[1][1], 1, stream=False)
        ptok = probe.get("prompt_tokens") or 0
        prefill = round(ptok / probe["wall_s"], 1) if ptok and probe.get("wall_s") else None
        print(f"[{a.tag}] p{psize} prefill: {ptok} tokens counted, {probe['wall_s']} s -> {prefill} tok/s"
              + (f" ERROR {probe['error']}" if probe.get("error") else ""))
        rows = []
        for rep in range(a.reps + 1):                                  # one warm-up, then the measured reps
            r = ask(eng.cfg["port"], eng.cfg["api_key"], text, a.max_new, stream=True)
            r["rep"] = rep
            r["warm"] = rep == 0
            r["nominal_prompt_tokens"] = psize
            r["decode_s"] = round(r["wall_s"] - r["ttft_s"], 3) if r.get("ttft_s") else None
            r["decode_tok_s"] = (round(r["tokens"] / r["decode_s"], 2)
                                 if r.get("decode_s") and r.get("tokens") else None)
            # nominal tokens over time-to-first-event: kept only to show how flat it is across prompt
            # sizes, which is the reason it is not used as throughput
            r["ttft_rate_tok_s"] = (round(psize / r["ttft_s"], 1) if r.get("ttft_s") else None)
            rows.append(r)
            if r.get("error"):
                bad += 1
            if rep:                                                    # skip the warm-up in the printout
                print(f"[{a.tag}] p{psize} r{rep} ttft {r.get('ttft_s')}s decode {r.get('decode_tok_s')} tok/s "
                      f"tok {r.get('tokens')} {r.get('error', '')}")
        if "load_s" not in res and rows:
            res["load_s"] = rows[0].get("wall_s")      # cold request: model load + this prompt + its decode
        meas = [r for r in rows if not r["warm"] and r.get("decode_tok_s")]
        ent = {"prompt_tokens": psize, "rows": rows,
               "ttft_med": statistics.median([r["ttft_s"] for r in meas]) if meas else None,
               "decode_med": statistics.median([r["decode_tok_s"] for r in meas]) if meas else None,
               "decode_min": min([r["decode_tok_s"] for r in meas], default=None),
               "decode_max": max([r["decode_tok_s"] for r in meas], default=None),
               "prefill_tok_s": prefill, "counted_prompt_tokens": ptok, "prefill_probe_error": probe.get("error")}
        res["sizes"].append(ent)
        if meas:
            print(f"[{a.tag}] p{psize}: ttft med {ent['ttft_med']:.2f}s, decode med {ent['decode_med']:.2f} tok/s "
                  f"({ent['decode_min']}-{ent['decode_max']}), prefill {prefill} tok/s")
        else:   # nothing measurable at this size: say why instead of formatting None
            errs = [r.get("error") for r in rows if r.get("error")]
            print(f"[{a.tag}] p{psize}: NOT MEASURED, {len(rows) - len(meas)} of {len(rows)} requests unusable"
                  + (f"; first error: {errs[0]}" if errs else "; no ttft reported"))
            res["raw"] = res.get("raw", []) + [{"prompt_tokens": psize, "rows": rows}]
    res["sysfs_after"] = sysfs_read()
    res["sysfs_after_stop"] = sysfs_read()
    (out / f"bench-{a.tag}.json").write_text(json.dumps(res, indent=1))
    return 1 if bad and bad == len(res["sizes"]) * a.reps else 0


def cmd_cycles(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    idle0 = sysfs_read()
    print("idle baseline:", json.dumps(idle0))
    for cyc in range(1, a.cycles + 1):
        eng = Engine(Path(a.cfg), a.tree, out, f"{a.tag}-c{cyc}")
        ok = eng.wait_ready(a.ready_timeout)
        got = 0
        if ok:
            for i in range(a.requests_per_cycle):
                r = ask(eng.cfg["port"], eng.cfg["api_key"], prompts(a.tree, a.prompt_tokens, 1)[0][1], a.max_new)
                got += 1
                print(f"[{a.tag} c{cyc}] req {i} {r['tok_s']} tok/s sha {r['sha256'][:10]}")
        st = eng.stop(signal.SIGINT, a.stop_timeout)
        time.sleep(a.settle)
        row = {"cycle": cyc, "ready": ok, "requests": got, **st, "sysfs_after_stop": sysfs_read()}
        rows.append(row)
        print(f"[{a.tag} c{cyc}] stop rc={row['exit_code']} after {row['stop_s']}s; residual {json.dumps(row['sysfs_after_stop'])}")
    (out / f"cycles-{a.tag}.json").write_text(json.dumps({"idle0": idle0, "cycles": rows}, indent=1))
    return 0 if all(r["ready"] and r["exit_code"] in (0, -2, 130) for r in rows) else 1


def cmd_sigint(a) -> int:
    out = Path(a.out)
    eng = Engine(Path(a.cfg), a.tree, out, f"{a.tag}-pre")
    if not eng.wait_ready(a.ready_timeout):
        eng.stop(signal.SIGKILL, 60)
        print("FAIL: not ready")
        return 1
    holder = {}

    def long_req():
        try:
            holder["r"] = ask(eng.cfg["port"], eng.cfg["api_key"], prompts(a.tree, a.prompt_tokens, 1)[0][1], 1024)
        except Exception as e:                                        # noqa: BLE001 - the point is what the kill does
            holder["err"] = repr(e)
    th = threading.Thread(target=long_req)
    th.start()
    time.sleep(a.kill_after)
    killed = eng.stop(signal.SIGINT, a.stop_timeout)
    th.join(timeout=120)
    print(f"interrupted mid-generation: {killed}; request said {holder}")
    time.sleep(a.settle)
    eng2 = Engine(Path(a.cfg), a.tree, out, f"{a.tag}-post")
    ok = eng2.wait_ready(a.ready_timeout)
    r2 = None
    if ok:
        r2 = ask(eng2.cfg["port"], eng2.cfg["api_key"], "Reply with exactly: PONG", 16)
        print(f"after restart: {r2['tok_s']} tok/s sha {r2['sha256'][:12]}")
    eng2.stop()
    res = {"kill": killed, "during_kill": holder, "sysfs_after_kill": sysfs_read(),
           "restart_ready": ok, "after_restart": r2}
    (out / f"sigint-{a.tag}.json").write_text(json.dumps(res, indent=1, default=str))
    return 0 if ok and r2 else 1


def cmd_power(a) -> int:
    """Power, temperature, clock and memory occupancy while one long generation runs."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    eng = Engine(Path(a.cfg), a.tree, out, a.tag)
    if not eng.wait_ready(a.ready_timeout):
        eng.stop(signal.SIGKILL, 60)
        print("FAIL: not ready")
        return 1
    holder: dict = {}

    def gen():
        try:
            holder["r"] = ask(eng.cfg["port"], eng.cfg["api_key"],
                              prompts(a.tree, a.prompt_tokens, 1)[0][1], a.max_new, stream=True)
        except Exception as e:                          # noqa: BLE001 - a failed request is a sample too
            holder["err"] = repr(e)

    th = threading.Thread(target=gen)
    th.start()
    time.sleep(a.skip)                                  # past the prompt, into the decode loop
    samples = []
    while th.is_alive() and len(samples) < a.samples:
        samples.append({"t_s": round(time.time() - eng.t_start, 1), **sysfs_read(), **hwmon()})
        time.sleep(a.interval)
    th.join(timeout=900)
    stopped = eng.stop(signal.SIGINT, a.stop_timeout)
    r = holder.get("r") or {}
    res = {"tag": a.tag, "cfg": str(a.cfg), "holder": holder.get("err"),
           "request": {k: r.get(k) for k in
                       ("wall_s", "ttft_s", "prompt_tokens", "completion_tokens", "tok_s", "error")},
           "stop": stopped, "samples": samples}
    (out / f"power-{a.tag}.json").write_text(json.dumps(res, indent=1, default=str))
    peak = {}
    for k in (samples[0] if samples else {}):
        vals = [s[k] for s in samples if isinstance(s.get(k), int)]
        if vals:
            peak[k] = max(vals)
    print(f"[{a.tag}] {len(samples)} samples over the decode of {r.get('completion_tokens')} tokens "
          f"({r.get('tok_s')} tok/s); peaks: "
          + json.dumps({k: v for k, v in sorted(peak.items())
                        if any(w in k for w in ("power", "temp", "busy", "freq"))}))
    return 0 if samples and not r.get("error") else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, default=Path.home() / "khval/B")
    ap.add_argument("--out", default=str(Path.home() / "khval/logs"))
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("cfg")
    c.add_argument("--tag", required=True)
    c.add_argument("--exe", required=True)
    c.add_argument("--port", type=int, default=8123)
    c.add_argument("--api-key", default="khv-test-key")
    c.add_argument("--split", default="24")
    c.add_argument("--gpus", default="0,1", help="HIP device ordinals, e.g. 1 for the Strix APU alone")
    c.add_argument("--lib-dirs", default="/usr/lib64,/usr/lib64/rocm/lib")
    c.add_argument("--p2p", default="0")
    c.add_argument("--preload", default="")
    c.add_argument("--context", type=int, default=32768)
    c.add_argument("--reserve", type=int, default=3072)
    c.add_argument("--no-prompt-cache", action="store_true")
    c.add_argument("--ds4", default="", help="path to a DS4 config to patch instead of the GLM one")
    c.add_argument("--drop-helper", action="store_true")
    c.set_defaults(fn=cmd_cfg)

    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--cfg", required=True)
    r.add_argument("--max-new", type=int, default=64)
    r.add_argument("--prompt-tokens", type=int, default=2048)
    r.add_argument("--short-requests", type=int, default=3)
    r.add_argument("--tiny", action="store_true", help="eight forced-answer prompts, reasoning off")
    r.add_argument("--ready-timeout", type=float, default=1800)
    r.set_defaults(fn=cmd_run)

    b = sub.add_parser("bench")
    b.add_argument("--tag", required=True)
    b.add_argument("--cfg", required=True)
    b.add_argument("--sizes", default="1024,4096,16384")
    b.add_argument("--reps", type=int, default=3)
    b.add_argument("--max-new", type=int, default=128)
    b.add_argument("--ready-timeout", type=float, default=1800)
    b.set_defaults(fn=cmd_bench)

    y = sub.add_parser("cycles")
    y.add_argument("--tag", required=True)
    y.add_argument("--cfg", required=True)
    y.add_argument("--cycles", type=int, default=3)
    y.add_argument("--requests-per-cycle", type=int, default=2)
    y.add_argument("--max-new", type=int, default=48)
    y.add_argument("--prompt-tokens", type=int, default=1024)
    y.add_argument("--ready-timeout", type=float, default=1800)
    y.add_argument("--stop-timeout", type=float, default=240)
    y.add_argument("--settle", type=float, default=20)
    y.set_defaults(fn=cmd_cycles)

    s = sub.add_parser("sigint")
    s.add_argument("--tag", required=True)
    s.add_argument("--cfg", required=True)
    s.add_argument("--prompt-tokens", type=int, default=1024)
    s.add_argument("--kill-after", type=float, default=12)
    s.add_argument("--stop-timeout", type=float, default=240)
    s.add_argument("--settle", type=float, default=20)
    s.add_argument("--ready-timeout", type=float, default=1800)
    s.set_defaults(fn=cmd_sigint)

    w = sub.add_parser("power")
    w.add_argument("--tag", required=True)
    w.add_argument("--cfg", required=True)
    w.add_argument("--prompt-tokens", type=int, default=1024)
    w.add_argument("--max-new", type=int, default=512)
    w.add_argument("--skip", type=float, default=10.0, help="seconds to wait before sampling starts")
    w.add_argument("--interval", type=float, default=2.0)
    w.add_argument("--samples", type=int, default=40)
    w.add_argument("--ready-timeout", type=float, default=1800)
    w.add_argument("--stop-timeout", type=float, default=240)
    w.set_defaults(fn=cmd_power)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
