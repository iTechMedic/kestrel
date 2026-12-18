#!/usr/bin/env python3
"""Ask the frozen corpus of one DeepSeek-V4.1-Flash-1214 engine start, greedy, one fresh conversation per item.

The GLM runner (`khv-scored-run.py`) cannot do this: it speaks that engine's `GEN` pipe protocol, renders the prompt
itself through `serve.frontend.ChatTemplate` and `strata_tokenizer`, reads its command line out of a GLM
`serve.server` config, and its `--arm` values are `MAYA_GLM_RESIDENT_TOPK` settings.  The 1214 comparison's arms are
*packs*, its front end renders the template, and its protocol is HTTP.  What carries over is every gate, rebuilt here
one for one; the frozen GLM tools stay byte-identical because their digests are pinned in `bench-corpus/manifest.json`.

    python3 ds4-scored-run.py --tree ~/kestrel-src-f8cbd3e0 \
        --bench-config ~/kestrel-bench/kestrel-ds4.json \
        --pack ~/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS/maya-ds4 \
        --arm gguf-xs --start-index 1 --out ~/ds4-1214-scored/gguf-xs-1 \
        --corpus tools/hardware-validation/bench-subset-40 \
        --preflight8 tools/hardware-validation/ds4-scored-preflight8.json \
        --ctx 32768 --port 8301 --expect-sha <sha256 of the engine binary>

What is refused rather than tolerated: a corpus or preflight list that does not hash as frozen; an output directory
that already holds evidence (one directory, one engine process); a live engine that is not this run's, or a process
table that cannot be read; an engine whose `/proc/<pid>/exe` is not `--expect-sha`; an engine environment that is not
what the arm declared; a start that runs past `--max-engine-seconds`; and - the rule this route earns because four
mutable files used to live in the pack - **any change to the installed pack**.

Nothing here writes to a pack, and nothing here deletes one's `lane-times.txt`.  Every file the engine learns into is
pointed at a copy inside `--out` (`MAYA_DS4_LT_STORE`, `DS4_LANE_CAL`, `MAYA_DS4_LATE_FILE`, `--profile-out`, the slot
directory), each copied from the pack so both arms and every start begin from the same bytes; `--lane-cal none` and
`--late-file none` select the other honest setting, in which the engine reads neither and keeps neither (what Phase 4
ran).  The whole pack tree is digested before the front end forks and again in the `finally`: a difference stops the
run with exit 2, because an arm that moved its own weights is no longer the arm the report names.
"""

import argparse
import base64
import hashlib
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
READY_TIMEOUT = 1500            # Phase 4 measured the 2.9 bpw pack loading in 60-81 s at 65536; this is the ceiling
ITEM_TIMEOUT = 900              # one greedy item at the slowest observed EXL3 rate, with room
MUTABLE = ("expert-profile.bin", "lt-picks.txt", "vram-late.txt", "lane-times.txt")
ENGINE_NAMES = ("maya-ds4", "maya_ds4", "maya")      # any Maya engine holds the cards, whichever pack it was told
PLACE_PATTERNS = [r"[^\n]*helper[^\n]*", r"[^\n]*RAM available[^\n]*", r"[^\n]*layers \[[^\n]*",
                  r"[^\n]*in VRAM\)[^\n]*", r"[^\n]*mmap-experts[^\n]*", r"[^\n]*reserve[^\n]*",
                  r"[^\n]*lane[^\n]*", r"[^\n]*drafter[^\n]*", r"[^\n]*vision[^\n]*", r"[^\n]*WARNING[^\n]*"]


# ------------------------------------------------------------------ small helpers
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def corpus_tool():
    """`ds4-scored-corpus.py` by path: a hyphenated file name is not an importable module name."""
    path = HERE / "ds4-scored-corpus.py"
    spec = importlib.util.spec_from_file_location("ds4_scored_corpus", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fresh_start_dir(out):
    """Claim an output directory for exactly one engine start, or refuse (the GLM runner's rule, same reasoning)."""
    out = Path(out).expanduser()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(
            "%s already holds evidence of an earlier engine start (%s): this runner files one engine process per "
            "directory and will not append a second one's answers under one start identity.  Recovery: a new --out "
            "directory - everything here stays as it is - or delete this directory yourself, once you know what its "
            "records are worth." % (out, ", ".join(sorted(p.name for p in out.iterdir())[:6])))
    out.mkdir(parents=True, exist_ok=True)
    return out


# ------------------------------------------------------------------ the installed pack: read, never written
def pack_state(pack):
    """Every file under the pack, digested.  A second of hashing buys the only claim about mutable state that
    matters: nothing in the pack moved while this start ran."""
    pack = Path(pack)
    state = {}
    for root, _dirs, files in os.walk(pack):
        for name in files:
            path = Path(root) / name
            rel = str(path.relative_to(pack))
            try:
                state[rel] = (path.stat().st_size, sha256_file(path))
            except OSError:
                state[rel] = (None, "unreadable")
    return state


def isolate_state(pack, out, names=MUTABLE, lane_cal="copy", late_file="copy"):
    """Point every file the engine learns into at `out`, starting from the pack's own bytes.

    `copy`: the pack's file is copied *out* into the run directory and the engine is told to read and write that copy -
    every start of both arms begins from the same bytes, and the pack is never written.  `none`: the engine is told to
    read neither and keep neither.  `expert-profile.bin` needs neither: `--profile-readonly` plus `--profile-out` keeps
    this run's routing counts beside the run.  Neither setting removes a file from a pack.
    """
    pack, out = Path(pack), Path(out)
    modes = {"expert-profile.bin": "readonly", "lt-picks.txt": "copy", "lane-times.txt": lane_cal,
             "vram-late.txt": late_file}
    plan = {}
    for name in names:
        src = pack / name
        mode = modes[name]
        entry = {"mode": mode, "in_pack": src.exists(),
                 "pack_sha256": sha256_file(src) if src.exists() else None}
        if mode == "copy":
            copy = out / name
            if src.exists():
                copy.write_bytes(src.read_bytes())
            entry["run_copy"] = str(copy)
            entry["copy_sha256"] = sha256_file(copy) if copy.exists() else None
        plan[name] = entry
    return plan


def mutable_paths(out, plan):
    """The engine settings that keep learning out of the pack, given the isolation plan."""
    return {"MAYA_DS4_LT_STORE": str(Path(out) / "lt-picks.txt"),      # always a run-dir path: never the pack
            "DS4_LANE_CAL": plan["lane-times.txt"].get("run_copy") or "none",
            "MAYA_DS4_LATE_FILE": plan["vram-late.txt"].get("run_copy") or "none",
            "profile_out": str(Path(out) / "profile-this-run.bin")}


# ------------------------------------------------------------------ the start, from the bench config
def start_command(bench_config, pack, ctx, out, plan, extra_args=()):
    """(engine args, engine env, the bench config as read): the way `serve/server.py` starts this engine, with the
    pack, the context and every mutable file redirected into `out`.  The bench config is read, never written."""
    cfg = json.loads(Path(bench_config).expanduser().read_text(encoding="utf-8"))
    args = list(cfg["args"])
    paths = mutable_paths(out, plan)
    for flag, want in (("--pack", str(Path(pack).expanduser().resolve())), ("--max-context", str(ctx))):
        if flag not in args:
            raise SystemExit("the bench config's engine args carry no %s: the arm could not be named" % flag)
        args[args.index(flag) + 1] = want
    for flag in ("--profile-readonly", "--profile-out"):
        if flag in args:
            raise SystemExit("the bench config already passes %s; this runner redirects the profile itself and will "
                             "not pass it twice" % flag)
    args += ["--profile-readonly", "--profile-out", paths["profile_out"]]
    args += list(extra_args)
    env = dict(cfg.get("env") or {})
    env.update({k: v for k, v in paths.items() if k != "profile_out"})
    env.update({"MAYA_DS4_SLOT_DIR": str(Path(out) / "slots"), "KESTREL_DS4_SLOT_DIR": str(Path(out) / "slots"),
                "MAYA_GLM_P2P": "0", "MAYA_NO_OPEN": "1"})
    return args, env, cfg


def write_server_config(out, cfg, args, env, pack, port, key):
    """The run's own `serve.server` config, beside its evidence: no config outside the run directory is opened
    for writing.  `thinking_budget` and `fit_max_tokens` are Phase 4's values, identical in both arms, so a token cap
    cannot be the thing that differs."""
    server_cfg = {"exe": cfg["exe"], "args": args, "cwd": cfg.get("cwd"), "tokenizer": str(Path(pack) / "tokenizer"),
                  "backend": cfg.get("backend", "hip"), "model_name": cfg.get("model_name", "deepseek-v4.1-flash"),
                  "gpu": cfg.get("gpu", [0, 1]), "sampling": cfg.get("sampling", {"temperature": 1.0, "top_p": 1.0}),
                  "reasoning_effort": cfg.get("reasoning_effort", "high"), "lib_dirs": cfg.get("lib_dirs", []),
                  "port": port, "env": env, "log": str(Path(out) / "engine.log"), "host": "127.0.0.1",
                  "api_key": key, "fit_max_tokens": True, "thinking_budget": 400}
    (Path(out) / "config.json").write_text(json.dumps(server_cfg, indent=1) + "\n", encoding="utf-8")
    (Path(out) / "slots").mkdir(exist_ok=True)
    return server_cfg


# ------------------------------------------------------------------ the process table, fail closed
def processes(proc="/proc"):
    """Every process in the table, or None when the table cannot be read - which is never read as an empty table."""
    out = []
    try:
        entries = sorted(Path(proc).iterdir())
    except OSError:
        return None
    for entry in entries:
        if not (entry.name.isdigit() and (entry / "cmdline").exists()):
            continue
        try:
            argv = [a.decode(errors="replace") for a in (entry / "cmdline").read_bytes().split(b"\0") if a]
        except OSError:
            continue                                   # a process that exited mid-scan is not an error
        try:
            exe = os.readlink(str(entry / "exe"))
        except OSError:
            exe = ""
        ppid = None
        try:
            for line in (entry / "status").read_text(errors="replace").splitlines():
                if line.startswith("PPid:"):
                    ppid = int(line.split()[1])
                    break
        except OSError:
            pass
        out.append({"pid": int(entry.name), "argv": argv, "exe": exe, "ppid": ppid})
    return out


def is_engine_process(p):
    """A Maya engine serving, or a front end holding one.  Wider than `khv-exe-verify.py:is_engine`, which knows
    only the GLM names - and that file stays as it is, because the GLM stages are tuned to what it detects."""
    return serving(p) or carries_the_pack(p)


def serving(p):
    """It calls itself a Maya engine, or it is the front end holding one: the process' own name, not its arguments."""
    argv, exe = p["argv"], p["exe"]
    names = [os.path.basename(a) for a in argv[:1]] + ([os.path.basename(exe)] if exe else [])
    if any(n in ENGINE_NAMES for n in names) and any(a.startswith("--") for a in argv[1:]):
        return True                                    # `maya-ds4 --serve ...`, or any flagged Maya invocation
    return "server.py" in names and "--engine" in argv and "maya" in argv


def carries_the_pack(p):
    """An engine reached through a wrapper: it names the pack it holds without calling itself one.  Read loosely -
    whatever argv mentions the pack - because an engine started by a script is still an engine; see `ancestors` for
    the one carrier that cannot be beside this run: the command line that started it."""
    argv = p["argv"]
    return "--pack" in argv and any("maya-ds4" in a for a in argv)


def ancestors(table, pid):
    """Every pid this process was started by.  `systemd-run --wait`, `sudo`, `timeout` and a shell's `-c` carry our own
    argv - including `--pack <dir>/maya-ds4` - and outlive the exec, so the loose reading above would refuse a start
    on account of the very wrapper it is running under.  Nothing that started this run can be an engine beside it."""
    by_pid = {p["pid"]: p for p in table}
    seen, at = set(), by_pid.get(pid)
    while at is not None and at["pid"] not in seen:
        seen.add(at["pid"])
        at = by_pid.get(at["ppid"])
    return seen


def descendants(table, root_pid):
    """Every pid whose parentage leads through root_pid (a front end and the engine it forked)."""
    by_parent = {}
    for p in table:
        by_parent.setdefault(p["ppid"], []).append(p["pid"])
    seen, queue = {root_pid}, [root_pid]
    while queue:
        for child in by_parent.get(queue.pop(), []):
            if child not in seen:
                seen.add(child)
                queue.append(child)
    return seen


def guard_no_live_engine(proc="/proc", own_pid=None):
    """Refuse to start beside another engine - and refuse to guess about it.  Detection only: nothing here signals a
    process it did not start."""
    table = processes(proc)
    if table is None:
        raise SystemExit("refusing to start an engine: the process table at %s cannot be read.  A start that cannot "
                         "check for a live engine is a start taken beside one." % proc)
    mine = descendants(table, own_pid) if own_pid else set()
    wrappers = ancestors(table, own_pid) if own_pid else set()
    foreign = [p for p in table if p["pid"] not in mine
               and (serving(p) or (carries_the_pack(p) and p["pid"] not in wrappers))]
    if foreign:
        raise SystemExit("refusing to start: an engine is already running - %s.  Stop it by whoever started it; this "
                         "tool never terminates an engine it did not start."
                         % "; ".join("pid %d %s" % (p["pid"], " ".join(p["argv"])[:120]) for p in foreign[:4]))


def engine_child(table, front_pid):
    """The engine process this front end forked (the one beneath it that carries --serve)."""
    for pid in sorted(descendants(table, front_pid)):
        p = next((x for x in table if x["pid"] == pid), None)
        if p and p["argv"] and ("--serve" in p["argv"] or os.path.basename(p["argv"][0]) in ENGINE_NAMES):
            return p
    return None


def process_environ(pid, proc="/proc"):
    try:
        raw = Path(proc, str(pid), "environ").read_bytes()
    except OSError:
        return None
    env = {}
    for chunk in raw.split(b"\0"):
        if b"=" in chunk:
            k, v = chunk.split(b"=", 1)
            env[k.decode(errors="replace")] = v.decode(errors="replace")
    return env


# ------------------------------------------------------------------ the memory sampler
def read_int(path):
    with open(path) as handle:
        return int(handle.read().strip())


def meminfo_gib(path="/proc/meminfo"):
    """MemAvailable and GPUReclaim in GiB, under the keys the reports read.

    The field names in `/proc/meminfo` carry a trailing colon ("MemAvailable:"), and the first version of this kept it:
    the summary then held `memavailable:_gib` while the report asked for `memavailable_gib`, so a start that had
    measured its memory printed `n/a` for it.  The colon is stripped here rather than tolerated downstream, because the
    key name is what two tools have to agree on.
    """
    got = {}
    try:
        with open(path) as handle:
            for line in handle:
                if line.startswith(("MemAvailable", "GPUReclaim")):
                    key, value, _unit = line.split()
                    got[key.rstrip(":").lower() + "_gib"] = int(value) / 1048576
    except OSError:
        pass                                    # no /proc is a machine this sampler cannot read, not a reading of zero
    return got


class Sample(threading.Thread):
    """VRAM used and free per card, GTT, MemAvailable, GPUReclaim and this run's engine RSS, twice a second.

    The engine is found in the process table by the pack it was given - Phase 2's pattern matched only the GGUF pack's
    folder, so the 2.9 bpw starts recorded no engine RSS at all, and the first version of this used
    `pgrep -f "--pack <path>"`, which made `pgrep` read the pattern as an option, returned nothing, and recorded no RSS
    for either arm while still reporting VRAM as if the read had happened.  Free VRAM is kept as a *minimum*, because
    the question asked of it ("did the 1024 MiB reserve hold") is a floor question, and Phase 4's single window-wide
    sampler file could not answer it per start.

    Only `card<N>` nodes are read.  `/sys/class/drm` also offers `renderD<N>`, which is the same GPU behind a render
    node and reports the same numbers, and a peak recorded twice under two names reads as two devices in the report's
    per-card columns.
    """

    def __init__(self, pack, interval=0.5, drm="/sys/class/drm", meminfo="/proc/meminfo", proc="/proc"):
        super().__init__(daemon=True)
        self.pack, self.interval, self.stop, self.peak = str(pack), interval, False, {}
        self.meminfo, self.proc = meminfo, proc
        self.cards = {}
        for card in sorted(os.listdir(drm)) if os.path.isdir(drm) else []:
            device = "%s/%s/device/" % (drm, card)
            if not card.startswith("card") or not card[4:].isdigit():
                continue
            try:
                total = read_int(device + "mem_info_vram_total")
            except (OSError, ValueError):
                continue
            self.cards[card] = (device, "discrete" if total > 20 * (1 << 20) else "apu", total)

    def engine_rss(self):
        """RSS of the process holding this run's pack, or nothing if no such process is visible.

        Read from `/proc` with the same table the engine gate uses, so the sampler and the gate cannot disagree about
        which process is the engine - and so a machine where the read fails yields a missing figure, which the report
        prints as `n/a`, rather than a zero that looks like a very efficient engine.
        """
        table = processes(self.proc)
        if table is None:
            return None
        best = None
        for p in table:
            if self.pack not in p["argv"] or "--pack" not in p["argv"]:
                continue
            try:
                with open("%s/%d/status" % (self.proc, p["pid"])) as status:
                    kb = int(status.read().split("VmRSS:")[1].split()[0])
            except (OSError, IndexError, ValueError):
                continue
            best = kb if best is None else max(best, kb)
        return best / 1048576 if best is not None else None

    def measure(self):
        """One reading: per-card VRAM used and free, GTT, MemAvailable, GPUReclaim, engine RSS."""
        got = {}
        for card, (device, kind, total) in self.cards.items():
            try:
                used = read_int(device + "mem_info_vram_used")
                gtt = read_int(device + "mem_info_gtt_used")
            except (OSError, ValueError):
                continue
            got["%s:%s:vram_used_gib" % (card, kind)] = used / 1073741824
            got["%s:%s:vram_free_mib" % (card, kind)] = (total - used) / 1048576
            got["%s:%s:gtt_gib" % (card, kind)] = gtt / 1073741824
        got.update(meminfo_gib(self.meminfo))
        rss = self.engine_rss()
        if rss is not None:
            got["engine_rss_gib"] = rss
        return got

    def observe(self):
        """Fold one reading into the peaks: floors for free VRAM and MemAvailable, ceilings for everything else."""
        for key, value in self.measure().items():
            if key.endswith("vram_free_mib") or key == "memavailable_gib":
                self.peak[key] = min(self.peak.get(key, 1e9), value)
            else:
                self.peak[key] = max(self.peak.get(key, 0), value)
        return self.peak

    def run(self):
        while not self.stop:
            self.observe()
            time.sleep(self.interval)
        return self.peak


# ------------------------------------------------------------------ the request
def request_body(prompt, max_tokens, stream=True):
    """One item, one fresh conversation, greedy, thinking off.

    Thinking is switched with `chat_template_kwargs: {"enable_thinking": false}` because that is the switch the
    OpenAI-completions path actually reads (`serve/model_api.py:124`).  Anthropic's `thinking` field is ignored on this
    path, and the preflight proved what that costs: with `"thinking": "off"` in the body, every answer of a start on
    rig-01 came back with a reasoning block anyway, and one coding item spent 605 of its 640 tokens on thinking -
    which the report would have counted as a near-truncation of the model rather than as this file's own mistake.
    Saying nothing is worse still: the run config carries `reasoning_effort: "high"`, and the front end fills that into
    any request that names no level of its own (`serve/server.py:3773`).  The corpus was frozen for
    `enable_thinking=False`, so both arms have to be asked that way or their answers are not comparable with the GLM
    numbers, let alone with each other.

    `stream: true` is what makes time-to-first-token measurable at all - the front end reports the engine's own timings
    either way, but only a stream shows when the first token landed.
    """
    return {"model": "m", "temperature": 0, "top_p": 1.0, "max_tokens": int(max_tokens), "stream": bool(stream),
            "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": prompt}]}


def read_stream(response):
    """The SSE body of one chat completion: (answer, reasoning, finish, usage, timings, ttft, ttft_reasoning, calls).

    The first `delta.content` is the timestamp time-to-first-token is taken from.  A reasoning delta is timed
    separately and never counted as the answer, since with thinking off there should not be one.  A response that
    arrives as a single JSON object (a front end that did not stream) yields the same fields with `ttft_s` None: the
    answer is still the answer, and the report then says the front end did not stream.
    """
    if "event-stream" not in response.headers.get("Content-Type", ""):
        body = json.load(response)
        choice = body["choices"][0]
        msg = choice.get("message") or {}
        return ((msg.get("content") or ""), (msg.get("reasoning_content") or ""), choice.get("finish_reason"),
                body.get("usage") or {}, body.get("timings"), None, None, len(msg.get("tool_calls") or []))
    content, reasoning, finish, usage, timings, calls = [], [], None, {}, None, 0
    started, ttft, ttft_reason = time.time(), None, None
    for raw in response:
        if not raw.startswith(b"data:"):
            continue                                   # named events (return_progress) and heartbeats are not the answer
        text = raw[5:].strip()
        if not text or text == b"[DONE]":
            continue
        try:
            chunk = json.loads(text)
        except json.JSONDecodeError:
            continue
        for key, sink in (("content", content), ("reasoning_content", reasoning)):
            for choice in chunk.get("choices") or []:
                piece = (choice.get("delta") or {}).get(key)
                if piece:
                    sink.append(piece)
                    if key == "content" and ttft is None:
                        ttft = round(time.time() - started, 3)
                    if key == "reasoning_content" and ttft_reason is None:
                        ttft_reason = round(time.time() - started, 3)
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
        calls = max(calls, sum(len((c.get("delta") or {}).get("tool_calls") or [])
                               for c in chunk.get("choices") or []))
        if chunk.get("usage"):
            usage = chunk["usage"]
        if chunk.get("timings"):
            timings = chunk["timings"]
    return "".join(content), "".join(reasoning), finish, usage, timings, ttft, ttft_reason, calls


def is_truncated(finish, produced, max_tokens):
    """The cap was reached.  The front end says `length`; an engine that stops at the cap without saying so counts
    the same way, because an answer cut at the cap cannot be scored as if it had finished."""
    if finish in ("length", "max_tokens"):
        return True
    return produced >= int(max_tokens) and (finish or "") not in ("stop", "eos", "end", "tool_calls")


def chat(port, key, body, timeout=ITEM_TIMEOUT):
    """One chat completion over HTTP, read as a stream: (answer, reasoning, finish, usage, timings, ttft,
    ttft_reasoning, tool_calls, wall_s).  The corpus items and the functional prompts go through here, so the smoke
    checks measure the same request path the accuracy figures come from.
    """
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port,
                                 data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as response:
        got = read_stream(response)
    return got + (round(time.time() - t0, 2),)


def ask_one(port, key, row, timeout=ITEM_TIMEOUT):
    """One item over HTTP, timed at the client and read back with the engine's own figures."""
    body = request_body(row["prompt"], row["max_tokens"])
    answer, reasoning, finish, usage, timings, ttft, ttft_reason, calls, wall = chat(port, key, body, timeout)
    timings = timings or {}
    produced = int((usage or {}).get("completion_tokens") or timings.get("predicted_n") or 0)
    cached = int(((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or timings.get("cache_n") or 0)
    return {"id": row["id"], "category": row["category"], "answer": answer, "reasoning": reasoning, "finish": finish,
            "tool_calls": calls, "usage": usage, "timings": timings,
            "prompt_tokens": int((usage or {}).get("prompt_tokens") or 0), "completion_tokens": produced,
            "produced": produced, "cached": cached, "reused": cached, "prompt_ms": timings.get("prompt_ms"),
            "decode_ms": timings.get("predicted_ms"), "ttft_s": ttft, "ttft_reasoning_s": ttft_reason,
            "wall_s": wall, "max_tokens": int(row["max_tokens"]),
            "truncated": is_truncated(finish, produced, row["max_tokens"])}


# ------------------------------------------------------------------ the functional smoke
def smoke_picture(want, sidecar_dir, pack):
    """(data url, where it came from, problem): the picture this check was frozen with, found by digest.

    The sidecar's own directory first, because that is where the committed copy lives - the packs carry no picture of
    their own, as Phase 2 and Phase 4 both found out by keeping it beside their own scripts - and the pack second, so
    somebody who drops the same file beside a pack is still asked the same question.  A file that is present but is not
    these bytes is a problem rather than a picture: showing the model something else would be a different check that
    the report went on calling `vision`.  Nothing is asked when there is a problem, and the problem is what gets
    recorded - validate.py's `missing.png` fallback could report a description of nothing as a vision result.
    """
    problems = []
    for where in (sidecar_dir, pack):
        path = Path(where) / want["file"]
        if not path.exists():
            problems.append("no %s in %s" % (path.name, where))
            continue
        digest = sha256_file(path)
        if digest != want["sha256"]:
            problems.append("%s in %s is %s…, this check was frozen with %s…"
                            % (path.name, where, digest[:16], want["sha256"][:16]))
            continue
        url = "data:%s;base64,%s" % (want["mime"], base64.b64encode(path.read_bytes()).decode())
        return url, str(where), None
    return None, None, "; ".join(problems)


def smoke_bodies(sidecar, pack):
    """The seven Phase 2 functional prompts as request bodies, the picture resolved before anything is asked.

    `ok` in a smoke row means the request completed.  Whether the answer *shows the capability* is judged by the report
    against the sidecar's expectations, which the start copies beside its evidence: a check the harness grades itself
    would be a check nobody can re-open.
    """
    spec = json.loads(Path(sidecar).read_text(encoding="utf-8"))
    entries = []
    for prompt in spec["prompts"]:
        messages = json.loads(json.dumps(prompt["messages"]))        # a copy per body: the image goes into one part
        url, source, problem = (None, None, None)
        if prompt.get("image"):
            url, source, problem = smoke_picture(prompt["image"], Path(sidecar).resolve().parent, pack)
            for message in messages:
                parts = message["content"] if isinstance(message["content"], list) else []
                for part in parts:
                    if part.get("type") == "image_url":
                        part["image_url"]["url"] = url or ""
        body = {"model": "m", "temperature": 0, "top_p": 1.0, "max_tokens": int(prompt["max_tokens"]), "stream": True,
                "chat_template_kwargs": {"enable_thinking": bool(prompt["enable_thinking"])}, "messages": messages}
        if prompt.get("tools"):
            body["tools"] = prompt["tools"]
            body["tool_choice"] = prompt.get("tool_choice", "auto")
        entries.append({"name": prompt["name"], "missing": problem, "picture_from": source, "body": body})
    return spec, entries


def ask_smoke(port, key, entry, timeout=ITEM_TIMEOUT):
    name = entry["name"]
    if entry["missing"]:
        return {"name": name, "ok": False, "error": entry["missing"]}
    try:
        answer, reasoning, finish, usage, timings, ttft, ttft_reason, calls, wall = chat(port, key, entry["body"],
                                                                                         timeout)
    except (TimeoutError, RuntimeError, OSError, urllib.error.URLError) as e:
        return {"name": name, "ok": False, "error": "%s: %s" % (type(e).__name__, str(e)[:300])}
    timings = timings or {}
    produced = int((usage or {}).get("completion_tokens") or timings.get("predicted_n") or 0)
    return {"name": name, "ok": True, "answer": answer, "reasoning_chars": len(reasoning), "finish": finish,
            "tool_calls": calls, "produced": produced, "prompt_tokens": int((usage or {}).get("prompt_tokens") or 0),
            "ttft_s": ttft, "wall_s": wall, "max_tokens": int(entry["body"]["max_tokens"]),
            "picture_from": entry.get("picture_from"),
            "truncated": is_truncated(finish, produced, entry["body"]["max_tokens"])}


# ------------------------------------------------------------------ one start
def wait_ready(port, key, front, since):
    t0 = time.time()
    while time.time() - t0 < READY_TIMEOUT:
        try:
            req = urllib.request.Request("http://127.0.0.1:%d/v1/models" % port,
                                         headers={"Authorization": "Bearer " + key})
            with urllib.request.urlopen(req, timeout=10):
                return round(time.time() - since, 1)
        except (urllib.error.HTTPError, urllib.error.URLError, ConnectionError, OSError):
            if front.poll() is not None:
                raise RuntimeError("the front end exited early, code %s (see server.log)" % front.returncode)
            time.sleep(3)
    raise RuntimeError("the engine did not become ready within %d s" % READY_TIMEOUT)


def verify_engine(front_pid, expect_sha, declared, proc="/proc"):
    """Which bytes are answering, and what they were told: `/proc`, not a banner.  An unreadable `/proc/<pid>/exe` is
    a failure, not a gap in the record."""
    table = processes(proc)
    if table is None:
        raise RuntimeError("the process table cannot be read: which binary is answering cannot be said")
    child = engine_child(table, front_pid)
    if child is None:
        raise RuntimeError("no engine process was forked beneath the front end (pid %d)" % front_pid)
    try:
        exe = os.readlink(str(Path(proc, str(child["pid"]), "exe")))
    except OSError as e:
        raise RuntimeError("the engine's executable cannot be read from the process table: %s" % e)
    digest = sha256_file(exe)
    if digest != expect_sha:
        raise RuntimeError("the running binary is %s (%s), expected %s" % (digest[:16], exe, expect_sha[:16]))
    environ = process_environ(child["pid"], proc)
    if environ is None:
        raise RuntimeError("the engine's environment cannot be read: the arm cannot be claimed")
    wrong = {k: (environ.get(k), v) for k, v in declared.items() if environ.get(k) != v}
    if wrong:
        raise RuntimeError("the engine was not started as the arm declared: %s" % wrong)
    return {"pid": child["pid"], "exe": exe, "sha256": digest, "env_verified": sorted(declared)}


def run_start(args):
    tree = Path(args.tree).expanduser().resolve()
    out = fresh_start_dir(args.out)
    tool = corpus_tool()
    items, _answers, manifest, _notes = tool.load_corpus(args.corpus, parent=Path(args.parent))
    chosen = items
    if args.preflight8:
        wanted = {row["id"] for row in tool.items_of(args.corpus, args.preflight8)}   # verifies against these bytes
        chosen = [row for row in items if row["id"] in wanted]
        if len(chosen) != len(wanted):
            raise SystemExit("the preflight names %d ids, %d of them are in this corpus" % (len(wanted), len(chosen)))
    if args.limit:
        chosen = chosen[: args.limit]

    pack = Path(args.pack).expanduser().resolve()
    if not (pack / "tokenizer").is_dir():
        raise SystemExit("%s has no tokenizer: that is not a packed model" % pack)
    plan = isolate_state(pack, out, lane_cal=args.lane_cal, late_file=args.late_file)
    engine_args, env, cfg = start_command(args.bench_config, pack, args.ctx, out, plan, args.engine_arg or ())
    key = hashlib.sha256(("ds4-scored-%s-%d" % (args.arm, args.start_index)).encode()).hexdigest()[:32]
    server_cfg = write_server_config(out, cfg, engine_args, env, pack, args.port, key)
    declared = {k: env[k] for k in ("MAYA_DS4_LT_STORE", "DS4_LANE_CAL", "MAYA_DS4_LATE_FILE", "MAYA_GLM_P2P",
                                    "MAYA_DS4_SLOT_DIR")}
    front_cmd = [args.venv, str(tree / "serve" / "server.py"), "--engine", "maya", "--config",
                 str(out / "config.json"), "--port", str(args.port)]
    if args.dry_run:
        print(json.dumps({"arm": args.arm, "start_index": args.start_index, "pack": str(pack),
                          "engine_args": engine_args, "front_cmd": front_cmd + ["--api-key", "<derived>"],
                          "mutable_state": plan, "declared_env": declared, "corpus_manifest":
                          manifest["manifest_sha256"], "items": [row["id"] for row in chosen],
                          "worst_case_tokens": sum(int(row["max_tokens"]) for row in chosen)}, indent=1) + "\n")
        print("dry run: %s holds the config; nothing was started" % out)
        return 0

    guard_no_live_engine(proc=args.proc, own_pid=os.getpid())
    answers_path = out / "answers.jsonl"
    before = pack_state(pack)                       # the last read of the pack before anything is forked
    log = open(out / "server.log", "wb")
    started = time.time()
    front = subprocess.Popen(front_cmd + ["--api-key", key], cwd=str(tree), stdout=log, stderr=subprocess.STDOUT,
                             env=dict(os.environ, MAYA_NO_OPEN="1"), start_new_session=True)
    sampler = Sample(pack, proc=args.proc)
    sampler.start()
    summary = {"arm": args.arm, "start_index": args.start_index,
               "role": "primary" if args.start_index <= args.expect_starts else "diagnostic",
               "expect_starts": args.expect_starts, "tree": str(tree), "pack": str(pack),
               "bench_config": str(Path(args.bench_config).expanduser().resolve()), "front_cmd": front_cmd,
               "engine_args": engine_args, "cwd": str(tree), "front_pid": front.pid, "port": args.port,
               "ctx": args.ctx, "thinking_budget": server_cfg["thinking_budget"],
               "corpus": Path(args.corpus).name, "corpus_version": manifest["version"],
               "corpus_manifest": manifest["manifest_sha256"], "corpus_items": len(items),
               "preflight8": str(Path(args.preflight8).resolve()) if args.preflight8 else None,
               "smoke": None, "asked_ids": [row["id"] for row in chosen], "mutable_state": plan,
               "declared_env": declared}

    def stop_engine():
        if front.poll() is None:
            front.send_signal(signal.SIGTERM)
            try:
                front.wait(timeout=120)
            except subprocess.TimeoutExpired:
                pass

    def stop(signum, _frame):
        stop_engine()
        raise SystemExit("stopped by signal %s: the front end and its engine were closed first" % signum)

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, stop)
        except ValueError:
            pass                                    # not the main thread: the caller owns shutdown

    asked, failure = 0, None
    try:
        summary["ready_s"] = wait_ready(args.port, key, front, started)
        summary["identity"] = verify_engine(front.pid, args.expect_sha, declared, args.proc)
        print("front %d, engine %s (%s), ready in %.0f s" % (front.pid, summary["identity"]["pid"],
                                                             summary["identity"]["sha256"][:16],
                                                             summary["ready_s"]), flush=True)
        with answers_path.open("a", encoding="utf-8") as sink:
            for row in chosen:
                if time.time() - started > args.max_engine_seconds:
                    failure = "gave up past --max-engine-seconds %d, before asking %s" % (args.max_engine_seconds,
                                                                                          row["id"])
                    print("  %s" % failure, flush=True)
                    break
                try:
                    rec = ask_one(args.port, key, row)
                except (TimeoutError, RuntimeError, OSError, urllib.error.URLError) as e:
                    failure = "%s on %s: %s" % (type(e).__name__, row["id"], str(e)[:300])
                    print("  %s" % failure, flush=True)
                    break
                rec.update({"arm": args.arm, "start_index": args.start_index})
                sink.write(json.dumps(rec, ensure_ascii=True) + "\n")
                sink.flush()
                asked += 1
                print("  %d/%d %s: %d tok in %.1f s (ttft %s s, prefill %s tok/s, decode %s tok/s, finish %s%s)"
                      % (asked, len(chosen), row["id"], rec["produced"], rec["wall_s"], rec["ttft_s"],
                         rec["timings"].get("prompt_per_second"), rec["timings"].get("predicted_per_second"),
                         rec["finish"] or "-", ", TRUNCATED" if rec["truncated"] else ""), flush=True)
        if args.smoke:                                   # beside the graded items, never among them
            try:
                spec, entries = smoke_bodies(args.smoke, pack)
                (out / "smoke-sidecar.json").write_text(Path(args.smoke).read_text(encoding="utf-8"),
                                                        encoding="utf-8")
                summary["smoke"] = {"version": spec["version"], "sidecar": Path(args.smoke).name,
                                    "sidecar_sha256": sha256_file(args.smoke),
                                    "prompts": [entry["name"] for entry in entries]}
                with (out / "smoke.jsonl").open("a", encoding="utf-8") as sink:
                    for entry in entries:
                        rec = ask_smoke(args.port, key, entry)
                        rec.update({"arm": args.arm, "start_index": args.start_index})
                        sink.write(json.dumps(rec, ensure_ascii=True) + "\n")
                        sink.flush()
                        print("  smoke %s: %s%s%s" % (rec["name"], "ok" if rec["ok"] else "FAILED (%s)"
                                                      % str(rec.get("error"))[:140],
                                                      " tools=%d" % rec["tool_calls"] if rec.get("tool_calls") else "",
                                                      " [truncated]" if rec.get("truncated") else ""), flush=True)
            except (TimeoutError, RuntimeError, OSError, urllib.error.URLError) as e:
                summary["smoke_error"] = "%s: %s" % (type(e).__name__, str(e)[:300])
    except Exception as e:
        failure = "%s: %s" % (type(e).__name__, str(e)[:400])
    finally:
        stop_engine()
        try:
            front.wait(timeout=60)
        except Exception:
            try:
                os.killpg(os.getpgid(front.pid), signal.SIGKILL)
            except (OSError, ProcessLookupError):
                pass
        time.sleep(4)                               # the driver gives the pages back a moment after the process does
        sampler.stop = True
        time.sleep(1)
        summary["peaks"] = {k: round(v, 2) for k, v in sampler.peak.items()}
        summary["asked"] = asked
        summary["answered"] = len(load_jsonl(answers_path)) if answers_path.exists() else 0
        text = (out / "engine.log").read_text(errors="replace") if (out / "engine.log").exists() else ""
        summary["placement"] = sorted({line.strip()[:220] for pat in PLACE_PATTERNS
                                       for line in re.findall(pat, text)})[:80]
        summary["stop_reason"] = failure
        summary["total_s"] = round(time.time() - started, 1)
        summary["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
        after = pack_state(pack)
        summary["pack_files"] = len(after)
        summary["pack_changed"] = {k: [str(before.get(k, (None, "absent"))[1])[:16], str(v[1])[:16]]
                                   for k, v in after.items() if before.get(k) != v}
        summary["pack_added"] = sorted(set(after) - set(before))
        summary["pack_removed"] = sorted(set(before) - set(after))
        summary["pack_modified"] = bool(summary["pack_changed"] or summary["pack_added"] or summary["pack_removed"])
        (out / "start-summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    if summary["pack_modified"]:
        print("STOP: the installed pack changed while this start ran (%s).  Nothing in this runner writes a pack; find "
              "what did before any answer here is used."
              % ", ".join(sorted(set(summary["pack_changed"]) | set(summary["pack_added"]) |
                                 set(summary["pack_removed"]))[:8]), file=sys.stderr)
        return 2
    if failure:
        print("start %s/%s incomplete: %s (%d items answered)"
              % (args.arm, args.start_index, failure, asked))
        return 1
    print("start %s/%s: %d items answered in %.0f s, pack untouched (%d files)"
          % (args.arm, args.start_index, summary["answered"], summary["total_s"], summary["pack_files"]))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tree", required=True, help="the tree serve/server.py runs from")
    ap.add_argument("--bench-config", required=True, help="the bench config whose engine args and env are used, read "
                                                          "only (this run writes its own config beside its evidence)")
    ap.add_argument("--pack", required=True, help="this arm's packed model directory")
    ap.add_argument("--arm", required=True, help="the arm's name as the report should print it (gguf-xs, exl3-29)")
    ap.add_argument("--start-index", type=int, required=True)
    ap.add_argument("--out", required=True, help="this start's directory; one engine process per directory")
    ap.add_argument("--corpus", required=True, help="the frozen corpus directory")
    ap.add_argument("--parent", default=str(HERE / "bench-corpus"), help="the corpus the subset was cut from")
    ap.add_argument("--preflight8", default="", help="ask only the items this preflight sidecar names")
    ap.add_argument("--limit", type=int, default=0, help="ask only the first N items (a smoke, not evidence)")
    ap.add_argument("--expect-sha", default="", help="sha256 the running engine binary must have")
    ap.add_argument("--smoke", default="", metavar="FILE",
                    help="after the corpus items, ask this sidecar's functional prompts (vision, tool calling, "
                         "multi-turn, thinking-on) and record them beside, never among, the graded answers")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--venv", default=str(Path.home() / "kestrel/.venv/bin/python3"),
                    help="the interpreter the front end runs on (production's own venv)")
    ap.add_argument("--engine-arg", action="append", default=[], metavar="ARG",
                    help="one extra engine argument, repeated: --engine-arg --vram-experts --engine-arg 0.7")
    ap.add_argument("--lane-cal", choices=("copy", "none"), default="copy")
    ap.add_argument("--late-file", choices=("copy", "none"), default="copy")
    ap.add_argument("--expect-starts", type=int, default=3, help="starts per arm the report treats as primary")
    ap.add_argument("--max-engine-seconds", type=int, default=1800, help="give up on this start past this wall clock")
    ap.add_argument("--proc", default="/proc", help="the process table (relocated in the CPU regressions)")
    ap.add_argument("--dry-run", action="store_true", help="write the run's config, print the plan, start nothing")
    args = ap.parse_args(argv)
    for bad in ("=", ",", " "):
        if bad in args.arm:
            raise SystemExit("an arm name may not contain %r: it is a separator in a report's --runs" % bad)
    if not args.dry_run and not args.expect_sha:
        raise SystemExit("--expect-sha is required for a real start: an answer from an unidentified binary is not "
                         "evidence about this pack")
    return run_start(args)


if __name__ == "__main__":
    sys.exit(main())
