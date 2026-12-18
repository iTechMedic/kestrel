#!/usr/bin/env python3
"""Phase 8A: how far to the top of its window DeepSeek-V4.1-Flash-1214 (Maya-XS GGUF) actually reads.

The frozen corpus (`ds4-scored-run.py`) asks forty short items; none of them comes close to filling a
65536-token window, so it cannot answer whether the engine reads what it was given at the top, whether
anything is left over for the answer, or whether a request that does not fit is refused or quietly cut.
This asks those, and nothing else.

    python3 phase8a-longctx.py --tree ~/phase8a/kestrel \
        --bench-config ~/phase8a/cfg-8a-65536.json \
        --pack ~/phase8a/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS/maya-ds4 \
        --arm ctx65536 --start-index 1 --out ~/phase8a/evidence/run-a \
        --ctx 65536 --gen 384 --port 8411 --expect-sha <sha256 of the engine binary>

One start = one engine process = one output directory, and the ladder it walks:

  short     a ~500-token question, for the decode rate a corpus start measures anyway
  <rungs>   prompts sized to a fraction of the context (0.25, 0.5, 0.75, 0.9, 0.965 by default), each a
            fresh seed, so no rung reads the previous one's prefill back out of the cache
  fit       a prompt of exactly `context - CTX_SLACK - --gen` tokens: the largest prompt that leaves the
            whole answer budget, which is the generation-headroom test rather than a near-miss of it
  overflow  a prompt two tokens past that, which the front end must reject with 400 and never truncate
  reuse     the 0.965 prompt asked again with a shorter question: the prefix cache's `cached_tokens`, so
            a cold prefill and a warm one are never quoted against each other
  smoke     the seven functional prompts, when --smoke names their sidecar, so correctness is read from
            the same start as the memory figures

Every rung carries three needles - a four-decimal reading at 1%, 50% and 98% of the document - asked for
in one request, so retrieval near the beginning, in the middle and near the end is scored per request, and
a miss says which of the three went missing rather than that "long context failed".

The start itself is the Phase 7 runner's, imported by path rather than restated: its gates (no live engine,
`/proc/<pid>/exe` equals `--expect-sha`, the arm's declared environment, the whole pack digested either side
of the fork) and its 2 Hz sampler are what make these numbers comparable with `PHASE7_FRESH_INSTALL_PLAN.md`
§16 and §18, and a second copy of them would be a second set of rules to keep honest.

What stops the start before the ladder is done: `MemAvailable` under `--stop-memavailable-gib`, free VRAM on the
layer card under `--stop-vram-free-mib`, the engine process disappearing, or the wall clock passing
`--max-engine-seconds`. The reason is recorded in `stop_reason` and the start exits 1: a run that was cut off
for safety is evidence about the safety limit, not a clean start.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import random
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
RUNNER = HERE / "ds4-scored-run.py"

CTX_SLACK = 8            # serve/server.py:313: prepare() rejects prompt + max_new + 8 > context
MAX_LINES = 14000        # filler lines generated up front; the longest prompt here needs ~3200
WORDS = """buoy relay anchor beacon trawl mooring sonar current thermistor anemometer ballast winch
hydrophone drift tide salinity depth bearing knot fathom hull deck mast sensor cable logger datum sample
plankton sediment kelp basalt granite storm squall trough ridge""".split()

# name, where in the document it sits
NEEDLES = (("BUOY-1137", 0.010), ("BUOY-2459", 0.500), ("BUOY-3781", 0.980))

# every rung asks with thinking off, and the sizing pass must render the template the request will actually
# send. `/tokenize` without these kwargs answers with the run config's default thinking level as well: on the
# first starts that measured 26 tokens more than the request's own prompt, on every rung and in the same
# direction (`work/oldwatch-65536-1`: sized 65116 against the front end's 65090). Sizing high is safe - it
# leaves more room than was claimed - but it is not the boundary this ladder is meant to sit on.
CHAT_KWARGS = {"enable_thinking": False}

# what each rung is for, as the report names it
PURPOSE = {"short": "the decode rate a corpus start reads anyway",
           "fit": "the largest prompt that leaves the whole answer budget",
           "overflow": "past the window: refused with 400, never truncated",
           "reuse": "the same prompt again: the prefix cache's own reading"}

LOG_PATTERNS = {
    "oom": r"(?i)out of memory|cannot allocate|allocation failed|failed to alloc|bad alloc|HIP error|hipErrorOutOfMemory",
    "reserve": r"(?i)reserve|MiB of VRAM free|short of|keeps [0-9]+ MiB",
    "fallback": r"(?i)GPUReclaim|fall ?back|falling back|CPU lane|degrade",
    "truncation": r"(?i)truncat|clip|context full|too long|slide|evict|discard|window is full",
    "prefill": r"(?i)prompt read: [^\n]*",
    "slow": r"(?i)stall|slow read|waited|timed out|retry|no free slot|queue",
}


def harness():
    """The Phase 7 runner, by path: this probe is its start with a different set of prompts."""
    if not RUNNER.exists():
        raise SystemExit("%s is not here; this probe reuses that file's start, gates and sampler" % RUNNER)
    spec = importlib.util.spec_from_file_location("ds4_scored_run", str(RUNNER))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ds4_scored_run"] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ the prompts
class Document:
    """`lines` of seeded filler, with the three needles at fixed fractions of them.

    The filler is prose-shaped rather than one sentence repeated: a 60k-token block of identical text is a
    pathological input for a prefix cache and for the model, and a failure there would say nothing about a
    real long prompt. Values are 2-decimal and the needles' 4-decimal, so a needle cannot collide with the
    noise around it, and both the filler and the needle readings come out of one seed, so a rung asked twice
    is the same document twice.
    """

    def __init__(self, seed):
        rng = random.Random(seed)
        self.readings = {name: "%.4f" % rng.uniform(1.0, 99.0) for name, _frac in NEEDLES}
        self.lines = [self._line(rng, i) for i in range(MAX_LINES)]

    @staticmethod
    def _line(rng, i):
        a, b = rng.choice(WORDS), rng.choice(WORDS)
        return ("%05d. The %s on %s logged a swing of %.2f units over %d minutes while the %s stayed "
                "nominal against the %s reference." % (i, a, b, rng.uniform(0, 100), rng.randint(1, 600), b, a))

    def note(self, name, value, i):
        return ("%05d. NOTE: %s reported a calibrated reading of %s units at station %d, and there are "
                "exactly three NOTE lines in this log." % (i, name, value, i))

    def build(self, n_lines):
        out, where = [], {max(0, int(f * n_lines)): name for name, f in NEEDLES}
        for i in range(n_lines):
            name = where.get(i)
            out.append(self.note(name, self.readings[name], i) if name
                       else self.lines[i % len(self.lines)])
        return "\n".join(out)


def question(one=None):
    """Ask for all three readings, or for one of them (the reuse rung)."""
    names = [one] if one else [name for name, _frac in NEEDLES]
    return ("\n\nThe log above holds exactly three NOTE lines. Report the calibrated reading of "
            + ", ".join(names) + ", one per line, in that order, as the number alone.")


def size_to(mod, port, key, doc, target, timeout):
    """(lines, text, tokens): the templated prompt within 0.2% of `target` tokens.

    Sized through `POST /tokenize` with the same `messages` and the same `chat_template_kwargs` the request will
    carry, so this is the template's count - the one `prepare()` compares against the context - and not an
    estimate from characters, and not the count of a prompt the request never sends.
    """
    per, n, got = 24.0, max(8, int(target / 24.0)), None
    for _step in range(10):
        text = doc.build(n)
        count = count_tokens(mod, port, key, text + question(), timeout)
        got = (n, text, count)
        err = target - count
        if abs(err) <= max(3, 0.002 * target):
            break
        per = max(4.0, count / max(1, n))
        n = max(8, n + int(round(err / per)))
    return got


def post(port, key, path, body, timeout):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def count_tokens(mod, port, key, content, timeout):
    return int(post(port, key, "/tokenize", {"messages": [{"role": "user", "content": content}],
                                             "chat_template_kwargs": dict(CHAT_KWARGS)},
                    timeout)["count"])


def reported_context(port, key):
    """What the loaded model says its window is: `meta.n_ctx` and `context_length` (/v1/models)."""
    req = urllib.request.Request("http://127.0.0.1:%d/v1/models" % port, headers={"Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=20) as response:
        data = (json.load(response).get("data") or [{}])[0]
    return {"meta_n_ctx": (data.get("meta") or {}).get("n_ctx"), "context_length": data.get("context_length"),
            "id": data.get("id")}


# ------------------------------------------------------------------ the watch
class Watch(threading.Thread):
    """The runner's sampler, driven at its own rate, with the floors that decide whether the ladder may go on.

    `Sample.measure()` is the reading; this keeps the whole series as well as the floors, because the question
    at 65536 is not only how low the memory went but when it went there - before the first big prefill, or
    during it. `Sample`'s own thread is not started: one reader, one rate, one set of numbers.
    """

    def __init__(self, sampler, sink, interval=0.5, stop_memavail_gib=8.0, stop_vram_free_mib=256):
        super().__init__(daemon=True)
        self.sampler, self.sink, self.interval = sampler, sink, interval
        self.stop_memavail_gib, self.stop_vram_free_mib = stop_memavail_gib, stop_vram_free_mib
        self.breach, self.stopped, self.samples, self.floor = None, False, 0, {}
        # The layer card is the one with the most VRAM, which here is the R9700 (31.9 GiB). It is not "the card
        # Sample labels discrete": the 8060S's own VRAM window is 512 MiB and Sample labels it discrete too, and
        # watching the min over both would read the APU's 340 MiB of headroom as if it were the layer card's.
        self.watch_card = max(sampler.cards, key=lambda c: sampler.cards[c][2]) if sampler.cards else None

    def free_on_watch_card(self, got):
        """The layer card's free VRAM out of one reading.

        `Sample.measure()` labels a reading `card:kind:metric`, and `kind` is its own guess about the card, so
        the key is taken from the reading rather than rebuilt here - a rebuilt one goes missing quietly, and a
        missing figure in a stop condition is the worst kind of dead code.
        """
        if not self.watch_card:
            return None
        prefix = self.watch_card + ":"
        for key, value in got.items():
            if key.startswith(prefix) and key.endswith(":vram_free_mib"):
                return value
        return None

    def measure(self):
        got = self.sampler.measure()
        self.samples += 1
        self.sink.write(json.dumps(got) + "\n")
        self.sink.flush()
        for key, value in got.items():
            if key.endswith("vram_free_mib") or key == "memavailable_gib":
                self.floor[key] = min(self.floor.get(key, 1e9), value)
            else:
                self.floor[key] = max(self.floor.get(key, 0), value)
        mem = got.get("memavailable_gib")
        if self.breach is None and mem is not None and mem < self.stop_memavail_gib:
            self.breach = "MemAvailable fell to %.2f GiB, under the %.1f GiB this arm stops at" % (
                mem, self.stop_memavail_gib)
        free = self.free_on_watch_card(got)
        if self.breach is None and free is not None and free < self.stop_vram_free_mib:
            self.breach = ("free VRAM on %s fell to %.0f MiB, under the %d MiB this arm stops at"
                           % (self.watch_card, free, self.stop_vram_free_mib))
        return got

    def run(self):
        while not self.stopped:
            try:
                self.measure()
            except OSError:
                pass                       # a card node that cannot be read leaves that figure missing, not zero
            time.sleep(self.interval)
        return self.floor


# ------------------------------------------------------------------ one request
def ask(mod, port, key, tag, kind, content, gen, expect, timeout, ctx):
    """One request, scored. `expect` is the readings this document hid, empty for the rungs that ask none."""
    body = {"model": "m", "temperature": 0, "top_p": 1.0, "max_tokens": int(gen), "stream": True,
            "chat_template_kwargs": dict(CHAT_KWARGS), "messages": [{"role": "user", "content": content}]}
    rec = {"tag": tag, "kind": kind, "purpose": PURPOSE.get(kind, "a rung of the ladder"),
           "max_tokens": int(gen), "asked_needles": sorted(expect), "doc_sha256":
               hashlib.sha256(content.encode()).hexdigest()[:16]}
    t0 = time.time()
    try:
        answer, reasoning, finish, usage, timings, ttft, ttft_r, calls, wall = mod.chat(port, key, body, timeout)
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        rec.update({"http": e.code, "rejected": True, "error": raw[:400], "wall_s": round(time.time() - t0, 2)})
        try:
            rec["error_body"] = json.loads(raw)
        except json.JSONDecodeError:
            pass                       # an error that is not JSON is still the error the client saw
        return rec
    except (TimeoutError, RuntimeError, OSError, urllib.error.URLError) as e:
        rec.update({"http": None, "rejected": True, "error": "%s: %s" % (type(e).__name__, str(e)[:300]),
                    "wall_s": round(time.time() - t0, 2)})
        return rec
    timings = timings or {}
    usage = usage or {}
    produced = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
    cached = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                  or timings.get("cache_n") or 0))
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    room = ctx - CTX_SLACK - prompt_tokens
    rec.update({"answer_head": answer[:400], "reasoning_chars": len(reasoning), "finish": finish,
                "http": 200, "rejected": False, "prompt_tokens": prompt_tokens, "completion_tokens": produced,
                "cached_tokens": cached, "room_tokens": room, "ttft_s": ttft, "wall_s": wall,
                "prompt_ms": timings.get("prompt_ms"), "decode_ms": timings.get("predicted_ms"),
                "prefill_tok_s": timings.get("prompt_per_second"), "decode_tok_s": timings.get("predicted_per_second"),
                "tool_calls": calls, "truncated": mod.is_truncated(finish, produced, gen),
                "needles": {name: {"wanted": value, "in_answer": value in answer}
                            for name, value in expect.items()},
                "headroom_ok": produced <= max(0, room)})
    return rec


# ------------------------------------------------------------------ the start
def main(argv=None):
    mod = harness()
    ap = argparse.ArgumentParser(description="One engine start, walked up to the top of its context.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tree", required=True, help="the tree serve/server.py runs from")
    ap.add_argument("--bench-config", required=True, help="read, never written: the engine args and env")
    ap.add_argument("--pack", required=True, help="this arm's packed model directory")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--start-index", type=int, required=True)
    ap.add_argument("--out", required=True, help="this start's directory; one engine process per directory")
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--venv", required=True, help="the python that runs serve/server.py")
    ap.add_argument("--expect-sha", required=True, help="sha256 the running engine binary must have")
    ap.add_argument("--expect-reserve-mib", type=int, default=3072,
                    help="fail unless the engine's --reserve-mib is this: the arm is named for it")
    ap.add_argument("--gen", type=int, default=384, help="answer budget for every rung")
    ap.add_argument("--ladder", default="0.25,0.5,0.75,0.9,0.965",
                    help="fractions of --ctx to build prompts at; `fit` and `overflow` are always asked too")
    ap.add_argument("--seed", type=int, default=8001, help="one document per rung, rung by rung from this seed")
    ap.add_argument("--late-from", default="", metavar="FILE",
                    help="seed this start's vram-late.txt copy from an earlier start's learned file (a convergence "
                         "start); empty leaves the pack's own file in front of it")
    ap.add_argument("--lane-cal", choices=("copy", "none"), default="copy")
    ap.add_argument("--late-file", choices=("copy", "none"), default="copy")
    ap.add_argument("--smoke", default="", help="the seven functional prompts' sidecar, asked last")
    ap.add_argument("--max-probe-seconds", type=int, default=2400, help="give up on one rung past this")
    ap.add_argument("--max-engine-seconds", type=int, default=5400, help="give up on the start past this")
    ap.add_argument("--sample-interval", type=float, default=0.5, help="the runner samples at 0.5 s; keep the same rate")
    ap.add_argument("--stop-memavailable-gib", type=float, default=8.0)
    ap.add_argument("--stop-vram-free-mib", type=int, default=256)
    ap.add_argument("--skip-rungs", default="", help="comma-separated fractions to leave out (a short pilot)")
    ap.add_argument("--proc", default="/proc")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.port < 1024 or args.port > 65535:
        raise SystemExit("--port %d is outside 1024-65535; a 6-digit value costs a start directory" % args.port)
    tree, pack, out = Path(args.tree).expanduser().resolve(), Path(args.pack).expanduser().resolve(), None
    if not (pack / "tokenizer").is_dir():
        raise SystemExit("%s has no tokenizer: that is not a packed model" % pack)
    cfg = json.loads(Path(args.bench_config).expanduser().read_text(encoding="utf-8"))
    eng_args = cfg["args"]
    reserve = eng_args[eng_args.index("--reserve-mib") + 1] if "--reserve-mib" in eng_args else None
    if str(reserve) != str(args.expect_reserve_mib):
        raise SystemExit("%s passes --reserve-mib %s, not %s: this arm is named for the reserve"
                         % (args.bench_config, reserve, args.expect_reserve_mib))

    out = mod.fresh_start_dir(args.out)
    plan = mod.isolate_state(pack, out, lane_cal=args.lane_cal, late_file=args.late_file)
    if args.late_from:                     # the convergence start: learn from the previous start's file
        src = Path(args.late_from).expanduser().resolve()
        if not src.exists():
            raise SystemExit("--late-from %s does not exist" % src)
        (out / "vram-late.txt").write_bytes(src.read_bytes())
        plan["vram-late.txt"]["late_from"] = str(src)
        plan["vram-late.txt"]["copy_sha256"] = mod.sha256_file(out / "vram-late.txt")
    engine_args, env, _cfg = mod.start_command(args.bench_config, pack, args.ctx, out, plan, [])
    env["DS4_AR_P2P"] = "0"                # both peer paths pinned off, not merely left unset
    declared = {k: env[k] for k in ("MAYA_DS4_LT_STORE", "DS4_LANE_CAL", "MAYA_DS4_LATE_FILE", "MAYA_GLM_P2P",
                                    "DS4_AR_P2P", "MAYA_DS4_SLOT_DIR")}
    key = hashlib.sha256(("phase8a-%s-%d" % (args.arm, args.start_index)).encode()).hexdigest()[:32]
    server_cfg = mod.write_server_config(out, cfg, engine_args, env, pack, args.port, key)
    front_cmd = [args.venv, str(tree / "serve" / "server.py"), "--engine", "maya", "--config",
                 str(out / "config.json"), "--port", str(args.port)]
    rungs = [r.strip() for r in args.ladder.split(",") if r.strip()]
    skip = {r.strip() for r in args.skip_rungs.split(",") if r.strip()}

    summary = {"arm": args.arm, "start_index": args.start_index, "tree": str(tree), "pack": str(pack),
               "bench_config": str(Path(args.bench_config).expanduser().resolve()), "engine_args": engine_args,
               "front_cmd": front_cmd + ["--api-key", "<derived>"], "ctx": args.ctx, "gen": args.gen,
               "ctx_slack": CTX_SLACK, "rungs": rungs, "skipped": sorted(skip), "seed": args.seed,
               "reserve_mib_asked": int(args.expect_reserve_mib), "mutable_state": plan,
               "declared_env": declared, "thinking_budget": server_cfg["thinking_budget"],
               "fit_max_tokens": server_cfg["fit_max_tokens"], "stop_limits":
                   {"memavailable_gib": args.stop_memavailable_gib, "vram_free_mib": args.stop_vram_free_mib},
               "role": "primary" if args.start_index <= 3 else "diagnostic"}

    if args.dry_run:
        (out / "start-summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=1))
        print("dry run: %s holds the config; nothing was started" % out)
        return 0

    mod.guard_no_live_engine(proc=args.proc, own_pid=os.getpid())
    before = mod.pack_state(pack)
    log = open(out / "server.log", "wb")
    started = time.time()
    front = subprocess.Popen(front_cmd + ["--api-key", key], cwd=str(tree), stdout=log, stderr=subprocess.STDOUT,
                             env=dict(os.environ, MAYA_NO_OPEN="1"), start_new_session=True)
    sampler = mod.Sample(pack, proc=args.proc)
    samples_path = out / "samples.jsonl"
    sink = open(samples_path, "w", encoding="utf-8")
    watch = Watch(sampler, sink, interval=args.sample_interval, stop_memavail_gib=args.stop_memavailable_gib,
                  stop_vram_free_mib=args.stop_vram_free_mib)
    failure, probes = None, []
    probes_path = out / "probes.jsonl"

    def stop_engine():
        if front.poll() is None:
            front.send_signal(signal.SIGTERM)
            try:
                front.wait(timeout=120)
            except subprocess.TimeoutExpired:
                pass

    def on_signal(signum, _frame):
        stop_engine()
        raise SystemExit("stopped by signal %s: the front end and its engine were closed first" % signum)

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, on_signal)
        except ValueError:
            pass

    log_pos, engine_log = 0, out / "engine.log"

    def engine_lines():
        """What the engine printed since the last rung: its own `prompt read: N tokens in X s` line above all."""
        nonlocal log_pos
        try:
            with engine_log.open(errors="replace") as handle:
                handle.seek(log_pos)
                fresh = handle.read()
                log_pos = handle.tell()
        except OSError:
            return []
        return [line.strip()[:200] for line in fresh.splitlines()
                if "prompt read:" in line or "reserve" in line.lower() or "WARNING" in line]

    def probe(rec):
        rec["engine_lines"] = engine_lines()
        probes.append(rec)
        with probes_path.open("a", encoding="utf-8") as sink2:
            sink2.write(json.dumps(rec, ensure_ascii=True) + "\n")
        notes = ["HIT(%s)" % n if v["in_answer"] else "MISS(%s)" % n
                 for n, v in (rec.get("needles") or {}).items()]
        if rec.get("truncated"):
            notes.append("TRUNCATED")
        if rec.get("error"):
            notes.append("http=%s %s" % (rec.get("http"), str(rec["error"])[:90]))
        cells = ["%-9s" % rec["tag"], "%-8s" % rec["kind"],
                 "prompt=%s" % rec.get("prompt_tokens", "refused"), "gen=%s" % rec.get("completion_tokens", "-"),
                 "cached=%s" % rec.get("cached_tokens", "-"), "prefill=%s" % rec.get("prefill_tok_s", "-"),
                 "decode=%s" % rec.get("decode_tok_s", "-"), "ttft=%s" % rec.get("ttft_s", "-"),
                 "finish=%s" % rec.get("finish", "-"), " ".join(notes)]
        print("  " + " ".join(cells), flush=True)

    try:
        summary["ready_s"] = mod.wait_ready(args.port, key, front, started)
        summary["identity"] = mod.verify_engine(front.pid, args.expect_sha, declared, args.proc)
        summary["model_reported"] = reported_context(args.port, key)
        watch.start()
        print("front %d, engine %s (%s), ready in %.0f s, ctx %s reported %s"
              % (front.pid, summary["identity"]["pid"], summary["identity"]["sha256"][:16], summary["ready_s"],
                 args.ctx, summary["model_reported"]), flush=True)

        # -- short: the rate a corpus start measures anyway, and the frame's own token count
        short = "Q: A cargo of 12480 tonnes sails at 14.5 knots for 31.0 hours. How many nautical miles? " \
                "Answer with the number alone."
        probe(ask(mod, args.port, key, "short", "short", short, 128, {}, args.max_probe_seconds, args.ctx))

        # -- the ladder: one fresh document per rung, sized against the running context
        for i, frac in enumerate(rungs):
            if frac in skip or watch.breach or time.time() - started > args.max_engine_seconds:
                continue
            target = int(float(frac) * args.ctx)
            doc = Document(args.seed + 7 * (i + 1))
            n_lines, text, tokens = size_to(mod, args.port, key, doc, target, args.max_probe_seconds)
            summary.setdefault("sized", {})[frac] = {"lines": n_lines, "tokens": tokens, "target": target}
            rec = ask(mod, args.port, key, "r%s" % frac, "rung", text + question(), args.gen,
                      doc.readings, args.max_probe_seconds, args.ctx)
            rec["frac"], rec["doc_lines"] = float(frac), n_lines
            probe(rec)
            if rec.get("error"):
                failure = "the %s rung did not answer: %s" % (frac, str(rec["error"])[:200])
                break

        # -- fit: the largest prompt that still leaves the whole answer budget, and overflow past it
        big_doc = Document(args.seed + 7 * (len(rungs) + 1))
        fit_text = ""
        room_target = args.ctx - CTX_SLACK - args.gen
        n_lines, text, tokens = size_to(mod, args.port, key, big_doc, room_target, args.max_probe_seconds)
        for _trim in range(8):                            # over the line is a different test than on it
            if tokens <= room_target:
                break
            n_lines = max(8, n_lines - max(1, int((tokens - room_target) / 24)))
            text = big_doc.build(n_lines)
            tokens = count_tokens(mod, args.port, key, text + question(), args.max_probe_seconds)
        summary["sized_fit"] = {"lines": n_lines, "tokens": tokens, "room_target": room_target}
        fit_text = text + question()
        rec = ask(mod, args.port, key, "fit", "fit", fit_text, args.gen, big_doc.readings,
                  args.max_probe_seconds, args.ctx)
        rec["doc_lines"] = n_lines
        probe(rec)

        # The prompt has to leave the front end no room at all: sizing to `ctx - slack + 1` is not enough, since
        # size_to is allowed to land 0.2% under its target and a prompt 46 tokens short answers happily.
        if not watch.breach:
            over_doc = Document(args.seed + 7 * (len(rungs) + 2))
            for _grow in range(10):
                n_lines, over_text, tokens = size_to(mod, args.port, key, over_doc,
                                                     args.ctx - CTX_SLACK + 96, args.max_probe_seconds)
                if tokens >= args.ctx - CTX_SLACK + 1:
                    break
            summary["sized_overflow"] = {"lines": n_lines, "tokens": tokens,
                                         "room": args.ctx - CTX_SLACK - tokens,
                                         "boundary": args.ctx - CTX_SLACK}
            probe(ask(mod, args.port, key, "overflow", "overflow", over_text + question(), args.gen,
                      over_doc.readings, args.max_probe_seconds, args.ctx))

        # -- reuse: the fit prompt again, one question shorter; only cached_tokens may differ
        if not watch.breach and fit_text:
            probe(ask(mod, args.port, key, "reuse", "reuse", fit_text + question(NEEDLES[2][0]),
                      max(64, args.gen // 4), {NEEDLES[2][0]: big_doc.readings[NEEDLES[2][0]]},
                      args.max_probe_seconds, args.ctx))

        # -- the seven functional prompts, beside the ladder, never among its rungs
        if args.smoke and not watch.breach:
            spec, entries = mod.smoke_bodies(args.smoke, pack)
            (out / "smoke-sidecar.json").write_text(Path(args.smoke).read_text(encoding="utf-8"), encoding="utf-8")
            summary["smoke"] = {"version": spec["version"], "sidecar": Path(args.smoke).name,
                                "sidecar_sha256": mod.sha256_file(args.smoke)}
            ok = 0
            with (out / "smoke.jsonl").open("a", encoding="utf-8") as sink2:
                for entry in entries:
                    rec = mod.ask_smoke(args.port, key, entry, args.max_probe_seconds)
                    rec.update({"arm": args.arm, "start_index": args.start_index})
                    sink2.write(json.dumps(rec, ensure_ascii=True) + "\n")
                    ok += 1 if rec.get("ok") and not rec.get("truncated") else 0
                    print("  smoke %s: %s%s" % (rec["name"], "ok" if rec.get("ok") else "FAILED (%s)"
                                                % str(rec.get("error"))[:120],
                                                " [truncated]" if rec.get("truncated") else ""), flush=True)
            summary["smoke_ok"] = ok
    except Exception as e:                                # a start that cannot go on is recorded, not swallowed
        failure = "%s: %s" % (type(e).__name__, str(e)[:400])
    finally:
        if watch.breach and not failure:
            failure = watch.breach
        stop_engine()
        try:
            front.wait(timeout=60)
        except Exception:
            try:
                os.killpg(os.getpgid(front.pid), signal.SIGKILL)
            except (OSError, ProcessLookupError):
                pass
        time.sleep(4)
        watch.stopped = True
        time.sleep(1)
        sink.close()
        # The floors and ceilings are the Watch's own, at the runner's rate: `Sample.peak` stays empty here
        # because this start drives `measure()` from one thread instead of running a second sampler.
        summary["sample_interval_s"] = args.sample_interval
        summary["watch_card"] = watch.watch_card
        summary["watch_floor"] = {k: round(v, 2) for k, v in watch.floor.items()}
        summary["watch_samples"] = watch.samples
        summary["watch_breach"] = watch.breach
        text = (out / "engine.log").read_text(errors="replace") if (out / "engine.log").exists() else ""
        summary["placement"] = sorted({line.strip()[:220] for pat in mod.PLACE_PATTERNS
                                       for line in re.findall(pat, text)})[:120]
        compiled = {name: re.compile(pat) for name, pat in LOG_PATTERNS.items()}
        hits = {name: [] for name in compiled}
        for line in text.splitlines():
            for name, pat in compiled.items():
                if pat.search(line) and len(hits[name]) < 40:
                    hits[name].append(line.strip()[:220])
        summary["log_lines"] = hits
        summary["log_counts"] = {name: len(summary["log_lines"][name]) for name in summary["log_lines"]}
        summary["log_line_total"] = len(text.splitlines())
        summary["probes"] = probes
        summary["stop_reason"] = failure
        summary["total_s"] = round(time.time() - started, 1)
        summary["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
        after = mod.pack_state(pack)
        summary["pack_files"] = len(after)
        summary["pack_changed"] = {k: [str(before.get(k, (None, "absent"))[1])[:16], str(v[1])[:16]]
                                   for k, v in after.items() if before.get(k) != v}
        summary["pack_added"] = sorted(set(after) - set(before))
        summary["pack_removed"] = sorted(set(before) - set(after))
        summary["pack_modified"] = bool(summary["pack_changed"] or summary["pack_added"] or summary["pack_removed"])
        (out / "start-summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

    answered = sum(1 for r in probes if not r.get("error"))
    print("start %s/%s: %d probes answered in %.0f s%s" % (args.arm, args.start_index, answered, summary["total_s"],
                                                            "; " + failure if failure else ""))
    if summary["pack_modified"]:
        print("STOP: the installed pack changed while this start ran (%s)."
              % ", ".join(sorted(set(summary["pack_changed"]) | set(summary["pack_added"])
                                 | set(summary["pack_removed"]))[:8]), file=sys.stderr)
        return 2
    return 1 if failure else 0


if __name__ == "__main__":
    sys.exit(main())
