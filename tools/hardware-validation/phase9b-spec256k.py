#!/usr/bin/env python3
"""Phase 9B: DeepSeek-V4.1-Flash-1214 (Maya-XS GGUF) - what the DSpark drafter is worth, and whether a genuine
262144-token prompt is read whole.  rig-01, ROCm 10.1, R9700 (CUDA0) + 8060S (helper), P2P off.

    python3 phase9b-spec256k.py --tree ~/phase8a/kestrel --runner ~/phase8a/kestrel/tools/hardware-validation/ds4-scored-run.py \
        --bench-config ~/phase9b/cfg-9b-32768-A.json --pack <pack>/maya-ds4 \
        --arm specA --start-index 1 --out ~/phase9b/evidence/specA-1 \
        --mode spec --ctx 32768 --port 8431 --venv <venv>/bin/python3 --expect-sha <sha256>

One start = one engine process = one output directory, as in Phase 8A, and the start itself is that campaign's
runner imported by path: its gates (no live engine, `/proc/<pid>/exe` equals `--expect-sha`, the declared
environment, the pack digested either side of the fork), its isolation of every file the engine learns into, and
its 2 Hz sampler.  A second copy of those rules would be a second set of rules to keep honest.

`--mode spec` - the speculative-decoding comparison.  One start answers two of the four cells of the 2x2 (the
engine's `--dspark` decides the drafter, a request's own `strata_tune: {"suffix_draft": 0}` decides the prompt
lookup):

    ds_lk    the drafter and the lookup round together   (what setup writes: --dspark on, suffix_draft 3)
    ds_nolk  the drafter alone                           (the same engine, lookup asked off per request)
    nk_lk    the lookup alone                            (--dspark none: its blocks are not even loaded)
    nk_nolk  nothing speculative: the plain token loop

so the drafter's effect is measured against both "no drafter, same memory" and "no speculation at all", in one
engine start each, and never between two states that differ in more than one thing.  The cells alternate which
one is asked first, and every request carries a seeded preamble that no other request shares, so no cell can be
the one that read its prompt out of the prefix cache.  Which drafts actually ran is read back from the engine's
own DONE lines (and from /metrics), not inferred from a switch that was set.

`--mode 256k` - one near-full-context validation: `short`, then `fit` at `ctx - 8 - gen` tokens carrying the
three needles (1 %, 50 %, 98 %) and three ledger facts whose product is askable only across them, then
`overflow` (must be refused with 400, never cut) and `reuse` (the same prompt again, for `cached_tokens`).

Gates before the fork (fail closed): MemAvailable, the GPU page cache's depth (`nr_gpu_reclaim` - see the report,
this box never shows 120 GiB free once an engine has run), the GTT ceiling, no live engine.  Gates during:
MemAvailable and free VRAM on the layer card, the engine process, the wall clock, and prefill liveness (engine
CPU ticks + gpu_busy_percent, so a slow read is not called a stall).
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
import traceback
import urllib.error
import urllib.request
from pathlib import Path


def load(path, name):
    if not Path(path).exists():
        raise SystemExit("%s is not there" % path)
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ memory, gates
def meminfo(path="/proc/meminfo"):
    got = {}
    wanted = ("MemTotal", "MemFree", "MemAvailable", "Cached", "Slab", "GPUActive", "GPUReclaim", "Committed_AS", "SwapTotal")
    try:
        with open(path) as handle:
            for line in handle:
                parts = line.split()
                if len(parts) < 2:
                    continue
                key = parts[0].rstrip(":")
                if key in wanted:
                    got[key] = int(parts[1]) / 1048576.0     # kB -> GiB
    except OSError:
        return {}
    # `/proc/vmstat` holds the same pool in pages, and /proc/meminfo's GPUReclaim line multiplies that counter
    # again: the two spellings disagree by 4x on this kernel, so both are read and neither is trusted alone.
    try:
        for line in open("/proc/vmstat"):
            if line.startswith("nr_gpu_reclaim"):
                got["gpu_pool_gib_vmstat"] = int(line.split()[1]) / 1048576.0     # counted in KiB here
            if line.startswith("oom_kill"):
                got["oom_kill"] = int(line.split()[1])
    except OSError:
        pass
    return got


def gtt_ceiling_gib(drm="/sys/class/drm"):
    best = 0.0
    for card in Path(drm).glob("card*/device/mem_info_gtt_total"):
        try:
            best = max(best, int(card.read_text().strip()) / 1073741824)
        except (OSError, ValueError):
            continue
    return best


def engine_state(pid, proc="/proc", drm="/sys/class/drm"):
    """(cpu ticks, gpu busy % per card): does this engine move at all right now.

    The two readings live under different roots - the process clock under /proc, the card's own busy percentage
    under /sys - and reading the second from the first's root finds nothing and says so by being empty."""
    ticks = None
    try:
        with open("%s/%d/stat" % (proc, pid)) as handle:
            fields = handle.read().rsplit(") ", 1)[1].split()
            ticks = int(fields[11]) + int(fields[12])          # utime + stime
    except (OSError, IndexError, ValueError):
        pass
    busy = {}
    for node in Path(drm).glob("card*/device/gpu_busy_percent"):
        try:
            busy[node.parent.parent.name] = int(node.read_text().strip())
        except (OSError, ValueError):
            continue
    return ticks, busy


class Liveness(threading.Thread):
    """Is a long prefill slow, or stuck?  Engine CPU ticks and each card's `gpu_busy_percent`, every 0.5 s.

    A flat stretch counts only inside a request that is in flight (`enter`/`exit` around one answer), because
    between two requests the engine sits idle with nothing to advance its clock, and that is not a stall.  The
    reading is evidence either way: the report can say the prefill kept the cards busy for its whole N seconds
    rather than asserting that it obviously did.
    """

    def __init__(self, pid, proc="/proc", drm="/sys/class/drm", interval=0.5, stall_seconds=180, sink=None):
        super().__init__(daemon=True)
        self.pid, self.proc, self.drm, self.interval = pid, proc, drm, interval
        self.stall_seconds, self.sink, self.stop = stall_seconds, sink, False
        self.window = None
        self.last_move = time.time()
        self.samples = 0
        self.busy_peak = {}
        self.cpu_ticks_last = None
        self.breach = None

    def enter(self, tag=""):
        self.window = {"tag": tag, "flat": 0.0, "t0": time.time()}
        self.last_move = time.time()

    def exit(self):
        window, self.window = self.window, None
        if window is None:
            return None
        window["seconds"] = round(time.time() - window["t0"], 1)
        window["max_flat_s"] = round(window["flat"], 1)
        return window

    def run(self):
        while not self.stop:
            ticks, busy = engine_state(self.pid, self.proc, self.drm)
            now = time.time()
            if (ticks is not None and self.cpu_ticks_last != ticks) or any(v > 0 for v in busy.values()):
                self.last_move = now
            self.cpu_ticks_last = ticks
            flat = now - self.last_move
            if self.window is not None:
                self.window["flat"] = max(self.window["flat"], flat)
                if flat > self.stall_seconds and self.breach is None:
                    self.breach = ("no engine CPU time and no GPU busy for %.0f s inside %s"
                                   % (flat, self.window.get("tag") or "a request"))
            for card, value in busy.items():
                self.busy_peak[card] = max(self.busy_peak.get(card, 0), value)
            self.samples += 1
            if self.sink is not None:
                rec = {"t": round(now, 2), "cpu_ticks": ticks}
                rec.update({"%s:gpu_busy_pct" % c: v for c, v in busy.items()})
                self.sink.write(json.dumps(rec) + "\n")
            time.sleep(self.interval)


# ------------------------------------------------------------------ the 8A probe, by path
def probe8(path):
    return load(path, "phase8a_longctx")


# ------------------------------------------------------------------ the workloads (mode spec)
FILLER = ("buoy relay anchor beacon trawl mooring sonar current thermistor anemometer ballast winch hydrophone "
          "drift tide salinity depth bearing knot fathom hull deck mast sensor cable logger datum sample plankton "
          "sediment kelp basalt granite storm squall trough ridge").split()


class Lines:
    """The 8A filler lines, reseeded: a preamble no other request shares, so the prefix cache is off the table."""

    def __init__(self, seed):
        self.rng = random.Random(seed)

    def line(self):
        a, b = self.rng.choice(FILLER), self.rng.choice(FILLER)
        return ("%05d. The %s on %s logged a swing of %.2f units over %d minutes while the %s stayed nominal "
                "against the %s reference." % (self.rng.randint(0, 99999), a, b, self.rng.uniform(0, 100),
                                               self.rng.randint(1, 600), b, a))

    def preamble(self, n=4):
        return "\n".join(self.line() for _ in range(n))


def workloads(tree):
    """The corpus one cell answers: (kind, purpose, prompts, tools).  The first three kinds are the setup's own
    calibration corpus (tools/calibrate_ds4.py), so these figures read against the `speed_calibration` the
    installed config already carries; the last two cover the longer prompt and the sustained answer."""
    cds = load(Path(tree) / "tools" / "calibrate_ds4.py", "calibrate_ds4")
    out = []
    # the corpus rows are (prompt, thinking-asked); this campaign answers every prompt with thinking off in both
    # arms, so the flag is dropped here rather than smuggled through as a third field of a tuple.  Its tool list is
    # the shape the calibration hands to the chat template (name, description, parameters); over HTTP the same tools
    # are OpenAI-shaped, and the front end answers a bare one with "malformed request (KeyError: 'function')" -
    # so they are wrapped here, which changes the wire envelope and no word of the tool definitions.
    for kind, label, rows, extra in cds.KINDS:
        tools = None if not extra else [t if "function" in t else {"type": "function", "function": t} for t in extra]
        out.append((kind, "the setup's own %s corpus" % label, [(row[0], None) for row in list(rows)[:2]], tools))
    # the longdoc request carries no text of its own: the question is the 8A one, named against the seed's needle,
    # and it is built where the document is built
    out.append(("longdoc", "longer prompt processing: a seeded document read before the answer",
                [("", None)], None))
    reasoning = [("A cargo vessel swaps its ballast water in port: 12 480 tonnes taken on, 3 270 tonnes pumped out, "
                  "then 41 tonnes burned as fuel. Fuel oil weighs 0.94 tonnes per cubic metre, the ship's tanks hold "
                  "2 400 cubic metres, and each of its 6 holds may carry at most 1 850 tonnes of grain. Work out "
                  "step by step how full the tanks are after the bunkering and how many holds are needed for 8 600 "
                  "tonnes of grain, then say whether a 10 000-tonne cargo of grain could be carried in whole holds.",
                  None)]
    out.append(("reason", "multi-step reasoning, the steps counted by hand", reasoning, None))
    out.append(("sustained", "generation held long enough to measure the decode rate",
                [("Write the operating section of a field manual for a network of 24 marine weather buoys. Use "
                  "numbered sections, at least twelve of them, and give each section two paragraphs of practical "
                  "detail: siting, mooring, sensor calibration, biofouling, telemetry, power budget, spare parts, "
                  "crew safety, data QC, gap filling, storm procedures, maintenance windows, record keeping. Do not "
                  "summarise; write the sections out.", None)], None))
    return out


# ------------------------------------------------------------------ the request
LIVE = None     # the Liveness thread, once the engine has a pid; `ask` brackets each request around it, which is
                # why it is a module name rather than an argument of eleven on every call below


def ask(p8, mod, port, key, tag, kind, purpose, content, gen, tune, expect, timeout, ctx, tools=None,
        engine_log=None, log_pos=0):
    body = {"model": "m", "temperature": 0, "top_p": 1.0, "max_tokens": int(gen), "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": content}]}
    if tools:
        body["tools"] = tools
    if tune:
        body["strata_tune"] = dict(tune)
    rec = {"tag": tag, "kind": kind, "purpose": purpose, "max_tokens": int(gen), "tune": dict(tune or {}),
           "asked_needles": sorted(expect), "doc_sha256": hashlib.sha256(content.encode()).hexdigest()[:16],
           "t_start": round(time.time(), 3)}
    pre = log_pos
    t0 = time.time()
    if LIVE is not None:
        LIVE.enter(tag)
    try:
        return _ask_body(p8, mod, port, key, tag, rec, body, expect, timeout, ctx, engine_log, pre, t0)
    finally:
        rec["t_end"] = round(time.time(), 3)
        if LIVE is not None:
            rec["liveness"] = LIVE.exit()


def _ask_body(p8, mod, port, key, tag, rec, body, expect, timeout, ctx, engine_log, pre, t0):
    """One request, read and scored; the answers and the engine's own lines come back with the timings."""
    try:
        answer, reasoning, finish, usage, timings, ttft, ttft_r, calls, wall = mod.chat(port, key, body, timeout)
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        rec.update({"http": e.code, "rejected": True, "error": raw[:400], "wall_s": round(time.time() - t0, 2),
                    "engine_lines": read_log(engine_log, pre)[0]})
        return rec, pre
    except (TimeoutError, RuntimeError, OSError, urllib.error.URLError) as e:
        rec.update({"http": None, "rejected": True, "error": "%s: %s" % (type(e).__name__, str(e)[:300]),
                    "wall_s": round(time.time() - t0, 2), "engine_lines": read_log(engine_log, pre)[0]})
        return rec, pre
    timings, usage = timings or {}, usage or {}
    produced = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
    cached = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or timings.get("cache_n") or 0))
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    fresh, newpos = read_log(engine_log, pre)
    rec.update({"answer_head": answer[:400], "answer_sha256": hashlib.sha256(answer.encode()).hexdigest()[:16],
                "answer_chars": len(answer), "reasoning_chars": len(reasoning), "finish": finish, "http": 200,
                "rejected": False, "prompt_tokens": prompt_tokens, "completion_tokens": produced,
                "cached_tokens": cached, "room_tokens": ctx - p8.CTX_SLACK - prompt_tokens, "ttft_s": ttft,
                "wall_s": wall, "prompt_ms": timings.get("prompt_ms"), "decode_ms": timings.get("predicted_ms"),
                "prefill_tok_s": timings.get("prompt_per_second"), "decode_tok_s": timings.get("predicted_per_second"),
                "tool_calls": calls, "truncated": mod.is_truncated(finish, produced, rec["max_tokens"]),
                "needles": {name: {"wanted": value, "in_answer": value in answer} for name, value in expect.items()},
                "headroom_ok": produced <= max(0, ctx - p8.CTX_SLACK - prompt_tokens),
                "engine_lines": fresh})
    rec.update(spec_counters(fresh))
    rec["full_answer"] = answer
    return rec, newpos


def read_log(path, pos):
    """The engine's own lines since `pos`, and the new offset."""
    if not path:
        return [], pos
    try:
        with open(path, errors="replace") as handle:
            handle.seek(pos)
            text = handle.read()
            return [ln.strip() for ln in text.splitlines() if ln.strip()], handle.tell()
    except OSError:
        return [], pos


DONE = re.compile(r"drafts (?P<kept>\d+) of (?P<offered>\d+) kept \(DSpark (?P<ds_kept>\d+) of (?P<ds_offered>\d+)\)")
LOOKUP = re.compile(r"prompt lookup: (?P<rounds>\d+) rounds \((?P<nodraft>\d+) without a draft\), "
                    r"(?P<lk_kept>\d+) of its (?P<lk_offered>\d+) drafts kept")
REQUEST = re.compile(r"prompt (?P<prompt>\d+) tokens = (?P<reused>\d+) reused \+ (?P<read>\d+) read in "
                     r"(?P<prompt_ms>\d+) ms \((?P<prefill>[\d.]+) tok/s\), (?P<gen>\d+) generated in "
                     r"(?P<decode_ms>\d+) ms \((?P<decode>[\d.]+) tok/s\); CPU lane (?P<lane>[\d.]+)%")


def spec_counters(lines):
    """The engine's own per-request report of what it drafted - the only proof of the speculative state."""
    got = {"engine_drafts_kept": None, "engine_drafts_offered": None, "engine_dspark_kept": None,
           "engine_dspark_offered": None, "engine_lookup_rounds": None, "engine_lookup_kept": None,
           "engine_lookup_offered": None, "engine_request": None, "engine_prompt_tokens": None,
           "engine_reused_tokens": None, "engine_read_tokens": None, "engine_prefill_ms": None,
           "engine_decode_ms": None, "engine_cpu_lane_pct": None, "engine_spec_lines": 0}
    for line in lines:
        if (m := DONE.search(line)):
            got.update({"engine_drafts_kept": int(m["kept"]), "engine_drafts_offered": int(m["offered"]),
                        "engine_dspark_kept": int(m["ds_kept"]), "engine_dspark_offered": int(m["ds_offered"])})
            got["engine_spec_lines"] += 1
        elif (m := re.search(r"drafts (?P<kept>\d+) of (?P<offered>\d+) kept", line)) and got["engine_drafts_offered"] is None:
            got.update({"engine_drafts_kept": int(m["kept"]), "engine_drafts_offered": int(m["offered"])})
        if (m := LOOKUP.search(line)):
            got.update({"engine_lookup_rounds": int(m["rounds"]), "engine_lookup_kept": int(m["lk_kept"]),
                        "engine_lookup_offered": int(m["lk_offered"])})
        if (m := REQUEST.search(line)):
            got.update({"engine_prompt_tokens": int(m["prompt"]), "engine_reused_tokens": int(m["reused"]),
                        "engine_read_tokens": int(m["read"]), "engine_prefill_ms": int(m["prompt_ms"]),
                        "engine_decode_ms": int(m["decode_ms"]), "engine_cpu_lane_pct": float(m["lane"]),
                        "engine_request": line[:220]})
    return got


def metrics(port, key):
    """maya:* draft counters off /metrics; tolerant of how the endpoint spells its prefix.

    An empty dict used to mean "the endpoint said nothing" and "the scrape failed" equally, which makes a dead
    cross-check look like a measurement of zero; the reason is returned instead."""
    try:
        req = urllib.request.Request("http://127.0.0.1:%d/metrics" % port,
                                     headers={"Authorization": "Bearer " + key})
        with urllib.request.urlopen(req, timeout=20) as response:
            text = response.read().decode("utf-8", "replace")
    except Exception as e:     # noqa: BLE001 - a cross-check must never end a start, but it must say why it is empty
        return {"scrape_error": "%s: %s" % (type(e).__name__, str(e)[:160])}
    out = {}
    for name in ("dspark_drafts_offered_total", "dspark_drafts_accepted_total", "lookup_drafts_offered_total",
                 "lookup_drafts_accepted_total", "drafts_offered_total", "drafts_accepted_total",
                 "requests_total", "output_tokens_total"):
        m = re.search(r"^.*%s\b[^\d\n]*([\d.]+)" % name, text, re.M)
        if m:
            out[name] = float(m.group(1))
    return out


# ------------------------------------------------------------------ the 256K prompt
LEDGER = (("LEDGER-A", 0.020, "it loaded exactly %d crates of instruments at the pier"),
          ("LEDGER-B", 0.450, "at the midway mark each of those crates was opened and found to hold exactly %d instruments"),
          ("LEDGER-C", 0.960, "before docking %d of those instruments were left on the dock and never returned to a crate"))
LEDGER_NUMS = (47, 13, 29)


def question_big():
    return ("\n\nThis log holds exactly three BUOY NOTE lines and three LEDGER NOTE lines. Report, in this order, "
            "one item per line and nothing else: the calibrated reading of BUOY-1137, of BUOY-2459 and of "
            "BUOY-3781 as the number alone; then the total number of instruments that were aboard after the crates "
            "were opened at the midway mark, less the ones left on the dock, as the number alone.")


def question_one(needle):
    return ("\n\nReport the calibrated reading of %s as the number alone." % needle)


def build_big(doc, n_lines, nums=LEDGER_NUMS):
    """`n_lines` of seeded filler, the three needles at 1/50/98 % of them, and the three ledger facts inside them.
    Each fact alone is a fact; the question needs all three, so an answer proves the whole depth was read and
    held, not that one region of it survived."""
    lines = doc.build(n_lines).split("\n")
    for k, (name, frac, tmpl) in enumerate(LEDGER):
        at = max(0, min(len(lines) - 1, int(frac * n_lines)))
        lines[at] = "NOTE: %s - the vessel KESTREL's cargo: %s." % (name, tmpl % nums[k])
    return "\n".join(lines)


def size_build(port, key, build, ask_text, target, timeout):
    """(lines, text, tokens): the templated prompt within 0.2 % of `target`, counted through `/tokenize` with the
    question the request really carries - the 8A sizing pass, with the document builder and the question as
    arguments, since this file sizes two very different prompts."""
    per, n, got = 24.0, max(8, int(target / 31.0)), None
    for _step in range(12):
        text = build(n)
        count = count_tokens(port, key, text + ask_text, timeout)
        got = (n, text, count)
        err = target - count
        if abs(err) <= max(3, 0.002 * target):
            break
        per = max(4.0, count / max(1, n))
        n = max(8, n + int(round(err / per)))
    return got


def p8_post(port, key, path, body, timeout):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def count_tokens(port, key, content, timeout):
    return int(p8_post(port, key, "/tokenize", {"messages": [{"role": "user", "content": content}],
                                                "chat_template_kwargs": {"enable_thinking": False}},
                       timeout)["count"])


# ------------------------------------------------------------------ the start
def main(argv=None):
    ap = argparse.ArgumentParser(description="One Phase 9B engine start: the drafting 2x2, or the 256K validation.")
    ap.add_argument("--tree", required=True)
    ap.add_argument("--runner", default="", help="ds4-scored-run.py (default: <tree>/tools/hardware-validation/)")
    ap.add_argument("--probe8", default="", help="phase8a-longctx.py (default: beside --runner)")
    ap.add_argument("--bench-config", required=True, help="read, never written")
    ap.add_argument("--pack", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--start-index", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("spec", "256k"), required=True)
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--venv", required=True)
    ap.add_argument("--expect-sha", required=True)
    ap.add_argument("--expect-reserve-mib", type=int, default=3072)
    ap.add_argument("--gen", type=int, default=640)
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--cells", default="ds_lk,ds_nolk", help="the cells this arm answers")
    ap.add_argument("--min-cell-tokens", type=int, default=512)
    ap.add_argument("--doc-tokens", type=int, default=8192, help="the long-prompt workload's document")
    ap.add_argument("--max-probe-seconds", type=int, default=2400)
    ap.add_argument("--max-engine-seconds", type=int, default=5400)
    ap.add_argument("--sample-interval", type=float, default=0.5)
    ap.add_argument("--require-memavailable-gib", type=float, default=15.0)
    ap.add_argument("--require-gpu-pool-gib", type=float, default=60.0,
                    help="the depth of GPU page cache the helper pool's pages come back out of")
    ap.add_argument("--require-gtt-gib", type=float, default=100.0)
    ap.add_argument("--stop-memavailable-gib", type=float, default=8.0)
    ap.add_argument("--stop-vram-free-mib", type=int, default=2048)
    ap.add_argument("--stall-seconds", type=int, default=180, help="no engine CPU time and no GPU busy for this long")
    ap.add_argument("--proc", default="/proc")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    global LIVE

    args.tree = str(Path(args.tree).expanduser().resolve())
    runner = (Path(args.runner).expanduser() if args.runner
              else Path(args.tree) / "tools/hardware-validation/ds4-scored-run.py")
    mod = load(runner, "ds4_scored_run")
    p8 = probe8(Path(args.probe8).expanduser() if args.probe8 else runner.parent / "phase8a-longctx.py")
    tree, pack = Path(args.tree), Path(args.pack).expanduser().resolve()
    if not (pack / "tokenizer").is_dir():
        raise SystemExit("%s has no tokenizer: that is not a packed model" % pack)
    cfg = json.loads(Path(args.bench_config).expanduser().read_text(encoding="utf-8"))
    eng_args = cfg["args"]
    reserve = eng_args[eng_args.index("--reserve-mib") + 1] if "--reserve-mib" in eng_args else None
    if str(reserve) != str(args.expect_reserve_mib):
        raise SystemExit("%s passes --reserve-mib %s, not %s" % (args.bench_config, reserve, args.expect_reserve_mib))
    dspark = eng_args[eng_args.index("--dspark") + 1] if "--dspark" in eng_args else "default"
    suffix = eng_args[eng_args.index("--suffix-draft") + 1] if "--suffix-draft" in eng_args else "default"
    known = {"ds_lk": {}, "ds_nolk": {"suffix_draft": 0}, "nk_lk": {}, "nk_nolk": {"suffix_draft": 0}}
    cells = [c.strip() for c in args.cells.split(",") if c.strip()]
    for c in cells:
        if c not in known:
            raise SystemExit("unknown cell %r (the cells are %s)" % (c, ", ".join(sorted(known))))
        if c.startswith("ds_") and dspark != "on":
            raise SystemExit("cell %s drafts with DSpark but this config starts --dspark %s" % (c, dspark))
        if c.startswith("nk_") and dspark not in ("none", "off"):
            raise SystemExit("cell %s has no drafter but this config starts --dspark %s" % (c, dspark))

    # ---- the gate: this box never shows 120 GiB free once an engine has run; see the 9B report's §1
    mem = meminfo()
    gates = [("memavailable_gib", mem.get("MemAvailable"), args.require_memavailable_gib),
             ("gpu_pool_gib_vmstat", mem.get("gpu_pool_gib_vmstat"), args.require_gpu_pool_gib),
             ("gtt_ceiling_gib", gtt_ceiling_gib(), args.require_gtt_gib),
             ("oom_kills_so_far", mem.get("oom_kill", 0), None)]
    refused = ["%s reads %s, this arm requires at least %s" % (name, got, want)
               for name, got, want in gates if want is not None and (got is None or got < want)]
    if refused or args.dry_run:
        dry = {"arm": args.arm, "start_index": args.start_index, "gates": {n: g for n, g, _w in gates},
               "gate_refused": refused, "engine_dspark": dspark, "engine_suffix_draft": suffix, "cells": cells,
               "engine_args": eng_args, "ctx": args.ctx, "gen": args.gen, "mode": args.mode,
               "stop_limits": {"memavailable_gib": args.stop_memavailable_gib,
                               "vram_free_mib": args.stop_vram_free_mib, "stall_seconds": args.stall_seconds},
               "stop_reason": "preflight gate: " + "; ".join(refused) if refused else None}
        out = mod.fresh_start_dir(args.out)
        (out / "start-summary.json").write_text(json.dumps(dry, indent=1) + "\n", encoding="utf-8")
        for line in refused:
            print("GATE: " + line, file=sys.stderr)
        print(json.dumps(dry, indent=1))
        return 1 if refused else 0

    out = mod.fresh_start_dir(args.out)
    plan = mod.isolate_state(pack, out)
    engine_args, env, _cfg = mod.start_command(args.bench_config, pack, args.ctx, out, plan, [])
    env["DS4_AR_P2P"] = "0"
    declared = {k: env[k] for k in ("MAYA_DS4_LT_STORE", "DS4_LANE_CAL", "MAYA_DS4_LATE_FILE", "MAYA_GLM_P2P",
                                    "DS4_AR_P2P", "MAYA_DS4_SLOT_DIR")}
    key = hashlib.sha256(("phase9b-%s-%d" % (args.arm, args.start_index)).encode()).hexdigest()[:32]
    server_cfg = mod.write_server_config(out, cfg, engine_args, env, pack, args.port, key)
    front_cmd = [args.venv, str(tree / "serve" / "server.py"), "--engine", "maya", "--config",
                 str(out / "config.json"), "--port", str(args.port)]
    summary = {"phase": "9B", "mode": args.mode, "arm": args.arm, "start_index": args.start_index, "tree": str(tree),
               "pack": str(pack), "bench_config": str(Path(args.bench_config).expanduser().resolve()),
               "engine_dspark": dspark, "engine_suffix_draft": suffix, "cells": cells,
               "engine_args": engine_args, "front_cmd": front_cmd + ["--api-key", "<derived>"], "ctx": args.ctx,
               "gen": args.gen, "seed": args.seed, "gates": {n: g for n, g, _w in gates},
               "stop_limits": {"memavailable_gib": args.stop_memavailable_gib, "vram_free_mib": args.stop_vram_free_mib,
                               "stall_seconds": args.stall_seconds},
               "reserve_mib_asked": int(args.expect_reserve_mib), "mutable_state": plan, "declared_env": declared,
               "thinking_budget": server_cfg["thinking_budget"], "fit_max_tokens": server_cfg["fit_max_tokens"]}
    (out / "answers").mkdir(exist_ok=True)

    mod.guard_no_live_engine(proc=args.proc, own_pid=os.getpid())
    before = mod.pack_state(pack)
    log = open(out / "server.log", "wb")
    started = time.time()
    front = subprocess.Popen(front_cmd + ["--api-key", key], cwd=str(tree), stdout=log, stderr=subprocess.STDOUT,
                             env=dict(os.environ, MAYA_NO_OPEN="1"), start_new_session=True)
    sampler = mod.Sample(pack, proc=args.proc)
    sink = open(out / "samples.jsonl", "w", encoding="utf-8")
    live_sink = open(out / "liveness.jsonl", "w", encoding="utf-8")
    watch = p8.Watch(sampler, sink, interval=args.sample_interval, stop_memavail_gib=args.stop_memavailable_gib,
                     stop_vram_free_mib=args.stop_vram_free_mib)
    probes, probes_path, engine_log = [], out / "probes.jsonl", out / "engine.log"
    log_pos = 0
    failure = []

    def stop_engine():
        if front.poll() is None:
            front.send_signal(signal.SIGTERM)
            try:
                front.wait(timeout=180)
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

    def probe(rec):
        probes.append(rec)
        with probes_path.open("a", encoding="utf-8") as sink:
            sink.write(json.dumps(rec, ensure_ascii=True) + "\n")
        hits = ["HIT(%s)" % n if v["in_answer"] else "MISS(%s)" % n for n, v in (rec.get("needles") or {}).items()]
        print("  %-22s %-9s prompt=%-6s gen=%-5s cached=%-6s prefill=%-8s decode=%-7s ttft=%-6s finish=%-8s "
              "ds=%s/%s lk=%s/%s %s" % (rec["tag"], rec["kind"], rec.get("prompt_tokens", "refused"),
                                        rec.get("completion_tokens", "-"), rec.get("cached_tokens", "-"),
                                        rec.get("prefill_tok_s", "-"), rec.get("decode_tok_s", "-"),
                                        rec.get("ttft_s", "-"), rec.get("finish", "-"),
                                        rec.get("engine_dspark_kept", "?"), rec.get("engine_dspark_offered", "?"),
                                        rec.get("engine_lookup_kept", "?"), rec.get("engine_lookup_offered", "?"),
                                        " ".join(hits)), flush=True)

    try:
        summary["ready_s"] = mod.wait_ready(args.port, key, front, started)
        summary["identity"] = mod.verify_engine(front.pid, args.expect_sha, declared, args.proc)
        summary["model_reported"] = p8.reported_context(args.port, key)
        watch.start()
        log_text = engine_log.read_text(errors="replace") if engine_log.exists() else ""
        summary["placement"] = sorted({ln.strip()[:220] for pat in mod.PLACE_PATTERNS for ln in re.findall(pat, log_text)})[:120]
        LIVE = Liveness(summary["identity"]["pid"], proc=args.proc, interval=args.sample_interval,
                        stall_seconds=args.stall_seconds, sink=live_sink)
        LIVE.start()
        # the 9A R3 gate: every expert placed, and nothing on the CPU lane (a CPU-lane expert arms the pinned
        # layer-major prompt state, which wants ~21 GiB of host RAM for a whole 256K prompt)
        vram = re.findall(r"experts \d+\.\d+ GB \((\d+) of (\d+) in VRAM\)", log_text)
        helper = re.findall(r"helper CUDA\d+ holds (\d+) experts", log_text)
        lane = re.findall(r"CPU lane ([\d.]+)% of the experts", log_text)
        placed = (int(vram[-1][0]) + int(helper[-1])) if vram and helper else None
        total = int(vram[-1][1]) if vram else None
        summary["placement_gate"] = {"in_vram": int(vram[-1][0]) if vram else None,
                                     "in_helper": int(helper[-1]) if helper else None, "total": total,
                                     "cpu_lane_pct_last": float(lane[-1]) if lane else None}
        if total and placed != total:
            failure.append("placement: %d of %d experts placed" % (placed, total))
        print("front %d, engine %s (%s), ready %.0f s, ctx %s reported %s, experts %s/%s, CPU lane %s%%"
              % (front.pid, summary["identity"]["pid"], summary["identity"]["sha256"][:16], summary["ready_s"],
                 args.ctx, summary["model_reported"].get("meta_n_ctx"), placed, total,
                 summary["placement_gate"]["cpu_lane_pct_last"]), flush=True)
        print("live engine log: %s" % engine_log, flush=True)

        if args.mode == "spec":
            rows = workloads(tree)
            rec, log_pos = ask(p8, mod, args.port, key, "warmup-unmeasured", "warm",
                               "not counted: the first answer a start writes", "Say hello in one sentence.",
                               64, {}, {}, args.max_probe_seconds, args.ctx, engine_log=engine_log, log_pos=log_pos)
            probe(rec)
            summary["metrics_after_warmup"] = metrics(args.port, key)
            cell_tokens = {c: 0 for c in cells}
            for w, (kind, purpose, prompts, tools) in enumerate(rows):
                for i, (text, _extra) in enumerate(prompts):
                    order = cells if (w + i) % 2 == 0 else list(reversed(cells))
                    for c in order:
                        if watch.breach or (LIVE and LIVE.breach) or time.time() - started > args.max_engine_seconds:
                            continue
                        # one seed per (workload, cell): a different preamble up front, so no cell can be the one
                        # that read its prompt out of the prefix cache instead of reading it
                        seed = args.seed + 101 * w + 7 * i + 13 * cells.index(c)
                        expect = {}
                        if kind == "longdoc":
                            doc = p8.Document(seed)
                            want = p8.NEEDLES[1][0]
                            # the 8A question, which names the one needle this request asks for: the log holds three
                            # NOTE lines, so a question that says "the NOTE line" without a name leaves the model to
                            # choose one, and scoring that against a particular reading measures the question
                            ask_text = p8.question(want)
                            text = ask_text.strip()
                            n_lines, doc_text, tokens = size_build(args.port, key, lambda n, d=doc: d.build(n),
                                                                  ask_text, args.doc_tokens, args.max_probe_seconds)
                            body = ("The log below is unrelated to the task; keep it out of your answer.\n%s%s"
                                    % (doc_text, ask_text))
                            expect = {want: doc.readings[want]}
                            rec_note = {"doc_lines": n_lines, "doc_tokens": tokens}
                        else:
                            body = ("Context block (unrelated to the task; keep it out of your answer):\n%s\n\n%s"
                                    % (Lines(seed).preamble(), text))
                            rec_note = {}
                        rec, log_pos = ask(p8, mod, args.port, key, "%s.%d.%s" % (kind, i, c), kind, purpose, body,
                                           args.gen, known[c], expect, args.max_probe_seconds, args.ctx, tools=tools,
                                           engine_log=engine_log, log_pos=log_pos)
                        rec["cell"] = c
                        rec.update(rec_note)
                        if rec.get("full_answer"):
                            (out / "answers" / ("%s.txt" % rec["tag"])).write_text(rec["full_answer"], encoding="utf-8")
                        cell_tokens[c] += int(rec.get("completion_tokens") or 0)
                        probe(rec)
                        if rec.get("error"):
                            failure.append("%s did not answer: %s" % (rec["tag"], str(rec["error"])[:160]))
            # a cell that wrote too little to measure a decode rate is topped up, and said to be topped up
            for c in cells:
                extra = 0
                while cell_tokens[c] < args.min_cell_tokens and extra < 6 and not watch.breach:
                    extra += 1
                    seed = args.seed + 4001 + extra
                    rec, log_pos = ask(p8, mod, args.port, key, "topup%d.%s" % (extra, c), "topup",
                                       "reaching the arm's generated-token floor",
                                       "Context block (unrelated to the task; keep it out of your answer):\n%s\n\n"
                                       "List 200 named lighthouses of the North Atlantic with their station number, "
                                       "one per line, and nothing else." % Lines(seed).preamble(),
                                       args.gen, known[c], {}, args.max_probe_seconds, args.ctx,
                                       engine_log=engine_log, log_pos=log_pos)
                    rec["cell"] = c
                    cell_tokens[c] += int(rec.get("completion_tokens") or 0)
                    probe(rec)
            summary["cell_tokens"] = cell_tokens
            summary["metrics_end"] = metrics(args.port, key)
            for c in cells:
                if cell_tokens[c] < args.min_cell_tokens:
                    failure.append("cell %s generated only %d tokens, under the %d floor"
                                   % (c, cell_tokens[c], args.min_cell_tokens))

        else:   # --mode 256k
            if args.gen < 384:
                raise SystemExit("--gen %d: the 256K validation asks for at least 384 tokens of answer budget" % args.gen)
            tune = known[cells[0]] if cells else {}   # the winning arm's cell: one lookup state for the whole start
            short = ("Q: A cargo of 12480 tonnes sails at 14.5 knots for 31.0 hours. How many nautical miles? "
                     "Answer with the number alone.")
            rec, log_pos = ask(p8, mod, args.port, key, "short", "short", "the decode rate at this context", short,
                               min(384, args.gen), tune, {}, args.max_probe_seconds,
                               args.ctx, engine_log=engine_log, log_pos=log_pos)
            probe(rec)
            big = p8.Document(args.seed)
            room_target = args.ctx - p8.CTX_SLACK - args.gen
            build = lambda n: build_big(big, n)
            n_lines, text, tokens = size_build(args.port, key, build, question_big(), room_target - 40,
                                               args.max_probe_seconds)
            if n_lines > p8.MAX_LINES:
                raise SystemExit("%d templated tokens need %d lines, over this document's %d: it would repeat "
                                 "itself, and a repeating document is not a long prompt" % (room_target, n_lines,
                                                                                            p8.MAX_LINES))
            for _trim in range(10):
                if tokens <= room_target:
                    break
                n_lines = max(8, n_lines - max(1, int((tokens - room_target) / 31.2)))
                tokens = count_tokens(args.port, key, build(n_lines) + question_big(), args.max_probe_seconds)
            summary["sized_fit"] = {"lines": n_lines, "tokens": tokens, "room_target": room_target,
                                    "utilization_pct": round(100.0 * tokens / args.ctx, 3)}
            print("  fit sized: %d lines, %d templated tokens (target %d)" % (n_lines, tokens, room_target), flush=True)
            fit_text = build(n_lines) + question_big()
            want = dict(big.readings)
            rec, log_pos = ask(p8, mod, args.port, key, "fit", "fit", "the largest prompt that leaves the whole answer budget",
                               fit_text, args.gen, tune, want, args.max_probe_seconds, args.ctx,
                               engine_log=engine_log, log_pos=log_pos)
            rec["doc_lines"] = n_lines
            rec["cross_doc"] = {"nums": list(LEDGER_NUMS), "expected": LEDGER_NUMS[0] * LEDGER_NUMS[1] - LEDGER_NUMS[2]}
            ans = rec.get("full_answer") or ""
            rec["cross_doc"]["in_answer"] = str(rec["cross_doc"]["expected"]) in ans
            (out / "answers" / "fit.txt").write_text(ans, encoding="utf-8")
            rec.pop("full_answer", None)
            probe(rec)
            if str(rec["cross_doc"]["expected"]) not in ans:
                failure.append("the cross-ledger answer (%d) was not in the fit reply" % rec["cross_doc"]["expected"])
            for name, val in want.items():
                if val not in ans:
                    failure.append("needle %s (%s) missing from the fit reply" % (name, val))
            summary["metrics_fit"] = metrics(args.port, key)
            if not watch.breach:
                # past the window by whole lines, not by a second sizing pass: the fit prompt was sized to leave
                # `--gen` tokens of room, so lines worth about that much plus a little put it over the boundary the
                # engine checks.  One /tokenize call says by how far, and the request is only asked if it is really
                # over - a prompt that turned out to fit is reported as untested, not as a refusal that failed.
                boundary = args.ctx - p8.CTX_SLACK
                over_lines = n_lines + 16
                over_text = build_big(big, over_lines) + question_big()
                tokens2 = count_tokens(args.port, key, over_text, args.max_probe_seconds)
                summary["sized_overflow"] = {"lines": over_lines, "tokens": tokens2, "boundary": boundary,
                                             "past_the_boundary_by": tokens2 - boundary}
                if tokens2 > boundary:
                    rec, log_pos = ask(p8, mod, args.port, key, "overflow", "overflow",
                                       "past the window: refused 400, never cut",
                                       over_text, min(128, args.gen), tune, {}, args.max_probe_seconds, args.ctx,
                                       engine_log=engine_log, log_pos=log_pos)
                    rec["refused_as_expected"] = bool(rec.get("rejected"))
                    probe(rec)
                    if not rec.get("rejected"):
                        failure.append("a prompt over the window was answered instead of refused")
                else:
                    summary["sized_overflow"]["asked"] = False
                    failure.append("the overflow prompt came out %d tokens under the window, so the refusal was not "
                                   "tested" % (boundary - tokens2))
            if not watch.breach:
                rec, log_pos = ask(p8, mod, args.port, key, "reuse", "reuse", "the same prompt again: the prefix cache's reading",
                                   build(n_lines) + question_one(p8.NEEDLES[2][0]), max(64, args.gen // 4), tune,
                                   {p8.NEEDLES[2][0]: big.readings[p8.NEEDLES[2][0]]}, args.max_probe_seconds, args.ctx,
                                   engine_log=engine_log, log_pos=log_pos)
                (out / "answers" / "reuse.txt").write_text(rec.pop("full_answer") or "", encoding="utf-8")
                probe(rec)
    except Exception as e:
        # the harness's own fault is as much evidence as the engine's: keep the frames, not just the message
        (out / "harness-traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        failure.append("%s: %s" % (type(e).__name__, str(e)[:400]))
    finally:
        if LIVE is not None:
            LIVE.stop = True
            time.sleep(1)
        if watch.breach and not failure:
            failure.append(watch.breach)
        if LIVE is not None and LIVE.breach and not failure:
            failure.append(LIVE.breach)
        stop_engine()
        try:
            front.wait(timeout=180)
        except Exception:
            try:
                os.killpg(os.getpgid(front.pid), signal.SIGKILL)
            except (OSError, ProcessLookupError):
                pass
        time.sleep(6)
        watch.stopped = True
        sink.close()
        live_sink.close()
        if LIVE is not None:
            summary["liveness"] = {"samples": LIVE.samples, "gpu_busy_peak_pct": LIVE.busy_peak,
                                   "engine_pid": LIVE.pid}
        summary["watch_card"] = watch.watch_card
        summary["watch_floor"] = {k: round(v, 2) for k, v in watch.floor.items()}
        summary["watch_samples"] = watch.samples
        summary["watch_breach"] = watch.breach
        text = engine_log.read_text(errors="replace") if engine_log.exists() else ""
        compiled = {name: re.compile(pat) for name, pat in p8.LOG_PATTERNS.items()}
        hits = {name: [] for name in compiled}
        for line in text.splitlines():
            for name, pat in compiled.items():
                if pat.search(line) and len(hits[name]) < 40:
                    hits[name].append(line.strip()[:220])
        summary["log_lines"] = hits
        summary["log_counts"] = {name: len(hits[name]) for name in hits}
        summary["engine_rss_peak_gib"] = summary["watch_floor"].get("engine_rss_gib")
        summary["memavailable_after_engine_gone_gib"] = meminfo().get("MemAvailable")
        summary["probes"] = [{k: v for k, v in r.items() if k != "engine_lines"} for r in probes]
        summary["failure"] = failure
        summary["stop_reason"] = failure[0] if failure else None
        summary["total_s"] = round(time.time() - started, 1)
        summary["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
        after = mod.pack_state(pack)
        summary["pack_changed"] = {k: [str(before.get(k, (None, "absent"))[1])[:16], str(v[1])[:16]]
                                   for k, v in after.items() if before.get(k) != v}
        summary["pack_modified"] = bool(summary["pack_changed"])
        (out / "start-summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

    answered = sum(1 for r in probes if not r.get("error"))
    print("start %s/%s: %d probes answered in %.0f s%s" % (args.arm, args.start_index, answered, summary["total_s"],
                                                            "; " + summary["stop_reason"] if failure else ""))
    if summary["pack_modified"]:
        print("STOP: the installed pack changed while this start ran: %s" % ", ".join(summary["pack_changed"]),
              file=sys.stderr)
        return 2
    return 1 if failure else 0


if __name__ == "__main__":
    sys.exit(main())
