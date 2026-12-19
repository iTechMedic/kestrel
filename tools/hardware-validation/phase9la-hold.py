#!/usr/bin/env python3
"""Phase 9L-A: matched baselines and one configuration variable per start, on 9J's machinery.

This file is a copy of tools/hardware-validation/phase9j-hold.py (9J, kept untouched) with exactly one
addition: a --solo24k phase that reads the same ~24 000-token prompt the asymmetric arm arrives with,
alone, as the matched solo prefill baseline 9J §13.4 named as missing.  Everything else - the gates,
the sampler, the live guard, the identity checks, the delivery-arm field, the token clock, the teardown -
is 9J's, byte for byte, so 9L-A's arms are comparable with 9J's R0 rows and with each other.

The arms differ only in the process environment each start exports (recorded in the start's identity):
  B - baseline: guard on at the shipped hold bound, MAYA_DS4_READ_ROUNDS default, no light offload.
  C - MAYA_DS4_READ_ROUNDS=3 and nothing else.
  D - DS4_PROMPT_LIGHT=8 and nothing else (DS4_HELPER_PROMPT stays unset: the two are mutually exclusive).
  E - MAYA_LOOP_HOLD_MAX=0 with the guard explicitly on - the live zero-hold run 9J could not make.

Engine and workload are 9F's arm C and 9H/9J's workload exactly: Maya-XS 1214 GGUF, --parallel 2,
262 144 a slot, --prefill-chunk 4096, DSpark on, DS4_DRAFT_COST unset, DS4_PROF off, MAYA_DS4_READ_PROF=1
for the piece walls, MAYA_TURN_TRACE=1, one conversation decoding while another arrives --asym-delay
later with a ~--asym-tokens prompt, greedy, thinking off, no prefix reuse for the arriving prompt.

9H-A measured the engine side of a decoding conversation's wait (one piece's wall: 5.56-6.77 s, 10.9-12.0 s at the
tail piece) and 9I measured the part that is not the engine's: 26.51 s of the 59.59 s a `C-3` client sat silent was
spent inside the front end, and all 359 of its late tokens were ones `serve/loop_guard.py` was holding back - a token
is settled by `hold` FURTHER tokens arriving, so while the other slot reads a prompt one owed token costs a whole
piece (5.62 s, 5.88 s).  9I bounded that hold with MAYA_LOOP_HOLD_MAX and tested it offline; this start measures it
live, against the engine's own clock in the same seconds.

Both arms run in ONE front-end process against ONE engine, because the difference between them is per request:
  R0 - the shipped delivery.  The request carries `"loop_guard": true`, so the guard runs and holds its
       retractable tail (MAYA_LOOP_HOLD_MAX = loop_guard.HOLD_MAX = 64).  A request asking for the guard gets
       exactly what a production request gets by default (serve/server.py:_loop_guard_on).
  R1 - no streaming hold.  The same request with no such field, in a front end whose own guard is off
       (MAYA_LOOP_GUARD=0 in that process's environment): nothing is held, every token goes as the engine writes it.
The process-wide guard is off and the R0 requests ask back in, rather than the other way round, so that the arm under
test needs no new code in the delivery path at all: what is measured is shipped code on both sides.  The deployment
setting (guard on, MAYA_LOOP_HOLD_MAX=0) is shown equal to R1's delivery offline, on the scripted engine, by
docs/hardware-validation/raw/phase9j-hold/arm-equivalence-test.py, and every answer's recorded token ids are replayed
through the production guard afterwards to prove no loop was present for either arm to find.  The server itself
attests each request's state on a `9hA A` line (KESTREL_SSE_TRACE=1); MAYA_LOOP_GUARD is read back out of the serving
process's /proc environ, never taken on trust from the shell that started it.

Engine and workload are 9F's arm C and 9H's workload exactly: Maya-XS 1214 GGUF, --parallel 2, 262 144 a slot,
--prefill-chunk 4096, DSpark on, DS4_DRAFT_COST unset, DS4_PROF off, MAYA_DS4_READ_PROF=1 for the piece walls,
MAYA_TURN_TRACE=1 for the arriving request's own preparation marks, one conversation decoding while another arrives
--asym-delay later with a ~--asym-tokens prompt, greedy, thinking off, no prefix reuse.  What is new beside 9H-A is a
/health canary at --canary-ms (whole-process responsiveness, measured next to the stream) and --asym-gen, which is
shorter than 9H's 1 000 tokens because the engine's whole budget is 240 s: the tokens that starve are the ones after
the other conversation's prompt arrives, and 9H-A's recorded stream puts its two seconds-long holds at tokens 249-250.

Everything else - the gates, the sampler, the live guard, the identity checks, the teardown - is the machinery phases
8A/9B/9C ran, imported rather than rewritten.
"""
import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path

TOOLS = Path(__file__).resolve().parent

RUN = {}          # request tag -> {"arrivals": [stamps of the answer's deltas], …}, filled by read_stream_timed
TAGS = {}         # thread ident -> the tag of the request that thread sent, so a clock row can be named
LOCK = threading.Lock()
ARMS = {}         # request tag -> this request's delivery arm; ask() builds the body, so the field goes in below


def install_arm_field(nine):
    """Let each request carry its own delivery arm.

    `nine.ask()` assembles the request body itself and the campaign's runner is shared with the phases that ran before
    this one, so the arm's single field is added where the finished body is handed to the requester - which also keeps
    it out of every other request the start makes (the warm-up, the token counting)."""
    original = nine._ask_body

    def with_arm(p8, mod, port, key, tag, rec, body, *rest, **kw):
        arm = ARMS.get(tag)
        if arm is not None:
            body.update(arm["body"])
            rec["arm"] = arm["name"]
            rec["arm_says"] = arm["says"]
        return original(p8, mod, port, key, tag, rec, body, *rest, **kw)

    nine._ask_body = with_arm


# ------------------------------------------------------------------ the per-token clock
def read_stream_timed(response):
    """The runner's `read_stream` with one addition: when a piece of the answer arrives, the clock is noted.

    The parsing is the runner's own, line for line, so the answer, its usage, its timings and its `ttft` are exactly
    what phases 9B and 9C recorded; only the clock is new.  Keyed by the request's tag, not by the thread: Python
    hands a finished thread's ident to the next one, and keying by ident made each request overwrite the clock of
    whichever earlier request had drawn that ident, leaving one row per ident instead of one per request (the first
    arm's file held 2 rows for 13 requests).
    """
    arrivals = []
    started = time.time()
    ident = threading.get_ident()
    with LOCK:
        RUN[TAGS.get(ident, ident)] = {"arrivals": arrivals, "t0": started, "tag": TAGS.get(ident),
                                       "thread": ident}
    if "event-stream" not in response.headers.get("Content-Type", ""):
        body = json.load(response)
        choice = body["choices"][0]
        msg = choice.get("message") or {}
        arrivals.append(time.time())
        return ((msg.get("content") or ""), (msg.get("reasoning_content") or ""), choice.get("finish_reason"),
                body.get("usage") or {}, body.get("timings"), None, None, len(msg.get("tool_calls") or []))
    content, reasoning, finish, usage, timings, calls = [], [], None, {}, None, 0
    ttft = None
    for raw in response:
        if not raw.startswith(b"data:"):
            continue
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
                    if key == "content":
                        arrivals.append(time.time())
                        if ttft is None:
                            ttft = round(time.time() - started, 3)
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
        calls = max(calls, sum(len((c.get("delta") or {}).get("tool_calls") or [])
                               for c in chunk.get("choices") or []))
        if chunk.get("usage"):
            usage = chunk["usage"]
        if chunk.get("timings"):
            timings = chunk["timings"]
    return "".join(content), "".join(reasoning), finish, usage, timings, ttft, None, calls


def itl_stats(rec, lo=None, hi=None):
    """The gaps between answer tokens, whole-request and (for the asymmetric run) inside another slot's prefill.

    `lo`/`hi` are wall-clock seconds; a token counts when its arrival falls in that window, and the gap charged to it
    is the one that precedes it.  A window that holds fewer than 5 tokens says so rather than quoting a p95 of three.
    """
    got = RUN.get(rec.get("tag")) or RUN.get(rec.get("_tid")) or {}
    arr = got.get("arrivals") or []
    produced = int(rec.get("completion_tokens") or 0)

    def one(stamps):
        gaps = [(stamps[i] - stamps[i - 1]) * 1000.0 for i in range(1, len(stamps))]
        if len(gaps) < 5:
            return {"tokens_timed": len(stamps), "note": "fewer than 5 gaps: no stall figure quoted"}
        gaps.sort()
        q = lambda p: round(gaps[min(len(gaps) - 1, int(p * len(gaps)))], 1)
        return {"tokens_timed": len(stamps), "itl_p50_ms": q(0.50), "itl_p95_ms": q(0.95),
                "itl_max_ms": round(gaps[-1], 1),
                "itl_mean_ms": round(sum(gaps) / len(gaps), 1),
                "gaps_over_1s": sum(1 for g in gaps if g > 1000.0)}

    out = one(arr)
    out["pieces_per_token"] = (round(len(arr) / produced, 3) if produced else None)
    if lo is not None and hi is not None:
        # A slot the prefill has frozen answers nothing inside the window: `tokens_in_window` 0 is the measurement, not
        # a missing clock.  What the window is about is the silence in it - the longest single gap of the answer that
        # overlaps the window, clipped to it - so it is computed over the pairs that straddle it, not over in-window
        # tokens alone, and step gaps are quoted there only when the window really held enough tokens to have any.
        inside = [t for t in arr if lo <= t <= hi]
        win = window_metrics(arr, lo, hi)
        if len(inside) >= 6:
            base = [t for t in arr if t < lo][-1:]
            for k, v in one(base + inside).items():
                if k.startswith("itl_") or k == "gaps_over_1s":
                    win[k] = v
            win["tok_s_active_span"] = round((len(inside) - 1) / max(1e-9, (inside[-1] - inside[0])), 2)
            win["tok_s_in_window"] = win["tok_s_active_span"]      # the historical key, same value: 9D-9L-A
                                                                    # evidence files carry it and stay readable
        else:
            win["note"] = ("%d tokens answered inside the window: the slot was starved there, so its step gaps "
                           "cannot be measured in it" % len(inside))
        out["during_other_prefill"] = win
    return out


def window_metrics(stamps, lo, hi):
    """Throughput of a token clock inside a [lo,hi] window, honestly named (9L-B review point 1).

    `tok_s_full_window` is tokens_in_window / window_s: it charges the leading and trailing starvation to the
    rate, which is what a user waiting for tokens experiences.  `active_span_s` is the first-to-last span of the
    in-window tokens; its rate is computed by the caller only when the window holds enough tokens to have step
    gaps, under the name `tok_s_active_span` - and, for historical compatibility with 9D-9L-A evidence, the
    identical value also stays under the old key `tok_s_in_window`.  The two diverge whenever the window is not
    fully packed: LA-B-1 measured 0.47 active-span against 0.295 full-window tok/s.  A zero-length window
    reports None rates rather than dividing by nothing; an empty window measures 0.0 tok/s, which is a result.
    """
    inside = [t for t in stamps if lo <= t <= hi]
    longest = 0.0
    for i in range(1, len(stamps)):
        seg = min(stamps[i], hi) - max(stamps[i - 1], lo)
        if seg > longest:
            longest = seg
    return {"window_s": round(hi - lo, 2), "tokens_in_window": len(inside),
            "longest_silence_ms": round(longest * 1000.0, 1),
            "silence_pct_of_window": (round(100.0 * longest / (hi - lo), 1) if hi > lo else None),
            "tok_s_full_window": (round(len(inside) / (hi - lo), 3) if hi > lo else None),
            "active_span_s": (round(inside[-1] - inside[0], 2) if len(inside) >= 2 else None)}


# ------------------------------------------------------------------ clients
def run_jobs(nine, mod, port, key, jobs, ctx, timeout):
    """Independent clients for the jobs; `job["delay"]` seconds after the release, or all on one barrier.

    Each thread carries its own urllib request and its own thread ident, which is where read_stream_timed keys the
    token clock, so nothing here needs a lock on the measurements.
    """
    was = nine.LIVE
    nine.LIVE = None
    barrier = all("delay" not in j for j in jobs)
    gate = threading.Barrier(len(jobs)) if barrier else None
    got, release = {}, time.time()

    def run(job):
        TAGS[threading.get_ident()] = job["tag"]
        if gate is not None:
            gate.wait()
        else:
            # a job whose moment has already passed goes now: sleep() takes no negative duration, and a job released
            # 0.0 s after the release can be woken a microsecond late
            wait = release + float(job.get("delay", 0.0)) - time.time()
            if wait > 0:
                time.sleep(wait)
        job["t_send"] = round(time.time(), 3)
        rec, _pos = nine.ask(p8, mod, port, key, job["tag"], job["kind"], job["purpose"], job["content"],
                             job["gen"], job.get("tune") or {}, job.get("expect") or {}, timeout, ctx,
                             engine_log=None)
        rec["t_send"] = job["t_send"]
        rec["_tid"] = threading.get_ident()
        rec["client"] = job.get("client", job["tag"])
        got[job["tag"]] = rec

    threads = [threading.Thread(target=run, args=(j,), daemon=True) for j in jobs]
    for t in threads:
        t.start()
    try:
        for t in threads:
            t.join(timeout + 90)
    finally:
        nine.LIVE = was
    return [got.get(j["tag"], {"tag": j["tag"], "kind": j["kind"], "error": "the client thread never returned"})
            for j in jobs]


def summed(recs, key="completion_tokens", over="decode_ms"):
    """The pooled per-slot rate: tokens a second summed over the slots' own decode time (what 9C named
    mean_of_slot_rates).  It is not an aggregate a user feels - two users' worth of seconds go into it."""
    tok = sum(int(r.get(key) or 0) for r in recs)
    ms = sum(float(r.get(over) or 0) for r in recs)
    return round(tok / (ms / 1000.0), 2) if ms else None


def wall_aggregate(recs):
    """Tokens a second over the shared wall clock: everything the arm produced, divided by the time the box spent
    producing it, from the first request sent to the last answer finished."""
    sent = [r["t_send"] for r in recs if r.get("t_send")]
    end = [r.get("t_end") or (r["t_send"] + float(r.get("wall_s") or 0)) for r in recs if r.get("t_send")]
    if not sent:
        return None, None
    span = round(max(end) - min(sent), 2)
    tok = sum(int(r.get("completion_tokens") or 0) for r in recs)
    return (round(tok / span, 2) if span else None), span


def read_turns(lines):
    """The engine's own read-turn lines (MAYA_DS4_READ_PROF) as rows of {tokens, ms, done, total}.

    `done` is the prompt's token count after the turn, so a turn's own size is the step from the previous line for the
    same request; the first turn of a request reads its whole first piece.  Nothing here is inferred from timings: these
    are the numbers the scheduler printed about the feed it made.
    """
    rows, last = {}, {}
    for ln in lines:
        m = re.search(r"read turn: request (\d+) [a-z ]+, (\d+) of (\d+) read \(([\d.]+) ms this turn", ln)
        if not m:
            continue
        rid, done, total, ms = m.group(1), int(m.group(2)), int(m.group(3)), float(m.group(4))
        took = done - last.get(rid, 0) if done > last.get(rid, 0) else done
        last[rid] = done
        rows[rid] = rows.get(rid, [])
        rows[rid].append({"rid": rid, "tokens": took, "ms": ms, "done": done, "total": total})
    return [r for got in rows.values() for r in got]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Phase 9F: the prompt chunk's price to a decoding slot, two slots at 262144.")
    ap.add_argument("--tree", required=True)
    ap.add_argument("--runner", default="", help="ds4-scored-run.py (default: <tree>/tools/hardware-validation/)")
    ap.add_argument("--probe8", default="", help="phase8a-longctx.py (default: beside --runner)")
    ap.add_argument("--bench-config", required=True, help="phase 9C's arm, read, never written")
    ap.add_argument("--pack", required=True)
    ap.add_argument("--arm", required=True, choices=["A", "B", "C", "J"],
                    help="J: this phase (A/B/C stay for the 9F starts this file was forked from)")
    ap.add_argument("--asym-arms", default="R0,R1,R1",
                    help="one delivery arm per repeat, in order: R0 = the guard runs and holds its tail, "
                         "R1 = nothing is held; a repeat whose arm would not fit the engine budget is skipped, not cut")
    ap.add_argument("--rep-estimate-seconds", type=float, default=62.0,
                    help="what one asymmetric repeat is expected to cost of the engine's wall clock")
    ap.add_argument("--rep-reserve-seconds", type=float, default=45.0,
                    help="engine seconds kept back for the load of what is running and for the shutdown")
    ap.add_argument("--canary-ms", type=int, default=100,
                    help="how often to ask /health, in milliseconds (0: no canary)")
    ap.add_argument("--expect-front-env", action="append", default=[], metavar="KEY=VALUE",
                    help="a KEY=VALUE the serving process's own environment must carry (repeatable); this phase's "
                         "arms are independent only if the front-end process, not the shell, really holds them")
    ap.add_argument("--expect-engine-env", action="append", default=[], metavar="KEY=VALUE",
                    help="a KEY=VALUE the bench config's engine env must carry (repeatable; 9L-A): the engine's "
                         "environment is start_command's, not the shell's, so an arm's variable rides in the config "
                         "and this gate proves it is really there")
    ap.add_argument("--forbid-engine-env", action="append", default=[], metavar="KEY",
                    help="a KEY the bench config's engine env must NOT carry (repeatable; 9L-C): arms whose "
                         "meaning depends on a mechanism staying off prove it is off before inference")
    ap.add_argument("--start-index", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--venv", required=True)
    ap.add_argument("--expect-sha", required=True)
    ap.add_argument("--expect-parallel", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=0, help="this arm's --prefill-chunk (0: ask for nothing, take the default)")
    ap.add_argument("--expect-chunk", type=int, required=True,
                    help="the chunk the engine's own banner must report, whatever the flag said")
    ap.add_argument("--seed-a", type=int, default=9101)
    ap.add_argument("--seed-b", type=int, default=9307)
    ap.add_argument("--gen-short", type=int, default=1600, help="conc: each client's answer budget")
    ap.add_argument("--solo-gen", type=int, default=1000, help="solo: one conversation's answer budget")
    ap.add_argument("--asym-gen", type=int, default=1000, help="asym: the decoding slot's answer budget")
    ap.add_argument("--asym-answer", type=int, default=64, help="asym: the slot that arrives mid-decode")
    ap.add_argument("--asym-tokens", type=int, default=24000, help="asym: the arriving prompt's size")
    ap.add_argument("--asym-delay", type=float, default=6.0, help="asym: how long the first slot decodes alone")
    ap.add_argument("--repeats", type=int, default=3, help="repeats of the asymmetric run (the one that matters)")
    ap.add_argument("--conc-repeats", type=int, default=0, help="repeats of the two-client round (default: --repeats)")
    ap.add_argument("--skip-solo", action="store_true", help="run only what is still unmeasured: no solo phase")
    ap.add_argument("--solo24k", action="store_true",
                    help="read the ~--asym-tokens prompt alone (fixed seed) before the asymmetric repeats: "
                         "the matched solo prefill baseline 9J §13.4 named as missing")
    ap.add_argument("--solo24k-reps", type=int, default=1,
                    help="how many times to read the solo prompt (2: the first read warms the pool's pages, "
                         "the second is the warm matched baseline; the two reads separate first-start effects)")
    ap.add_argument("--skip-conc", action="store_true", help="run only what is still unmeasured: no two-client phase")
    ap.add_argument("--min-overlap-seconds", type=float, default=20.0)
    ap.add_argument("--max-probe-seconds", type=int, default=600)
    ap.add_argument("--max-engine-seconds", type=int, default=540,
                    help="the arm's own bound: the guard closes the engine at it, so the budget is enforced, not hoped for")
    ap.add_argument("--sample-interval", type=float, default=0.5)
    ap.add_argument("--require-memavailable-gib", type=float, default=15.0)
    ap.add_argument("--require-gpu-pool-gib", type=float, default=60.0)
    ap.add_argument("--require-gtt-gib", type=float, default=100.0)
    ap.add_argument("--stop-memavailable-gib", type=float, default=8.0)
    ap.add_argument("--stop-vram-free-mib", type=int, default=2048)
    ap.add_argument("--stall-seconds", type=int, default=180)
    ap.add_argument("--proc", default="/proc")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    p9c = p9c_load()                       # 9C's helpers, imported, so one measuring convention exists
    nine = p9c_load(TOOLS / "phase9b-spec256k.py", "phase9b")
    global p8
    args.tree = str(Path(args.tree).expanduser().resolve())
    runner = (Path(args.runner).expanduser() if args.runner
              else Path(args.tree) / "tools/hardware-validation/ds4-scored-run.py")
    mod = p9c_load(runner, "ds4_scored_run")
    mod.read_stream = read_stream_timed    # the runner's chat() picks this up by name at call time
    install_arm_field(nine)                # (and here the delivery arm's one request field)
    p8 = nine.probe8(Path(args.probe8).expanduser() if args.probe8 else runner.parent / "phase8a-longctx.py")
    missing = [n for n in ("CTX_SLACK", "NEEDLES", "Document", "Watch", "LOG_PATTERNS", "reported_context")
               if not hasattr(p8, n)]
    if missing:
        raise SystemExit("%s is missing %s" % (runner, ", ".join(missing)))

    tree, pack = Path(args.tree), Path(args.pack).expanduser().resolve()
    cfg = json.loads(Path(args.bench_config).expanduser().read_text(encoding="utf-8"))
    eng = cfg["args"]

    def flag(name, default=None):
        return eng[eng.index(name) + 1] if name in eng else default

    # ---- the arm: 9C's configuration, and the difference between the arms is one engine flag, no more
    want_cost = None                      # 9F: DS4_DRAFT_COST stays unset in every arm (9D §10's decision)
    conc_repeats = args.conc_repeats or args.repeats
    chunk_flag = ["--prefill-chunk", str(args.chunk)] if args.chunk > 0 else []
    in_cfg = {k: v for k, v in (cfg.get("env") or {}).items()
              if "DRAFT_COST" in k or "PREFILL_CHUNK" in k or k in ("DS4_CHUNK", "DS4_CHUNK_MIN", "DS4_BORROW")
              or (k.startswith("MAYA_DS4_READ_") and k != "MAYA_DS4_READ_ROUNDS")}
    if in_cfg:
        raise SystemExit("%s already carries %s: an arm must not pre-set the key under test"
                         % (args.bench_config, in_cfg))
    # 9L-A: MAYA_DS4_READ_ROUNDS and DS4_PROMPT_LIGHT are this campaign's keys under test and ride in the bench
    # config's env (the engine's environment is start_command's, not the shell's - 9L-A learned that the hard way,
    # which is why LA-C-1/LA-D-1 are withdrawn).  Every --expect-engine-env key must then be in that env, and
    # verify_engine checks the whole declared set against the engine's /proc environ, so an arm cannot silently
    # degrade to the baseline.
    for kv in args.expect_engine_env:
        k, _, v = kv.partition("=")
        got = (cfg.get("env") or {}).get(k)
        if got != v:
            raise SystemExit("--expect-engine-env %s=%s: the bench config's engine env reads %s=%r - the arm "
                             "would run without its variable" % (k, v, k, got))
    # 9L-C: an arm that depends on a mechanism being OFF proves it is off at the same gate that proves the
    # ones being on; verify_engine then carries both sets into the engine's /proc check.
    for k in args.forbid_engine_env:
        got = (cfg.get("env") or {}).get(k)
        if got is not None and str(got) != "0":
            raise SystemExit("--forbid-engine-env %s: the bench config carries %s=%r - this arm must run without it"
                             % (k, k, got))
    problems = []
    if int(flag("--parallel", 1)) != args.expect_parallel:
        problems.append("--parallel reads %s, expected %d" % (flag("--parallel"), args.expect_parallel))
    if str(flag("--max-context")) != str(args.ctx):
        problems.append("--max-context reads %s but --ctx is %d" % (flag("--max-context"), args.ctx))
    if flag("--dspark") != "on":
        problems.append("--dspark reads %r: this arm measures DSpark's window" % flag("--dspark"))
    if str(flag("--reserve-mib")) != "3072":
        problems.append("--reserve-mib reads %s, 9C's arm used 3072" % flag("--reserve-mib"))
    if "--prefill-chunk" in eng:
        problems.append("9C's arm already carries --prefill-chunk: this campaign is the one that sets it")
    if args.expect_chunk <= 0 or (args.chunk > 0 and args.expect_chunk != args.chunk):
        problems.append("--expect-chunk %d does not match the chunk this arm asks for (--chunk %d)"
                        % (args.expect_chunk, args.chunk))
    capped = {k: v for src in (cfg.get("env") or {}, os.environ) for k, v in src.items()
              if k.endswith("PAR_MAX") and str(v).strip().isdigit() and int(str(v).strip()) >= 1}
    if capped:
        problems.append("MAYA_PAR_MAX is set (%s): the front end would cap --parallel" % capped)
    if problems:
        raise SystemExit("%s: %s" % (args.bench_config, "; ".join(problems)))

    # ---- the same preflight gates 9B and 9C ran
    mem = nine.meminfo()
    gates = [("memavailable_gib", mem.get("MemAvailable"), args.require_memavailable_gib),
             ("gpu_pool_gib_vmstat", mem.get("gpu_pool_gib_vmstat"), args.require_gpu_pool_gib),
             ("gtt_ceiling_gib", nine.gtt_ceiling_gib(), args.require_gtt_gib),
             ("oom_kills_so_far", mem.get("oom_kill", 0), None)]
    refused = ["%s reads %s, this arm requires at least %s" % (name, got, want)
               for name, got, want in gates if want is not None and (got is None or got < want)]
    if refused or args.dry_run:
        dry = {"arm": args.arm, "gates": {n: g for n, g, _w in gates}, "gate_refused": refused,
               "engine_args": eng, "ctx": args.ctx, "repeats": args.repeats,
                "gen_short": args.gen_short, "solo_gen": args.solo_gen, "asym_gen": args.asym_gen,
                "asym_tokens": args.asym_tokens, "draft_cost_expected": want_cost,
                "chunk": args.chunk, "expect_chunk": args.expect_chunk, "engine_extra_args": chunk_flag,
                "conc_repeats": conc_repeats,
               "stop_limits": {"memavailable_gib": args.stop_memavailable_gib,
                               "vram_free_mib": args.stop_vram_free_mib, "stall_seconds": args.stall_seconds},
               "stop_reason": ("preflight gate: " + "; ".join(refused)) if refused else None}
        out = mod.fresh_start_dir(args.out)
        (out / "start-summary.json").write_text(json.dumps(dry, indent=1) + "\n", encoding="utf-8")
        for line in refused:
            print("GATE: " + line, file=sys.stderr)
        print(json.dumps(dry, indent=1))
        return 1 if refused else 0

    out = mod.fresh_start_dir(args.out)
    plan = mod.isolate_state(pack, out)
    engine_args, env, _cfg = mod.start_command(args.bench_config, pack, args.ctx, out, plan, list(chunk_flag))
    env["DS4_AR_P2P"] = "0"
    env["MAYA_DS4_READ_PROF"] = "1"   # one stderr line per read turn with its tokens and ms (ds4_main.cpp:3095-3099):
                                      # logging only, identical in all three arms, and its absence fails the arm
    if want_cost is not None:
        env["DS4_DRAFT_COST"] = want_cost      # the arm's whole difference, and it lands in the start's config.json
    if "--parallel" not in engine_args or int(engine_args[engine_args.index("--parallel") + 1]) != args.expect_parallel:
        raise SystemExit("the isolated start lost --parallel: %s" % " ".join(engine_args))
    declared = {k: env[k] for k in sorted(env) if k.startswith(("MAYA_", "DS4_"))}
    key = hashlib.sha256(("phase9f-%s-%d" % (args.arm, args.start_index)).encode()).hexdigest()[:32]
    server_cfg = mod.write_server_config(out, cfg, engine_args, env, pack, args.port, key)
    summary = {"phase": "9J", "arm": args.arm, "start_index": args.start_index, "tree": str(tree), "pack": str(pack),
               "bench_config": str(Path(args.bench_config).expanduser().resolve()), "engine_args": engine_args,
               "draft_cost_asked": want_cost, "ctx": args.ctx, "expect_parallel": args.expect_parallel,
               "seeds": [args.seed_a, args.seed_b], "gen_short": args.gen_short, "solo_gen": args.solo_gen,
               "asym": {"gen": args.asym_gen, "answer": args.asym_answer, "tokens": args.asym_tokens,
                        "delay_s": args.asym_delay, "arms_asked": args.asym_arms},
               "engine_seconds_max": args.max_engine_seconds, "rep_estimate_seconds": args.rep_estimate_seconds,
               "rep_reserve_seconds": args.rep_reserve_seconds, "canary_ms": args.canary_ms,
               "front_env_expected": dict(kv.split("=", 1) for kv in args.expect_front_env),
               "repeats": args.repeats, "gates": {n: g for n, g, _w in gates},
               "stop_limits": {"memavailable_gib": args.stop_memavailable_gib,
                               "vram_free_mib": args.stop_vram_free_mib, "stall_seconds": args.stall_seconds},
               "mutable_state": plan, "injected_env": {k: v for k, v in env.items() if "DRAFT_COST" in k},
               "chunk_asked": args.chunk, "chunk_expected": args.expect_chunk, "engine_extra_args": chunk_flag,
               "conc_repeats": conc_repeats, "read_prof_env": env.get("MAYA_DS4_READ_PROF"),
               "thinking_budget": server_cfg["thinking_budget"]}
    (out / "answers").mkdir(exist_ok=True)
    probes, probes_path, engine_log = [], out / "probes.jsonl", out / "engine.log"
    samples, failure = p9c.Samples(out / "samples.jsonl"), []

    def probe(rec):
        probes.append(rec)
        row = {k: v for k, v in rec.items() if k != "_answer"}
        with probes_path.open("a", encoding="utf-8") as sink:
            sink.write(json.dumps(row, ensure_ascii=True) + "\n")
        hits = ["HIT(%s)" % n if v["in_answer"] else "MISS(%s)" % n for n, v in (rec.get("needles") or {}).items()]
        itl = rec.get("itl") or {}
        print("  %-12s %-6s prompt=%-7s gen=%-5s cached=%-7s prefill=%-7s decode=%-6s ttft=%-7s p95=%-7s max=%-8s "
              "finish=%-6s %s"
              % (rec["tag"], rec.get("kind"), rec.get("prompt_tokens", "refused"), rec.get("completion_tokens", "-"),
                 rec.get("cached_tokens", "-"), rec.get("prefill_tok_s", "-"), rec.get("decode_tok_s", "-"),
                 rec.get("ttft_s", "-"), itl.get("itl_p95_ms", "-"), itl.get("itl_max_ms", "-"),
                 rec.get("finish", "-"), " ".join(hits)), flush=True)

    mod.guard_no_live_engine(proc=args.proc, own_pid=os.getpid())
    before = mod.pack_state(pack)
    log = open(out / "server.log", "wb")
    started = time.time()
    front = subprocess.Popen([args.venv, str(tree / "serve" / "server.py"), "--engine", "maya", "--config",
                              str(out / "config.json"), "--port", str(args.port), "--api-key", key],
                             cwd=str(tree), stdout=log, stderr=subprocess.STDOUT,
                             env=dict(os.environ, MAYA_NO_OPEN="1"), start_new_session=True)
    sampler = mod.Sample(pack, proc=args.proc)
    sink = open(out / "samples.jsonl", "w", encoding="utf-8")
    live_sink = open(out / "liveness.jsonl", "w", encoding="utf-8")
    watch = p8.Watch(sampler, sink, interval=args.sample_interval, stop_memavail_gib=args.stop_memavailable_gib,
                     stop_vram_free_mib=args.stop_vram_free_mib)
    stop_poll = threading.Event()
    guard = {"fired": None}

    def stop_engine():
        if front.poll() is None:
            front.send_signal(signal.SIGTERM)
            try:
                front.wait(timeout=180)
            except subprocess.TimeoutExpired:
                pass

    def canary_thread():
        """GET /health, --canary-ms apart, all the while the arm's requests run.

        The server is a ThreadingHTTPServer, so this is answered on a thread of its own and never touches the engine:
        what it costs is the serving process - its threads, its GIL, its queue behind the stream it is writing.  9I
        could not settle offline whether the process is merely waiting or busy while a held token waits; this can."""
        canary_path = out / "canary.jsonl"
        with canary_path.open("w", encoding="utf-8") as sink:
            while not stop_poll.is_set():
                t0 = time.time()
                rec = {"t": round(t0, 3)}
                try:
                    rq = urllib.request.Request("http://127.0.0.1:%d/health" % args.port,
                                                headers={"Authorization": "Bearer " + key})
                    with urllib.request.urlopen(rq, timeout=10) as response:
                        rec["http"] = response.status
                        response.read()
                except Exception as e:                     # a refused or timed-out canary is a measurement too
                    rec["http"] = None
                    rec["error"] = "%s: %s" % (type(e).__name__, str(e)[:140])
                rec["ms"] = round((time.time() - t0) * 1000.0, 1)
                sink.write(json.dumps(rec) + "\n")
                time.sleep(max(0.0, args.canary_ms / 1000.0 - (time.time() - t0)))

    def guard_thread():
        while guard["fired"] is None and front.poll() is None:
            if watch.breach:
                guard["fired"] = "watch: " + watch.breach
            elif live and live.breach:
                guard["fired"] = "liveness: " + live.breach
            elif time.time() - started > args.max_engine_seconds:
                guard["fired"] = "the %d s engine wall clock for this arm" % args.max_engine_seconds
            if guard["fired"]:
                print("STOP: %s - closing the front end and its engine" % guard["fired"], file=sys.stderr, flush=True)
                stop_engine()
                return
            time.sleep(0.5)

    def on_signal(signum, _frame):
        stop_engine()
        raise SystemExit("stopped by signal %s" % signum)

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, on_signal)
        except ValueError:
            pass

    live = None
    try:
        summary["ready_s"] = mod.wait_ready(args.port, key, front, started)
        summary["identity"] = mod.verify_engine(front.pid, args.expect_sha, declared, args.proc)
        summary["model_reported"] = p8.reported_context(args.port, key)
        # The FRONT END is the process that holds a token back, so its environment is part of the arm and is read the
        # same way: out of the process table.  MAYA_LOOP_GUARD set in the shell that launched this probe would mean
        # nothing at all if the front end did not carry it, and then both arms would be the shipped one.
        try:
            fraw = (Path(args.proc) / str(front.pid) / "environ").read_bytes()
            fenv = dict(kv.split("=", 1) for kv in (p.decode(errors="replace") for p in fraw.split(b"\0") if b"=" in p))
        except OSError as e:
            fenv = {}
            failure.append("the front end's environment could not be read: %s" % e)
        summary["front_pid"] = front.pid
        summary["front_env"] = {k: fenv.get(k) for k in ("MAYA_LOOP_GUARD", "MAYA_LOOP_HOLD_MAX", "KESTREL_SSE_TRACE",
                                                        "MAYA_TURN_TRACE", "MAYA_THINK_RECLOSE_WAIT_MS",
                                                        "MAYA_THINK_RECLOSE_HOLD")}
        for key_ in args.expect_front_env:
            k, _sep, want = key_.partition("=")
            if fenv.get(k) != want:
                failure.append("the front-end process carries %s=%r, not %s=%s: the two arms would not be two arms"
                               % (k, fenv.get(k), k, want))
        # the arm, read out of the engine's own environment in the process table - not out of what this file hoped
        try:
            raw = (Path(args.proc) / str(summary["identity"]["pid"]) / "environ").read_bytes()
            seen = dict(kv.split("=", 1) for kv in (p.decode(errors="replace") for p in raw.split(b"\0") if b"=" in p))
        except OSError as e:
            seen = {}
            failure.append("the engine's environment could not be read: %s" % e)
        summary["engine_env_draft_cost"] = seen.get("DS4_DRAFT_COST", seen.get("MAYA_DS4_DRAFT_COST"))
        summary["engine_env_maya_keys"] = sorted(k for k in seen if k.startswith(("MAYA_", "DS4_")))
        got_cost = summary["engine_env_draft_cost"]
        if (got_cost if want_cost is not None else None) != want_cost:
            failure.append("arm %s wanted DS4_DRAFT_COST=%r but the engine process carries %r"
                           % (args.arm, want_cost, got_cost))
        try:
            argv = [a for a in (Path(args.proc) / str(summary["identity"]["pid"]) / "cmdline").read_bytes()
                    .decode(errors="replace").split("\0") if a]
        except OSError as e:
            argv = []
            failure.append("the engine's command line could not be read: %s" % e)
        summary["engine_cmdline_parallel"] = ([argv[i + 1] for i, a in enumerate(argv) if a == "--parallel"] or [None])[0]
        if summary["engine_cmdline_parallel"] != str(args.expect_parallel):
            failure.append("the engine process carries --parallel %s, not %d"
                           % (summary["engine_cmdline_parallel"], args.expect_parallel))
        # the arm's flag, read out of the engine's own command line: the same proof, one argument over
        got_chunk = ([argv[i + 1] for i, a in enumerate(argv) if a == "--prefill-chunk"] or [None])[0]
        summary["engine_cmdline_prefill_chunk"] = got_chunk
        if got_chunk != (str(args.chunk) if args.chunk > 0 else None):
            failure.append("arm %s asked for --prefill-chunk %r, the engine process carries %r"
                           % (args.arm, str(args.chunk) if args.chunk > 0 else None, got_chunk))
        if env.get("MAYA_DS4_READ_PROF") is not None and seen.get("MAYA_DS4_READ_PROF") != env.get("MAYA_DS4_READ_PROF"):
            failure.append("the read-turn profiler did not reach the engine process (it carries %r)"
                           % seen.get("MAYA_DS4_READ_PROF"))
        watch.start()
        live = nine.Liveness(summary["identity"]["pid"], proc=args.proc, interval=args.sample_interval,
                             stall_seconds=args.stall_seconds, sink=live_sink)
        live.start()
        threading.Thread(target=guard_thread, daemon=True).start()
        poll = threading.Thread(target=p9c.status_poll, args=(args.port, key, out / "status.jsonl", stop_poll, 1.0),
                                daemon=True)
        poll.start()
        if args.canary_ms > 0:
            threading.Thread(target=canary_thread, daemon=True).start()

        # ---- the engine's own words about its slots and its draft window, before any request is sent
        def grab(text, pat, cast=str):
            m = re.search(pat, text)
            return cast(m.group(1)) if m else None

        log_text = engine_log.read_text(errors="replace") if engine_log.exists() else ""
        summary["parallel_alloc"] = grab(log_text, r"each its own rings and KV \(([\d.]+) GB more VRAM for the other")
        summary["engine_conversations"] = grab(log_text, r"(\d+) conversations at once \(--parallel\): GEN needs rid")
        summary["multi_attn_mb"] = grab(log_text, r"in one launch a step, ([\d.]+) MB a GPU")
        summary["vram_free_at_load_mib"] = {k: int(v) for k, v in re.findall(
            r"(CUDA\d+): (\d+) MiB of VRAM free with everything loaded", log_text)}
        summary["draft_cost_load_line"] = ([ln.strip()[:200] for ln in log_text.splitlines()
                                            if "DS4_DRAFT_COST" in ln] or None)
        summary["front_end_parallel_line"] = ([ln for ln in (out / "server.log").read_text(errors="replace").splitlines()
                                               if "conversations at once" in ln or "capped to" in ln] or None)
        summary["placement"] = sorted({ln.strip()[:220] for pat in mod.PLACE_PATTERNS
                                       for ln in re.findall(pat, log_text)})[:120]
        vram = re.findall(r"experts \d+\.\d+ GB \((\d+) of (\d+) in VRAM\)", log_text)
        helper = re.findall(r"helper CUDA\d+ holds (\d+) experts", log_text)
        placed = (int(vram[-1][0]) + int(helper[-1])) if vram and helper else None
        total = int(vram[-1][1]) if vram else None
        summary["placement_gate"] = {"in_vram": int(vram[-1][0]) if vram else None,
                                     "in_helper": int(helper[-1]) if helper else None, "total": total}
        if total and placed != total:
            failure.append("placement: %d of %d experts placed" % (placed, total))
        # 9F's control list: the cost-aware draft window stays off in every arm, so the log must never mention it
        on = bool(summary["draft_cost_load_line"])
        if on or got_cost is not None:
            failure.append("arm %s must leave DS4_DRAFT_COST off, but the engine carries env=%r and log line %s"
                           % (args.arm, got_cost, summary["draft_cost_load_line"]))
        # the chunk this start really got, from the engine's own banner - an override that was ignored would show here
        summary["chunk_load_lines"] = [ln.strip()[:240] for ln in log_text.splitlines() if "chunks of" in ln][:4]
        summary["chunk_reported"] = grab(log_text, r"prompts in chunks of (\d+)")
        if summary["chunk_reported"] is None:
            failure.append("the engine never said what size its prompt chunks are: no \"prompts in chunks of\" line")
        elif summary["chunk_reported"] != str(args.expect_chunk):
            failure.append("the chunk was silently not what arm %s asked for: the engine reads chunks of %s, expected %d"
                           % (args.arm, summary["chunk_reported"], args.expect_chunk))
        print("arm %s: front %d, engine %s (%s), ready %.0f s, ctx %d, conversations=%s, chunk asked=%d reported=%s, "
              "draft_cost env=%r, experts %s/%s in VRAM + %s helper, %s MiB free at load"
              % (args.arm, front.pid, summary["identity"]["pid"], summary["identity"]["sha256"][:16],
                 summary["ready_s"], args.ctx, summary["engine_conversations"], args.chunk,
                 summary["chunk_reported"], got_cost,
                 summary["placement_gate"]["in_vram"], total, summary["placement_gate"]["in_helper"],
                 min(list(summary["vram_free_at_load_mib"].values() or [0])), ), flush=True)
        print("live engine log: %s" % engine_log, flush=True)

        def ask_job(tag, kind, purpose, content, gen, expect=None, phase=0):
            return {"tag": tag, "kind": kind, "client": "client-1", "purpose": purpose, "content": content,
                    "gen": gen, "tune": {}, "expect": expect or {}, "phase": phase}

        def settle(recs, phase, lo=None, hi=None):
            """Timings, the token clock and the answer files for one job set, then the line for the terminal."""
            rows = []
            for r in recs:
                r["phase"] = phase
                ans = r.pop("full_answer", "") or ""
                if ans:
                    (out / "answers" / ("%s.txt" % r["tag"])).write_text(ans, encoding="utf-8")
                    r["answer_sha256"] = hashlib.sha256(ans.encode()).hexdigest()[:16]
                    r["answer_chars"] = len(ans)
                r["_answer"] = ans
                r.pop("engine_lines", None)
                if r.get("tag") in RUN or r.get("_tid") in RUN:
                    r["itl"] = itl_stats(r, lo, hi)
                rows.append(r)
                probe(r)
            return p9c.overlap(recs), samples.mark()

        # ---------------- the warm-up, unmeasured: the first answer a start writes is not a measurement
        rec, _ = nine.ask(p8, mod, args.port, key, "warmup-unmeasured", "warm", "not counted",
                          "Say hello in one sentence.", 64, {}, {}, args.max_probe_seconds, args.ctx,
                          engine_log=engine_log, log_pos=0)
        RUN.clear()      # the warm-up ran on this thread: its clock is not evidence, and its ident is now reusable
        log_pos = engine_log.stat().st_size

        # ---- the two conversations' texts: 9C's own prompts and its 120-item budgets, one marker a piece apiece,
        #      so an answer carrying the other conversation's marker would be cross-slot contamination
        ASK = ((args.seed_a, "MARIGOLD-4471",
                "List and explain 120 things that can go wrong in a small Python service that reads a CSV file and "
                "writes a report. Number them 1 to 120, give each one a short paragraph of its own, and do not "
                "summarise or conclude until number 120."),
               (args.seed_b, "PETREL-9902",
                "List and explain 120 things a technician checks when a heat pump stops holding temperature. Number "
                "them 1 to 120, give each one a short paragraph of its own, and do not summarise or conclude until "
                "number 120."))
        texts = []
        for seed, marker, ask_text in ASK:
            doc = nine.Lines(seed).preamble()
            texts.append("Context block (unrelated to the task; keep it out of your answer; the block's reference is "
                         "%s):\n%s\n\n%s" % (marker, doc, ask_text))
        markers = [m for _s, m, _a in ASK]

        # ---- solo: one conversation alone, which is what the two-slot figures are compared against
        solo = []
        if not args.skip_solo:
            mark = samples.mark()
            solo = run_jobs(nine, mod, args.port, key,
                            [dict(ask_job("solo", "solo", "one conversation alone: the reference for both arms",
                                          texts[0], args.solo_gen, phase=1), delay=0.0)],
                            args.ctx, args.max_probe_seconds)
            ov1, mark_end = settle(solo, 1)
            summary["solo"] = {"records": [r["tag"] for r in solo], "window": samples.window(mark, mark_end),
                               "decode_tok_s": solo[0].get("decode_tok_s"), "ttft_s": solo[0].get("ttft_s"),
                               "prompt_tokens": solo[0].get("prompt_tokens"),
                               "itl": solo[0].get("itl"), "answer_sha256": solo[0].get("answer_sha256")}
            for r in solo:
                if r.get("error") or not r.get("completion_tokens"):
                    failure.append("solo did not answer: %s" % str(r.get("error") or "no tokens")[:160])

        # ---- solo24k (9L-A's one addition): the same ~24 000-token prompt the asymmetric arm arrives with, read
        #      alone.  An alone prompt is read in one run (read_turn_next, ds4_main.cpp:3092-3094), so this is the
        #      uncut read at this start's chunk flag: the matched solo prefill baseline, same session, same binary,
        #      same placement.  Fixed seed, so arm B and arm D read byte-identical prompts and their answers compare.
        if args.solo24k:
            for rep24 in range(1, max(1, args.solo24k_reps) + 1):
                mark = samples.mark()
                doc = p8.Document(args.seed_a + 4000 + rep24 - 1)   # a different document per rep (9L-B B0): the
                #   warm rep must not inherit the cold rep's prefix cache, or its "warm" rate measures reuse, not
                #   a warm expert pool; same builder and size, so the prefill work itself is equivalent
                n_lines, text, tokens = nine.size_build(args.port, key, lambda n, d=doc: d.build(n),
                                                        " Report the calibrated reading of %s as the number alone."
                                                        % p8.NEEDLES[0][0], args.asym_tokens, args.max_probe_seconds)
                needle = doc.readings[p8.NEEDLES[0][0]]
                solo24k_recs = run_jobs(nine, mod, args.port, key,
                                        [dict(ask_job("solo24k-%d" % rep24, "solo", "the %d-token prompt read alone: "
                                                      "the matched prefill baseline (rep %d)" % (tokens, rep24),
                                                  text + "\n\nReport the calibrated reading of %s as the number "
                                                       "alone." % p8.NEEDLES[0][0],
                                                  64, {p8.NEEDLES[0][0]: needle}, phase=1), delay=0.0)],
                                        args.ctx, args.max_probe_seconds)
                settle(solo24k_recs, 1)
                fresh, log_pos = nine.read_log(engine_log, log_pos)
                (out / ("engine-window-solo24k-%d.log" % rep24)).write_text("\n".join(fresh) + "\n", encoding="utf-8")
                turns = [t for t in read_turns(fresh) if t["total"] >= int(0.8 * args.asym_tokens)]
                r0 = solo24k_recs[0]
                summary.setdefault("solo24k", []).append(
                    {"rep": rep24, "tokens": tokens, "lines": n_lines, "prefill_tok_s": r0.get("prefill_tok_s"),
                     "cached_tokens": r0.get("cached_tokens"),
                     "ttft_s": r0.get("ttft_s"), "answer_sha256": r0.get("answer_sha256"),
                     "needle_hit": bool((r0.get("needles") or {}).get(p8.NEEDLES[0][0], {}).get("in_answer")),
                     "read_turns": turns,
                     "read_wall_ms": round(sum(t["ms"] for t in turns), 1) if turns else None,
                     "window": samples.window(mark, samples.mark())})
                if r0.get("error") or not summary["solo24k"][-1]["needle_hit"]:
                    failure.append("solo24k-%d: %s" % (rep24, str(r0.get("error") or "the needle was not answered")[:160]))
                if not turns:
                    failure.append("solo24k-%d: the engine printed no read turn (profiler off?)" % rep24)

        # ---- conc: the matched pair, --conc-repeats times, released on one barrier each time
        conc = []
        for rep in range(1, (0 if args.skip_conc else conc_repeats) + 1):
            mark = samples.mark()
            jobs = [{"tag": "conc-r%d.%d" % (rep, slot + 1), "kind": "conc", "client": "client-%d" % (slot + 1),
                     "purpose": "two conversations decoded together, repeat %d" % rep,
                     "content": texts[slot], "gen": args.gen_short, "tune": {}, "expect": {}, "phase": 2}
                    for slot in range(2)]
            recs = run_jobs(nine, mod, args.port, key, jobs, args.ctx, args.max_probe_seconds)
            ov, mark_end = settle(recs, 2)
            agg, span = wall_aggregate(recs)
            row = {"repeat": rep, "overlap": ov, "window": samples.window(mark, mark_end),
                   "per_slot_pooled_rate_tok_s": summed(recs),
                   "summed_slot_rates_tok_s": (round(2 * summed(recs), 2) if summed(recs) is not None else None),
                   "aggregate_over_decode_window_tok_s": p9c.per_second_over_window(recs, ov.get("decode_window_s")),
                   "aggregate_over_request_wall_tok_s": agg, "request_wall_s": span,
                   "per_slot": [{"tag": r["tag"], "prompt_tokens": r.get("prompt_tokens"),
                                 "cached_tokens": r.get("cached_tokens"), "completion_tokens": r.get("completion_tokens"),
                                 "decode_tok_s": r.get("decode_tok_s"), "prefill_tok_s": r.get("prefill_tok_s"),
                                 "ttft_s": r.get("ttft_s"), "finish": r.get("finish"),
                                 "answer_sha256": r.get("answer_sha256"), "itl": r.get("itl"),
                                 "engine_request": r.get("engine_request")} for r in recs],
                   "free_vram_min_mib": p9c.free_of(samples.window(mark, mark_end), watch.watch_card),
                   "engine_running_counts": None, "status_in_flight_max": None}
            fresh, log_pos = nine.read_log(engine_log, log_pos)
            (out / ("engine-window-conc-r%d.log" % rep)).write_text("\n".join(fresh) + "\n", encoding="utf-8")
            row["engine_running_counts"] = re.findall(r"request (\d+):.*?(\d+) conversations running", "\n".join(fresh))
            row["draft_lines"] = [ln[:200] for ln in fresh if "drafts " in ln and "kept" in ln][:8]
            row["status_in_flight_max"], _rows = p9c.active_peak(out / "status.jsonl", mark["t"])
            conc.append(row)
            for r in recs:
                if r.get("error"):
                    failure.append("%s did not answer: %s" % (r["tag"], str(r["error"])[:160]))
                    continue
                if int(r.get("completion_tokens") or 0) != args.gen_short:
                    failure.append("%s produced %s tokens, not the %d it was asked for"
                                   % (r["tag"], r.get("completion_tokens"), args.gen_short))
                other = markers[1 if r["tag"].endswith(".1") else 0]
                if other in (r.get("answer_head") or "") + (r.get("_answer") or ""):
                    failure.append("%s carries the other conversation's marker %s" % (r["tag"], other))
            if (ov.get("overlap_s") or 0) < args.min_overlap_seconds:
                failure.append("repeat %d: the two clients overlapped by %.1f s, under the %.0f s that proves it"
                               % (rep, ov.get("overlap_s") or -1, args.min_overlap_seconds))
        summary["conc"] = conc

        # ---- asym: one slot decoding, another arriving --asym-delay later with a ~--asym-tokens prompt.
        #      9C met this state by accident (the slot that read first decoded 24 tokens at 0.58 tok/s while the
        #      other's 261 702-token prompt was still being read); here it is aimed at, with the token clock on.
        # the two delivery arms, and the one field that tells them apart in the request body.  What the bound really is
        # (64, or whatever MAYA_LOOP_HOLD_MAX says) is not repeated here: the server says it on each request's own
        # `9hA A` line, and the analyzer reads that - a number copied into a harness would be a claim, not a reading.
        DELIVERY_ARMS = {
            "R0": {"name": "R0", "body": {"loop_guard": True},
                   "says": "the shipped delivery: the loop guard runs for this request and holds back its tail so "
                           "that a loop it finds can still be retracted"},
            "R1": {"name": "R1", "body": {},
                   "says": "no streaming hold: this front end has no guard for a request that does not ask for one, "
                           "so every token the engine writes goes to the client as it arrives"}}

        asym, skipped = [], []
        arms = [a.strip().upper() for a in args.asym_arms.split(",") if a.strip()]
        bad = [a for a in arms if a not in DELIVERY_ARMS]
        if bad:
            raise SystemExit("--asym-arms: unknown arm(s) %s (known: %s)" % (bad, sorted(DELIVERY_ARMS)))
        for rep in range(1, args.repeats + 1):
            arm = DELIVERY_ARMS[arms[(rep - 1) % len(arms)]]
            # the budget is enforced, not hoped for: a repeat that cannot finish inside the engine's own bound is
            # skipped whole, so the watchdog never truncates an answer mid-stream and the evidence stays interpretable
            left = args.max_engine_seconds - (time.time() - started)
            need = args.rep_estimate_seconds + args.rep_reserve_seconds
            if left < need:
                skipped.append({"repeat": rep, "arm": arm["name"], "engine_seconds_left": round(left, 1),
                                "needs_engine_seconds": need})
                print("SKIP repeat %d (%s): %.0f s of the %d s engine budget left, and a repeat plus its shutdown "
                      "needs %.0f s" % (rep, arm["name"], left, args.max_engine_seconds, need), flush=True)
                continue
            ARMS["asym-r%d.decode" % rep] = arm
            ARMS["asym-r%d.arrive" % rep] = arm
            print("== repeat %d: arm %s - %s (%.0f s of engine budget used so far)"
                  % (rep, arm["name"], arm["says"], time.time() - started), flush=True)
            doc = p8.Document(args.seed_a + 40 * rep)
            n_lines, text, tokens = nine.size_build(args.port, key, lambda n, d=doc: d.build(n),
                                                    " Report the calibrated reading of %s as the number alone."
                                                    % p8.NEEDLES[0][0], args.asym_tokens, args.max_probe_seconds)
            needle = doc.readings[p8.NEEDLES[0][0]]
            arrive = text + "\n\nReport the calibrated reading of %s as the number alone." % p8.NEEDLES[0][0]
            summary.setdefault("asym_sizes", []).append({"repeat": rep, "lines": n_lines, "tokens": tokens,
                                                         "target": args.asym_tokens})
            mark = samples.mark()
            # 9L-B fix (B0 r2): the decode prompt must not be fully prefix-cached, or the decode answers in
            # seconds BEFORE the read is even sent, the read runs alone as one full-prompt turn, and the repeat
            # measures nothing.  A per-repeat nonce at the tail guarantees a cache miss (a handful of rows), so
            # the decode's read queues behind the arriving prompt exactly as 9F-9L-A's starved repeats did;
            # the prompt grows by a few tokens, the scheduling shape is what the phase measures and it is kept.
            dec_text = texts[0] + "\n\nWorking copy %d of %d: answer the task as stated." % (rep, args.repeats)
            jobs = [dict(ask_job("asym-r%d.decode" % rep, "asym", "the slot already decoding when the other arrives",
                                 dec_text, args.asym_gen, phase=3), delay=0.0),
                    dict(ask_job("asym-r%d.arrive" % rep, "asym", "the slot that arrives mid-decode with a %d-token "
                                                                 "prompt" % tokens, arrive, args.asym_answer,
                                 {p8.NEEDLES[0][0]: needle}, phase=3), delay=args.asym_delay)]
            recs = run_jobs(nine, mod, args.port, key, jobs, args.ctx, args.max_probe_seconds)
            by = {r["tag"]: r for r in recs}
            dec, arr = by[jobs[0]["tag"]], by[jobs[1]["tag"]]
            lo = arr.get("t_send")
            hi = (lo + float(arr["ttft_s"])) if (lo and arr.get("ttft_s")) else None
            ov, mark_end = settle(recs, 3, lo, hi)
            agg, span = wall_aggregate(recs)
            row = {"repeat": rep, "arm": arm["name"], "arm_field": dict(arm["body"]), "arm_says": arm["says"],
                   "prompt_tokens_arriving": tokens, "overlap": ov,
                   "engine_seconds_used_at_start": round(mark["t"] - started, 1),
                   "window": samples.window(mark, mark_end),
                   "arriving_ttft_s": arr.get("ttft_s"), "arriving_prefill_tok_s": arr.get("prefill_tok_s"),
                   "arriving_needle_hit": bool((arr.get("needles") or {}).get(p8.NEEDLES[0][0], {}).get("in_answer")),
                   "decoding_decode_tok_s": dec.get("decode_tok_s"),
                   "decoding_during_prefill": (dec.get("itl") or {}).get("during_other_prefill"),
                   "aggregate_over_request_wall_tok_s": agg, "request_wall_s": span,
                   "free_vram_min_mib": p9c.free_of(samples.window(mark, mark_end), watch.watch_card),
                   "per_slot": [{"tag": r["tag"], "prompt_tokens": r.get("prompt_tokens"),
                                 "completion_tokens": r.get("completion_tokens"), "decode_tok_s": r.get("decode_tok_s"),
                                 "prefill_tok_s": r.get("prefill_tok_s"), "ttft_s": r.get("ttft_s"),
                                 "finish": r.get("finish"), "answer_sha256": r.get("answer_sha256"),
                                 "itl": r.get("itl"), "engine_request": r.get("engine_request")} for r in recs]}
            fresh, log_pos = nine.read_log(engine_log, log_pos)
            (out / ("engine-window-asym-r%d.log" % rep)).write_text("\n".join(fresh) + "\n", encoding="utf-8")
            row["engine_running_counts"] = re.findall(r"request (\d+):.*?(\d+) conversations running", "\n".join(fresh))
            # the engine's own account of the read: one line per read turn, with the turn's tokens and its milliseconds
            turns = [t for t in read_turns(fresh) if t["total"] >= int(0.8 * args.asym_tokens)]
            row["read_turns"] = turns
            row["piece_tokens"] = sorted({t["tokens"] for t in turns})
            row["piece_ms"] = [t["ms"] for t in turns]
            row["piece_ms_max"] = max(t["ms"] for t in turns) if turns else None
            row["read_wall_ms"] = round(sum(t["ms"] for t in turns), 1) if turns else None
            asym.append(row)
            # 9L-B: the concurrency is checked, not assumed - the decode's answer span must overlap the read's
            # prefill window by --min-overlap-seconds.  B0 r2 answered 350 tokens in 5.9 s at ttft 0.041 s while
            # the read ran its 49.5 s alone: a cached decode prompt, not a starved slot, and it must not count.
            dec_span_end = None
            if dec.get("t_send") and dec.get("ttft_s") and (dec.get("decode_tok_s") or 0) > 0:
                dec_span_end = (dec["t_send"] + float(dec["ttft_s"])
                                + int(dec.get("completion_tokens") or 0) / dec["decode_tok_s"])
            if lo and hi and dec_span_end:
                ov_s = max(0.0, min(hi, dec_span_end) - max(lo, dec.get("t_send") or lo))
                row["decode_read_overlap_s"] = round(ov_s, 1)
                if ov_s < args.min_overlap_seconds:
                    failure.append("%s: the decode overlapped the read's prefill by only %.1f s (under %.0f): the "
                                   "repeat is not a concurrency measurement (cached decode prompt, ttft %s s)"
                                   % (dec["tag"], ov_s, args.min_overlap_seconds, dec.get("ttft_s")))
            big = [t for t in turns if t["tokens"] > args.expect_chunk]
            if big:
                failure.append("arm %s read pieces bigger than its chunk: %s (chunk %d)"
                               % (args.arm, big[:3], args.expect_chunk))
            if not turns:
                failure.append("arm %s: the engine printed no read turn for the %d-token prompt (profiler off?)"
                               % (args.arm, tokens))
            if dec.get("error"):
                failure.append("%s did not answer: %s" % (dec["tag"], str(dec["error"])[:160]))
            if not row["arriving_needle_hit"]:
                failure.append("%s: the %d-token prompt was read but its %s needle was not answered"
                               % (arr["tag"], tokens, p8.NEEDLES[0][0]))
            if not row["decoding_during_prefill"]:
                failure.append("%s: the decoding slot has no token clock at all (window %s..%s)"
                               % (dec["tag"], lo, hi))
        summary["asym"] = asym
        summary["asym_skipped_repeats"] = skipped
        summary["delivery_arms"] = DELIVERY_ARMS

        # ---- the arm's own consistency: the answers must be the answers, at temperature 0 and the same prompts
        for rep in range(1, len(summary["conc"]) + 1):
            shas = {r["tag"][-1]: r.get("answer_sha256") for r in summary["conc"][rep - 1]["per_slot"]}
            if len({s for s in shas.values() if s}) != 2:
                failure.append("repeat %d: the two conversations did not produce two distinct answers (%s)"
                               % (rep, shas))
    except Exception as e:      # the harness's own fault is evidence too: keep the frames
        (out / "harness-traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        failure.append("%s: %s" % (type(e).__name__, str(e)[:400]))
    finally:
        stop_poll.set()
        if live is not None:
            live.stop = True
            time.sleep(1)
        if not guard["fired"] and (watch.breach or (live and live.breach)):
            guard["fired"] = "watch: " + (watch.breach or live.breach)
            stop_engine()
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
        if live is not None:
            summary["liveness"] = {"samples": live.samples, "engine_pid": live.pid}
        summary["guard_fired"] = guard["fired"]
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
        # what the front end itself said: the per-request attestation of what its delivery is bound to, the number of
        # stamps on each of the three moments a token can be delayed at, the heartbeat cadence, and the canary's own
        # figures for the whole start (the analyzer cuts them per repeat window)
        slog = (out / "server.log").read_text(encoding="utf-8", errors="replace") if (out / "server.log").exists() else ""
        summary["front_end_attestations"] = [ln.strip()[:200] for ln in slog.splitlines() if ln.startswith("9hA A ")][:40]
        summary["trace_stamps"] = {k: sum(1 for ln in slog.splitlines() if ln.startswith("9hA %s " % k))
                                   for k in ("T", "W", "P", "A")}
        summary["turn_trace_lines"] = sum(1 for ln in slog.splitlines() if ln.startswith("[maya] trace "))
        canaries = [json.loads(ln) for ln in (out / "canary.jsonl").read_text(encoding="utf-8").splitlines()
                    if ln.strip()] if (out / "canary.jsonl").exists() else []
        slow = sorted((c["ms"] for c in canaries), reverse=True)
        summary["canary"] = {"samples": len(canaries), "errors": sum(1 for c in canaries if c.get("http") != 200),
                             "p50_ms": (slow[len(slow) // 2] if slow else None),
                             "p95_ms": (slow[max(0, int(len(slow) * 0.05) - 1)] if slow else None),
                             "max_ms": (slow[0] if slow else None)}
        # the cost-aware window's own line: what the arm measured a round to cost, by its rows, as the run ended
        summary["draft_cost_lines"] = [ln.strip()[:400] for ln in text.splitlines()
                                       if "draft cost (DS4_DRAFT_COST)" in ln][:8]
        (out / "tokens-clock.jsonl").write_text(
            "".join(json.dumps({"thread": got["thread"], "tag": got["tag"] or str(got["thread"]),
                                "t0": round(got["t0"], 3),
                                "arrivals_ms": [round((t - got["t0"]) * 1000.0, 1) for t in got["arrivals"]]}) + "\n"
                      for _key, got in sorted(RUN.items(), key=lambda kv: str(kv[0]))), encoding="utf-8")
        summary["memavailable_after_engine_gone_gib"] = nine.meminfo().get("MemAvailable")
        summary["probes"] = [{k: v for k, v in r.items() if k not in ("engine_lines", "_answer", "_tid")}
                             for r in probes]
        summary["answers_written"] = sorted(p.name for p in (out / "answers").iterdir())
        summary["failure"] = failure
        summary["stop_reason"] = guard["fired"] or (failure[0] if failure else None)
        summary["engine_seconds"] = summary["total_s"] = round(time.time() - started, 1)
        summary["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
        after = mod.pack_state(pack)
        summary["pack_changed"] = {k: [str(before.get(k, (None, "absent"))[1])[:16], str(v[1])[:16]]
                                   for k, v in after.items() if before.get(k) != v}
        summary["pack_modified"] = bool(summary["pack_changed"])
        (out / "start-summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

    answered = sum(1 for r in probes if not r.get("error"))
    print("arm %s start %s: %d probes answered in %.0f s%s" % (args.arm, args.start_index, answered,
                                                                summary["total_s"],
                                                                "; " + str(summary["stop_reason"])
                                                                if summary["stop_reason"] else ""))
    if summary["pack_modified"]:
        print("STOP: the installed pack changed while this arm ran: %s" % ", ".join(summary["pack_changed"]),
              file=sys.stderr)
        return 2
    return 1 if (failure or summary["guard_fired"]) else 0


def p9c_load(path=None, name=None):
    """Import 9C's harness (or any file beside it) the way 9C imports 9B's."""
    import importlib.util
    if path is None:
        path, name = TOOLS / "phase9c-par2.py", "phase9c"
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    sys.exit(main())
