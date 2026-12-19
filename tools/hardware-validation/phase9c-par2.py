#!/usr/bin/env python3
"""Phase 9C: one engine start, `--parallel 2` at `--max-context 262144`, two full independent contexts.

The Phase 9B runner (`phase9b-spec256k.py`) is imported, not modified: its arm, its gates, its document builder,
its request recorder and its liveness thread are reused as they are, so 9B's evidence and this campaign's come from
the same measuring code and the 9B digests stay what its report says they are. What is new here is the shape of the
work: two clients at once, and a headroom decision taken from the numbers this start itself measured.

Two phases, one engine start (a 262K start costs 78 s of load; the objective asks for one isolated engine):

  phase 2  two simultaneous, distinct, short-prompt/long-generation requests - does the box really decode two
           conversations together, what does each cost, and what is the free VRAM while it happens;
  phase 3  only if phase 2 passed and the measured headroom, projected by 9B's own per-conversation cost, stays
           above the abort floor: two independent ~255K-token documents, sent together, each with its own needles
           and its own cross-fact arithmetic, then each re-asked in its own context (the isolation and reuse pair).

The floors are 9B's and are not relaxed: below 2048 MiB free VRAM on the layer card or 8 GiB MemAvailable the guard
closes the front end (9B's Watch only records the breach and the ladder checks it between rungs; mid-prefill there is
no "between rungs", so this campaign stops the engine at once - a safe stop, the same signal 9B's SIGTERM handler used).

Nothing here changes the engine, the production config or the installed binaries.
"""

import argparse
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
import traceback
import urllib.error
import urllib.request
from pathlib import Path

TOOLS = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ two clients at once
def pair(nine, p8, mod, port, key, jobs, ctx, timeout):
    """The jobs, sent by independent clients that start on one barrier; the records, in job order.

    `ask()` brackets each request in the Liveness thread's window, which holds one tag at a time - with two
    requests in flight that bracketing would attribute one answer's stall to the other, so it is turned off for the
    concurrent window and the sampler thread (which is independent) carries the liveness. The engine's own log is
    read for the whole window afterwards, by byte offset, so no line is attributed to a request by guesswork.
    """
    was = nine.LIVE         # the module global ask() brackets each request with; the Liveness thread keeps running
    nine.LIVE = None        # its window holds one tag at a time - two in flight would blame one for the other's stall
    gate = threading.Barrier(len(jobs))
    got = {}

    def run(job):
        gate.wait()
        job["t_send"] = round(time.time(), 3)
        rec, _pos = nine.ask(p8, mod, port, key, job["tag"], job["kind"], job["purpose"], job["content"],
                            job["gen"], job.get("tune") or {}, job.get("expect") or {}, timeout, ctx,
                            engine_log=None)
        rec["t_send"] = job["t_send"]
        rec["client"] = job.get("client", job["tag"])
        got[job["tag"]] = rec

    threads = [threading.Thread(target=run, args=(j,), daemon=True) for j in jobs]
    for t in threads:
        t.start()
    try:
        for t in threads:
            t.join(timeout + 60)
    finally:
        nine.LIVE = was
    return [got.get(j["tag"], {"tag": j["tag"], "error": "the client thread never returned"}) for j in jobs]


def overlap(recs):
    """Did they really run together? Client-side windows first, then the answering part of each."""
    sent = [(r["t_send"], r["t_send"] + float(r.get("wall_s") or 0)) for r in recs if r.get("t_send")]
    if len(sent) < 2:
        return {"overlap_s": None, "reason": "fewer than two clients recorded a window"}
    win = min(e for _s, e in sent) - max(s for s, _e in sent)
    dec = []
    for r in recs:
        if not r.get("t_send") or r.get("ttft_s") is None or not r.get("wall_s"):
            continue
        dec.append((r["t_send"] + float(r["ttft_s"]), r["t_send"] + float(r["wall_s"])))
    dout = None
    if len(dec) >= 2:
        dout = min(e for _s, e in dec) - max(s for s, _e in dec)
    dw = round(max(e for _s, e in dec) - min(s for s, _e in dec), 3) if len(dec) >= 2 else None
    return {"overlap_s": round(win, 3), "decode_overlap_s": (round(dout, 3) if dout is not None else None),
            "decode_window_s": dw,
            "windows": [{"tag": r.get("tag"), "t_send": r.get("t_send"), "ttft_s": r.get("ttft_s"),
                         "wall_s": r.get("wall_s")} for r in recs]}


def per_second_over_window(recs, window_s):
    """Tokens a second over the window in which the conversations were decoding at all - the aggregate a user
    feels. `sum(tokens)/sum(decode_ms)` is the mean of the two slots' own rates instead, and it reads low whenever
    one answer runs longer than the other, because it charges the lone tail to the shared window too."""
    tokens = sum(int(r.get("completion_tokens") or 0) for r in recs)
    return round(tokens / window_s, 2) if window_s else None


def status_poll(port, key, path, stop, interval=1.0):
    """GET /v1/status once a second: `activity.in_flight` is the front end's own count of answers it is holding at
    once, and `concurrency.serving` is the engine's place count (--parallel's). Plain /status carries only busy and
    queued, so polling it records no concurrency at all - 9C's first starts proved that by writing rows in which no
    `active` key ever appeared."""
    with open(path, "a", encoding="utf-8") as sink:
        while not stop.is_set():
            row = {"t": round(time.time(), 3)}
            try:
                req = urllib.request.Request("http://127.0.0.1:%d/v1/status" % port,
                                             headers={"Authorization": "Bearer " + key})
                with urllib.request.urlopen(req, timeout=10) as response:
                    body = json.load(response)
                act = body.get("activity") or {}
                row["in_flight"] = act.get("in_flight")
                row["waiting"] = (act.get("queue") or {}).get("waiting")
                row["serving"] = (body.get("concurrency") or {}).get("serving")
                row["state"] = body.get("state")
            except Exception as e:     # noqa: BLE001 - a poller must never end a start; it says why it is empty
                row["error"] = "%s: %s" % (type(e).__name__, str(e)[:120])
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            time.sleep(interval)


# ------------------------------------------------------------------ the memory window of one phase
class Samples:
    """Per-phase floors and peaks out of the one sample stream, by byte offset.

    `Watch` owns the reader; its rows carry no timestamp, so a phase is bounded by where its rows begin and end in
    the file. Reading the cumulative `Watch.floor` instead would say only that a low water mark exists, not in which
    phase the box got there.
    """

    def __init__(self, path):
        self.path = Path(path)

    def mark(self):
        try:
            return {"offset": self.path.stat().st_size, "t": round(time.time(), 3)}
        except OSError:
            return {"offset": 0, "t": round(time.time(), 3)}

    def window(self, start, end):
        rows = []
        try:
            with self.path.open(encoding="utf-8") as handle:
                handle.seek(start["offset"])
                for line in handle.read(max(0, end["offset"] - start["offset"])).splitlines():
                    if line.strip():
                        rows.append(json.loads(line))
        except OSError:
            return {}
        keys = {k for r in rows for k in r}
        out = {"samples": len(rows), "seconds": round(end["t"] - start["t"], 1)}
        for k in sorted(keys):
            vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
            if not vals:
                continue
            out[k + " min"] = round(min(vals), 4)
            out[k + " max"] = round(max(vals), 4)
        return out


def free_of(window, card):
    for key, value in window.items():
        if key.startswith(card + ":") and key.endswith("vram_free_mib min"):
            return value
    return None


def active_peak(path, since=None):
    """The most answers the front end ever said it had in flight at once, off the /v1/status poll."""
    rows = []
    try:
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except (OSError, ValueError):
        return None, 0
    if since is not None:
        rows = [r for r in rows if r.get("t", 0) >= since]
    got = [r.get("in_flight") or 0 for r in rows if "in_flight" in r]
    return (max(got) if got else None), len(rows)


def isolation(recs, docs):
    """Leakage: a slot's answer must carry its own values and none of the other slot's."""
    out = []
    for mine, other in ((0, 1), (1, 0)):
        rec, frem = recs[mine], recs[other]
        ans = rec.get("_answer") or ""
        mine_vals = set(docs[mine]["doc"].readings.values()) | {str(docs[mine]["cross"])}
        frem_vals = set(docs[other]["doc"].readings.values()) | {str(docs[other]["cross"])}
        out.append({"tag": rec.get("tag"), "own_values_in_answer": sorted(v for v in mine_vals if v in ans),
                    "own_missing": sorted(v for v in mine_vals if v not in ans),
                    "other_values_in_answer": sorted(v for v in frem_vals if v in ans)})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Phase 9C: --parallel 2 at 262144, two conversations at once.")
    ap.add_argument("--tree", required=True)
    ap.add_argument("--runner", default="", help="ds4-scored-run.py (default: <tree>/tools/hardware-validation/)")
    ap.add_argument("--probe8", default="", help="phase8a-longctx.py (default: beside --runner)")
    ap.add_argument("--bench-config", required=True, help="read, never written")
    ap.add_argument("--pack", required=True)
    ap.add_argument("--arm", default="par2")
    ap.add_argument("--start-index", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--venv", required=True)
    ap.add_argument("--expect-sha", required=True)
    ap.add_argument("--expect-reserve-mib", type=int, default=3072)
    ap.add_argument("--expect-parallel", type=int, default=2)
    ap.add_argument("--seed-a", type=int, default=9101)
    ap.add_argument("--seed-b", type=int, default=9307)
    ap.add_argument("--gen-short", type=int, default=1600, help="phase 2: each client's answer budget")
    ap.add_argument("--gen-long", type=int, default=384, help="phase 3: each slot's answer budget")
    ap.add_argument("--min-overlap-seconds", type=float, default=20.0)
    ap.add_argument("--per-slot-prompt-cost-mib", type=float, default=407.0,
                    help="phase 9B's measured drop from free-at-load to the floor, one slot at 262K")
    ap.add_argument("--margin-mib", type=float, default=128.0,
                    help="how far above the abort floor the projection must stay to attempt phase 3")
    ap.add_argument("--per-prompt-host-gib", type=float, default=3.2,
                    help="phase 9B's measured MemAvailable draw of one whole 262144-token prompt: its samples ran "
                         "19.44 GiB right after the load down to a 16.22 GiB floor during that prompt")
    ap.add_argument("--skip-phase3", action="store_true")
    ap.add_argument("--max-probe-seconds", type=int, default=2400)
    ap.add_argument("--max-engine-seconds", type=int, default=5400)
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

    nine = load(TOOLS / "phase9b-spec256k.py", "phase9b")     # the 9B measuring code, unchanged
    args.tree = str(Path(args.tree).expanduser().resolve())
    runner = (Path(args.runner).expanduser() if args.runner
              else Path(args.tree) / "tools/hardware-validation/ds4-scored-run.py")
    mod = load(runner, "ds4_scored_run")
    p8 = nine.probe8(Path(args.probe8).expanduser() if args.probe8 else runner.parent / "phase8a-longctx.py")
    # every one of these is used deep inside phase 3; a rig copy of 8A's probe that predates one of them would
    # otherwise say so after a 78 s load and a 4 min prefill
    missing = [name for name in ("CTX_SLACK", "NEEDLES", "Document", "Watch", "LOG_PATTERNS", "reported_context")
               if not hasattr(p8, name)]
    if missing:
        raise SystemExit("%s is missing %s: this campaign needs the probe the 9A/9B campaigns ran"
                         % (runner.parent / "phase8a-longctx.py", ", ".join(missing)))
    tree, pack = Path(args.tree), Path(args.pack).expanduser().resolve()
    cfg = json.loads(Path(args.bench_config).expanduser().read_text(encoding="utf-8"))
    eng = cfg["args"]

    def flag(name, default=None):
        return eng[eng.index(name) + 1] if name in eng else default

    # ---- the arm is checked before anything starts: 9B's arm, plus --parallel, and nothing else moved
    problems = []
    if int(flag("--parallel", 1)) != args.expect_parallel:
        problems.append("--parallel reads %s, this campaign expects %d" % (flag("--parallel"), args.expect_parallel))
    if str(flag("--reserve-mib")) != str(args.expect_reserve_mib):
        problems.append("--reserve-mib reads %s, expected %d" % (flag("--reserve-mib"), args.expect_reserve_mib))
    if flag("--dspark") != "on":
        problems.append("--dspark reads %r: 9C asks about DSpark drafting with two slots" % flag("--dspark"))
    if str(flag("--max-context")) != str(args.ctx):
        problems.append("--max-context reads %s but --ctx is %d" % (flag("--max-context"), args.ctx))
    # serve/server.py:2838-2846 quietly lowers --parallel to MAYA_PAR_MAX before the engine starts; a start that
    # answered one request at a time while this file recorded "parallel 2" would be the worst possible result.
    capped = {k: v for src in (cfg.get("env") or {}, os.environ) for k, v in src.items()
              if k.endswith("PAR_MAX") and str(v).strip().isdigit() and int(str(v).strip()) >= 1}
    if capped:
        problems.append("MAYA_PAR_MAX is set (%s): the front end would cap --parallel before the engine starts" % capped)
    if problems:
        raise SystemExit("%s: %s" % (args.bench_config, "; ".join(problems)))

    # ---- the same preflight gates 9B ran (its §1 records why the 120 GiB figure this box cannot show was replaced)
    mem = nine.meminfo()
    gates = [("memavailable_gib", mem.get("MemAvailable"), args.require_memavailable_gib),
             ("gpu_pool_gib_vmstat", mem.get("gpu_pool_gib_vmstat"), args.require_gpu_pool_gib),
             ("gtt_ceiling_gib", nine.gtt_ceiling_gib(), args.require_gtt_gib),
             ("oom_kills_so_far", mem.get("oom_kill", 0), None)]
    refused = ["%s reads %s, this arm requires at least %s" % (name, got, want)
               for name, got, want in gates if want is not None and (got is None or got < want)]
    if refused or args.dry_run:
        dry = {"arm": args.arm, "start_index": args.start_index, "gates": {n: g for n, g, _w in gates},
               "gate_refused": refused, "engine_args": eng, "ctx": args.ctx,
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
    if "--parallel" not in engine_args or int(engine_args[engine_args.index("--parallel") + 1]) != args.expect_parallel:
        raise SystemExit("the isolated start lost --parallel: %s" % " ".join(engine_args))
    declared = {k: env[k] for k in ("MAYA_DS4_LT_STORE", "DS4_LANE_CAL", "MAYA_DS4_LATE_FILE", "MAYA_GLM_P2P",
                                    "DS4_AR_P2P", "MAYA_DS4_SLOT_DIR")}
    key = hashlib.sha256(("phase9c-%s-%d" % (args.arm, args.start_index)).encode()).hexdigest()[:32]
    server_cfg = mod.write_server_config(out, cfg, engine_args, env, pack, args.port, key)
    front_cmd = [args.venv, str(tree / "serve" / "server.py"), "--engine", "maya", "--config",
                 str(out / "config.json"), "--port", str(args.port)]
    summary = {"phase": "9C", "arm": args.arm, "start_index": args.start_index, "tree": str(tree), "pack": str(pack),
               "bench_config": str(Path(args.bench_config).expanduser().resolve()), "engine_args": engine_args,
               "front_cmd": front_cmd + ["--api-key", "<derived>"], "ctx": args.ctx,
               "expect_parallel": args.expect_parallel, "seeds": [args.seed_a, args.seed_b],
               "gen_short": args.gen_short, "gen_long": args.gen_long,
               "gates": {n: g for n, g, _w in gates},
               "stop_limits": {"memavailable_gib": args.stop_memavailable_gib, "vram_free_mib": args.stop_vram_free_mib,
                               "stall_seconds": args.stall_seconds},
               "reserve_mib_asked": int(args.expect_reserve_mib), "mutable_state": plan,
               "declared_env": declared, "thinking_budget": server_cfg["thinking_budget"]}
    (out / "answers").mkdir(exist_ok=True)
    probes, probes_path, engine_log = [], out / "probes.jsonl", out / "engine.log"
    samples, failure = Samples(out / "samples.jsonl"), []

    def probe(rec):
        probes.append(rec)
        with probes_path.open("a", encoding="utf-8") as sink:
            sink.write(json.dumps(rec, ensure_ascii=True) + "\n")
        hits = ["HIT(%s)" % n if v["in_answer"] else "MISS(%s)" % n for n, v in (rec.get("needles") or {}).items()]
        print("  %-14s %-9s prompt=%-7s gen=%-5s cached=%-7s prefill=%-8s decode=%-7s ttft=%-8s finish=%-6s %s"
              % (rec["tag"], rec["kind"], rec.get("prompt_tokens", "refused"), rec.get("completion_tokens", "-"),
                 rec.get("cached_tokens", "-"), rec.get("prefill_tok_s", "-"), rec.get("decode_tok_s", "-"),
                 rec.get("ttft_s", "-"), rec.get("finish", "-"), " ".join(hits)), flush=True)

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

    def guard_thread():
        """The floors are live, not advisory: mid-prefill there is no rung boundary to notice them at."""
        while guard["fired"] is None and front.poll() is None:
            if watch.breach:
                guard["fired"] = "watch: " + watch.breach
            elif live.breach:
                guard["fired"] = "liveness: " + live.breach
            elif time.time() - started > args.max_engine_seconds:
                guard["fired"] = "the %d s engine wall clock for this start" % args.max_engine_seconds
            if guard["fired"]:
                print("STOP: %s - closing the front end and its engine" % guard["fired"], file=sys.stderr, flush=True)
                stop_engine()
                return
            time.sleep(0.5)

    def on_signal(signum, _frame):
        stop_engine()
        raise SystemExit("stopped by signal %s: the front end and its engine were closed first" % signum)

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
        # the host figure the phase 3 projection is charged against: the engine is loaded, its helper pool is
        # resident, and no long prompt has been read yet - the same point in the run phase 9B's figure came from
        summary["memavailable_after_load_gib"] = nine.meminfo().get("MemAvailable")
        # what the engine process was really started with, out of the process table: --parallel included, uncapped
        try:
            argv = [a.decode(errors="replace") for a in
                    (Path(args.proc) / str(summary["identity"]["pid"]) / "cmdline").read_bytes().split(b"\0") if a]
        except OSError as e:
            argv = []
            failure.append("the engine's command line could not be read: %s" % e)
        summary["engine_cmdline_parallel"] = ([argv[i + 1] for i, a in enumerate(argv) if a == "--parallel"] or [None])[0]
        summary["engine_cmdline"] = " ".join(argv[:24]) + (" ..." if len(argv) > 24 else "")
        if summary["engine_cmdline_parallel"] != str(args.expect_parallel):
            failure.append("the engine process carries --parallel %s, not %d"
                           % (summary["engine_cmdline_parallel"], args.expect_parallel))
        watch.start()
        log_text = engine_log.read_text(errors="replace") if engine_log.exists() else ""
        live = nine.Liveness(summary["identity"]["pid"], proc=args.proc, interval=args.sample_interval,
                             stall_seconds=args.stall_seconds, sink=live_sink)
        live.start()
        threading.Thread(target=guard_thread, daemon=True).start()
        poll = threading.Thread(target=status_poll, args=(args.port, key, out / "status.jsonl", stop_poll, 1.0),
                                daemon=True)
        poll.start()

        # ---- what the engine says about its own slots, from its own stderr, before any request is sent
        def grab(text, pat, cast=str):
            m = re.search(pat, text)
            return cast(m.group(1)) if m else None

        summary["parallel_alloc"] = grab(log_text, r"--parallel \d+: \d+ conversations at once, each its own rings "
                                                 r"and KV \(([\d.]+) GB more VRAM for the other \d+, from the "
                                                 r"experts' room\)")
        summary["engine_conversations"] = grab(log_text, r"(\d+) conversations at once \(--parallel\): GEN needs rid")
        summary["read_slots"] = grab(log_text, r"at most (\d+) of the prompts being read take turns")
        summary["multi_attn_mb"] = grab(log_text, r"a multi step's attention for all its rows in one launch a step, "
                                                  r"([\d.]+) MB a GPU")
        summary["prompt_path_room_gb"] = re.findall(r"CUDA(\d+) keeps the prompt path's room for itself \(([\d.]+) GB\)",
                                                    log_text)
        summary["vram_free_at_load_mib"] = {k: int(v) for k, v in re.findall(
            r"(CUDA\d+): (\d+) MiB of VRAM free with everything loaded", log_text)}
        summary["placement"] = sorted({ln.strip()[:220] for pat in mod.PLACE_PATTERNS for ln in re.findall(pat, log_text)})[:120]
        summary["front_end_parallel_line"] = ([ln for ln in (out / "server.log").read_text(errors="replace").splitlines()
                                               if "conversations at once" in ln or "capped to" in ln] or None)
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
        if summary["engine_conversations"] and int(summary["engine_conversations"]) != args.expect_parallel:
            failure.append("the engine serves %s conversations, not %d"
                           % (summary["engine_conversations"], args.expect_parallel))
        print("front %d, engine %s (%s), ready %.0f s, ctx %s, conversations=%s, more VRAM for the other slot=%s GB, "
              "experts %s/%s in VRAM + %s helper, CPU lane %s%%"
              % (front.pid, summary["identity"]["pid"], summary["identity"]["sha256"][:16], summary["ready_s"],
                 args.ctx, summary["engine_conversations"], summary["parallel_alloc"],
                 summary["placement_gate"]["in_vram"], total, summary["placement_gate"]["in_helper"],
                 summary["placement_gate"]["cpu_lane_pct_last"]), flush=True)
        print("live engine log: %s" % engine_log, flush=True)

        # ---------------- warm-up, alone: the first answer a start writes is not measured
        rec, log_pos = nine.ask(p8, mod, args.port, key, "warmup-unmeasured", "warm",
                                "not counted: the first answer a start writes", "Say hello in one sentence.",
                                64, {}, {}, args.max_probe_seconds, args.ctx, engine_log=engine_log, log_pos=0)
        probe(rec)
        log_pos = engine_log.stat().st_size

        # ---------------- phase 2: two clients, distinct conversations, long generations
        mark2a, mark2b = samples.mark(), None
        jobs = []
        # 120 items each against a 1600-token budget: the answer has to run to its budget, not to the model's own
        # ending. Asked for an essay, and for 60 items, this model stopped at 306-400 tokens (9C starts 1 and 2),
        # which left ~10 s of shared decode - a measurement of the model's terseness, not of the slot count.
        for slot, (seed, ask_text) in enumerate((
                (args.seed_a, "List and explain 120 things that can go wrong in a small Python service that reads a "
                              "CSV file and writes a report. Number them 1 to 120, give each one a short paragraph of "
                              "its own, and do not summarise or conclude until number 120."),
                (args.seed_b, "List and explain 120 things a technician checks when a heat pump stops holding "
                              "temperature. Number them 1 to 120, give each one a short paragraph of its own, and do "
                              "not summarise or conclude until number 120.")),
                start=0):
            doc = nine.Lines(seed).preamble()
            jobs.append({"tag": "conc.%d" % (slot + 1), "kind": "conc", "client": "client-%d" % (slot + 1),
                         "purpose": "two conversations decoded together at 262144 per slot",
                         "content": "Context block (unrelated to the task; keep it out of your answer):\n%s\n\n%s"
                                    % (doc, ask_text), "gen": args.gen_short, "tune": {}})
        recs2 = pair(nine, p8, mod, args.port, key, jobs, args.ctx, args.max_probe_seconds)
        for r in recs2:
            r["phase"] = 2
            if r.get("full_answer"):
                (out / "answers" / ("%s.txt" % r["tag"])).write_text(r.pop("full_answer"), encoding="utf-8")
            r.pop("engine_lines", None)
            probe(r)
        mark2b = samples.mark()
        window2 = samples.window(mark2a, mark2b)
        ov2 = overlap(recs2)
        summary["phase2"] = {"records": [r.get("tag") for r in recs2], "overlap": ov2,
                             "window": window2,
                             "mean_of_slot_rates_tok_s": round(
                                 sum(int(r.get("completion_tokens") or 0) for r in recs2)
                                 / max(1e-9, sum(float(r.get("decode_ms") or 0) for r in recs2) / 1000.0), 2),
                             "aggregate_over_decode_window_tok_s": per_second_over_window(recs2,
                                                                                          ov2.get("decode_window_s"))}
        free2 = free_of(window2, watch.watch_card)
        summary["phase2"]["free_vram_min_mib"] = free2
        # the engine's own lines for the window, kept whole: two conversations' lines interleaved is the proof
        fresh, log_pos = nine.read_log(engine_log, log_pos)
        (out / "engine-window-phase2.log").write_text("\n".join(fresh) + "\n", encoding="utf-8")
        summary["phase2"]["engine_rid_lines"] = sorted({m for ln in fresh for m in re.findall(r"rid=(\d+)", ln)})
        summary["phase2"]["engine_draft_lines"] = [ln[:200] for ln in fresh if "drafts " in ln and "kept" in ln][:12]
        # "request N: ... X conversations running" is the engine's own count of answers it was decoding together when
        # it finished one of them: the proof of overlap that does not depend on this harness's clocks
        summary["phase2"]["engine_running_counts"] = re.findall(
            r"request (\d+):.*?(\d+) conversations running", "\n".join(fresh))
        summary["phase2"]["status_active_max"], summary["status_poll_rows"] = active_peak(out / "status.jsonl")
        for r in recs2:
            if r.get("error"):
                failure.append("%s did not answer: %s" % (r["tag"], str(r["error"])[:160]))
        ov = summary["phase2"]["overlap"].get("overlap_s")
        if ov is not None and ov < args.min_overlap_seconds:
            failure.append("the two clients overlapped by only %.1f s, under the %.0f s that proves parallel decoding"
                           % (ov, args.min_overlap_seconds))

        # ---------------- the headroom decision, from what this start measured
        # The VRAM baseline is this start's own free VRAM with both slots' rings and KV already resident - the
        # engine's "MiB of VRAM free with everything loaded", printed at load - and not phase 2's low-water mark:
        # that mark also holds the transient scratch of two *short* prompts, and charging a transient as permanently
        # spent headroom bills the same megabytes twice (9C's first start skipped phase 3 on exactly that error, by
        # 174 MiB). The cost is 9B's measured per-prompt figure, charged once per slot: its components are not
        # attributed per-device anywhere in the source, so the worst case (both prompt paths live at once, which is
        # what an unset MAYA_DS4_READ_SLOTS allows) is what is assumed here. Nothing in this decision moves a floor:
        # the live guard still stops the engine below --stop-vram-free-mib / --stop-memavailable-gib.
        per = args.per_slot_prompt_cost_mib
        at_load = summary["vram_free_at_load_mib"]
        base = at_load.get("CUDA0", min(at_load.values()) if at_load else None)
        projected = (None if base is None else round(base - per * args.expect_parallel, 1))
        need = args.stop_vram_free_mib + args.margin_mib
        now = nine.meminfo()
        host_now = now.get("MemAvailable")
        projected_host = (None if host_now is None else round(host_now - args.expect_parallel * args.per_prompt_host_gib, 2))
        host_ok = projected_host is not None and projected_host >= args.stop_memavailable_gib
        go = (not failure and not watch.breach and not args.skip_phase3
              and projected is not None and projected >= need and host_ok)
        summary["headroom_decision"] = {"free_vram_at_load_mib": at_load,
                                        "baseline_used_mib": base,
                                        "free_vram_min_during_phase2_mib": free2,
                                        "per_slot_prompt_cost_mib": per,
                                        "per_slot_source": "phase 9B: free at load 3016 MiB to the floor 2609 MiB, "
                                                           "one slot at 262144, charged once per slot",
                                        "projected_min_free_mib": projected, "needs_at_least_mib": need,
                                        "host": {"memavailable_at_gate_gib": host_now,
                                                 "per_prompt_host_gib": args.per_prompt_host_gib,
                                                 "source": "phase 9B's samples: 19.44 GiB right after the load to a "
                                                           "16.22 GiB floor during its one 262144-token prompt; the "
                                                           "load's own draw (23.4 to 19.44) is already spent here",
                                                 "projected_min_gib": projected_host,
                                                 "stops_below_gib": args.stop_memavailable_gib,
                                                 "passes": host_ok},
                                        "phase3": "attempt" if go else "skip",
                                        "skipped_phase3_by_flag": bool(args.skip_phase3)}
        print("headroom: free at load %s MiB; two slots' prompt cost %.0f MiB (9B measured %.0f a slot) -> projected "
              "%s MiB against a %d MiB floor + %.0f margin; host: %s GiB available, two prompts at %.1f GiB each -> "
              "%s GiB against an %.0f GiB floor => phase 3 %s"
              % (base, per * args.expect_parallel, per, projected, args.stop_vram_free_mib, args.margin_mib,
                 host_now, args.per_prompt_host_gib, projected_host, args.stop_memavailable_gib,
                 summary["headroom_decision"]["phase3"]), flush=True)

        # ---------------- phase 3: two whole contexts, filled together
        if go:
            docs = []
            for seed in (args.seed_a, args.seed_b):
                doc = p8.Document(seed)
                docs.append({"doc": doc, "nums": None, "cross": None})
            # The ledger's three facts carry different numbers per slot, so a reply holding the other slot's total is
            # evidence of leakage rather than of coincidence. The totals sit above 600 deliberately: the filler's own
            # numbers are a 2-decimal swing (0-100) and a minutes count of 1-600, so a total of 582 - what phase 9B's
            # arm used, and what 9C's first attempt here reproduced - appears a dozen times inside *both* documents,
            # which makes "the total was in the answer" worthless. 9B's own negative result stands (its needles are
            # 4-decimal, and its finding was that the total was absent); this makes the positive check sound.
            nums_pair = ((47, 31, 29), (61, 17, 23))    # totals 1428 and 1014: outside the filler's number range
            for slot, entry in enumerate(docs):
                entry["nums"] = nums_pair[slot]
                entry["cross"] = entry["nums"][0] * entry["nums"][1] - entry["nums"][2]
            shared = set(docs[0]["doc"].readings.values()) & set(docs[1]["doc"].readings.values())
            if shared:
                raise SystemExit("the two documents share a needle value (%s): a shared value cannot prove isolation"
                                 % sorted(shared))
            room = args.ctx - p8.CTX_SLACK - args.gen_long
            for entry in docs:   # sized first, one at a time: /tokenize is not part of the measurement
                n, _text, tokens = nine.size_build(args.port, key,
                                                   lambda lines, e=entry: nine.build_big(e["doc"], lines, e["nums"]),
                                                   nine.question_big(), room - 40, args.max_probe_seconds)
                for _trim in range(10):
                    if tokens <= room:
                        break
                    n = max(8, n - max(1, int((tokens - room) / 31.2)))
                    tokens = nine.count_tokens(args.port, key,
                                               nine.build_big(entry["doc"], n, entry["nums"]) + nine.question_big(),
                                               args.max_probe_seconds)
                entry["lines"], entry["tokens"] = n, tokens
            texts = [nine.build_big(e["doc"], e["lines"], e["nums"]) for e in docs]
            for i, entry in enumerate(docs):
                # a marker that already sits in the filler proves nothing when it comes back. The three 4-decimal
                # readings must be findable in their own document and nowhere in the other one; the ledger total must be
                # in neither, since it is only derivable from the three facts. "As a number on its own": the filler's
                # line indices are 5 digits with leading zeros, so "00582." is not a 582 and "1014.53" is not a 1014.
                must_be_absent = [(v, texts[1 - i], "the other conversation's document")
                                  for v in entry["doc"].readings.values()]
                must_be_absent += [(str(entry["cross"]), texts[i], "its own document"),
                                   (str(entry["cross"]), texts[1 - i], "the other conversation's document")]
                for value, text, where in must_be_absent:
                    if re.search(r"(?<![\d.])%s(?![\d.])" % re.escape(value), text):
                        raise SystemExit("slot %d's marker %s already sits in %s: it needs other seeds or ledger "
                                         "numbers" % (i + 1, value, where))
                missing = [n for n, v in entry["doc"].readings.items() if v not in texts[i]]
                if missing:
                    raise SystemExit("slot %d's needle(s) %s are not in its own document at %d lines: the question "
                                     "would have no answer to find" % (i + 1, missing, entry["lines"]))
            summary["sized"] = [{"seed": seed, "lines": e["lines"], "tokens": e["tokens"],
                                 "utilization_pct": round(100.0 * e["tokens"] / args.ctx, 3), "nums": e["nums"],
                                 "cross_expected": e["cross"]}
                                for seed, e in zip((args.seed_a, args.seed_b), docs)]
            print("  both documents sized: %s" % ", ".join("%d tokens (%.2f%% of %d)"
                                                           % (e["tokens"], 100.0 * e["tokens"] / args.ctx, args.ctx)
                                                           for e in docs), flush=True)
            mark3a = samples.mark()
            jobs3 = []
            for slot, entry in enumerate(docs):
                body = texts[slot] + nine.question_big()
                jobs3.append({"tag": "full.%d" % (slot + 1), "kind": "fit", "client": "client-%d" % (slot + 1),
                              "purpose": "a whole second context, filled and answered while the other was",
                              "content": body, "gen": args.gen_long, "tune": {},
                              "expect": dict(entry["doc"].readings)})
            recs3 = pair(nine, p8, mod, args.port, key, jobs3, args.ctx, args.max_probe_seconds)
            mark3b = samples.mark()
            window3 = samples.window(mark3a, mark3b)
            for r, entry in zip(recs3, docs):
                r["phase"] = 3
                ans = r.pop("full_answer", "") or ""
                r["_answer"] = ans
                (out / "answers" / ("%s.txt" % r["tag"])).write_text(ans, encoding="utf-8")
                r["cross_doc"] = {"nums": list(entry["nums"]), "expected": entry["cross"],
                                  "in_answer": bool(re.search(r"(?<![\d.])%d(?![\d.])" % entry["cross"], ans))}
                r.pop("engine_lines", None)
                probe(r)
            fresh3, log_pos = nine.read_log(engine_log, log_pos)
            (out / "engine-window-phase3.log").write_text("\n".join(fresh3) + "\n", encoding="utf-8")
            iso = isolation(recs3, docs)
            ov3 = overlap(recs3)
            summary["phase3"] = {"overlap": ov3, "window": window3, "isolation": iso,
                                 "mean_of_slot_rates_tok_s": round(
                                     sum(int(r.get("completion_tokens") or 0) for r in recs3)
                                     / max(1e-9, sum(float(r.get("decode_ms") or 0) for r in recs3) / 1000.0), 2),
                                 "aggregate_over_decode_window_tok_s": per_second_over_window(
                                     recs3, ov3.get("decode_window_s")),
                                 "cross_ledger_ok": [(r.get("tag"), r["cross_doc"]["expected"],
                                                      r["cross_doc"]["in_answer"]) for r in recs3],
                                 "free_vram_min_mib": free_of(window3, watch.watch_card),
                                 "engine_rid_lines": sorted({m for ln in fresh3 for m in re.findall(r"rid=(\d+)", ln)}),
                                 "status_active_max": active_peak(out / "status.jsonl", mark3a["t"])[0]}
            for r, entry in zip(recs3, docs):
                for name, val in entry["doc"].readings.items():
                    if val not in r["_answer"]:
                        failure.append("%s: needle %s (%s) missing" % (r["tag"], name, val))
                # the cross-ledger sum is recorded, not enforced: phase 9B's own 256K start retrieved all three
                # needles at temperature 0 and still answered the arithmetic wrong (582 missing, PHASE9B §4). That is
                # the model, not the slot count - and here the same question is asked of a second slot, so the
                # honest figure is per slot, kept where the report can compare it with 9B's.
                if not r["cross_doc"]["in_answer"]:
                    r["cross_doc"]["note"] = ("9B's single-slot 256K start missed this same arithmetic; recorded, "
                                              "not treated as a parallel-slot failure")
                if r.get("truncated"):
                    failure.append("%s: the answer was cut at the token budget" % r["tag"])
                if int(r.get("prompt_tokens") or 0) + args.gen_long + p8.CTX_SLACK > args.ctx:
                    failure.append("%s: prompt %s + budget left no room in %d"
                                   % (r["tag"], r.get("prompt_tokens"), args.ctx))
            for row in iso:
                if row["other_values_in_answer"]:
                    failure.append("%s carries the other slot's values: %s" % (row["tag"], row["other_values_in_answer"]))

            # each slot re-asked in its own context: its own far needle, and the other's name it cannot know
            jobs4 = []
            for slot, entry in enumerate(docs):
                jobs4.append({"tag": "reuse.%d" % (slot + 1), "kind": "reuse", "client": "client-%d" % (slot + 1),
                              "purpose": "the same slot asked again: its own prefix, and the other slot's needle "
                                         "it must not be able to read",
                              "content": nine.build_big(entry["doc"], entry["lines"], entry["nums"])
                                         + "\n\nReport the calibrated reading of BUOY-3781 as the number alone. "
                                           "If this log does not contain a BUOY-9999 line, answer exactly NO-SUCH-NOTE "
                                           "for that one.",
                              "gen": 96, "tune": {}, "expect": {p8.NEEDLES[2][0]: entry["doc"].readings[p8.NEEDLES[2][0]]}})
            recs4 = pair(nine, p8, mod, args.port, key, jobs4, args.ctx, args.max_probe_seconds)
            for r in recs4:
                r["phase"] = 4
                ans = r.pop("full_answer", "") or ""
                (out / "answers" / ("%s.txt" % r["tag"])).write_text(ans, encoding="utf-8")
                other_vals = [v for d2 in docs if d2 is not docs[0 if r["tag"].endswith("1") else 1]
                              for v in d2["doc"].readings.values()]
                r["leaked_other_values"] = [v for v in other_vals if v in ans]
                r["invented_note_answered"] = "NO-SUCH-NOTE" not in ans
                r.pop("engine_lines", None)
                probe(r)
            summary["reuse_pair"] = {"overlap": overlap(recs4),
                                     "cached": [(r.get("tag"), r.get("cached_tokens"), r.get("ttft_s")) for r in recs4],
                                     "leaks": [r.get("leaked_other_values") for r in recs4],
                                     "invented_note_answered": [r.get("invented_note_answered") for r in recs4]}
            for r in recs4:
                if r.get("leaked_other_values"):
                    failure.append("%s: the other slot's reading(s) %s appeared" % (r["tag"], r["leaked_other_values"]))
                if r.get("invented_note_answered"):
                    failure.append("%s: it answered a note the log never carried" % r["tag"])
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
        summary["memavailable_after_engine_gone_gib"] = nine.meminfo().get("MemAvailable")
        summary["probes"] = [{k: v for k, v in r.items() if k not in ("engine_lines", "_answer")} for r in probes]
        summary["failure"] = failure
        summary["stop_reason"] = (guard["fired"] or (failure[0] if failure else None))
        summary["total_s"] = round(time.time() - started, 1)
        summary["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
        after = mod.pack_state(pack)
        summary["pack_changed"] = {k: [str(before.get(k, (None, "absent"))[1])[:16], str(v[1])[:16]]
                                   for k, v in after.items() if before.get(k) != v}
        summary["pack_modified"] = bool(summary["pack_changed"])
        (out / "start-summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

    answered = sum(1 for r in probes if not r.get("error"))
    print("start %s/%s: %d probes answered in %.0f s%s" % (args.arm, args.start_index, answered, summary["total_s"],
                                                            "; " + str(summary["stop_reason"]) if summary["stop_reason"] else ""))
    if summary["pack_modified"]:
        print("STOP: the installed pack changed while this start ran: %s" % ", ".join(summary["pack_changed"]),
              file=sys.stderr)
        return 2
    return 1 if (failure or summary["guard_fired"]) else 0


if __name__ == "__main__":
    sys.exit(main())
