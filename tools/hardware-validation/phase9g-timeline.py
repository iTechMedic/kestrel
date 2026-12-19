#!/usr/bin/env python3
"""Phase 9G: what the engine and the client clock say about the same seconds.

Offline only — it reads the evidence 9B/9C/9D/9F already left behind and starts nothing.  Two questions, two modes.

`timeline`  One repetition, one axis.  The decoding conversation's own token arrivals (the client's SSE stamps in
            `tokens-clock.jsonl`) and the engine's read turns (its `read turn:` lines in that repetition's engine
            window) are put on one millisecond axis, so a silence can be attributed to a piece instead of being
            counted as an unexplained gap.  The window is the arriving request's own read: [t_send, t_send + ttft].
            Every figure the 9F summary recorded for the window is recomputed here and cross-checked; a window with
            too few arrivals to measure step gaps is reported as censored rather than as a measurement.

`depth`     The read's own speed curve.  The front end prints `reading the prompt: X of N tokens, E s so far` once a
            second while a prompt is being read, so the read's cumulative position is sampled at 1 s resolution.
            Differences give the token rate at that depth — which is what separates "deeper KV reads slower" (a
            curve) from "the seam costs seconds" (a plateau: the position does not move for whole seconds, and the
            piece's own milliseconds from `read turn:` say the piece is over).

Usage:
    phase9g-timeline.py timeline --run DIR [--rep N] [--burst-ms 250]
    phase9g-timeline.py depth    --log ENGINE_LOG [--log ENGINE_LOG ...] [--json]
"""

import argparse
import datetime as dt
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

TURN = re.compile(r"read turn: request (\d+) (a piece|alone), (\d+) of (\d+) read \(([\d.]+) ms this turn")
PROG = re.compile(r"^(\d\d):(\d\d):(\d\d) \[kestrel\] reading the prompt: ([\d,]+) of ([\d,]+) tokens, "
                  r"(\d+) s so far")
ANSW = re.compile(r"^(\d\d):(\d\d):(\d\d) \[kestrel\] (answering|done): (\d+) tokens?")
DONE = re.compile(r"^(\d\d):(\d\d):(\d\d) \[kestrel\] done: ")
REQ = re.compile(r"read turn: request (\d+).*?\(([\d.]+) ms this turn")


def hhmmss(line):
    m = PROG.match(line) or ANSW.match(line)
    if not m:
        return None
    h, mi, s = m.group(1), m.group(2), m.group(3)
    return int(h) * 3600 + int(mi) * 60 + int(s)


def load_run(run):
    out = Path(run)
    s = json.loads((out / "start-summary.json").read_text(encoding="utf-8"))
    clock = {}
    f = out / "tokens-clock.jsonl"
    if f.exists():
        for ln in f.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                clock[r.get("tag") or str(r.get("thread"))] = r
    return out, s, clock


def rep_row(s, rep):
    for r in s.get("asym") or []:
        if r.get("repeat") == rep:
            return r
    return None


def window_of(s, summary_row, rep):
    """The window the probe used: lo = the arriving request's send, hi = lo + its time to first token."""
    for p in s.get("probes") or []:
        if str(p.get("tag", "")).startswith("asym-r%d." % rep) and "arriv" in str(p.get("tag")):
            lo, ttft = p.get("t_send"), p.get("ttft_s")
            if lo and ttft:
                return lo, lo + float(ttft)
    for w in ((summary_row or {}).get("overlap") or {}).get("windows") or []:   # (9D saved it only here)
        if "arriv" in str(w.get("tag", "")) and w.get("t_send") and w.get("ttft_s"):
            return w["t_send"], w["t_send"] + float(w["ttft_s"])
    return None, None


def clipped_longest(arr, lo, hi):
    """The longest gap of the answer that overlaps [lo, hi], clipped to it (the 9F probe's definition)."""
    best = 0.0
    for i in range(1, len(arr)):
        seg = min(arr[i], hi) - max(arr[i - 1], lo)
        if seg > best:
            best = seg
    return best * 1000.0


def clock_by_send(clock):
    """9D's clock file carries no tag, only the thread and its own t0, so the answer is found by when it started."""
    return [((rec.get("t0") or 0.0), clock_to_epoch(rec)) for rec in clock.values()]


def clock_for(clock, tag, t_send):
    rec = clock.get(tag)
    if rec is not None:
        return clock_to_epoch(rec)
    if t_send is None:
        return []
    best, dt = [], 2.0
    for t0, arr in clock_by_send(clock):
        if arr and abs(t0 - t_send) < dt:
            best, dt = arr, abs(t0 - t_send)
    return best


def clock_to_epoch(rec):
    """The client's arrival stamps as wall-clock seconds since the epoch."""
    return [rec["t0"] + ms / 1000.0 for ms in rec.get("arrivals_ms") or []]


def turns_from_window_file(path, want_pieces_at_least):
    """The engine's read turns in one repetition's window: (line time, request, tokens read, piece ms)."""
    turns = []
    last_t = None
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        t = hhmmss(ln)
        if t is not None:
            last_t = t
        m = TURN.search(ln)
        if m:
            read, total, ms = int(m.group(3)), int(m.group(4)), float(m.group(5))
            if m.group(2) == "a piece" and total == want_pieces_at_least:
                turns.append({"at": last_t, "request": int(m.group(1)), "read": read, "total": total, "ms": ms})
    return turns


def cmd_timeline(args):
    out, s, clock = load_run(args.run)
    reps = [args.rep] if args.rep else [r["repeat"] for r in (s.get("asym") or [])]
    print("# %s — the decoding conversation's clock against the engine's read turns" % out)
    for rep in reps:
        row = rep_row(s, rep)
        if row is None:
            print("rep %d: not in this start" % rep)
            continue
        tag = "asym-r%d.decode" % rep
        d_send = next((x.get("t_send") for x in ((row.get("overlap") or {}).get("windows") or [])
                       if str(x.get("tag", "")).endswith(".decode")), None)
        arr = clock_for(clock, tag, d_send)
        lo, hi = window_of(s, row, rep)
        print("\n## repetition %d — arriving prompt %s tokens, window %.2f s" %
              (rep, row.get("prompt_tokens_arriving"), (hi - lo) if lo and hi else float("nan")))
        if not arr or not lo:
            print("   no client clock for %s in this start (censored: nothing to measure)" % tag)
            continue
        inside = [t for t in arr if lo <= t <= hi]
        longest = clipped_longest(arr, lo, hi)
        rec_dp = row.get("decoding_during_prefill") or {}
        got = rec_dp.get("tokens_in_window")
        verdict = "no window metrics recorded for this start" if got is None else (
            "MATCHES the recorded figures" if (got == len(inside) and
                                               abs((rec_dp.get("longest_silence_ms") or -1) - longest) < 250)
            else "DIFFERS from the recorded figures")
        print("   recomputed: %d arrivals inside the window, longest silence inside it %.1f ms — %s "
              "(recorded: %s arrivals, %s ms)" % (len(inside), longest, verdict, got,
                                                  rec_dp.get("longest_silence_ms")))
        if len(inside) < 6:
            print("   CENSORED: %d arrivals inside the window — its step gaps (p50/p95/max) cannot be measured "
                  "from it; only the clipped longest silence and the arrival count are reported" % len(inside))
        # the engine's turns, on the client's axis
        win = out / ("engine-window-asym-r%d.log" % rep)
        turns = turns_from_window_file(win, int(row.get("prompt_tokens_arriving") or -1)) if win.exists() else []
        # anchor: the engine prints a line the instant a turn ends; the client's hi is the arriving request's first
        # token, which follows the last turn.  Second resolution, so say so.
        if turns:
            end_at = turns[-1]["at"]
            # The engine prints a turn's line the moment the turn ends, so its second is the turn's end; the last piece
            # ends at the arriving request's first token, which is the window's end.  That anchors the engine's seconds
            # to the client's axis to ±1 s, and the gap between two turns is then the round between them, measured.
            day = lo - (lo % 86400)
            spans = []
            if end_at is not None:
                shift = day + end_at - hi + (lo - lo)     # (engine second of day -> client epoch)
                print("   alignment: the engine's %02d:%02d:%02d line = the window's end (±1 s)" %
                      (end_at // 3600, end_at // 60 % 60, end_at % 60))
                for tu in turns:
                    if tu["at"] is None:
                        continue
                    b = tu["at"] + shift + 0.5
                    spans.append((b - tu["ms"] / 1000.0, b, tu))
            else:
                t = lo
                for tu in turns:
                    spans.append((t, t + tu["ms"] / 1000.0, tu))
                    t += tu["ms"] / 1000.0
            print("   (the turns this repetition's window file captured: the earliest piece may predate the capture, and")
            print("    the engine stamps its lines to the second, so `since last` is +-1 s; the harness-recorded piece")
            print("    walls, which are exact, are what `recount` prints)")
            print("   %6s %9s %9s %9s %9s  %s" % ("piece", "tokens", "wall ms", "since last", "arrivals",
                                                  "longest silence in the span"))
            prev, prev_end = 0, None
            for i, (a, b, tu) in enumerate(spans, 1):
                in_span = [x for x in arr if a - 0.5 <= x <= b + 0.5]
                marks = [a] + in_span + [b]
                sil = max((marks[j] - marks[j - 1]) for j in range(1, len(marks))) * 1000.0 if len(marks) > 1 else None
                since = ("%.2f s" % (a - prev_end)) if prev_end is not None else "-"
                print("   %6d %9d %9.1f %9s %9d  %s" % (i, tu["read"] - prev, tu["ms"], since, len(in_span),
                                                        "%.0f ms" % sil if sil else "-"))
                prev, prev_end = tu["read"], b
        # the bursts the client actually saw
        bursts, cur = [], []
        for x in arr:
            if cur and (x - cur[-1]) * 1000.0 > args.burst_ms:
                bursts.append(cur)
                cur = []
            cur.append(x)
        if cur:
            bursts.append(cur)
        print("   bursts of arrivals over the whole answer (%d tokens, %.2f s): %s" %
              (len(arr), arr[-1] - arr[0],
               ", ".join("%+6.2f s×%d" % (b[0] - lo, len(b)) for b in bursts[:18])))
        gaps = sorted(((arr[i] - arr[i - 1]) * 1000.0 for i in range(1, len(arr))), reverse=True)[:5]
        print("   its five longest gaps: %s ms" % [round(g, 1) for g in gaps])
        print("   after the window closed: %d arrivals in %.2f s (%.1f tok/s)" %
              (len([x for x in arr if x > hi]), arr[-1] - hi,
               (len([x for x in arr if x > hi]) - 1) / max(1e-9, arr[-1] - hi)))
    return 0


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1)))]


def rounds_in(arr, lo, hi, drain=1.0, burst_ms=250.0):
    """Bursts the engine granted *inside* the window: a burst counts only after the answer already in flight when the
    read began had drained (its first arrival at least `drain` seconds after the window opened)."""
    bursts, cur = [], []
    for x in arr:
        if cur and (x - cur[-1]) * 1000.0 > burst_ms:
            bursts.append(cur)
            cur = []
        cur.append(x)
    if cur:
        bursts.append(cur)
    inside = [b for b in bursts if b[0] > lo + drain and b[0] <= hi]
    drain_n = len([x for x in arr if lo <= x <= lo + drain])
    return inside, drain_n


def cmd_recount(args):
    """One row per repetition, every figure bounded to that repetition's own prefill window."""
    runs = [Path(p) for p in args.run]
    print("| start | rep | window s | pieces (tokens) | piece ms | tail piece ms | Σ piece ms | rounds granted | "
          "arrivals in window | longest silence ms | step gaps p50/p95 ms | verdict |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for out in runs:
        s, clock = load_run(out)[1], load_run(out)[2]
        for row in s.get("asym") or []:
            rep = row["repeat"]
            lo, hi = window_of(s, row, rep)
            w = ((row.get("overlap") or {}).get("windows") or [])
            d_send = next((x.get("t_send") for x in w if str(x.get("tag", "")).endswith(".decode")), None)
            arr = clock_for(clock, "asym-r%d.decode" % rep, d_send)
            if not lo or not arr:
                print("| %s | %d | no window or no clock | | | | | | | | | CENSORED |" % (out.name, rep))
                continue
            turns = turns_from_window_file(out / ("engine-window-asym-r%d.log" % rep),
                                           int(row.get("prompt_tokens_arriving") or -1))
            pieces_ms = row.get("piece_ms") or [t["ms"] for t in turns]
            chunk = int(s.get("chunk_reported") or 0)
            total = int(row.get("prompt_tokens_arriving") or 0)
            pieces_n = ([chunk] * (len(pieces_ms) - 1) + [total - chunk * (len(pieces_ms) - 1)]
                        if chunk > 0 and pieces_ms else [])
            granted, drain_n = rounds_in(arr, lo, hi)
            inside = [x for x in arr if lo <= x <= lo + 1.0] + [x for x in arr if lo + 1.0 < x <= hi]
            gaps = [(inside[i] - inside[i - 1]) * 1000.0 for i in range(1, len(inside)) if inside[i] > lo + 1.0]
            verdict = ("starved: no round granted inside the window" if not granted else
                       ("rounds granted at %d of %d boundaries" % (len(granted), max(0, len(pieces_ms) - 1))))
            if len(gaps) < 6:
                verdict += "; gap stats censored (%d gaps)" % len(gaps)
            print("| %s | %d | %.2f | %s | %s | %.1f | %.1f | %d | %d (%d in flight at open) | %.1f | %s | %s |" %
                  (out.name, rep, hi - lo,
                   ",".join(str(n) for n in pieces_n),
                   ",".join("%.2f" % (m / 1000.0) for m in pieces_ms) or "-",
                   pieces_ms[-1] if pieces_ms else 0.0, sum(pieces_ms) / 1000.0, len(granted), len(inside), drain_n,
                   clipped_longest(arr, lo, hi),
                   "-" if len(gaps) < 6 else "%.0f / %.0f" % (pct(gaps, 0.5), pct(gaps, 0.95)), verdict))
    return 0


def cmd_fit(args):
    """Least squares over the pieces the engine timed: wall = F + tokens/rate, fitted on every piece that is not the
    prompt's last; the last piece's leftover is the read's completion cost, paid once a prompt."""
    rows, tails = [], []
    for out in [Path(p) for p in args.run]:
        s = load_run(out)[1]
        for row in s.get("asym") or []:
            ms = row.get("piece_ms") or []
            # a piece is a chunk of the prompt, the last one what is left: the summary saves the *set* of sizes seen
            # over the repetitions, so the per-repetition sizes come from the chunk and the piece count
            k = len(ms)
            chunk = int(s.get("chunk_reported") or 0)
            total = int(row.get("prompt_tokens_arriving") or 0)
            if k < 2 or chunk <= 0 or total <= 0:
                continue
            n = [chunk] * (k - 1) + [total - chunk * (k - 1)]
            rows += list(zip(n[:-1], ms[:-1]))
            tails.append((n[-1], ms[-1]))
    if len(rows) < 3:
        print("not enough piece timings recorded (the harness saved piece_ms only from 9F on)")
        return 1
    sx = sum(n for n, _ in rows); sy = sum(m for _n, m in rows)
    sxx = sum(float(n) * n for n, _ in rows); sxy = sum(float(n) * m for n, m in rows)
    k = len(rows)
    if k * sxx - sx * sx <= 0:
        print("all the pieces are the same size: cost per run and read rate cannot be separated from one arm alone")
        return 1
    slope = (k * sxy - sx * sy) / (k * sxx - sx * sx)          # (ms per token)
    fixed = (sy - slope * sx) / k
    rate = 1000.0 / slope
    resid = [m - (fixed + slope * n) for n, m in rows]
    print("pieces fitted: %d (every piece but the last, all arms and repetitions)" % k)
    print("  read rate            %6.0f tokens/s   (%.3f ms a token)" % (rate, slope))
    print("  cost per piece       %6.0f ms          (chunk size and depth: see the piece tables)" % fixed)
    print("  piece residual       sd %.0f ms, worst %+.0f ms" %
          ((sum(r * r for r in resid) / k) ** 0.5, max(resid, key=abs)))
    t = [(n, m - (fixed + slope * n)) for n, m in tails]
    print("  read completion cost %6.0f ms mean over %d last pieces (%s ms each)" %
          (sum(x for _n, x in t) / len(t), len(t), ", ".join("%.0f" % x for _n, x in t)))
    return 0


READ = re.compile(r"serve: prompt read: (\d+) tokens in ([\d.]+) s")

def cmd_targets(args):
    """Can a read be cut often enough to answer a decoder within N seconds without losing the throughput?

    With the measured constants - a read costs `fixed` per run plus tokens/rate, plus `tail` once a prompt - cutting a
    prompt into k runs costs (k-1)*fixed extra and bounds the longest uninterrupted stretch at fixed + chunk/rate.
    Prints, per prompt size, the largest per-run cost for which both targets can hold at once."""

    def best_fixed(fixed, tokens, rate, tail, stop_ms, keep):
        for k in range(1, 400):                       # runs a prompt is cut into
            chunk = tokens / k
            wall = k * fixed + tokens / rate + tail
            stop = fixed + chunk / rate               # (seconds, the round between pieces aside)
            solo = fixed + tokens / rate + tail
            if 1000.0 * stop <= stop_ms and wall * keep <= solo:
                return k, chunk, stop, wall, 100.0 * solo / wall
        return None

    for tokens in args.tokens:
        print("prompt %d tokens (%.1f s of pure read at %.0f tok/s, + %.2f s tail), stop <= %.0f ms, "
              "retain >= %.0f%% of the uncut read:" % (tokens, tokens / args.rate, args.rate, args.tail,
                                                       args.stop, 100 * args.keep))
        for fixed in [0.25, 0.5, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.52]:
            r = best_fixed(fixed, tokens, args.rate, args.tail, args.stop, args.keep)
            print("     per-run cost %4.2f s -> %s" %
                  (fixed, "no cut meets both" if r is None else
                   "%d runs, chunk %d tokens, longest stop %.1f s, read wall %.1f s (retains %.0f%% of uncut)" %
                   (r[0], r[1], r[2], r[3], r[4])))
    return 0


def cmd_reads(args):
    """Every whole prompt read the engines timed, however short, fitted to wall = fixed + tokens/rate.

    A read of one or a few tokens is the fixed cost with nothing on top of it, so the short reads in the older logs
    measure it directly; the long ones fix the rate.  Nothing here is inferred from the piece timings."""
    pts = []
    for p in args.log:
        for m in READ.finditer(Path(p).read_text(encoding="utf-8", errors="replace")):
            pts.append((int(m.group(1)), float(m.group(2))))
    if len(pts) < 4:
        print("no prompt reads found")
        return 1
    short = sorted(x for x in pts if x[0] <= 32)
    print("   note: the engine times a prompt read from prompt_begin, which is when the request was admitted, so a")
    print("   short read's seconds can be queue time behind another conversation's turn.  `fit`, which uses the")
    print("   engine's own per-turn milliseconds, is the clean measurement of the per-run cost.")
    print("reads seen: %d (tokens 1 to %d); the shortest reads, queue time included:" %
          (len(pts), max(n for n, _ in pts)))
    print("   " + ", ".join("%d tok = %.1f s" % (n, s) for n, s in sorted(short)[:24]))
    sx = sum(n for n, _ in pts); sy = sum(s for _n, s in pts)
    sxx = sum(float(n) * n for n, _ in pts); sxy = sum(float(n) * s for n, s in pts)
    k = len(pts)
    slope = (k * sxy - sx * sy) / (k * sxx - sx * sx)
    fixed = (sy - slope * sx) / k
    print("   fit over all %d reads: %.1f s fixed + %.3f ms a token (%.0f tokens/s)" %
          (k, fixed, 1000 * slope, 1 / slope if slope > 0 else 0))
    for lo, hi in [(0, 64), (64, 512), (512, 4096), (4096, 40000), (40000, 10 ** 9)]:
        g = [(n, s) for n, s in pts if lo <= n < hi]
        if g:
            print("     %6d-%-9d tokens: %3d reads, %s" %
                  (lo, hi, len(g), ", ".join("%.1f s" % s for n, s in sorted(g)[:8])))
    return 0


def parse_progress(paths):
    """Every `reading the prompt` sample: prompt size -> [(position, elapsed s)] deduped and sorted."""
    reads = defaultdict(list)
    for p in paths:
        last = None
        for ln in Path(p).read_text(encoding="utf-8", errors="replace").splitlines():
            m = PROG.match(ln)
            if not m:
                continue
            pos = int(m.group(4).replace(",", ""))
            total = int(m.group(5).replace(",", ""))
            el = int(m.group(6))
            if last == (pos, total, el):
                continue
            last = (pos, total, el)
            reads[total].append((el, pos))
    return reads


def cmd_depth(args):
    reads = parse_progress(args.log)
    print("# the read's own speed, from the front end's once-a-second position samples")
    for total, samples in sorted(reads.items(), key=lambda kv: -kv[0]):
        samples = sorted(set(samples))
        if len(samples) < 3:
            print("\n## prompt of %d tokens: %d samples — too few to read a curve" % (total, len(samples)))
            continue
        rates, plateaus, cur_plateau = [], [], 0
        for i in range(1, len(samples)):
            dt_s = samples[i][0] - samples[i - 1][0]
            d = samples[i][1] - samples[i - 1][1]
            if dt_s <= 0:
                continue
            if d == 0:
                cur_plateau += dt_s
            else:
                if cur_plateau:
                    plateaus.append(cur_plateau)
                    cur_plateau = 0
                for k in range(int(dt_s)):       # a sample that skipped seconds carries its own average
                    pass
                depth = samples[i][1]
                rates.append((depth, d / dt_s, dt_s))
        if cur_plateau:
            plateaus.append(cur_plateau)
        bins = defaultdict(list)
        for depth, r, dt_s in rates:
            bins[min(9, depth * 10 // max(1, total))].append((r, dt_s))
        print("\n## prompt of %d tokens: %d samples, %.0f s sampled, %d dead second(s) in %d plateau(s) "
              "(total %.0f s of no progress)" %
              (total, len(samples), samples[-1][0] - samples[0][0], sum(plateaus), len(plateaus), sum(plateaus)))
        print("   rate by depth (each bin = a tenth of the prompt, seconds of samples in brackets):")
        for b in sorted(bins):
            xs = bins[b]
            w = sum(dt_s for _r, dt_s in xs)
            med = st.median([r for r, _ in xs])
            print("     %3d%%–%3d%%: %7.0f tok/s median over %4.0f s  (min %6.0f, max %6.0f)" %
                  (b * 10, b * 10 + 10, med, w, min(r for r, _ in xs), max(r for r, _ in xs)))
        if plateaus:
            print("   plateaus (whole seconds where the position did not move): %s" % sorted(plateaus, reverse=True)[:12])
        if args.json:
            print("   " + json.dumps({"total": total, "samples": samples[:0],
                                      "rates": [[d, round(r, 1), s] for d, r, s in rates]}))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("timeline")
    t.add_argument("--run", required=True, help="a start directory")
    t.add_argument("--rep", type=int)
    t.add_argument("--burst-ms", type=float, default=250.0)
    t.set_defaults(func=cmd_timeline)
    r = sub.add_parser("recount")
    r.add_argument("--run", action="append", required=True, help="start directories (repeatable)")
    r.set_defaults(func=cmd_recount)
    tg = sub.add_parser("targets")
    tg.add_argument("--tokens", action="append", type=int, default=[24000, 261000])
    tg.add_argument("--rate", type=float, default=1758.0)
    tg.add_argument("--measured", type=float, default=3.52)
    tg.add_argument("--tail", type=float, default=5.83)
    tg.add_argument("--stop", type=float, default=6000.0)
    tg.add_argument("--keep", type=float, default=0.80)
    tg.set_defaults(func=cmd_targets)
    rr = sub.add_parser("reads")
    rr.add_argument("--log", action="append", required=True)
    rr.set_defaults(func=cmd_reads)
    f = sub.add_parser("fit")
    f.add_argument("--run", action="append", required=True)
    f.set_defaults(func=cmd_fit)
    d = sub.add_parser("depth")
    d.add_argument("--log", action="append", required=True, help="an engine.log (repeatable)")
    d.add_argument("--json", action="store_true")
    d.set_defaults(func=cmd_depth)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
