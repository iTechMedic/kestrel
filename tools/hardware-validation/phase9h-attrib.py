#!/usr/bin/env python3
"""Phase 9H-A: where did a prompt piece's wall actually go?

Reads one 9H-A start directory (or any engine log carrying the same lines) and turns the engine's own diagnostic
lines into a per-piece attribution:

  `ds4 runcost:`            one prompt run split by the phase it spent its wall in - before its room was lent (with
                            the RAM copies of the experts the buffers displace), before the layers started, the
                            devices themselves, handing the room back, and the head device's final wait
  `read turn:`              the wall of the piece as the scheduler saw it (9F's line, unchanged)
  `prompt end prof:`        the prompt's end: its VRAM line, its pictures, its checkpoint, its pin
  `answer start prof:`      the first token's sample, which happens inside the last piece's turn
  `turn prof:`              one scheduler turn while a prompt is being read: piece or round, what it wrote, what it
                            stepped, and every conversation's eligibility flags
  `ds4 prompt stream,`      (DS4_FLOW_STATS=1) the run's expert streaming: how many experts, from where, and how long
                            the compute waited for those reads

Nothing here measures a decision the engine did not already take: every number is a timestamp or counter the patched
build prints on one stderr line when its own opt-in key is set.

Modes
  pieces      every piece: its wall, the run's split inside it, and the wall outside the run
  segments    the same numbers reduced to per-bucket statistics (a full piece, a short piece, a whole read alone)
  completion  how a prompt's end and its first token split the last piece's turn
  turns       the scheduler's turn sequence beside the decoding client's arrival stamps
  flow        the expert-streaming lines, with the wait-for-reads share of the run's wall

Examples
  python3 phase9h-attrib.py pieces     --run docs/.../raw/phase9h-a-scheduling/C-1
  python3 phase9h-attrib.py turns      --run ... --rep 3
"""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

RUNCOST = re.compile(
    r"ds4 runcost: (\d+) tokens in (\d+) chunks \(widest (\d+)\): ([-\d.]+) ms before its room was lent "
    r"\(([-\d.]+) ms of RAM copies: (\d+) experts, ([-\d.]+) GB\), ([-\d.]+) ms more before the layers started, "
    r"the devices ([-\d.]+) ms, the room back ([-\d.]+) ms \(([-\d.]+) ms, (\d+) experts\), the head's wait "
    r"([-\d.]+) ms, the run ([-\d.]+) ms in all(.*)$")
READ_TURN = re.compile(r"read turn: request (\d+) (alone|a piece), (\d+) of (\d+) read \(([-\d.]+) ms this turn")
PROMPT_READ = re.compile(r"serve: prompt read: (\d+) tokens in ([-\d.]+) s")
PEND = re.compile(r"prompt end prof: (\d+) tokens read: its VRAM line ([-\d.]+) ms, its pictures ([-\d.]+) ms, "
                  r"checkpoint ([-\d.]+) ms, pin ([-\d.]+) ms, all ([-\d.]+) ms")
ASTART = re.compile(r"answer start prof: request (\d+): its prompt's end ([-\d.]+) ms, its first token sampled in "
                    r"([-\d.]+) ms")
TURNPROF = re.compile(r"turn prof: (\w+): (\d+) tokens written, (\d+) stepped; rounds=(\d+) due=(\d+) reading=(\d+) "
                      r"waiting=(\d+) answering=(\d+) rounds_ms=([-\d.]+) piece_ms=([-\d.]+) turn_ms=([-\d.]+)(.*)")
STREAM = re.compile(r"ds4 prompt stream, CUDA(\d+): (\d+) tokens in ([-\d.]+) ms; (\d+) experts streamed: "
                    r"(\d+) from the files \(([-\d.]+) GB, ([-\d.]+) GB/s: ([-\d.]+) GB from the disk unbuffered, "
                    r"([-\d.]+) GB through the page cache\), (\d+) from RAM \(([-\d.]+) GB\)"
                    r"(?:, (\d+) from the helper's pool \(([-\d.]+) GB\))?"
                    r"(?:; (\d+) likely ones queued early, (\d+) of them unpicked)?"
                    r"; the compute waited ([-\d.]+) ms for reads")
STAMP = re.compile(r"^(\d\d):(\d\d):(\d\d)")
SEGMENTS = [("lent", "before the room was lent"), ("take", "of which its RAM copies"),
            ("plan", "before the layers started"), ("dev", "the devices"),
            ("back", "the room handed back"), ("head", "the head's wait"), ("run", "the run in all")]


def seconds(line):
    m = STAMP.search(line)
    return None if m is None else int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))


def read_lines(run):
    """Every engine line of the start, in file order; a start's per-repetition window files are copies of parts of it."""
    out = Path(run)
    log = out / "engine.log"
    if not log.exists():
        raise SystemExit("%s has no engine.log" % out)
    return log.read_text(encoding="utf-8", errors="replace").splitlines()


def events(lines):
    """The diagnostic lines as records, in order, each stamped with the log's own second if it carries one."""
    ev, last_t = [], None
    for ln in lines:
        t = seconds(ln)
        if t is not None:
            last_t = t
        for kind, pat in (("runcost", RUNCOST), ("read_turn", READ_TURN), ("prompt_read", PROMPT_READ),
                          ("prompt_end", PEND), ("answer_start", ASTART), ("turn", TURNPROF), ("stream", STREAM)):
            m = pat.search(ln)
            if m is None:
                continue
            r = {"kind": kind, "at": last_t, "line": ln.strip()[:200]}
            g = m.groups()
            if kind == "runcost":
                r.update(n=int(g[0]), chunks=int(g[1]), widest=int(g[2]), lent=float(g[3]), take=float(g[4]),
                         take_n=int(g[5]), take_gb=float(g[6]), plan=float(g[7]), dev=float(g[8]), back=float(g[9]),
                         back_ms=float(g[10]), back_n=int(g[11]), head=float(g[12]), run=float(g[13]))
                r["parts"] = "read in parts" in g[14]
                r["kept"] = "room was kept" in g[14]
                r["yielded"] = "ended early" in g[14]
            elif kind == "read_turn":
                r.update(request=int(g[0]), alone=g[1] == "alone", read=int(g[2]), total=int(g[3]), wall=float(g[4]))
            elif kind == "prompt_read":
                r.update(tokens=int(g[0]), secs=float(g[1]))
            elif kind == "prompt_end":
                r.update(tokens=int(g[0]), vram=float(g[1]), pics=float(g[2]), checkpoint=float(g[3]),
                         pin=float(g[4]), all=float(g[5]))
            elif kind == "answer_start":
                r.update(request=int(g[0]), end=float(g[1]), sample=float(g[2]))
            elif kind == "turn":
                r.update(kind_=g[0], written=int(g[1]), stepped=int(g[2]), rounds=int(g[3]), due=int(g[4]),
                         reading=int(g[5]), waiting=int(g[6]), answering=int(g[7]), rounds_ms=float(g[8]),
                         piece_ms=float(g[9]), turn_ms=float(g[10]), flags=g[11].strip())
            else:
                gb = float(g[5]) + float(g[10]) + float(g[12] or 0.0)
                r.update(dev=int(g[0]), n=int(g[1]), ms=float(g[2]), experts=int(g[3]), it_file=int(g[4]),
                         file_gb=float(g[5]), gbps=float(g[6]), unbuff_gb=float(g[7]), page_gb=float(g[8]),
                         it_ram=int(g[9]), ram_gb=float(g[10]), it_pool=int(g[11] or 0), pool_gb=float(g[12] or 0.0),
                         queued=int(g[13] or 0), unpicked=int(g[14] or 0), wait=float(g[15]),
                         gb=gb, gbps_all=1000.0 * gb / max(1e-9, float(g[2])))
            ev.append(r)
            break
    return ev


def pieces(ev):
    """Pieces: each `read turn` line with the runs that finished inside it, in the order the log printed them.

    A run's line is printed by the engine when the run ends, the turn's when the piece's whole turn does, so the runs
    between two turn lines belong to the later one.  A piece that completes its prompt also carries that prompt's end
    and its first token, which is what `completion` counts.
    """
    out, pend, ends, starts = [], [], {}, {}
    for e in ev:
        if e["kind"] == "runcost":
            pend.append(e)
        elif e["kind"] == "prompt_end":
            ends[len(out)] = e
        elif e["kind"] == "answer_start":
            starts[len(out)] = e
        elif e["kind"] == "read_turn":
            p = {"turn": e, "runs": pend, "end": ends.get(len(out)), "start": starts.get(len(out))}
            p["outside"] = e["wall"] - sum(r["run"] for r in pend)
            out.append(p)
            pend = []
    if pend:
        out.append({"turn": None, "runs": pend, "end": None, "start": None, "outside": None})
    return out


def ms(x):
    return "%.0f" % x


def cmd_pieces(a):
    ev = events(read_lines(a.run))
    ps = pieces(ev)
    print("| # | request | piece tokens read | the turn's wall | the run | before its room was lent |"
          " of that, RAM copies | before the layers started | the devices | the room handed back |"
          " the head's wait | wall outside the run | notes |")
    print("|---|---------|-------------------|-----------------|---------|--------------------------|"
          "------------------------|----------------------------|-------------|--------------------------|"
          "------------------|----------------------|------|")
    for i, p in enumerate(ps):
        t = p["turn"]
        if t is None:
            print("| %d | - | (the log ends mid-turn) | | | | | | | | | | |" % i)
            continue
        read = t["read"] - (ps[i - 1]["turn"]["read"] if i and ps[i - 1]["turn"] and
                            ps[i - 1]["turn"]["request"] == t["request"] else 0)
        run = sum(r["run"] for r in p["runs"])
        notes = []
        for r in p["runs"]:
            if r["kept"]:
                notes.append("its room was kept")
            if r["yielded"]:
                notes.append("it ended early at a chunk")
            if r["parts"]:
                notes.append("read in parts")
        if p["end"]:
            notes.append("the prompt's end %.0f ms" % p["end"]["all"])
        if p["start"]:
            notes.append("its first token %.0f ms" % p["start"]["sample"])
        print("| %d | %d | %s%d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            i + 1, t["request"], "alone " if t["alone"] else "", read, ms(t["wall"]), ms(run),
            ms(sum(r["lent"] for r in p["runs"])), ms(sum(r["take"] for r in p["runs"])),
            ms(sum(r["plan"] for r in p["runs"])), ms(sum(r["dev"] for r in p["runs"])),
            ms(sum(r["back"] for r in p["runs"])), ms(sum(r["head"] for r in p["runs"])),
            "n/a" if p["outside"] is None else ms(p["outside"]), "; ".join(notes) or "-"))
    n_turn = sum(1 for p in ps if p["turn"] is not None)
    print("\npieces: %d, prompt runs: %d, prompt ends: %d, first tokens: %d"
          % (n_turn, sum(1 for e in ev if e["kind"] == "runcost"), sum(1 for e in ev if e["kind"] == "prompt_end"),
             sum(1 for e in ev if e["kind"] == "answer_start")))
    if any(p["turn"] is None for p in ps):
        print("note: the last turn has no `read turn` line: the log ended inside it (or the run ended there).")


def cmd_segments(a):
    ev = events(read_lines(a.run))
    ps = [p for p in pieces(ev) if p["turn"] is not None]
    buckets = {}
    for p in ps:
        t = p["turn"]
        if t["alone"]:
            key = "alone: the whole rest in one run"
        else:
            read = t["read"]
            full = max((r["widest"] for r in p["runs"]), default=0)
            key = "a piece of %d tokens beside an answer" % full if sum(r["n"] for r in p["runs"]) >= full \
                else "a short piece (%d tokens) beside an answer" % sum(r["n"] for r in p["runs"])
        buckets.setdefault(key, []).append(p)
    print("| bucket | pieces | wall, median | wall, min..max | before its room was lent | RAM copies |"
          " before the layers started | the devices | the room handed back | the head's wait | outside the run |")
    print("|--------|--------|--------------|----------------|--------------------------|------------|"
          "----------------------------|-------------|--------------------------|------------------|---------------|")
    for key in sorted(buckets):
        rows = buckets[key]
        def med(f):
            xs = [f(p) for p in rows]
            return statistics.median(xs)
        def lo(f):
            return min(f(p) for p in rows)
        def hi(f):
            return max(f(p) for p in rows)
        wall = lambda p: p["turn"]["wall"]
        seg = lambda k: (lambda p: sum(r[k] for r in p["runs"]))
        print("| %s | %d | %s | %s .. %s | %s | %s | %s | %s | %s | %s | %s |" % (
            key, len(rows), ms(med(wall)), ms(lo(wall)), ms(hi(wall)),
            ms(med(seg("lent"))), ms(med(seg("take"))), ms(med(seg("plan"))), ms(med(seg("dev"))),
            ms(med(seg("back"))), ms(med(seg("head"))), ms(med(lambda p: p["outside"] or 0.0))))
    if a.per_piece:
        print("\nper piece (devices wall, and what one token of the run's own compute would cost at that wall):")
        for p in ps:
            if p["turn"] is None:
                continue
            n = sum(r["n"] for r in p["runs"])
            dev = sum(r["dev"] for r in p["runs"])
            if n:
                print("  %6d tokens: devices %7.0f ms = %.3f ms a token; wall %7.0f ms; outside the run %6.0f ms"
                      % (n, dev, dev / n, p["turn"]["wall"], p["outside"] or 0.0))


def cmd_completion(a):
    ev = events(read_lines(a.run))
    ps = pieces(ev)
    print("| prompt | the last piece's wall | its run | the prompt's end | its VRAM line | its pictures |"
          " checkpoint | pin | first token | unexplained |")
    print("|--------|-----------------------|---------|------------------|---------------|----------------|"
          "-----------|-----|-------------|-------------|")
    for p in ps:
        if not p["end"] and not p["start"]:
            continue
        t = p["turn"] or {}
        run = sum(r["run"] for r in p["runs"])
        end = p["end"] or {"all": 0, "vram": 0, "pics": 0, "checkpoint": 0, "pin": 0}
        smp = (p["start"] or {"sample": 0})["sample"]
        wall = t.get("wall", 0.0)
        print("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            t.get("request", -1), ms(wall), ms(run), ms(end["all"]), ms(end["vram"]), ms(end["pics"]),
            ms(end["checkpoint"]), ms(end["pin"]), ms(smp), ms(wall - run - end["all"] - smp)))
    whole = [e for e in ev if e["kind"] == "prompt_read"]
    if whole:
        print("\nthe engine's own per-prompt line: " + "; ".join("%d tokens in %.1f s" % (w["tokens"], w["secs"])
                                                                for w in whole))


def reading_blocks(turns, records):
    """One long prompt's read: every turn from its first piece to its last, with the rounds between them.

    The log's `reading=` field is read *after* the turn, so it says nothing about a piece whose own turn left no long
    prompt in the line; the probe's record of the same read's piece walls is exact, so a read is found by its pieces:
    the first piece turn whose wall matches the first recorded wall, and the last up to the last recorded wall.
    """
    blocks = []
    for rec in records:
        if len(rec) < 3:
            continue
        i0 = next((i for i, t in enumerate(turns)
                   if t["kind_"] == "piece" and rec and abs(t["turn_ms"] - rec[0]) <= 2.0), None)
        if i0 is None:
            blocks.append([])
            continue
        t, j = 0.0, i0
        for i in range(i0, len(turns)):
            t += turns[i]["turn_ms"]
            if turns[i]["kind_"] == "piece" and len([x for x in turns[i0:i + 1] if x["kind_"] == "piece"]) == len(rec):
                j = i
                break
        blocks.append(turns[i0:j + 1])
    return blocks


def clock_of(out, tag):
    f = out / "tokens-clock.jsonl"
    if not f.exists():
        return None, []
    for ln in f.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if (r.get("tag") or str(r.get("thread"))) == tag:
            return r.get("t0"), [x / 1000.0 for x in (r.get("arrivals_ms") or [])]
    return None, []


def cmd_turns(a):
    ev = events(read_lines(a.run))
    turns = [e for e in ev if e["kind"] == "turn"]
    if not turns:
        print("no `turn prof` lines: this start did not run with MAYA_DS4_READ_PROF=1")
        return
    out = Path(a.run)
    s = json.loads((out / "start-summary.json").read_text(encoding="utf-8"))
    rows = s.get("asym") or []
    blocks = reading_blocks(turns, [list(r.get("piece_ms") or []) for r in rows])
    longb = [b for b in blocks if b]
    print("turns: %d in all; %d printed while a prompt was reading; the long reads of this start: %d, their turns: %s"
          % (len(turns), sum(1 for t in turns if t["reading"]), len(longb),
             ", ".join(str(len(b)) for b in blocks)))
    print("rounds while a prompt read: %d, of which they wrote nothing: %d; rounds that wrote: %d"
          % (sum(1 for t in turns if t["kind_"] == "round" and t["reading"]),
             sum(1 for t in turns if t["kind_"] == "round" and t["reading"] and t["written"] == 0),
             sum(1 for t in turns if t["kind_"] == "round" and not t["reading"])))
    if a.rep is None:
        print("pass --rep N (1..%d) for one long read's turn sequence" % len(longb))
        return
    if a.rep > len(longb):
        raise SystemExit("this start has %d long reads; --rep %d is not one of them" % (len(longb), a.rep))
    blk = longb[a.rep - 1]
    row = rows[min(a.rep, len(rows)) - 1]
    t_dec, arr = clock_of(out, "asym-r%d.decode" % a.rep)
    t_arr, arr2 = clock_of(out, "asym-r%d.arrive" % a.rep)
    shift = (t_arr - t_dec) * 1000.0 if (t_arr and t_dec) else None   # (the arriving prompt's send, in the decode clock's ms)
    print("\nrepetition %d: arriving prompt %s tokens; the decoding conversation sent its request %.2f s before it"
          % (a.rep, row.get("prompt_tokens_arriving"), (shift or 0) / 1000.0))
    # (the turn walls are exact; the client's stamps share the same origin, so both series run on one clock)
    print("\n| # | turn | its wall | clock, ms from the arriving prompt's send | tokens it wrote | stepped |"
          " the decoding client saw |")
    print("|---|------|----------|---------------------------------------------|-----------------|---------|"
          "----------------------|")
    t = 0.0
    for i, x in enumerate(blk):
        lo, t = t, t + x["turn_ms"]
        seen = []
        if shift is not None and arr:  # (the decoding client's stamps, moved onto this read's clock)
            seen = [a_ms for a_ms in [(v * 1000.0 - shift) for v in arr] if lo - 1.0 <= a_ms <= t + 1.0]
        seen = seen[:6]
        print("| %d | %s | %.1f | %.0f .. %.0f | %d | %d | %s | %s |" % (
            i + 1, x["kind_"], x["turn_ms"], lo, t, x["written"], x["stepped"],
            (", ".join("%.0f" % v for v in seen) + (" …" if len(seen) else "")) if seen else "",
            x["flags"][:110]))
    # (the recorded piece walls are the same clock: the sum of the block's piece turns must equal their sum)
    mine = sum(x["turn_ms"] for x in blk if x["kind_"] == "piece")
    theirs = sum(row.get("piece_ms") or [])
    print("\nsum of this read's piece turns: %.1f ms, the probe's own record of the same pieces: %.1f ms, difference %.1f ms"
          % (mine, theirs, mine - theirs))
    gaps = [(b - aa, aa, b) for aa, b in zip(arr[1:], arr[:-1])] if False else []
    # (the answer's silences, and where the read's boundaries fall inside them)
    if arr and shift is not None:
        rel = [v * 1000.0 - shift for v in arr]
        cut = [sum(y["turn_ms"] for y in blk[:k + 1]) for k in range(len(blk))]
        worst = max(((rel[i] - rel[i - 1], rel[i - 1], rel[i]) for i in range(1, len(rel))), default=(0, 0, 0))
        inside = sorted(((hi - lo, lo, hi) for lo, hi in zip(rel[:-1], rel[1:]) if hi <= (cut[-1] if cut else 0.0)),
                        reverse=True)
        print("the reading of this prompt spans %.0f ms of the decoding answer's clock; its longest silences inside it: %s"
              % (cut[-1] if cut else 0.0,
                 ", ".join("%.0f ms (%.0f..%.0f)" % (g, lo, hi) for g, lo, hi in inside[:6]) or "none"))
        print("its longest silence anywhere in the answer: %.0f ms (%.0f .. %.0f ms)" % (worst[0], worst[1], worst[2]))
        # (which turns fell inside that silence)
        if worst[0] > 0:
            hit = [(i + 1, x["kind_"], x["written"]) for i, x in enumerate(blk)
                   if any(lo <= cut[i] if False else False for lo, hi in [(worst[1], worst[2])])]
            lo_ms, hi_ms = worst[1], worst[2]
            t = 0.0
            inwin = []
            for i, x in enumerate(blk):
                lo2, t = t, t + x["turn_ms"]
                if t > lo_ms and lo2 < hi_ms:
                    inwin.append("#%d %s (%.0f ms, %d written)" % (i + 1, x["kind_"], x["turn_ms"], x["written"]))
            print("the engine's turns inside that silence: %s" % ("; ".join(inwin) or "none"))
    after = [(i + 1, blk[i + 1]["kind_"], blk[i + 1]["written"]) for i in range(len(blk) - 1)
             if blk[i]["kind_"] == "piece" and blk[i + 1]["kind_"] != "round"]
    print("piece turns not followed by a round: %s" % (after or "none"))
    print("rounds between this read's pieces: %d, tokens they wrote: %d, their walls: %s"
          % (sum(1 for x in blk if x["kind_"] == "round"),
             sum(x["written"] for x in blk if x["kind_"] == "round"),
             ", ".join("%.0f" % x["turn_ms"] for x in blk if x["kind_"] == "round")))


def cmd_flow(a):
    ev = events(read_lines(a.run))
    st = [e for e in ev if e["kind"] == "stream"]
    if not st:
        print("no `ds4 prompt stream` lines: this start did not run with DS4_FLOW_STATS=1")
        return
    print("| run | device | tokens | its wall | ms a token | experts streamed | experts a token | GB moved | GB a second |"
          " queued early, unpicked | the compute waited for reads | its share |")
    print("|-----|--------|--------|----------|------------|------------------|-----------------|----------|-----------|"
          "-----------------------|------------------------------|-----------|")
    for i, e in enumerate(st):
        print("| %d | CUDA%d | %d | %.0f | %.2f | %d | %.2f | %.1f | %.2f | %d, %d | %.0f | %.0f %% |" % (
            i + 1, e["dev"], e["n"], e["ms"], e["ms"] / max(1.0, e["n"]), e["experts"], e["experts"] / max(1.0, e["n"]),
            e["gb"], e["gbps_all"], e["queued"], e["unpicked"], e["wait"],
            100.0 * e["wait"] / max(1e-9, e["ms"])))
    tot_wait = sum(e["wait"] for e in st)
    tot_ms = sum(e["ms"] for e in st)
    print("\nruns: %d, their wall %.1f s, the compute's wait for reads %.1f s (%.0f %%)"
          % (len(st), tot_ms / 1000.0, tot_wait / 1000.0, 100.0 * tot_wait / max(1e-9, tot_ms)))
    rc = [e for e in ev if e["kind"] == "runcost"]
    if len(rc) == len(st):
        print("joined to the runs: " + ", ".join("%.0f/%.0f" % (s["wait"], r["dev"]) for s, r in zip(st, rc)))


def trace_lines(out):
    """The front end's two stamps (KESTREL_SSE_TRACE=1): when the engine's token line reached the server's reading
    thread and was put on its request's queue, and when the chunk built from it had been written and flushed to the
    client.  Their clocks are the client's own clock, so the three moments of one token are directly comparable."""
    routed, written = [], []
    f = out / "server.log"
    if not f.exists():
        return routed, written
    for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
        i = ln.find("9hA ")
        if i < 0:
            continue
        parts = ln[i:].split()
        if len(parts) < 3:
            continue
        try:
            when = float(parts[2])
        except ValueError:
            continue
        if parts[1] == "T" and len(parts) >= 4:
            routed.append((when, parts[3]))
        elif parts[1] == "W":
            written.append((when, parts[3] if len(parts) > 3 else ""))
    return routed, written


def _pct(vals, q):
    v = sorted(vals)
    return v[min(len(v) - 1, int(round(q / 100.0 * (len(v) - 1))))] if v else float("nan")


def cmd_delivery(a):
    """One token's whole road: the server heard it from the engine, the server wrote it, the client saw it.

    Phase 9G measured how long the decoding conversation went without a token from the client's chair alone, and a
    silence there does not say who held the token: the engine may not have written it, the server may have held it
    between its queue and the socket, or the bytes may have waited in between.  With KESTREL_SSE_TRACE=1 the server
    stamps the first two moments itself and the probe's clock holds the third, so the same silence reads as one of
    the three.  Which of the two streamed answers is the decoding one is taken from the counts: it writes a thousand
    tokens while the arriving one writes its sixty-four.
    """
    out = Path(a.run)
    s = json.loads((out / "start-summary.json").read_text(encoding="utf-8"))
    routed, written = trace_lines(out)
    if not routed and not written:
        print("no KESTREL_SSE_TRACE lines in %s/server.log: this start ran without the front end's stamps" % out)
        return
    clocks = {}
    for ln in (out / "tokens-clock.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if r.get("tag") and r.get("arrivals_ms") is not None:
            clocks[r["tag"]] = (float(r.get("t0") or 0.0), [float(v) / 1000.0 for v in r["arrivals_ms"]])
    by_rid, by_id = {}, {}
    for when, rid in routed:
        by_rid.setdefault(rid, []).append(when)
    for when, ident in written:
        by_id.setdefault(ident, []).append(when)
    print("front end's stamps: %d token lines routed (%s), %d chunks written (%s)"
          % (len(routed),
             ", ".join("%s: %d" % (k, len(v)) for k, v in sorted(by_rid.items(), key=lambda kv: -len(kv[1]))),
             len(written),
             ", ".join("…%s: %d" % (str(k)[-8:], len(v)) for k, v in sorted(by_id.items(), key=lambda kv: -len(kv[1])))))
    for i, row in enumerate(s.get("asym") or [], 1):
        tag = "asym-r%d.decode" % i
        if tag not in clocks:
            continue
        t0, rel = clocks[tag]
        arr = [t0 + v for v in rel]
        lo, hi = arr[0] - 2.0, arr[-1] + 2.0
        rid = max((k for k in by_rid if lo <= min(by_rid[k]) <= hi), key=lambda k: len(by_rid[k]), default=None)
        ident = max((k for k in by_id if lo <= min(by_id[k]) <= hi), key=lambda k: len(by_id[k]), default=None)
        heard = sorted(w for w, r in routed if r == rid and lo <= w <= hi)
        sent = sorted(w for w, n in written if n == ident and lo <= w <= hi)
        n = min(len(arr), len(sent))
        if n < 3:
            print("\nrepetition %d: %d arrivals, %d chunks - too few to pair" % (i, len(arr), len(sent)))
            continue
        # A token held at one stage makes a positional pairing of the two series shift by one without showing the hold,
        # so both readings are given: the gaps each series has on its own, and a join that walks the two series in
        # order and lets a token wait for its chunk however long it takes.
        h2s, j, join = [], 0, []
        for k in range(n):
            before = [w for w in heard if w <= sent[k] + 0.0005]
            if before:
                h2s.append((sent[k] - before[-1]) * 1000.0)
        for w in heard:
            while j < len(sent) and sent[j] < w:
                j += 1
            if j < len(sent):
                join.append(((sent[j] - w) * 1000.0, w))
        s2c = [(arr[k] - sent[k]) * 1000.0 for k in range(n)]
        print("\nrepetition %d: %d answer tokens (the decoding request's engine id %s): %d lines routed, %d chunks "
              "written, %d seen by the client" % (i, len(arr), rid, len(heard), len(sent), len(arr)))
        print("| the wait | median | p95 | worst |")
        print("|----------|--------|-----|-------|")
        print("| engine wrote the line to the server writing its chunk | %.1f | %.1f | %.1f ms |"
              % (_pct(h2s, 50), _pct(h2s, 95), max(h2s) if h2s else float("nan")))
        print("| server wrote the chunk to the client seeing it | %.1f | %.1f | %.1f ms |"
              % (_pct(s2c, 50), _pct(s2c, 95), max(s2c) if s2c else float("nan")))
        print("the same silences as gaps of at least a second, in each series: %s"
              % "; ".join("%s: %s" % (nm, ", ".join("%.2f s at +%.1f s" % (b - a, a - t0)
                                                    for a, b in zip(v, v[1:]) if b - a >= 1.0) or "none")
                          for nm, v in (("the engine wrote", heard), ("the server sent", sent), ("the client saw", arr))))
        big = sorted(join, reverse=True)[:3]
        print("its chunk waited for the line that built it: %d joined, median %.1f ms, the largest: %s"
              % (len(join), _pct([g for g, _ in join], 50),
                 ", ".join("%.2f s (the line at +%.1f s)" % (g / 1000.0, w - t0) for g, w in big) or "none"))
        late = sorted(((s2c[k], k) for k in range(n)), reverse=True)[:5]
        print("its five latest tokens, on the answer's own clock: %s"
              % ", ".join("%.0f ms at %.0f ms (written %.0f, seen %.0f)"
                          % (g, (arr[k] - t0) * 1000.0, (sent[k] - t0) * 1000.0, (arr[k] - t0) * 1000.0)
                          for g, k in late))
        gaps = sorted(((arr[k] - arr[k - 1]) * 1000.0, k) for k in range(1, n))
        print("its five longest silences between tokens: %s"
              % ", ".join("%.0f ms before its token %d (%.0f ms)" % (g, k, (arr[k] - t0) * 1000.0) for g, k in gaps[::-1][:5]))


def main(argv=None):
    # (the start's directory reads either before or after the mode: `--run DIR pieces` and `pieces --run DIR`;
    #  the mode's own copy is SUPPRESSed when absent so it cannot undo the one given first)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--run", default=argparse.SUPPRESS,
                        help="a 9H-A start directory (engine.log, start-summary.json)")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", dest="run", default=None, help=argparse.SUPPRESS)
    sub = ap.add_subparsers(dest="mode")
    p = sub.add_parser("pieces", parents=[common], help="one line a piece: its wall and the run's split inside it")
    p.set_defaults(func=None)
    s = sub.add_parser("segments", parents=[common], help="the same, reduced to per-bucket statistics")
    s.add_argument("--per-piece", action="store_true", help="and the per-piece wall a token")
    s.set_defaults(func=None)
    c = sub.add_parser("completion", parents=[common], help="how a prompt's end and first token split the last piece")
    c.set_defaults(func=None)
    t = sub.add_parser("turns", parents=[common], help="the scheduler's turns beside the decoding client's arrivals")
    t.add_argument("--rep", type=int, default=None)
    t.set_defaults(func=None)
    f = sub.add_parser("flow", parents=[common], help="the expert streaming a run waited for")
    f.set_defaults(func=None)
    d = sub.add_parser("delivery", parents=[common], help="where a token waited: the engine, the server, or between")
    d.set_defaults(func=None)
    a = ap.parse_args(argv)
    if a.mode is None:
        ap.print_help()
        return 2
    if not a.run:
        ap.error("a start directory is needed: --run DIR")
    {"pieces": cmd_pieces, "segments": cmd_segments, "completion": cmd_completion, "turns": cmd_turns,
     "flow": cmd_flow, "delivery": cmd_delivery}[a.mode](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
