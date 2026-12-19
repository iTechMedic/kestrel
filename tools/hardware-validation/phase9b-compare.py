#!/usr/bin/env python3
"""Phase 9B: the side-by-side reading of two or more starts, with the percentage differences.

Reads only what a start wrote - `start-summary.json`, `probes.jsonl`, `samples.jsonl` - and never the engine.
The rates are aggregate (tokens over the engine's own milliseconds), because a mean of per-request rates weights
a 30-token answer the same as a 640-token one; the per-request median comes along as well so a reader can see
whether one outlier is carrying the aggregate.

Usage: phase9b-compare.py [--pct base TARGET] DIR [DIR ...]
  DIR is a start directory; with --pct the first is the base and the second the target.
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path


def numbers(values):
    got = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return got


def agg(tokens, ms):
    """tokens per second over the whole pile, or None."""
    t, m = sum(tokens), sum(ms)
    return round(1000.0 * t / m, 2) if t > 0 and m > 0 else None


def pct(base, target):
    if not isinstance(base, (int, float)) or not isinstance(target, (int, float)) or not base:
        return "-"
    return "%+.1f%%" % (100.0 * (target - base) / base)


def read_start(path):
    summary = json.loads((path / "start-summary.json").read_text(encoding="utf-8"))
    probes = []
    pfile = path / "probes.jsonl"
    if pfile.exists():
        for line in pfile.read_text(encoding="utf-8").splitlines():
            if line.strip():
                probes.append(json.loads(line))
    samples = []
    sfile = path / "samples.jsonl"
    if sfile.exists():
        for line in sfile.read_text(encoding="utf-8").splitlines():
            if line.strip():
                samples.append(json.loads(line))
    return {"dir": path.name, "summary": summary, "probes": probes, "samples": samples}


def measure(start, cell=None, exclude_kind=("warm",)):
    """Everything comparable, from one start (optionally one cell of it)."""
    probes = [p for p in start["probes"]
              if p.get("kind") not in exclude_kind and not p.get("error") and not p.get("rejected")
              and (cell is None or p.get("cell") == cell)]
    bad = [p for p in start["probes"] if p.get("error") or p.get("rejected")]
    gen = numbers(p.get("completion_tokens") for p in probes)
    dec_ms = numbers(p.get("decode_ms") for p in probes)
    # prefill: only what the engine actually read, not what it reused from the prefix cache
    read = numbers(p.get("engine_read_tokens") for p in probes)
    pre_ms = numbers(p.get("engine_prefill_ms") for p in probes)
    kept = sum(int(p.get("engine_drafts_kept") or 0) for p in probes)
    offered = sum(int(p.get("engine_drafts_offered") or 0) for p in probes)
    ds_kept = sum(int(p.get("engine_dspark_kept") or 0) for p in probes)
    ds_off = sum(int(p.get("engine_dspark_offered") or 0) for p in probes)
    lk_rounds = sum(int(p.get("engine_lookup_rounds") or 0) for p in probes)
    lk_kept = sum(int(p.get("engine_lookup_kept") or 0) for p in probes)
    lk_off = sum(int(p.get("engine_lookup_offered") or 0) for p in probes)
    samples = start["samples"]
    # the sampler labels a reading "<card>:<kind>:<metric>", and the kind is its own guess about the card, so the
    # per-card keys are matched by prefix and suffix rather than rebuilt: a rebuilt one goes missing quietly, and a
    # missing figure in a memory report is the worst kind of dead code
    keys = {k for s in samples for k in s}
    loaded = [s for s in samples if (s.get("engine_rss_gib") or 0) > 1.0]      # the readings with the engine in
    vram, gtt, free = {}, {}, {}
    for card in sorted({k.split(":")[0] for k in keys if ":" in k}):
        def series(suffix, rows=samples, card=card):
            key = next((k for k in keys if k.startswith(card + ":") and k.endswith(suffix)), None)
            return numbers([s.get(key) for s in rows]) if key else []
        used = series(":vram_used_gib")
        if used:
            vram[card + " vram peak GiB"] = max(used)
            if loaded_used := series(":vram_used_gib", loaded):
                vram[card + " vram steady GiB"] = statistics.median(loaded_used)
        if got := series(":gtt_gib"):
            gtt[card + " gtt peak GiB"] = max(got)
        if got := series(":vram_free_mib"):
            free[card + " vram free min MiB"] = min(got)
    needles_asked = sum(len(p.get("asked_needles") or []) for p in probes)
    needles_hit = sum(1 for p in probes for name, got in (p.get("needles") or {}).items() if got.get("in_answer"))
    out = {
        "requests answered": len(probes),
        "requests failed": len(bad),
        "truncated answers": sum(1 for p in probes if p.get("truncated")),
        "generated tokens": int(sum(gen)),
        "prompt tokens read by the engine": int(sum(read)),
        "decode tok/s (aggregate)": agg(gen, dec_ms),
        "decode tok/s (median request)": round(statistics.median(numbers(
            p.get("decode_tok_s") for p in probes)), 2) if probes else None,
        "prefill tok/s (aggregate)": agg(read, pre_ms),
        "time to first token s (median)": round(statistics.median(numbers(
            p.get("ttft_s") for p in probes)), 2) if probes else None,
        "time to first token s (worst)": max(numbers(p.get("ttft_s") for p in probes), default=None),
        "request wall s (total)": round(sum(numbers(p.get("wall_s") for p in probes)), 1),
        "request wall s (median)": round(statistics.median(numbers(p.get("wall_s") for p in probes)), 2) if probes else None,
        "draft rounds kept": kept,
        "draft rounds offered": offered,
        "draft acceptance %": round(100.0 * kept / offered, 1) if offered else None,
        "DSpark kept/of offered": "%d/%d" % (ds_kept, ds_off),
        "lookup rounds": lk_rounds,
        "lookup kept/of offered": "%d/%d" % (lk_kept, lk_off),
        "lookup acceptance %": round(100.0 * lk_kept / lk_off, 1) if lk_off else None,
        "needles asked": needles_asked,
        "needles in answer": needles_hit,
        "tool-call answers": sum(1 for p in probes if (p.get("tool_calls") or 0) > 0),
        "engine ready s": start["summary"].get("ready_s"),
        "experts in VRAM": start["summary"].get("placement_gate", {}).get("in_vram"),
        "experts in helper pool": start["summary"].get("placement_gate", {}).get("in_helper"),
        "experts total": start["summary"].get("placement_gate", {}).get("total"),
        "CPU lane % (worst request)": max(numbers(p.get("engine_cpu_lane_pct") for p in probes) or [None]),
        "CPU lane % (engine at ready)": start["summary"].get("placement_gate", {}).get("cpu_lane_pct_last"),
        "engine RSS peak GiB": max((max(numbers([s.get("engine_rss_gib") for s in samples]) or [0]),
                                    float(start["summary"].get("engine_rss_peak_gib") or 0)), default=None),
        "MemAvailable min GiB": min(numbers([s.get("memavailable_gib") for s in samples]), default=None),
        "GPUReclaim max GiB": max(numbers([s.get("gpureclaim_gib") for s in samples]) or [None]),
        "memavail after engine gone GiB": start["summary"].get("memavailable_after_engine_gone_gib"),
        "liveness samples": (start["summary"].get("liveness") or {}).get("samples"),
    }
    out.update({k: (round(v, 2) if isinstance(v, float) else v) for k, v in list(vram.items()) + list(gtt.items())
                + list(free.items())})
    return out


def by_workload(start):
    """{workload: [probe, ...]} - the workload is the tag without its cell, so the same prompt asked of two arms
    lines up.  Requests inside one engine process are not independent draws, so the arm comparison is made
    workload by workload against the same prompt, not by pooling every request."""
    got = {}
    for p in start["probes"]:
        if p.get("kind") == "warm" or p.get("error") or p.get("rejected"):
            continue
        got.setdefault(p["tag"].rsplit(".", 1)[0], []).append(p)
    return got


def rate(rows, how):
    """Tokens per second for one workload: over the wall clock a user waits ("wall"), or over the engine's own
    decoding milliseconds only ("decode"), which is where a drafter can actually show."""
    tok = sum(int(p.get("completion_tokens") or 0) for p in rows)
    if how == "decode":
        sec = sum(float(p.get("decode_ms") or 0.0) for p in rows) / 1000.0
    else:
        sec = sum(float(p.get("wall_s") or 0.0) for p in rows)
    return tok / sec if tok and sec else None


def paired(base, target):
    """Workload-level rates for two starts, each pooled over its two cells, with the per-workload difference.
    The aggregate is the paired geometric mean, which no single workload can carry."""
    b, t = by_workload(base), by_workload(target)
    rows, ratios, dratios = [], [], []
    for key in sorted(set(b) | set(t)):
        vb, vt = rate(b[key], "wall") if key in b else None, rate(t[key], "wall") if key in t else None
        db, dt = rate(b[key], "decode") if key in b else None, rate(t[key], "decode") if key in t else None
        if vb and vt:
            ratios.append(vt / vb)
        if db and dt:
            dratios.append(dt / db)
        rows.append((key, vb, vt, pct(vb, vt) if vb and vt else "-", db, dt,
                     pct(db, dt) if db and dt else "-", len(b.get(key, [])), len(t.get(key, []))))

    def combine(rs):
        if not rs:
            return None, None, 0
        return (round(100.0 * (math.exp(sum(math.log(r) for r in rs) / len(rs)) - 1.0), 2),
                sum(1 for r in rs if r > 1.0), len(rs))

    return rows, combine(ratios), combine(dratios), len(ratios)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--cells", default="", help="comma list: also break each start out by these cell names")
    ap.add_argument("--pct", nargs=2, metavar=("BASE", "TARGET"), default=None,
                    help="name of the base start and of the start to express against it")
    ap.add_argument("--paired", nargs=2, metavar=("BASE", "TARGET"), default=None,
                    help="two start labels: compare them workload by workload, same prompt on both sides")
    ap.add_argument("--identity", nargs=2, metavar=("BASE", "TARGET"), default=None,
                    help="two start labels: are the answers the same bytes on both sides (a drafter that verifies "
                         "its drafts must not change what the model says)")
    ap.add_argument("--json", action="store_true", help="dump the measured records as JSON instead of a table")
    args = ap.parse_args(argv)

    starts = [read_start(d) for d in args.dirs]
    named = {}
    for start in starts:
        label = start["summary"].get("arm", start["dir"]) + "/" + start["dir"]
        named[label] = measure(start)
        for cell in [c.strip() for c in args.cells.split(",") if c.strip()]:
            if any(p.get("cell") == cell for p in start["probes"]):
                named[label + " " + cell] = measure(start, cell=cell)
    if args.json:
        print(json.dumps(named, indent=1))
        return 0

    if args.paired:
        byname = {s["summary"].get("arm", s["dir"]) + "/" + s["dir"]: s for s in starts}
        bn = next((n for n in byname if n.startswith(args.paired[0])), None)
        tn = next((n for n in byname if n.startswith(args.paired[1])), None)
        if not bn or not tn:
            raise SystemExit("--paired names %r / %r must each match a start label: %s"
                             % (args.paired[0], args.paired[1], list(byname)))
        rows, (gm, wins, _n), (dgm, dwins, _dn), n = paired(byname[bn], byname[tn])
        print("Paired by workload - the same prompt and seed on both sides, each side pooled over its two cells.")
        print("| workload | %s tok/s | %s tok/s | end-to-end change | %s decode tok/s | %s decode tok/s | "
              "decode change | requests |" % (bn, tn, bn, tn))
        print("|---|---|---|---|---|---|---|---|")
        for key, vb, vt, d, db, dt, dd, nb, nt in rows:
            print("| %s | %s | %s | %s | %s | %s | %s | %d/%d |"
                  % (key, "%.1f" % vb if vb else "-", "%.1f" % vt if vt else "-", d,
                     "%.1f" % db if db else "-", "%.1f" % dt if dt else "-", dd, nb, nt))
        print()
        print("paired end-to-end change: %s%% (geometric mean over %d workloads; the target won %s of %d)"
              % ("%+.2f" % gm if gm is not None else "-", n, wins, n))
        print("paired decode-only change: %s%% (the target won %s of %d)"
              % ("%+.2f" % dgm if dgm is not None else "-", dwins, len(rows)))
        return 0

    if args.identity:
        byname = {s["summary"].get("arm", s["dir"]) + "/" + s["dir"]: s for s in starts}
        bn = next((n for n in byname if n.startswith(args.identity[0])), None)
        tn = next((n for n in byname if n.startswith(args.identity[1])), None)
        if not bn or not tn:
            raise SystemExit("--identity names %r / %r must each match a start label: %s"
                             % (args.identity[0], args.identity[1], list(byname)))
        # the cell names differ by arm (`ds_*` against `nk_*`); what pairs a request across the arms is its place
        # in that arm's cell list, since both arms ask the same workloads in the same order with the same seeds
        def keyed(start):
            cells = start["summary"].get("cells") or []
            got = {}
            for p in start["probes"]:
                if p.get("kind") == "warm" or p.get("error") or p.get("rejected"):
                    continue
                at = cells.index(p["cell"]) if p.get("cell") in cells else -1
                got[(p["tag"].rsplit(".", 1)[0], at)] = p
            return got
        b, t = keyed(byname[bn]), keyed(byname[tn])
        same = diff = 0
        print("| request | %s answer sha | %s answer sha | same bytes | tokens |" % (bn, tn))
        print("|---|---|---|---|---|")
        for key in sorted(set(b) & set(t)):
            pb, pt = b[key], t[key]
            eq = pb.get("answer_sha256") == pt.get("answer_sha256")
            same, diff = same + eq, diff + (not eq)
            print("| %s/%d | %s | %s | %s | %s/%s |"
                  % (key[0], key[1], str(pb.get("answer_sha256"))[:12], str(pt.get("answer_sha256"))[:12],
                     "yes" if eq else "NO", pb.get("completion_tokens"), pt.get("completion_tokens")))
            if not eq:
                print("|   answer %s | %r |" % (key, str(pb.get("answer_head"))[:150]))
                print("|   answer %s | %r |" % (key, str(pt.get("answer_head"))[:150]))
        for only in sorted(set(b) ^ set(t)):
            print("| %s/%d | - | - | asked of one arm only | |" % only)
        print()
        print("answers byte-identical across the two arms: %d of %d; differing: %d"
              % (same, same + diff, diff))
        return 0

    keys = list(next(iter(named.values())).keys())
    names = list(named)
    base = target = None
    if args.pct:
        base = next((n for n in names if n.startswith(args.pct[0])), None)
        target = next((n for n in names if n.startswith(args.pct[1])), None)
        if not base or not target:
            raise SystemExit("--pct names %r / %r must each match a start label: %s" % (args.pct[0], args.pct[1], names))
    print("| metric | " + " | ".join(names) + (" | %s vs %s |" % (target, base) if base else " |"))
    print("|---" * (len(names) + 2) + "|")
    for key in keys:
        cells = []
        for n in names:
            v = named[n].get(key)
            cells.append("-" if v is None else ("%.2f" % v if isinstance(v, float) else str(v)))
        diff = pct(named[base].get(key), named[target].get(key)) if base else ""
        print("| %s | %s%s |" % (key, " | ".join(cells), (" " + diff if base else "")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
