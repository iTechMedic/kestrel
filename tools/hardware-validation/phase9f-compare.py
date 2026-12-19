#!/usr/bin/env python3
"""Phase 9F: the three prompt-chunk arms side by side, and the two decision targets applied to them.

Each arm's `start-summary.json` holds everything: the chunk the engine's own banner reported, the arm's flag read back
out of /proc/<pid>/cmdline, the engine's per-read-turn lines (the pieces it actually fed and their milliseconds), and the
client's per-token clock for the slot that was decoding while the other one read its 24 000-token prompt.  Nothing here
re-derives a number the engine or the clock already gave; this file only lines them up and applies the campaign's two
performance targets:

  1. the decoding slot's longest interruption is at most 6 000 ms;
  2. at least 80 % of the control arm's wall-clock prefill throughput is retained (90 % preferred).

Usage: phase9f-compare.py --arm A=~/phase9f/evidence/A-1 --arm B=... --arm C=... [--out FILE]
"""
import argparse
import json
import statistics
import sys
from pathlib import Path


def fmean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(statistics.fmean(xs), 3) if xs else None


def fmax(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(max(xs), 3) if xs else None


def load(spec):
    label, _, d = spec.partition("=")
    path = Path(d).expanduser().resolve()
    raw = json.loads((path / "start-summary.json").read_text(encoding="utf-8"))
    raw["_dir"] = str(path)
    raw["_label"] = label
    return raw


def probes(a, kind):
    return [p for p in (a.get("probes") or []) if p.get("kind") == kind]


def by_tag(a, tag):
    for p in (a.get("probes") or []):
        if p.get("tag") == tag:
            return p
    return {}


def wall_prefill_rate(a):
    """Tokens of the arriving prompt per second of the wall it took: TTFT is the prefill's whole cost to that slot,
    because its first token cannot be sampled before its prompt is read."""
    out = []
    for p in probes(a, "asym"):
        if not p.get("tag", "").endswith(".arrive"):
            continue
        tok, ttft = p.get("prompt_tokens"), p.get("ttft_s")
        if tok and ttft:
            out.append(tok / ttft)
    return out


def conc_row(a, key):
    """The first (and in 9F the only) two-client round's own figure."""
    return ((a.get("conc") or [{}])[0].get(key) or {}) if key == "overlap" else \
        ((a.get("conc") or [{}])[0].get(key))


def longest_stop(a):
    """The decoding slot's longest gap between two of its own answer tokens, in ms, measured at the client."""
    return [p.get("itl", {}).get("itl_max_ms") for p in probes(a, "asym") if p.get("tag", "").endswith(".decode")]


def in_window(a):
    """Answer tokens the decoding slot managed while the other one was still reading its prompt."""
    return [p.get("itl", {}).get("during_other_prefill", {}).get("tokens_in_window")
            for p in probes(a, "asym") if p.get("tag", "").endswith(".decode")]


def prefill_window(a):
    return [p.get("itl", {}).get("during_other_prefill", {}).get("window_s")
            for p in probes(a, "asym") if p.get("tag", "").endswith(".decode")]


def read_rows(a):
    rows = []
    for r in (a.get("asym") or []):
        rows.extend(r.get("read_turns") or [])
    return rows


def reused(a):
    return [p.get("engine_reused_tokens") for p in probes(a, "asym") if p.get("tag", "").endswith(".arrive")]


def needles(a):
    got = [(p.get("tag"), bool((p.get("needles") or {}).get(k, {}).get("in_answer")))
           for p in probes(a, "asym") if p.get("tag", "").endswith(".arrive") for k in (p.get("asked_needles") or [])]
    return got


def metric_rows(arms):
    """(row label, [value per arm]) - one measuring convention for all three."""
    a0 = arms[0]
    rows = [
        ("chunk the engine reported", [a.get("chunk_reported") for a in arms]),
        ("--prefill-chunk in its cmdline", [a.get("engine_cmdline_prefill_chunk") for a in arms]),
        ("engine sha256", [(a.get("identity") or {}).get("sha256", "")[:12] for a in arms]),
        ("DS4_DRAFT_COST in its env", [a.get("engine_env_draft_cost") for a in arms]),
        ("--parallel (cmdline)", [a.get("engine_cmdline_parallel") for a in arms]),
        ("ready (s)", [a.get("ready_s") for a in arms]),
        ("experts in VRAM / helper", ["/".join(str((a.get("placement_gate") or {}).get(k))
                                               for k in ("in_vram", "in_helper")) for a in arms]),
        ("free VRAM at load (MiB)", [fmean(list((a.get("vram_free_at_load_mib") or {}).values())) for a in arms]),
        ("solo decode (tok/s)", [by_tag(a, "solo").get("decode_tok_s") for a in arms]),
        ("conc: slot rates (tok/s)", [str([r.get("decode_tok_s") for r in (conc_row(a, "per_slot") or [])])
                                      for a in arms]),
        ("conc: aggregate over wall (tok/s)", [conc_row(a, "aggregate_over_request_wall_tok_s") for a in arms]),
        ("conc: overlap (s)", [(conc_row(a, "overlap") or {}).get("overlap_s") for a in arms]),
        ("asym: arriving prompt (tokens)", [fmean([r.get("prompt_tokens_arriving") for r in (a.get("asym") or [])])
                                            for a in arms]),
        ("asym: KV reused for it (tokens)", [fmax(reused(a)) for a in arms]),
        ("asym: pieces fed (per read)", [fmean([len(r.get("read_turns") or []) for r in (a.get("asym") or [])])
                                          for a in arms]),
        ("asym: piece sizes seen", [sorted({t.get("tokens") for r in (a.get("asym") or [])
                                            for t in (r.get("read_turns") or [])}) for a in arms]),
        ("asym: piece ms (mean)", [fmean([t.get("ms") for t in read_rows(a)]) for a in arms]),
        ("asym: piece ms (worst)", [fmax([t.get("ms") for t in read_rows(a)]) for a in arms]),
        ("asym: prefill ms summed (mean)", [fmean([r.get("read_wall_ms") for r in (a.get("asym") or [])]) for a in arms]),
        ("asym: wall prefill (tok/s)", [fmean(wall_prefill_rate(a)) for a in arms]),
        ("asym: arriving TTFT (s)", [fmean([r.get("arriving_ttft_s") for r in (a.get("asym") or [])]) for a in arms]),
        ("asym: LONGEST STOP (ms, mean)", [fmean(longest_stop(a)) for a in arms]),
        ("asym: longest stop (ms, worst)", [fmax(longest_stop(a)) for a in arms]),
        ("asym: tokens during prefill", [str(in_window(a)) for a in arms]),
        ("asym: prefill window (s)", [str(prefill_window(a)) for a in arms]),
        ("asym: decoding slot (tok/s)", [fmean([r.get("decoding_decode_tok_s") for r in (a.get("asym") or [])])
                                          for a in arms]),
        ("asym: needle hits", [sum(1 for _t, ok in needles(a) if ok) for a in arms]),
        ("asym: needle asked", [len(needles(a)) for a in arms]),
        ("memory floor: free VRAM (MiB)", [(a.get("watch_floor") or {}).get("card1:discrete:vram_free_mib") for a in arms]),
        ("memory floor: MemAvailable (GiB)", [(a.get("watch_floor") or {}).get("memavailable_gib") for a in arms]),
        ("memory floor: engine RSS (GiB)", [(a.get("watch_floor") or {}).get("engine_rss_gib") for a in arms]),
        ("MemAvailable after engine gone (GiB)", [a.get("memavailable_after_engine_gone_gib") for a in arms]),
        ("log counts", [a.get("log_counts") for a in arms]),
        ("watch breach", [a.get("watch_breach") for a in arms]),
        ("guard fired / stop reason", [(a.get("guard_fired"), a.get("stop_reason")) for a in arms]),
        ("liveness samples", [(a.get("liveness") or {}).get("samples") for a in arms]),
        ("harness failures", [len(a.get("failure") or []) for a in arms]),
    ]
    return rows


def verdicts(arms, out):
    """The campaign's two performance targets, plus the correctness and memory floors, applied to the measurements."""
    base = fmean(wall_prefill_rate(arms[0])) if arms else None
    lines = []
    for a in arms:
        stops = [x for x in longest_stop(a) if isinstance(x, (int, float))]
        worst = max(stops) if stops else None
        rate = fmean(wall_prefill_rate(a))
        keep = round(100.0 * rate / base, 1) if (rate and base) else None
        stop_ok = (worst is not None and worst <= 6000.0)
        keep_ok = (keep is not None and keep >= 80.0)
        keep_pref = (keep is not None and keep >= 90.0)
        bad = list(a.get("failure") or [])
        floor_vram = (a.get("watch_floor") or {}).get("card1:discrete:vram_free_mib")
        floor_mem = (a.get("watch_floor") or {}).get("memavailable_gib")
        needle_ok = all(ok for _t, ok in needles(a)) and len(needles(a)) > 0
        reuse = fmax(reused(a))
        oom = (a.get("log_counts") or {}).get("oom")
        trunc = (a.get("log_counts") or {}).get("truncation")
        lines.append({
            "arm": a["_label"], "chunk": a.get("chunk_reported"), "worst_stop_ms": worst, "stop_le_6s": stop_ok,
            "prefill_tok_s": rate, "retention_pct": keep, "keep_ge_80": keep_ok, "keep_ge_90": keep_pref,
            "needles_ok": needle_ok, "reused_max": reuse, "oom": oom, "truncations": trunc,
            "floor_vram_mib": floor_vram, "floor_mem_gib": floor_mem, "failures": bad})
    # the byte-level question: the same prompts, different chunks - did any answer change?
    tags = sorted({p.get("tag") for p in probes(arms[0], "asym")})
    diffs = []
    for tag in tags:
        shas = {a["_label"]: by_tag(a, tag).get("answer_sha256") for a in arms}
        if len({s for s in shas.values() if s}) > 1:
            diffs.append({"tag": tag, "sha256": shas})
    for v in lines:
        v["answers_match_control"] = not diffs
        out.append("%s (chunk %s): longest decode interruption %s ms -> target <= 6000 ms: %s; wall prefill %s tok/s "
                   "= %s%% of the control -> >= 80%%: %s, >= 90%%: %s"
                   % (v["arm"], v["chunk"], v["worst_stop_ms"], "MET" if v["stop_le_6s"] else "missed",
                      v["prefill_tok_s"], v["retention_pct"], "MET" if v["keep_ge_80"] else "missed",
                      "MET" if v["keep_ge_90"] else "missed"))
        out.append("    needles %s, KV reused for the arriving prompt: %s, oom %s, truncations %s, free VRAM floor %s MiB, "
                   "MemAvailable floor %s GiB, harness failures %d"
                   % ("all hit" if v["needles_ok"] else "MISSED", v["reused_max"], v["oom"], v["truncations"],
                      v["floor_vram_mib"], v["floor_mem_gib"], len(v["failures"])))
        for f in v["failures"]:
            out.append("    FAILURE: %s" % f)
    out.append("")
    out.append("byte-level answers across arms: %s" % ("identical for every asymmetric request" if not diffs
                                                       else "DIFFERENCES: %s" % json.dumps(diffs)))
    return lines, diffs


def main(argv=None):
    ap = argparse.ArgumentParser(description="Phase 9F: the chunk arms side by side.")
    ap.add_argument("--arm", action="append", required=True, metavar="LABEL=DIR",
                    help="an arm's evidence directory; the first is the control")
    ap.add_argument("--out", default="", help="write the markdown here too")
    args = ap.parse_args(argv)

    arms = [load(s) for s in args.arm]
    out = ["## Phase 9F: the measured numbers", "",
           "| | " + " | ".join("arm %s" % a["_label"] for a in arms) + " |",
           "|---|" + "---|" * len(arms)]
    for label, vals in metric_rows(arms):
        out.append("| %s | %s |" % (label, " | ".join("" if v is None else str(v) for v in vals)))
    out.append("")
    out.append("## Against the campaign's targets")
    lines, diffs = verdicts(arms, out)
    text = "\n".join(out) + "\n"
    if args.out:
        Path(args.out).expanduser().write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
