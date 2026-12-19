#!/usr/bin/env python3
"""Phase 9J: of the seconds a starved stream waits, how many are the front end's, and does the retraction hold make them?

Offline over one start's evidence.  Engine, front end and client all stamp `time.time()` on one host, so the three
clocks share a timebase and no calibration is involved.  No engine, no GPU, nothing is re-run.

  table     per repeat: the arm, the two silences, what the delivery layer added, throughput, needles, floors, verdicts
  gaps      every silence over 50 ms over the same window, each one classed against the arriving read's piece walls
  hold      replay serve/loop_guard.py over the arm's own token ids: what it held, what it detected, what a bound pays
  canary    the /health canary: the serving process's own responsiveness, whole start and per repeat
  identity  the answers: arm against arm, and against an archived start's bytes

Matching the three clocks.  The engine stamps a token when its `T <rid> <tid>` line is routed to its request's queue
(9hA T); the front end stamps a chunk once it has been written and flushed (9hA W); the client clock notes when bytes
land.  A chunk follows its token and neither stream reorders, so joining them is a monotone greedy match rather than a
guess: a wire chunk may only take an engine line at or before it.  Where the counts differ - a guard holds a token
back, or drops a repeat, so the wire is a subsequence of the engine - one chunk cannot be matched uniquely, and both
bounds are printed: closest engine line before it (the least the delivery layer can be charged) and earliest
unclaimed one (the most).  When the counts agree the two bounds are the same number, and that is the case that
matters: arm R1 has nothing holding anything back, so its engine lines, wire chunks and client arrivals are one-to-one.

Usage:
  python3 phase9j-analyze.py table    --run docs/hardware-validation/raw/phase9j-hold/J-1
  python3 phase9j-analyze.py gaps     --run <dir> --repeat 1
  python3 phase9j-analyze.py hold     --run <dir> --repeat 1 --bounds 0,64
  python3 phase9j-analyze.py hold     --run docs/.../raw/phase9h-a-scheduling/C-3 --series 9h --first 350
  python3 phase9j-analyze.py canary   --run <dir>
  python3 phase9j-analyze.py identity --run <dir> --compare docs/.../raw/phase9h-a-scheduling/C-1
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import statistics
import sys
from pathlib import Path

SILENCE_S = 1.0            # what counts as a silence, as in 9F, 9H and 9I
TRACK_MS = 100.0           # the acceptance bound: the client's gap tracks the engine's within this
BOUND_S = 1.5              # a gap ending this close to a piece boundary is charged to that piece
LATE_S = 0.002             # "late to the client": more than this between the flush and the arrival (9I's bound)


# ------------------------------------------------------------------ the evidence, read once
def rows(path: Path):
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stamps(path: Path):
    """The front end's stamped moments, split by what was stamped: {"T": [(t, rid, tid)], "W": [(t, id, content)],
    "P": [(t,)], "A": [(t, words)]}.  Both this campaign and 9H-A wrote the `9hA ` prefix; 9H-A used H for its
    keep-alive and P for its attestation, so those letters land in P and A here too."""
    out = {"T": [], "W": [], "P": [], "A": []}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("9hA "):
            continue
        parts = line.split(" ", 3)
        if len(parts) < 3:
            continue
        letter, rest = parts[1], (parts[3] if len(parts) > 3 else "")
        try:
            t = float(parts[2])
        except ValueError:
            continue
        if letter == "T":                                  # 9hA T <t> <rid> <tid>
            f = rest.split(" ")
            if len(f) >= 2 and f[1].lstrip("-").isdigit():
                out["T"].append((t, f[0], int(f[1])))
        elif letter == "W":                                # 9hA W <t> <chatcmpl id> <content>
            f = rest.split(" ", 1)
            out["W"].append((t, f[0], f[1] if len(f) > 1 else ""))
        elif letter == "H":                                # 9H-A's keep-alive
            out["P"].append((t,))
        elif letter == "P" and "asked=" in rest:           # 9H-A's attestation line
            out["A"].append((t, rest))
        elif letter == "P":                                # this campaign's keep-alive
            out["P"].append((t,))
        elif letter == "A":                                # this campaign's attestation line
            out["A"].append((t, rest))
    return out


def groups_by(series, key_at=1):
    groups = {}
    for rec in series:
        groups.setdefault(rec[key_at], []).append(rec)
    return groups


def pick_group(groups, want, lo, hi, not_key=None):
    """The stamped group (one request's stream) that belongs to a probe: 9L-C fix.

    9J matched by size-nearest with the window only as a tie-break, and that mis-associates when a repeat
    writes one chunk more or fewer than the token count: LA-B-1 r2's decode wrote 351 content chunks (the
    server flushes a trailing '\\n\\n' content delta at stream end), the size rule handed the analyzer the
    PREVIOUS repeat's 350-chunk group, and every wire figure of r2 was r1's stamps.  Time is the honest
    key: a stream's stamps live inside its own request's window, so the group holding the most stamps in
    [lo,hi] wins, with size-nearest only among equals.  `not_key` keeps one stream's group out of the other's.
    """
    def score(kv):
        k, ts = kv
        return (sum(1 for rec in ts if lo <= rec[0] <= hi), -abs(len(ts) - want))
    return max(((k, ts) for k, ts in groups.items() if k != not_key), key=score)


class Run:
    """One start's evidence: the three clocks, the probe's records, and one repeat's two streams lined up with them."""

    def __init__(self, directory: Path):
        self.dir = Path(directory)
        if not (self.dir / "start-summary.json").exists():
            raise SystemExit(f"{self.dir} holds no start-summary.json: name one start directory")
        self.summary = json.loads((self.dir / "start-summary.json").read_text(encoding="utf-8"))
        self.probes = {r["tag"]: r for r in rows(self.dir / "probes.jsonl")} if (self.dir / "probes.jsonl").exists() else {}
        self.clock = {}
        if (self.dir / "tokens-clock.jsonl").exists():
            for r in rows(self.dir / "tokens-clock.jsonl"):
                self.clock[r["tag"]] = [r["t0"] + ms / 1000.0 for ms in r["arrivals_ms"]]
        self.stamps = stamps(self.dir / "server.log")
        self.canary = rows(self.dir / "canary.jsonl") if (self.dir / "canary.jsonl").exists() else []

    def stream(self, series, probe, label, not_key=None):
        """The stamped series of one request: the group whose size is nearest the tokens that request reports, and
        among equals the one whose stamps land in its own window.  The two conversations of a repeat differ in size by
        two orders of magnitude (350 answer tokens and 5), so counting the request's own tokens settles it; the
        window is the tie-break and `not_key` keeps one stream's group out of the other's."""
        groups = groups_by(self.stamps.get(series, []), 1)
        if not groups or probe is None:
            return []
        lo, hi = probe["t_start"] - 1.0, probe["t_end"] + 1.0
        want = int(probe.get("completion_tokens") or 0)
        best = pick_group(groups, want, lo, hi, not_key)
        self.taken = getattr(self, "taken", {})
        self.taken[series] = self.taken.get(series, set()) | {best[0]}
        return sorted(best[1], key=lambda rec: rec[0])

    def repeat(self, rep: int) -> dict:
        row = next((r for r in self.summary.get("asym", []) if r.get("repeat") == rep), None)
        if row is None:
            raise SystemExit(f"{self.dir.name}: no asymmetric repeat {rep} (this start has "
                             f"{[r.get('repeat') for r in self.summary.get('asym', [])]})")
        dec = self.probes.get(f"asym-r{rep}.decode")
        arr = self.probes.get(f"asym-r{rep}.arrive")
        if dec is None or arr is None:
            raise SystemExit(f"repeat {rep}: its two requests are not in probes.jsonl")
        read_start = arr.get("t_send") or arr["t_start"]
        prefill = (read_start, arr["t_start"] + float(arr.get("ttft_s") or 0.0))
        engine = self.stream("T", dec, "engine")
        wire = self.stream("W", dec, "wire")
        return {"row": row, "rep": rep, "arm": row.get("arm") or self.summary.get("arm") or "?", "decode": dec,
                "arrive": arr, "client": self.clock.get(f"asym-r{rep}.decode", []),
                "engine": [s[0] for s in engine], "ids": [s[2] for s in engine],
                "wire": [s[0] for s in wire], "prefill": prefill,
                "pieces": piece_bounds(row.get("piece_ms") or [], read_start),
                "keepalive": [s[0] for s in self.stamps["P"] if dec["t_start"] - 1 <= s[0] <= dec["t_end"] + 1]}


def piece_bounds(piece_ms, read_start):
    """When each piece of the arriving read finished on the wall clock.  The read's pieces run one after another, so
    a boundary is its own wall added up from where the read began; ± the handover, which is far inside BOUND_S."""
    total, out = 0.0, []
    for i, ms in enumerate(piece_ms):
        total += ms / 1000.0
        out.append({"piece": i + 1, "at": read_start + total, "wall_s": ms / 1000.0, "tail": i == len(piece_ms) - 1})
    return out


# ------------------------------------------------------------------ the join, both its bounds
def match(src, dst, eps=0.002, last=True):
    """Monotone matching of two ordered time series in which every `dst` item follows its own `src` item.

    `last=True` gives each item the closest eligible source at or before it - the least time the delivery layer can
    be charged; `last=False` gives it the earliest source nothing earlier has claimed - the most.  Source items with
    nothing following them (an end-of-stream line, a token the guard dropped) stay unmatched."""
    out, j, pool = {}, 0, []                                # pool: eligible sources not yet claimed
    for i, d in enumerate(dst):
        while j < len(src) and src[j] <= d + eps:
            pool.append(j)
            j += 1
        if not pool:
            continue
        take = pool[-1] if last else pool[0]
        out[i] = take
        pool.remove(take)
    return out


def stats(times, window=None):
    """One clock's silences, whole or inside a window: how many tokens, the longest, the cumulative over 1 s, p95."""
    if window:
        lo, hi = window
        times = [t for t in times if lo <= t <= hi]
    if len(times) < 2:
        return {"tokens": len(times), "max_s": 0.0, "cum_s": 0.0, "p95_s": 0.0, "over_1s": 0}
    g = [times[i] - times[i - 1] for i in range(1, len(times))]
    return {"tokens": len(times), "max_s": round(max(g), 3), "cum_s": round(sum(x for x in g if x >= SILENCE_S), 2),
            "p95_s": round(sorted(g)[max(0, int(len(g) * 0.95) - 1)], 3), "over_1s": sum(1 for x in g if x >= SILENCE_S)}


def track_bounds(rep):
    """Client gap against the engine gap for the same two tokens, both bounds, plus the wire in between.

    When the engine's lines, the wire's chunks and the client's arrivals are the same number - which is what an arm
    with nothing held back must produce - the join is positional and exact, and there is no bound to give: token i of
    one clock is token i of the next.  Only when a stream is shorter (a token held, a repeat dropped) or longer (the
    server's trailing '\\n\\n' content delta is a chunk no engine token owns) do the two bounds differ, and then both
    are printed.  Per-clock silences are computed from each clock alone and never depend on the join."""
    client, engine, wire = rep["client"], rep["engine"], rep["wire"]
    out = {}
    if engine and len(engine) == len(wire) == len(client):
        same = dict(enumerate(range(len(client))))
        join = "positional: the three clocks carry the same number of tokens, so token i of one is token i of the next"
        pairs_tight = pairs_loose = same
    else:
        join = "bounded: one clock carries fewer tokens than another, so both bounds are printed"
        pairs_tight = match(engine, client, last=True)
        pairs_loose = match(engine, client, last=False)
    for name, prs in (("closest", pairs_tight), ("earliest", pairs_loose)):
        d = [(client[i] - client[i - 1]) - (engine[prs[i]] - engine[prs[i - 1]])
             for i in range(1, len(client)) if i in prs and (i - 1) in prs]
        out[name] = {"max_ms": round(max(d) * 1000.0, 1) if d else None,
                     "min_ms": round(min(d) * 1000.0, 1) if d else None,
                     "p95_ms": round(sorted(d)[max(0, int(len(d) * 0.95) - 1)] * 1000.0, 1) if d else None,
                     "over_bound": sum(1 for x in d if x * 1000.0 > TRACK_MS), "pairs": len(d)}
    pos = len(wire) == len(client) and len(engine) == len(wire)
    w_of_c = dict(enumerate(range(len(client)))) if pos else match(wire, client, last=True)
    e_of_w = dict(enumerate(range(len(wire)))) if pos else match(engine, wire, last=True)
    out["join"] = join
    out["wire_lags"] = [client[i] - wire[j] for i, j in w_of_c.items()]
    out["engine_to_wire"] = [wire[i] - engine[j] for i, j in e_of_w.items()]
    out["wire_lag_ms"] = round(max(out["wire_lags"]) * 1000.0, 1) if out["wire_lags"] else None
    out["engine_to_wire_ms"] = {"tight": round(max(out["engine_to_wire"]) * 1000.0, 1) if out["engine_to_wire"] else None,
                                "loose": round(max(out["engine_to_wire"]) * 1000.0, 1) if out["engine_to_wire"] else None}
    out["late_wire"] = sum(1 for x in out["engine_to_wire"] if x > LATE_S)
    out["late_client"] = sum(1 for x in out["wire_lags"] if x > LATE_S)
    out["counts"] = {"engine": len(engine), "wire": len(wire), "client": len(client)}
    return out


def read_offset(rep, silences):
    """How long the arriving read really started after its request was sent.  `piece_bounds` can only add the engine's
    own piece walls to the moment the request went out; tokenising a 24 000-token prompt and handing it over happens in
    between, and that gap is the same for every piece.  So it is fitted, not assumed: pair the silences of at least a
    second, in the order they happened, with the pieces in order, and take the middle of their disagreements."""
    walls = rep["pieces"]
    if len(silences) != len(walls) or not silences:
        return 0.0, "the silences and the pieces do not pair off one for one; the piece boundaries are used unshifted"
    offsets = sorted(s["end"] - walls[k]["at"] for k, s in enumerate(silences))
    return offsets[len(offsets) // 2], ("fitted from %d silences against %d pieces: the read began %.2f s after its "
                                        "request was sent" % (len(silences), len(walls), offsets[len(offsets) // 2]))


def classify(rep, worst_n=24):
    """Every client silence over 50 ms: inside the other conversation's prefill or after it, and against which piece
    of that read the gap ends; with the engine's own gap for the same two tokens beside it.  Where the client and the
    engine carry the same number of tokens the join is positional, exactly as in `track_bounds`.  Returns the widest
    `worst_n` of them, all of them, the ones of at least a second in the order they happened, and the fitted offset."""
    client, engine = rep["client"], rep["engine"]
    pairs = dict(enumerate(range(len(client)))) if (engine and len(engine) == len(client)) \
        else match(engine, client, last=True)
    raw = []
    for i in range(1, len(client)):
        gap = client[i] - client[i - 1]
        if gap < 0.05:
            continue
        eg = (engine[pairs[i]] - engine[pairs[i - 1]]) if i in pairs and (i - 1) in pairs else None
        raw.append({"i": i, "gap": gap, "end": client[i], "engine_gap": eg})
    offset, note = read_offset(rep, [s for s in raw if s["gap"] >= SILENCE_S])
    bounds = [dict(p, at=p["at"] + offset) for p in rep["pieces"]]
    out = []
    for s in raw:
        near = min(bounds, key=lambda p: abs(p["at"] - s["end"]), default=None)
        at_piece = near if near and abs(near["at"] - s["end"]) <= BOUND_S else None
        out.append({"i": s["i"], "gap_s": round(s["gap"], 3),
                    "inside_prefill": rep["prefill"][0] <= s["end"] <= rep["prefill"][1],
                    "piece": (at_piece or {}).get("piece"), "tail": bool(at_piece and at_piece["tail"]),
                    "engine_gap_s": (round(s["engine_gap"], 3) if s["engine_gap"] is not None else None),
                    "added_ms": (round((s["gap"] - s["engine_gap"]) * 1000.0, 1) if s["engine_gap"] is not None else None),
                    "piece_gap_s": (round(abs(s["end"] - near["at"]), 3) if near else None)})
    big = [s for s in out if s["gap_s"] >= SILENCE_S]
    return sorted(out, key=lambda c: -c["gap_s"])[:worst_n], out, big, offset, note


# ------------------------------------------------------------------ the modes
def table(run: Run, baseline: float | None) -> None:
    cols = ("rep arm engine_lines wire_chunks client cl_max cl_cum>1s en_max en_cum>1s wire_max_ms "
            "pair_max_over_100ms arriving_prefill_rate decode_rate tok_s_in_prefill needles finish trunc cached answer")
    print("Phase 9J: the delivery layer, per repeat  (%s)" % run.dir)
    print("| %s |" % " | ".join(cols.split()))
    print("|" + "---|" * len(cols.split()))
    verdicts = []
    for row in sorted(run.summary.get("asym", []), key=lambda r: r.get("repeat", 0)):
        rep = run.repeat(row["repeat"])
        dec = rep["decode"]
        cl, en = stats(rep["client"]), stats(rep["engine"])
        tr = track_bounds(rep)
        needles = dec.get("needles") or rep["arrive"].get("needles") or {}
        hit = "".join("yes" if v.get("in_answer") else "NO" for v in needles.values()) or "?"
        print("| %d | %s | %d | %d | %d | %.2f | %.2f | %.2f | %.2f | %.0f | %d | %.0f | %.1f | %.2f | %s | %s | %s | %d | %s |"
              % (rep["rep"], rep["arm"], tr["counts"]["engine"], tr["counts"]["wire"], cl["tokens"], cl["max_s"],
                 cl["cum_s"], en["max_s"], en["cum_s"], tr["engine_to_wire_ms"]["tight"], tr["earliest"]["over_bound"],
                 row.get("arriving_prefill_tok_s") or 0.0, dec.get("decode_tok_s") or 0.0,
                 (row.get("decoding_during_prefill") or {}).get("tok_s_in_window") or 0.0, hit, dec.get("finish"),
                 "yes" if dec.get("truncated") else "no", int(dec.get("cached_tokens") or 0),
                 (dec.get("answer_sha256") or "")[:12]))
        verdicts.append({"rep": rep["rep"], "arm": rep["arm"], "max_ms": tr["closest"]["max_ms"],
                         "min_ms": tr["closest"]["min_ms"], "join": tr["join"],
                         "cl_max": cl["max_s"], "en_max": en["max_s"],
                         "prefill": row.get("arriving_prefill_tok_s") or 0.0,
                         "pieces": len(rep["pieces"]),
                         "piece_ms_max": max(rep["pieces"], key=lambda p: p["wall_s"])["wall_s"],
                         "tight_ms": tr["closest"]["max_ms"], "wire_ms": tr["engine_to_wire_ms"]["tight"],
                         "late_wire": tr["late_wire"], "late_client": tr["late_client"], "tokens": cl["tokens"],
                         "wire_lag_ms": tr["wire_lag_ms"],
                         "needles_ok": all(bool(v.get("in_answer")) for v in needles.values()) if needles else None})
    print()
    print("## verdicts")
    for v in verdicts:
        ok = v["max_ms"] is not None and v["max_ms"] <= TRACK_MS
        print("- **repeat %d (%s)** the join of its clocks is %s. A client gap over the engine gap for the same two "
              "tokens: at most %+.0f ms, at least %+.0f ms (the bound is +%.0f ms) -> **%s**. Of %d tokens, %d reached "
              "the wire over %.0f ms after their engine line (worst %.0f ms) and %d reached the client over that much "
              "after their flush (worst %.1f ms). Longest client silence %.2f s where the engine itself was silent "
              "%.2f s: the scheduling target of a silence under 6 s is **%s**, and that silence is the engine's, not "
              "the delivery layer's."
              % (v["rep"], v["arm"], v["join"], v["max_ms"] or 0.0, v["min_ms"] or 0.0, TRACK_MS,
                 "met" if ok else "NOT met", v["tokens"], v["late_wire"], LATE_S * 1000.0, v["wire_ms"] or 0.0,
                 v["late_client"], v["wire_lag_ms"] or 0.0, v["cl_max"], v["en_max"],
                 "met" if v["cl_max"] <= 6.0 else "NOT met"))
    arms = {}
    for v in verdicts:
        arms.setdefault(v["arm"], []).append(v["prefill"])
    if len(arms) > 1:
        means = {a: sum(v) / len(v) for a, v in sorted(arms.items())}
        base = min(means.values())
        print("- **prefill throughput across the arms:** " + ", ".join("%s %.0f tok/s" % (a, m) for a, m in means.items())
              + "; the arms are %.1f%% apart, and the acceptance bound is 2%% of the matched baseline%s"
              % (100.0 * (max(means.values()) - base) / base,
                 "  (a comparison of %s)" % ", ".join("%s n=%d" % (a, len(v)) for a, v in sorted(arms.items()))))
    if baseline:
        for a, m in sorted({a: sum(v) / len(v) for a, v in arms.items()}.items()):
            print("- **prefill retention against the solo read (%.0f tok/s):** %s %.0f tok/s = %.0f%% of it, target 80%%: **%s**"
                  % (baseline, a, m, 100.0 * m / baseline, "met" if m >= 0.8 * baseline else "NOT met"))
    print("- **client silences that the engine did not make:** see `gaps` - the two bounds of the engine→client join "
          "are printed there; where the counts of engine lines, wire chunks and client arrivals agree there is no "
          "ambiguity to bound.")
    floors = run.summary.get("asym") or []
    if floors:
        w = [r.get("window") or {} for r in floors]
        print("- **floors over the whole campaign:** MemAvailable %.1f GiB, card 1 free VRAM %.0f MiB, card 2 free "
              "VRAM %.0f MiB, engine RSS up %.2f GiB (limits: 8 GiB and 2048 MiB)"
              % (min(x.get("memavailable_gib min", float("inf")) for x in w),
                 min(x.get("card1:discrete:vram_free_mib min", float("inf")) for x in w),
                 min(x.get("card2:discrete:vram_free_mib min", float("inf")) for x in w),
                 max(x.get("engine_rss_gib max", 0.0) for x in w)))
    env = run.summary.get("front_env") or {}
    if env:
        print("- **what the serving process carried (read from /proc/<pid>/environ, pid %s):** %s"
              % (run.summary.get("front_pid"), ", ".join("%s=%s" % (k, v) for k, v in sorted(env.items()))))
    for line in (run.summary.get("front_end_attestations") or [])[:8]:
        print("  - server's own words: `%s`" % line)


def gaps(run: Run, rep_no: int) -> None:
    """The engine's silences and the client's, over the same window, each one named by what made it."""
    rep = run.repeat(rep_no)
    shown, all_gaps, big, offset, note = classify(rep)
    kinds = {}
    for c in all_gaps:
        k = ("the tail piece" if c["tail"] else ("ordinary piece %d" % c["piece"] if c["piece"] else
                                                ("inside the prefill, not at a boundary" if c["inside_prefill"]
                                                 else "after the prefill")))
        kinds[k] = max(kinds.get(k, 0.0), c["gap_s"])
    print("### repeat %d (%s): %d engine lines, %d chunks written, %d client arrivals"
          % (rep_no, rep["arm"], len(rep["engine"]), len(rep["wire"]), len(rep["client"])))
    print("engine %s\nwire   %s\nclient %s" % (stats(rep["engine"]), stats(rep["wire"]), stats(rep["client"])))
    print("the arriving read: %d pieces, walls %s s; its prefill window runs %.1f..%.1f s after the decode request"
          % (len(rep["pieces"]), [p["wall_s"] for p in rep["pieces"]],
             rep["prefill"][0] - rep["decode"]["t_start"], rep["prefill"][1] - rep["decode"]["t_start"]))
    print("the read's start on the wall clock: %s" % note)
    print("keep-alives written in this repeat: %d" % len(rep["keepalive"]))
    if len(big) == len(rep["pieces"]):
        print("\nEach silence of at least a second, in the order it happened, against the piece that was running "
              "when it ended:")
        print("| piece | its wall (the engine's own figure) | the client's silence | difference | tail piece? |")
        print("|---|---|---|---|---|")
        for k, (s, p) in enumerate(zip(big, rep["pieces"])):
            print("| %d | %.3f s | %.3f s | %+.0f ms | %s |"
                  % (p["piece"], p["wall_s"], s["gap_s"], (s["gap_s"] - p["wall_s"]) * 1000.0,
                     "yes: the read's last piece" if p["tail"] else "no"))
    print("\n| # | client silence | engine, same pair | added | where it ends | distance to that boundary |")
    print("|---|---|---|---|---|---|")
    for c in shown:
        print("| %d | %.2f s | %s | %s | %s | %s |"
              % (c["i"], c["gap_s"], ("%+.2f s" % c["engine_gap_s"]) if c["engine_gap_s"] is not None else "-",
                 ("%+.0f ms" % c["added_ms"]) if c["added_ms"] is not None else "-",
                 "the other slot's prefill, " + (("piece %d%s" % (c["piece"], " (its tail)" if c["tail"] else ""))
                                                 if c["piece"] else "not at a boundary") if c["inside_prefill"]
                 else "after the prefill",
                 ("%s s" % c["piece_gap_s"]) if c["piece_gap_s"] is not None else "-"))
    print("\nLongest silence of each kind: " + ", ".join("%s: %.2f s" % (k, v) for k, v in sorted(kinds.items())))


def hold(run: Run, rep_no: int, guard_path: str, bounds: str, first: int | None) -> None:
    """What the shipped guard does with this stream's own tokens, and what each bound on its hold would have cost.

    The token ids come from the engine's stamped lines, so this is the answer as the engine wrote it, not as the
    client was allowed to see it.  A token the guard holds can reach the client no earlier than `h` further tokens
    have arrived, so its release time is the engine time of the token `h` after it: that rule, run over the engine's
    own clock, is what the delivery layer then either honours (a starved slot: nothing arrives, so nothing is
    released) or turns into one catch-up burst."""
    spec = importlib.util.spec_from_file_location("kestrel_loop_guard", guard_path)
    lg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lg)
    print("### repeat %d (%s): serve/loop_guard.py replayed over the engine's tokens (module's own HOLD_MAX = %d)"
          % (rep_no, run.repeat(rep_no)["arm"], lg.HOLD_MAX))
    for series_name, probe_key in (("the decoding conversation (the starved stream)", "decode"),
                                   ("the arriving conversation", "arrive")):
        probe = run.probes.get(f"asym-r{rep_no}.{probe_key}")
        if probe is None:
            continue
        series = run.stream("T", probe, "engine")
        ids = [s[2] for s in series]
        times = [s[0] for s in series]
        if first:
            ids, times = ids[:first], times[:first]
        if not ids:
            print("- %s: no token ids were stamped for it (the trace did not run, or nothing was produced)"
                  % series_name)
            continue
        print("- %s: %d tokens (the request reports %s)" % (series_name, len(ids), probe.get("completion_tokens")))
        for cap in [int(x) for x in bounds.split(",")]:
            g = lg.LoopGuard(think_end=None, in_think=False, detector=lg.LoopDetector())
            held, cuts = [], []
            for i, t in enumerate(ids):
                if g.push(t, i + 1) is not None:
                    cuts.append(i)
                held.append(min(g.hold, cap))
            release_at = [min(len(times) - 1, i + held[i]) for i in range(len(times))]
            waits = [times[release_at[i]] - times[i] for i in range(len(times))]
            running = sum(1 for h in held if h)
            print("    hold_max=%-3d held %d of %d tokens (%.0f%%), longest tail %d, loops detected %d%s; a held "
                  "token's wait for its release, worst %s s, median %s s, cumulative %s s"
                  % (cap, running, len(ids), 100.0 * running / len(ids), max(held) if held else 0, len(cuts),
                     (" (at tokens %s)" % cuts[:4]) if cuts else "",
                     [round(x, 2) for x in sorted(waits, reverse=True)[:3]],
                     round(statistics.median(waits), 3) if waits else 0.0,
                     round(sum(x for x in waits if x >= SILENCE_S), 2)))
        # the measured consequence in this arm: how late each token actually was, against what was held
        wire = [s[0] for s in run.stream("W", probe, "wire")]
        if len(wire) == len(times) == len(ids):
            g = lg.LoopGuard(think_end=None, in_think=False, detector=lg.LoopDetector())
            held = []
            for i, t in enumerate(ids):
                g.push(t, i + 1)
                held.append(g.hold)
            lag = [wire[i] - times[i] for i in range(len(ids))]
            h = {i for i, k in enumerate(held) if k > 0}
            late = {i for i, x in enumerate(lag) if x > LATE_S}
            print("    measured: %d of %d tokens reached the wire over %.0f ms after their engine line, of which the "
                  "guard was holding %d; held and on the wire at once: %d; longest %s ms (token %d, hold %d)"
                  % (len(late), len(ids), LATE_S * 1000.0, len(late & h), len(h - late),
                     round(max(lag) * 1000.0, 1) if lag else 0.0,
                     (max(range(len(lag)), key=lambda i: lag[i]) if lag else 0),
                     (held[max(range(len(lag)), key=lambda i: lag[i])] if lag else 0)))


def canary(run: Run) -> None:
    if not run.canary:
        print("no canary.jsonl: this start ran with --canary-ms 0")
        return
    ms = sorted(c["ms"] for c in run.canary)
    print("### the whole start: %d /health requests, %d not 200, p50 %.0f ms, p95 %.0f ms, max %.0f ms"
          % (len(ms), sum(1 for c in run.canary if c.get("http") != 200), ms[len(ms) // 2],
             ms[max(0, int(len(ms) * 0.95) - 1)], ms[-1]))
    print("\n| rep | arm | samples | p50_ms | p95_ms | max_ms | over 250 ms | during that repeat's worst silence |")
    print("|---|---|---|---|---|---|---|---|")
    for row in sorted(run.summary.get("asym", []), key=lambda r: r.get("repeat", 0)):
        rep = run.repeat(row["repeat"])
        lo, hi = rep["decode"]["t_start"], rep["decode"]["t_end"]
        inw = sorted(c["ms"] for c in run.canary if lo <= c["t"] <= hi)
        if not inw:
            continue
        gaps = [(rep["client"][i] - rep["client"][i - 1], rep["client"][i - 1], rep["client"][i])
                for i in range(1, len(rep["client"]))]
        worst = max(gaps, default=(0.0, 0.0, 0.0))
        during = [c["ms"] for c in run.canary if worst[1] <= c["t"] <= worst[2]]
        print("| %s | %s | %d | %.0f | %.0f | %.0f | %d | %s |"
              % (row["repeat"], row.get("arm") or "?", len(inw), inw[len(inw) // 2],
                 inw[max(0, int(len(inw) * 0.95) - 1)], inw[-1], sum(1 for x in inw if x > 250),
                 ("%.1f s long, %d samples, max %.0f ms" % (worst[0], len(during), max(during))) if during
                 else "%.1f s long, no sample fell inside" % worst[0]))


def identity(run: Run, compare: str | None) -> None:
    adir = run.dir / "answers"
    print("| file | characters | sha256 | finish | tokens | truncated |")
    print("|---|---|---|---|---|---|")
    texts = {}
    for f in sorted(adir.glob("*.txt")) if adir.exists() else []:
        t = f.read_text(encoding="utf-8", errors="replace")
        texts[f.stem] = t
        p = run.probes.get(f.stem) or {}
        print("| %s | %d | %s | %s | %s | %s |" % (f.name, len(t), sha(t)[:16], p.get("finish"),
                                                   p.get("completion_tokens"), p.get("truncated")))
    arms = {}
    for row in run.summary.get("asym", []):
        for kind in ("decode", "arrive"):
            arms.setdefault(row.get("arm") or "?", []).append(("asym-r%d.%s" % (row["repeat"], kind), row["repeat"]))
    for arm, tags in sorted(arms.items()):
        same = [sha(texts[t])[:16] for t, _ in tags if t in texts]
        print("- %s: %s%s" % (arm, ", ".join("%s %s" % (t, sha(texts[t])[:12]) for t, _ in tags if t in texts),
                              "   (the repeats of one arm answered identically)" if len(set(same)) == 1 and len(same) > 1
                              else ""))
    # two repeats of the same prompt at temperature 0 inside one start: if they differ, the difference belongs to the
    # engine's scheduling, not to the arm, and where it starts says so
    decodes = sorted(t for t in texts if t.endswith(".decode"))
    for a, b in zip(decodes, decodes[1:]):
        x, y = texts[a], texts[b]
        n = min(len(x), len(y))
        at = next((i for i in range(n) if x[i] != y[i]), n)
        print("- %s and %s: first difference at character %d of %d / %d%s" % (a, b, at, len(x), len(y),
              "  (identical)" if at == n and len(x) == len(y) else ""))
        if at < n:
            print("    %s: %r\n    %s: %r" % (a, x[at:at + 70], b, y[at:at + 70]))
    for tag, t in texts.items():                        # how much of an answer is repetition at all
        blocks = longest_repeat(t)
        if blocks:
            print("- %s: its longest exactly repeated block is %d characters, seen %d times" % (tag, *blocks))
    if compare:
        other = Path(compare)
        print("\nAgainst %s:" % other)
        for f in sorted(adir.glob("*.txt")) if adir.exists() else []:
            theirs = other / "answers" / f.name
            if not theirs.exists():
                print("  %s: not asked for there" % f.name)
                continue
            a, b = f.read_text(errors="replace"), theirs.read_text(errors="replace")
            n = min(len(a), len(b))
            at = next((i for i in range(n) if a[i] != b[i]), n)
            print("  %s: first difference at character %d of %d here / %d there%s"
                  % (f.name, at, len(a), len(b),
                     "  (one is the other's prefix: the same answer, cut at a different length)" if at == n
                     and len(a) != len(b) else ("  (identical)" if at == n and len(a) == len(b) else "")))
            if at < n:
                print("    here: %r\n    there: %r" % (a[at - 40:at + 40], b[at - 40:at + 40]))


def longest_repeat(text: str, min_block: int = 24):
    """The longest block of characters that occurs more than once (a guard's candidate: what its detector sees)."""
    best = None
    lo, hi = min_block, max(min_block, len(text) // 2)
    while lo <= hi:
        n = (lo + hi) // 2
        seen, hit = set(), None
        for i in range(0, len(text) - n + 1):
            block = text[i:i + n]
            if block in seen:
                hit = block
                break
            seen.add(block)
        if hit:
            best = (n, text.count(hit))
            lo = n + 1
        else:
            hi = n - 1
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("table", "gaps", "hold", "canary", "identity"))
    ap.add_argument("--run", required=True, help="one start directory")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--bounds", default="0,64", help="hold bounds to replay (hold)")
    ap.add_argument("--first", type=int, help="replay only the first N tokens (hold: a shorter answer than the archive's)")
    ap.add_argument("--guard-module", default=str(Path(__file__).resolve().parents[2] / "serve" / "loop_guard.py"))
    ap.add_argument("--compare", help="an archived start directory whose answers to compare with")
    ap.add_argument("--baseline", type=float, help="the same read's solo prefill rate, tok/s (table: the 80%% target)")
    args = ap.parse_args()
    run = Run(Path(args.run).expanduser())
    if args.mode == "table":
        table(run, args.baseline)
    elif args.mode == "gaps":
        gaps(run, args.repeat)
    elif args.mode == "hold":
        hold(run, args.repeat, args.guard_module, args.bounds, args.first)
    elif args.mode == "canary":
        canary(run)
    else:
        identity(run, args.compare)
    return 0


if __name__ == "__main__":
    sys.exit(main())
