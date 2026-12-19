#!/usr/bin/env python3
"""Phase 9H: attribute the DS4 parallel prefill overhead from engine logs.

Offline only. Reads one evidence directory written by phase9h-diag.sh /
phase9f-chunksweep.py (engine window logs, tokens-clock.jsonl, samples.jsonl)
and answers, per arriving prompt read:

  * per piece: rows, engine wall, streamed experts, bytes, lane rate
  * what the OTHER slot did at each piece boundary: rounds, tokens committed
  * engine-side vs client-side decode gaps (client clock vs piece walls)
  * what is provably repeat traffic across the pieces of one read
  * the completion gap after the last piece

`read turn: request R a piece, A of B read` reports the CUMULATIVE rows read,
so a piece's own width is the difference between consecutive lines. The engine's
`ds4 runcost` / `ds4 prompt stream` lines for a piece are printed just before
that piece's `read turn` line, so piece i's lines are the i-th of the run's
lines counted back from the request's summary line.

The repeat bound only needs a ceiling on distinct (layer, expert) pairs; if the
configured ceiling is too high the bound weakens, it never overstates.

usage: phase9h-seam.py --dir EVIDENCE_DIR [--label B-1] [--json OUT.json]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics

RE_PIECE = re.compile(
    r"read turn: request (\d+) a piece, (\d+) of (\d+) read \(([\d.]+) ms this turn")
RE_RUNCOST = re.compile(
    r"ds4 runcost: (\d+) tokens in (\d+) chunks \(widest (\d+)\): "
    r"(\d+) ms before its room was lent .* the devices (\d+) ms, "
    r"the room back (\d+) ms")
RE_STREAM = re.compile(
    r"ds4 prompt stream, CUDA\d+: (\d+) tokens in (\d+) ms; (\d+) experts streamed: "
    r"(\d+) from the files \(([\d.]+) GB.*?\)(?:, (\d+) from RAM \(([\d.]+) GB\))?, "
    r"(\d+) from the helper's pool \(([\d.]+) GB\)(?:; (\d+) likely ones queued early, "
    r"(\d+) of them unpicked)?")
RE_ROUND = re.compile(
    r"turn prof: (piece|round): (\d+) tokens written, (\d+) stepped; rounds=(\d+) "
    r"due=(\d+) reading=(\d+) waiting=(\d+) answering=(\d+) rounds_ms=([\d.]+) "
    r"piece_ms=([\d.]+) turn_ms=([\d.]+)")
RE_RID = re.compile(r"\[rid=(\d+) (\w+) tok=(-?\d+) got=(-?\d+) produced=(-?\d+)")
RE_REQUEST = re.compile(
    r"request (\d+): prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms "
    r"\(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s, "
    r"(\d+) conversations running(?:; drafts (\d+) of (\d+) kept, DSpark (\d+) of (\d+)\))?")


def parse_window(path: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for line in open(path, errors="replace"):
        for kind, rx in (("piece", RE_PIECE), ("runcost", RE_RUNCOST),
                         ("stream", RE_STREAM), ("round", RE_ROUND),
                         ("request", RE_REQUEST)):
            m = rx.search(line)
            if not m:
                continue
            ev = dict(zip((f"g{i}" for i in range(1, len(m.groups()) + 1)), m.groups()))
            ev["line"] = line
            if kind == "round":
                rid = RE_RID.search(line)
                if rid is None:
                    break
                ev["rid"] = int(rid.group(1))
                ev["state"] = rid.group(2)
            elif kind in ("piece", "request"):
                ev["rid"] = int(m.group(1))
            events.append((kind, ev))
    return events


def num(s, cast=float, default=0):
    return cast(s) if s not in (None, "") else default


def analyse_rep(events: list[tuple[str, dict]], rid: int) -> dict | None:
    """Pieces of one arriving read plus what the other slot did at each boundary."""
    piece_idx = [i for i, (k, e) in enumerate(events) if k == "piece" and e["rid"] == rid]
    if len(piece_idx) < 2:
        return None
    summary_idx = next((i for i, (k, e) in enumerate(events)
                       if k == "request" and e["rid"] == rid), len(events))
    # the run's runcost/stream lines, matched to pieces from the tail backwards
    runs = [i for i, (k, e) in enumerate(events) if k == "runcost" and i < summary_idx]
    streams = [i for i, (k, e) in enumerate(events) if k == "stream" and i < summary_idx]
    n = len(piece_idx)
    run_sel = runs[-n:] if len(runs) >= n else [None] * (n - len(runs)) + runs
    stream_sel = streams[-n:] if len(streams) >= n else [None] * (n - len(streams)) + streams
    # sanity: a piece's runcost/stream line carries that piece's own row count
    widths, seen = [], 0
    for pi in piece_idx:
        total = int(events[pi][1]["g2"])
        widths.append(total - seen)
        seen = total
    for i, (sel, name) in enumerate(((run_sel, "runcost"), (stream_sel, "stream"))):
        got = sel[i]
        if got is not None and int(events[got][1]["g1"]) != widths[i]:
            raise SystemExit(f"piece {i+1} ({name}): {events[got][1]['g1']} rows"
                             f" vs read turn {widths[i]}")
    # decode rounds of other slots, bucketed by the boundary they follow
    others: dict[int, list[dict]] = {}
    after_read: dict[int, list[dict]] = {}
    bounds = piece_idx + [summary_idx]
    for bi in range(len(bounds) - 1):
        lo, hi = bounds[bi], bounds[bi + 1]
        for i in range(lo, hi):
            k, e = events[i]
            if k != "round" or e["rid"] == rid:
                continue
            line = dict(boundary=bi + 1, rid=e["rid"], kind=e["g1"],
                        tokens=int(e["g2"]), stepped=int(e["g3"]),
                        piece_gap_ms=float(e["g10"]),
                        rounds=int(e["g4"]), due=int(e["g5"]), reading=int(e["g6"]),
                        waiting=int(e["g7"]), answering=int(e["g8"]),
                        rounds_ms=float(e["g9"]), turn_ms=float(e["g11"]))
            others.setdefault(e["rid"], []).append(line)
    summary = events[summary_idx][1]
    gen_after = [e for k, e in events[summary_idx:] if k == "round"]

    rows = []
    prev_total = 0
    for i, pi in enumerate(piece_idx):
        _, pe = events[pi]
        total, wall = int(pe["g2"]), float(pe["g4"])
        width = total - prev_total
        prev_total = total
        rc = events[run_sel[i]][1] if run_sel[i] else {}
        st = events[stream_sel[i]][1] if stream_sel[i] else {}
        gb = num(st.get("g5")) + num(st.get("g7")) + num(st.get("g9"))
        exp = num(st.get("g3"), int)
        bo = [l for l in sum(others.values(), []) if l["boundary"] == i + 1]
        ro = [l for l in bo if l["kind"] == "round"]
        rows.append(dict(
            piece=i + 1, rows=width, cum=total, wall_ms=wall,
            devices_ms=num(rc.get("g5"), int) or None,
            before_lend_ms=num(rc.get("g4"), int),
            room_back_ms=num(rc.get("g6"), int),
            room_kept="its room was kept" in rc.get("line", ""),
            experts=int(exp), gb=round(gb, 2),
            experts_per_token=round(exp / width, 3) if width else None,
            mb_per_token=round(1024 * gb / width, 2) if width else None,
            lane_gbs=round(gb / (wall / 1000), 2) if wall else None,
            likely=num(st.get("g10"), int), unpicked=num(st.get("g11"), int),
            boundary_turns=len(bo), boundary_rounds=len(ro),
            boundary_tokens=sum(l["tokens"] for l in ro),
            boundary_round_ms=round(sum(l["turn_ms"] for l in ro), 1),
            boundary_idle_ms=round(sum(l["piece_gap_ms"] for l in bo
                                       if l["kind"] == "piece"), 1),
        ))
    return dict(rows=rows, summary=summary, others=others,
                catchup_rounds=sum(1 for e in gen_after if e.get("rid") != rid))


def summarise(d: str, label: str, n_exp_layer: int, stream_layers: int) -> dict:
    tags = sorted(os.path.basename(p)[len("engine-window-"):-len(".log")]
                  for p in glob.glob(os.path.join(d, "engine-window-*.log")))
    clock = [json.loads(l) for l in open(os.path.join(d, "tokens-clock.jsonl"))
             if l.strip()] if os.path.exists(os.path.join(d, "tokens-clock.jsonl")) else []
    samples = [json.loads(l) for l in open(os.path.join(d, "samples.jsonl"))
               if l.strip()] if os.path.exists(os.path.join(d, "samples.jsonl")) else []
    res = {"label": label, "dir": d, "geometry": dict(experts_per_layer=n_exp_layer,
             stream_layers=stream_layers, ceiling_pairs=stream_layers * n_exp_layer),
           "reps": []}
    avg_bytes = None
    for tag in tags:
        events = parse_window(os.path.join(d, f"engine-window-{tag}.log"))
        arrive_rid = next((e["rid"] for k, e in events if k == "piece"), None)
        if arrive_rid is None:
            continue
        a = analyse_rep(events, arrive_rid)
        if a is None:
            continue
        rows, sm = a["rows"], a["summary"]
        prompt = int(sm["g2"])
        gb_total = sum(r["gb"] for r in rows)
        exp_total = sum(r["experts"] for r in rows)
        wall_total = sum(r["wall_ms"] for r in rows)
        if exp_total:
            avg_bytes = gb_total * 1e9 / exp_total
        ceiling = stream_layers * n_exp_layer
        first = rows[0]["experts"]
        later = sum(r["experts"] for r in rows[1:])
        repeat_items = max(0, later - max(0, ceiling - first))
        # boundaries: what the other slot committed vs what its client saw
        bnd = [r for r in rows[:-1]]
        other_rid = min(a["others"]) if a["others"] else None
        committed = {r["piece"]: (r["boundary_rounds"], r["boundary_tokens"]) for r in bnd}
        dtag, atag = f"{tag}.decode", f"{tag}.arrive"
        dcl = next((c for c in clock if c.get("tag") == dtag), None)
        acl = next((c for c in clock if c.get("tag") == atag), None)
        shift = (dcl["t0"] - acl["t0"]) * 1000 if (dcl and acl) else 0.0
        gaps = []
        if dcl:
            arr = dcl.get("arrivals_ms") or []
            gaps = [dict(tok=i, gap=arr[i] - arr[i - 1], at=arr[i - 1])
                    for i in range(1, len(arr))]
        # a delivery burst = tokens arriving within 5 ms of each other
        bursts = []
        if dcl:
            arr = dcl.get("arrivals_ms") or []
            size = 1
            for prev, t in zip(arr, arr[1:]):
                if t - prev <= 5.0:
                    size += 1
                else:
                    bursts.append(size)
                    size = 1
            if arr:
                bursts.append(size)
        worst = []
        for g in sorted(gaps, key=lambda x: -x["gap"])[:4]:
            start = g["at"] + shift
            acc, covers = 0.0, []
            for r in rows:
                if acc - 250 <= start <= acc + r["wall_ms"] + 250:
                    covers.append(r["piece"])
                acc += r["wall_ms"]
            worst.append(dict(tok=g["tok"], gap_ms=round(g["gap"], 1),
                              offset_in_read_ms=round(start, 1), covers_pieces=covers))
        res["reps"].append(dict(
            tag=tag, arrive_rid=arrive_rid, other_rid=other_rid,
            prompt_tokens=prompt, reused=int(sm["g3"]), read_ms=int(sm["g5"]),
            prefill_tps=float(sm["g6"]), gen=int(sm["g7"]), decode_tps=float(sm["g9"]),
            dspark=[int(sm["g13"]), int(sm["g14"])] if sm.get("g13") else None,
            sum_piece_wall_ms=round(wall_total, 1),
            completion_gap_ms=round(int(sm["g5"]) - wall_total, 1),
            gb_total=round(gb_total, 2),
            mb_per_token=round(1024 * gb_total / prompt, 2),
            lane_gbs=round(gb_total / (wall_total / 1000), 2),
            experts_total=exp_total,
            full_piece_items=[r["experts"] for r in rows[:-1]],
            last_piece=dict(rows=rows[-1]["rows"], experts=rows[-1]["experts"],
                            experts_per_token=rows[-1]["experts_per_token"],
                            wall_ms=rows[-1]["wall_ms"], gb=rows[-1]["gb"]),
            repeat_bound=dict(items_after_first=later, repeat_items=repeat_items,
                              share_of_read=round(repeat_items / exp_total, 3) if exp_total else None),
            committed_per_boundary=committed,
            boundaries=len(bnd),
            other_slot_rounds_during_read=sum(v[0] for v in committed.values()),
            other_slot_tokens_during_read=sum(v[1] for v in committed.values()),
            other_slot_idle_ms_during_read=sum(r["boundary_idle_ms"] for r in rows[:-1]),
            catchup_rounds_after_read=a["catchup_rounds"],
            client_max_gap_ms=round(max((g["gap"] for g in gaps), default=0.0), 1),
            client_p95_gap_ms=round(statistics.quantiles([g["gap"] for g in gaps], n=20)[-1], 1)
            if len(gaps) > 5 else None,
            client_delivery_burst_sizes=sorted(set(bursts)),
            client_worst_gaps=worst,
            arrive_ttft_ms=round(acl["arrivals_ms"][0], 1) if (acl and acl.get("arrivals_ms")) else None,
            table=rows,
        ))
    if samples:
        res["memory"] = dict(
            min_free_vram_card1_mib=round(min(s["card1:discrete:vram_free_mib"] for s in samples), 1),
            min_free_vram_card2_mib=round(min(s["card2:discrete:vram_free_mib"] for s in samples), 1),
            min_memavailable_gib=round(min(s["memavailable_gib"] for s in samples), 2),
            max_gtt_card2_gib=round(max(s["card2:discrete:gtt_gib"] for s in samples), 2),
            max_engine_rss_gib=round(max(s["engine_rss_gib"] for s in samples), 2),
            memavailable_at_exit_gib=round(samples[-1]["memavailable_gib"], 2))
    res["avg_streamed_expert_bytes"] = avg_bytes
    return res


def report(res: dict) -> None:
    g = res["geometry"]
    print(f"\n# {res['label']}  ({res['dir']})")
    if res.get("avg_streamed_expert_bytes"):
        print(f"avg streamed expert {res['avg_streamed_expert_bytes']/1e6:.2f} MB;"
              f" distinct-pair ceiling {g['ceiling_pairs']}"
              f" ({g['stream_layers']} streaming layers x {g['experts_per_layer']})")
    if res.get("memory"):
        m = res["memory"]
        print(f"memory: min free VRAM {m['min_free_vram_card1_mib']} / {m['min_free_vram_card2_mib']} MiB"
              f"; min MemAvailable {m['min_memavailable_gib']} GiB"
              f"; max GTT(card2) {m['max_gtt_card2_gib']} GiB"
              f"; max engine RSS {m['max_engine_rss_gib']} GiB"
              f"; MemAvailable at exit {m['memavailable_at_exit_gib']} GiB")
    for r in res["reps"]:
        print(f"\n## {r['tag']}  arriving rid={r['arrive_rid']}, decoding rid={r['other_rid']}"
              f"  prompt {r['prompt_tokens']} (reused {r['reused']})"
              f"  prefill {r['prefill_tps']} tok/s  DSpark {r['dspark']}")
        print("| piece | rows | wall ms | experts | exp/tok | MB/tok | GB | lane GB/s | decoding slot after this piece: rounds (tokens, ms) |")
        print("|---:|---:|---:|---:|---:|---:|---:|---:|:--|")
        for t in r["table"]:
            print(f"| {t['piece']} | {t['rows']} | {t['wall_ms']:.0f} | {t['experts']} |"
                  f" {t['experts_per_token']} | {t['mb_per_token']} | {t['gb']} | {t['lane_gbs']} |"
                  f" {t['boundary_rounds']} ({t['boundary_tokens']} tok,"
                  f" {t['boundary_round_ms']} ms) |")
        rb = r["repeat_bound"]
        lp = r["last_piece"]
        print(f"- read {r['sum_piece_wall_ms']} ms of pieces vs engine {r['read_ms']} ms"
              f" -> completion gap {r['completion_gap_ms']} ms;"
              f" {r['gb_total']} GB at {r['lane_gbs']} GB/s = {r['mb_per_token']} MB/token")
        print(f"- last piece: {lp['rows']} rows, {lp['experts']} experts"
              f" ({lp['experts_per_token']} exp/token) in {lp['wall_ms']:.0f} ms, {lp['gb']} GB;"
              f" full pieces {r['full_piece_items']}")
        print(f"- provable repeats: >= {rb['repeat_items']} of {r['experts_total']} items"
              f" ({100*(rb['share_of_read'] or 0):.0f}% of the read's bytes)")
        print(f"- other slot during the read: {r['other_slot_rounds_during_read']} rounds /"
              f" {r['other_slot_tokens_during_read']} tokens committed at"
              f" {r['boundaries']} boundaries; {r['catchup_rounds_after_read']} rounds after it ended")
        print(f"- its client: max gap {r['client_max_gap_ms']} ms, p95 {r['client_p95_gap_ms']} ms,"
              f" idle {r['other_slot_idle_ms_during_read']:.0f} ms engine-side;"
              f" delivery bursts {json.dumps(r['client_delivery_burst_sizes'])};"
              f" worst gaps {json.dumps(r['client_worst_gaps'][:2])}")
        print(f"- arriving slot client ttft {r['arrive_ttft_ms']} ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--label")
    ap.add_argument("--n-experts-per-layer", type=int, default=384,
                    help="15744 experts over 41 layers, as placed in Phase 9B")
    ap.add_argument("--stream-layers", type=int, default=40,
                    help="layers that stream CPU-lane experts (engine banner)")
    ap.add_argument("--json")
    a = ap.parse_args()
    res = summarise(a.dir, a.label or os.path.basename(a.dir.rstrip("/")),
                    a.n_experts_per_layer, a.stream_layers)
    report(res)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)
