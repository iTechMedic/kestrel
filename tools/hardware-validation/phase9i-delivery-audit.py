#!/usr/bin/env python3
"""Phase 9I: how long does a token spend between the engine and the client, and who is holding it?

Everything here is read from a start's own evidence; nothing is measured that the run did not already record.

  `9hA T <epoch> <rid> <token>`   the pump thread put this request's token line on its queue (KESTREL_SSE_TRACE=1,
                                  docs/.../raw/phase9h-a-scheduling/front-end-sse-trace.patch) - the engine is done
                                  with it here, and the server has it
  `9hA W <epoch> <chatcmpl-id>`   this request's chunk was written and flushed to the client
  `tokens-clock.jsonl`            the client's own stamp on every token it read
  `probes.jsonl`                  what each request got: reasoning characters, answer, TTFT, walls

A client-visible silence between two of its tokens splits three ways, and the two boundaries are inside the server:

    total gap  =  engine's part   (T[n+1] - W[n])   the engine said nothing of this request
                + server's part   (W[n+1] - T[n+1]) the server had the token and had not written it
                + the wire        (client stamp - W) measured separately: it was under 1 ms everywhere

Modes
  hold     could the #1392 re-close hold have been involved at all (its first token is a reasoning close)
  lag      engine -> queue -> wire -> client, per request: median, p95, worst, and where the worst ones sit
  gaps     the client's worst gaps, with the engine's part and the server's part of each
  guard    replay serve/loop_guard.py over the recorded token ids: the tokens it holds are the tokens that arrived late
  pieces   the per-piece fixed cost of a chunked prefill, fitted over Phase 9F's three arms

Examples
  python3 phase9i-delivery-audit.py hold --run docs/.../raw/phase9h-a-scheduling/C-3
  python3 phase9i-delivery-audit.py lag  --run .../C-3
  python3 phase9i-delivery-audit.py gaps --run .../C-3
  python3 phase9i-delivery-audit.py guard --run .../C-3
  python3 phase9i-delivery-audit.py pieces --table docs/.../raw/phase9f-prefill-chunk/table-pause-clocks.md
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

T_STAMP = re.compile(r"9hA T (\d+\.\d+) (\d+) (\d+)")
W_STAMP = re.compile(r"9hA W (\d+\.\d+) (chatcmpl-\w+)")


def start(path: str) -> Path:
    d = Path(path)
    if not (d / "probes.jsonl").exists():
        raise SystemExit(f"{d} holds no probes.jsonl: name one start directory")
    return d


def probes(d: Path) -> list[dict]:
    return [json.loads(line) for line in (d / "probes.jsonl").read_text(encoding="utf-8").splitlines() if line]


def traced(d: Path) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    """The two stamped moments, per rid and per completion id, in the order they happened."""
    t: dict[str, list[float]] = {}
    w: dict[str, list[float]] = {}
    for line in (d / "server.log").read_text(encoding="utf-8", errors="replace").splitlines():
        m = T_STAMP.match(line)
        if m:
            t.setdefault(m.group(2), []).append(float(m.group(1)))
            continue
        m = W_STAMP.match(line)
        if m:
            w.setdefault(m.group(2), []).append(float(m.group(1)))
    return t, w


def paired(d: Path) -> list[tuple[dict, list[float], list[float]]]:
    """Each streamed request with its T series and its W series: rids and completion ids are paired on the number of
    tokens the request answered with, and only used when both sides counted that number (so no chunk can be missing
    and the two series line up token for token)."""
    t, w = traced(d)
    rids = sorted(t, key=lambda r: t[r][0])
    ids = sorted(w, key=lambda c: w[c][0])
    out = []
    for probe in probes(d):
        want = probe["completion_tokens"]
        i = [k for k, r in enumerate(rids) if len(t[r]) == want]
        j = [k for k, c in enumerate(ids) if len(w[c]) == want]
        if not i or not j or want < 20:
            continue
        out.append((probe, t[rids[i[0]]], w[ids[j[0]]]))
    return out


def clock(d: Path, tag: str, t_ref: float) -> list[float] | None:
    """The client's stamps for one request, as absolute seconds."""
    for line in (d / "tokens-clock.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["tag"] == tag and abs(row["t0"] - t_ref) < 5.0:
            return [row["t0"] + ms / 1000.0 for ms in row["arrivals_ms"]]
    return None


def rows_of(table: Path, label: str) -> list[str]:
    """One row of Phase 9F's comparison table, without its label."""
    line = next(l for l in table.read_text(encoding="utf-8").splitlines() if l.startswith("|") and label in l)
    return [c.strip() for c in line.strip().strip("|").split("|")][1:]


def pieces(table: Path) -> None:
    arms = [(float(p), float(s) / 1000.0) for p, s in zip(rows_of(table, "pieces fed"),
                                                          rows_of(table, "prefill ms summed")) if p and s]
    tokens = max(float(p) for p in rows_of(table, "arriving prompt") if p)      # one prompt, the same in every arm
    (pA, tA), (pB, tB) = arms[-1], arms[-2]                                     # the two chunked arms: 3, 6
    fixed = (tB - tA) / (pB - pA)
    per_token = (tA - pA * fixed) / tokens
    print(f"arms {arms} at {tokens:.0f} tokens; the fit uses the two chunked arms\n")
    print("| pieces fed | summed prefill wall (s) | this fit says |")
    print("|---|---|---|")
    for p, t in arms:
        print(f"| {p:.0f} | {t:.2f} | {p * fixed + tokens * per_token:.2f} |")
    step = tokens / pB        # the arm with fewer pieces feeds the bigger piece: 24 008 / 3 = 8 003 tokens
    print(f"\nat the {pB:.0f}-piece arm's piece size ({step:.0f} tokens): {fixed:.2f} s of work a piece does whatever "
          f"its size, plus {step * per_token:.2f} s of tokens ({1 / per_token:,.0f} tok/s with the other slot "
          f"decoding) - the fixed part is {fixed / (fixed + step * per_token) * 100:.0f}% of that piece's wall")


def guard(run: Path) -> None:
    """Replay the loop guard (serve/loop_guard.py, the production module) over the token ids this start recorded, set
    beside the measured delivery lags. It holds back the answer's tail that could still turn out to be a loop's
    repeats, and a held token is settled by further tokens arriving: that is what the server's share of a client's
    silence turns out to be (Phase 9I §3), and MAYA_LOOP_HOLD_MAX bounds it."""
    import importlib.util
    src = Path(__file__).resolve().parents[2] / "serve" / "loop_guard.py"
    spec = importlib.util.spec_from_file_location("loop_guard", src)
    lg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lg)
    ids: dict[str, list[int]] = {}
    t_of: dict[str, list[float]] = {}
    w_of: dict[str, list[float]] = {}
    for line in (run / "server.log").read_text(encoding="utf-8", errors="replace").splitlines():
        m = T_STAMP.match(line)
        if m:
            ids.setdefault(m.group(2), []).append(int(m.group(3)))
            t_of.setdefault(m.group(2), []).append(float(m.group(1)))
            continue
        m = W_STAMP.match(line)
        if m:
            w_of.setdefault(m.group(2), []).append(float(m.group(1)))
    for probe in probes(run):
        want = probe["completion_tokens"]
        ri = [r for r in ids if len(ids[r]) == want]
        ci = [c for c in w_of if len(w_of[c]) == want]
        if not ri or not ci or want < 20:
            continue
        tok, t, w = ids[ri[0]], t_of[ri[0]], w_of[ci[0]]
        g, held = lg.LoopGuard(think_end=None, in_think=False), []
        for i, tk in enumerate(tok):
            if g.push(tk, i + 1) is not None:
                raise SystemExit(f"{probe['tag']}: the guard cut this answer at token {i}: the two series cannot line up")
            held.append(g.hold)
        lag = [w[i] - t[i] for i in range(want)]
        h = {i for i, k in enumerate(held) if k > 0}
        late = {i for i, s in enumerate(lag) if s > 0.002}
        print(f"{probe['tag']}: {want} tokens; the guard held {len(h)} of them (longest run {max(held)}), cut nothing")
        print(f"  late to the client (over 2 ms): {len(late)}, of which the guard was holding {len(late & h)}; "
              f"late with nothing held: {len(late - h)}")
        print(f"  held and gone within 2 ms (its next token was already there): {len(h - late)}")
        worst = sorted(range(want), key=lambda i: -lag[i])[:5]
        print("  the longest waits: " + ", ".join(f"token {i}: {lag[i] * 1000:,.0f} ms (hold {held[i]})" for i in worst))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("hold", "lag", "gaps", "guard", "pieces"))
    ap.add_argument("--run", help="one start directory (hold, lag, gaps, guard)")
    ap.add_argument("--table", help="Phase 9F's table-pause-clocks.md (pieces)")
    args = ap.parse_args()

    if args.mode == "pieces":
        pieces(Path(args.table or ""))
        return

    d = start(args.run or "")
    if args.mode == "guard":
        guard(d)
        return
    if args.mode == "hold":
        print("| request | reasoning characters | the re-close guard could hold? |")
        print("|---|---|---|")
        for p in probes(d):
            print(f"| {p['tag']} | {p['reasoning_chars']} | {'yes' if p['reasoning_chars'] else 'no: no close happened'} |")
        return

    rows = paired(d)
    if not rows:
        raise SystemExit(f"{d}: no request here carries both the T and the W stamps (KESTREL_SSE_TRACE was not set)")
    if args.mode == "lag":
        print("| request | tokens | queue -> wire: median | p95 | max | wire -> client: median | max |")
        print("|---|---|---|---|---|---|---|")
        for probe, t, w in rows:
            n = min(len(t), len(w))
            lag = sorted((w[i] - t[i]) * 1000 for i in range(n))
            client = clock(d, probe["tag"], t[0])
            net = [(client[i] - w[i]) * 1000 for i in range(min(n, len(client)))] if client else [0.0]
            print(f"| {probe['tag']} | {n} | {statistics.median(lag):.2f} ms | {lag[int(.95 * n)]:.1f} ms | "
                  f"{max(lag):.1f} ms | {statistics.median(net):.2f} ms | {max(net):.1f} ms |")
        for probe, t, w in rows:
            worst = sorted((((w[i] - t[i]) * 1000, i) for i in range(min(len(t), len(w)))), reverse=True)[:4]
            print(f"  {probe['tag']}: longest holds in the server {[(f'{v:.0f} ms', i) for v, i in worst]}")
        return

    print("| request | token pair | the client's silence | the engine's part | the server's part |")
    print("|---|---|---|---|---|")
    total = held = 0.0
    for probe, t, w in rows:
        n = min(len(t), len(w))
        for gap, i in sorted(((w[i + 1] - w[i], i) for i in range(n - 1)), reverse=True)[:4]:
            print(f"| {probe['tag']} | {i} -> {i + 1} | {gap * 1000:.0f} ms | {(t[i + 1] - w[i]) * 1000:.0f} ms | "
                  f"{(w[i + 1] - t[i + 1]) * 1000:.0f} ms |")
        total += sum(w[i + 1] - w[i] for i in range(n - 1))
        held += sum(max(0.0, w[i + 1] - t[i + 1]) for i in range(n - 1))
    print(f"\nall the silences between its own tokens: {total:.2f} s, of which the server held {held:.2f} s "
          f"({held / total * 100:.1f}%)")


if __name__ == "__main__":
    main()
