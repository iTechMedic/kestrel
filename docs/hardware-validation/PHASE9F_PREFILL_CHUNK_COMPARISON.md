# Phase 9F — does a smaller prompt chunk (`--prefill-chunk`, O0) unstick a decoding slot?

Run date 2026-12-19, rig-01 (ROCm 10.1, R9700 gfx1201 + Radeon 8060S gfx1151), `MAYA_GLM_P2P=0`.
Baseline: the Phase 9C/9D two-slot configuration unchanged — `--parallel 2`, ctx 262 144 **per slot**, DSpark on,
bench config `872b79884bc4aa2b` (`~/phase9c/cfg-9c-par2.json`), engine `maya-ds4` HIP `e2e834d0…c4` (not rebuilt,
not modified), `DS4_DRAFT_COST` unset in every arm (9D's verdict), `DS4_BORROW` / `MAYA_DS4_READ_ROUNDS` /
`MAYA_DS4_READ_SHARE` set in no arm. The only thing this phase moves is the prompt chunk asked for at load.

**Verdict in one line.** Chunking works mechanically and it does unfreeze the decoding conversation — inside the other
slot's prefill the decoding slot went from **1 token** (chunk 32 768) to **4–10** (8 192) and **8–15** (4 096) — but
it does not reach the pause target and it pays for the tokens in prompt throughput. The worst pause in a decoding
answer stays at **16.7 s in both arms** (its share of that inside the prefill window is 7.9–8.1 s at 8 192 and
6.0–12.3 s at 4 096, against a ≤ 6 s target), and the same 24 K prompt that reads in 21.7 s at 32 768 takes
**29.6 s (73–76 % retained)** and **40.7 s (53–56 % retained)**, because **every extra piece costs ≈ 3.7 s of wall
time** for reasons this phase did not explain. **Keep chunk 32 768. O0 is not the fix; O2 is still justified, and its
yield point must be cheaper than a piece boundary — the boundary cost alone is above the target.**

---

## 1. What ran

Five engine starts, one chunk value per start (the flag is read at load, so a start is the unit of comparison):

| start | chunk asked | chunk the engine's banner reported | `--prefill-chunk` in `/proc/<pid>/cmdline` | phases run | engine life |
|---|---|---|---|---|---|
| `A-1` | nothing (default) | **32 768** | absent ✓ | solo, conc, 3 × asym | 250 s |
| `B-1` | 8192 | **8192** | `--prefill-chunk 8192` ✓ | solo, conc, 3 × asym | 266 s |
| `C-1` | 4096 | **4096** | `--prefill-chunk 4096` ✓ | solo, conc, 3 × asym | 299 s |
| `B-2` | 8192 | **8192** | ✓ | 3 × asym only | 207 s |
| `C-2` | 4096 | **4096** | ✓ | 3 × asym only | 240 s |

Every start: same binary `e2e834d00ab5c0c4…`, same pack, same tree, `conversations=2`, experts
**2 611 in VRAM + 13 133 in the helper = 15 744 placed**, 3 010–3 012 MiB free at load, `DS4_DRAFT_COST` absent from
the engine environment and from the log (the probe fails an arm that carries it). Nothing was silently ignored: each
arm's banner chunk equals what it asked for, and the piece boundaries the engine then reports (§3) are exactly
`ceil(24 008 / chunk)`.

**The 32 768 control.** `A-1` carries the chunk, prefill-throughput, memory and stability figures for the default, but
not the inter-token clock (§7). Its interruption numbers are therefore taken from **Phase 9D arm A start 2**
(`phase9d-draft-cost-parallel/A-2`): same binary, same bench config, same `--parallel 2` / 262 144 / DSpark-on /
`DS4_DRAFT_COST`-off, same asym workload (24 008-token arriving prompt, 1 000-token decoding budget, 6 s stagger),
clocked at the client. That start is the matched control for the pause column, and it is labelled as a different
session wherever it is quoted.

Workload per start (identical across arms, seeds 9101/9307, temperature 0, `max_tokens` pinned): one conversation
decodes a 1 000-token answer, and 6 s into its decode a *second* conversation submits a fresh ~24 K-token document
(size-built per repeat to hit the target, and every arriving prompt was verified `cached=0` — no prefix reuse: the
engine read 24 000/24 014/24 010 tokens each time, reusing none). Three matched repetitions per arm.

Engine runtime: **1 262 s ≈ 21.0 min** across the five starts — 1 min over the 20-minute ceiling, and the overrun is
exactly the discarded `A-1` clock (§7). No full 256 K prompt was rerun; no phase was retried.

## 2. The pause and the price

Rates are means of the three repetitions; the pause is the longest gap between two of the decoding conversation's own
answer tokens, measured at the client from the SSE arrival stamps.

| | **32 768** (control, 9D start) | **8 192** (`B-2`) | **4 096** (`C-2`) | target |
|---|---|---|---|---|
| pieces the 24 008-token prompt is read in | 1 | 3 | 6 | – |
| arriving prompt TTFT (≈ its whole prefill) | 21.7 s | 29.6 s | 40.7 s | – |
| wall prefill throughput | **1 109 tok/s** | **811 tok/s** | **591 tok/s** | – |
| …retained vs the 32 768 control | 100 % | **73–76 %** | **53–56 %** | ≥ 80 % (prefer ≥ 90) |
| longest pause in the decoding answer, per repetition | 22.8 / 21.0 / 21.2 s | 16.7 / 13.5 / 13.4 s | 12.3 / 11.6 / 16.7 s | ≤ 6 s |
| longest pause, worst repetition | **22.8 s** | **16.7 s** | **16.7 s** | ≤ 6 s |
| …restricted to inside the prefill window | not quotable (1 token in it) | 8.1 / 7.9 s (rep 1: 4 tokens, below the 5-gap rule) | 12.3 / 11.5 / 6.0 s | – |
| decode tokens produced *inside* the prefill | 1 / 1 / 1 | 4 / 10 / 8 | 8 / 15 / 13 | – |
| decoding slot rate (whole answer) | 24.8 tok/s | 20.7 tok/s | 16.9 tok/s | – |
| whole exchange, both conversations, wall | 39.7–41.5 s | 47.7–50.5 s | 58.4–61.4 s | – |
| p95 of all inter-token gaps (decoding slot) | 64.9 ms | 63.9–65.0 ms | 65.0–65.4 ms | – |

Against the same-session control `A-1` (1 060 tok/s, its own three reps) the retention is 76 % and 56 %; against the
clocked 9D control (1 109 tok/s) it is 73 % and 53 %. Either way both arms miss the ≥ 80 % floor.

Two things in that table matter more than the averages. First, the pause does **not** shrink in proportion to the
chunk: halving 8 192 → 4 096 cut the in-window pause 8.1 → 6.0 s but left the worst whole-answer pause exactly where
it was, 16.7 s, because the stall simply moved elsewhere in the answer. Second, one repetition at 4 096 did reach
5.97 s, so the mechanism *can* deliver near the target — it just does not do so reliably (§3).

The matched two-decode round (solo/concurrent phases, `A-1`/`B-1`/`C-1` only, since the clocked re-runs skipped them)
is flat across the arms — per-slot 37.6/31.4, 37.2/30.6, 35.9/30.3 tok/s, aggregate over the request wall
52.2 / 51.0 / 57.9 tok/s — so chunk size does not disturb the case where both conversations are already decoding.
Solo single-conversation decode was 55.5 / 54.1 / 46.3 tok/s; the low third figure is one start whose solo prompt
read at 144 tok/s instead of 31.6, i.e. a cold/warm expert-streaming difference, not a chunk effect (§8, untested).

## 3. Why the pause has a floor: piece walls, and a yield that is not owed

The engine's own read profiler (`MAYA_DS4_READ_PROF=1`, one stderr line per read turn, set in all five starts and
verified in `/proc/<pid>/environ`) printed the wall time of every piece:

| arm | piece walls, one repetition | pieces | piece-sum |
|---|---|---|---|
| `A-1` 32 768 | 25 327 / 21 573 / 21 381 ms (the whole prompt, once) | 1 | 22.76 s |
| `B-1` 8 192 | 9 455 + 8 362 + 13 882 · 8 144 + 8 024 + 13 625 · 7 977 + 7 971 + 13 470 ms | 3 | 30.30 s |
| `C-1` 4 096 | 6 767 + 5 708 + 5 966 + 5 794 + 5 796 + 11 720 ms (and two near-identical repeats) | 6 | 41.00 s |

Three measured consequences:

1. **A boundary costs ≈ 3.7 s.** The same 24 008 tokens take 22.76 s read as one piece, 30.30 s as three
   (+7.54 s over 2 extra boundaries = 3.77 s each) and 41.00 s as six (+18.24 s over 5 = 3.65 s each). Per-piece
   rates confirm it is a fixed cost and not a throughput change: the *first* 8 192 tokens still read at ~930 tok/s,
   close to the one-piece run's 1 055 tok/s, and then each further boundary adds its ~3.7 s.
   **Measured; the mechanism is not** — the phase did not profile where those seconds go, and 9E's audit does not
   predict a cost this large for a piece seam.
2. **The pause floor is a piece wall, so small chunks stop helping.** The decoding conversation can only move where
   the reader yields, and the last piece is a wall no matter how finely the front is cut: 13.3–13.9 s at 8 192
   (7 616 tokens at the deepest context read at ~560 tok/s) and 11.0–11.7 s at 4 096 (3 520–3 534 tokens,
   ~310 tok/s). Extrapolating the measured 3.7 s/boundary, a chunk that would put *every* piece under 6 s for a
   24 K prompt costs 63 s of prefill (36 % retained) at 2 048 tokens and 107 s (21 %) at 1 024 — and the last piece
   would still be ~7–10 s, because the ~3.7 s boundary sits inside it. **O0 cannot reach a ≤ 6 s pause, let alone
   9E's < 1 s goal.**
3. **A piece boundary is not an owed decode point.** `C-2` repetition 1 paused 12.31 s inside a window whose longest
   single piece was 11.59 s, and `B-2` repetition 1's 16.74 s is longer than its worst piece (13.56 s): in some
   repetitions the reading conversation took the device back at the seam and the decoding one waited through two
   pieces. That is 9E §1's scheduling finding measured from the other side — yielding happens *between* read turns,
   and nothing forces the turn that follows to be the other conversation's. Chunking also **moves** the stall without
   removing it: the worst whole-answer pause at 4 096 (16.71 s, repetition 3) fell *after* the prefill window closed,
   while the arriving conversation was sampling its own answer — a second starvation source this phase did not
   isolate.

## 4. Correctness, memory, stability

* Retrieval: all three needles (≈ 1 %, 50 %, 98 % of the 24 K document) were returned by the arriving conversation in
  **every repetition of every arm** (3/3 hits, `truncated=0`, `finish=stop` on a 64-token budget).
* The arriving conversation's answers are **byte-identical across all six starts** — `40701c0f…`, `cf65980f…`,
  `a76d5cc2…` for repetitions 1/2/3 — so chunk size is not visible in the long-prompt answer.
* Memory floors (0.5 s sampling, all arms): free VRAM on the R9700 never below **2 601–2 607 MiB** (stop limit
  2 048), host `MemAvailable` never below **16.3–19.5 GiB** (stop limit 8 GiB), engine RSS 5.5–7.3 GiB, no watch
  breach, no guard firing, `oom=0`, `truncation=0`, `slow=0`, 5 baseline expert-`fallback` log lines as in 9C/9D.
  `MemAvailable` after each engine exited: 21.6–25.3 GiB (the rig's post-campaign resting level; the GTT/GPU page
  pool of ~88 GiB is still retained, exactly as recorded in 9C/9D — no new leak signature).
* Expert placement identical in all five starts (2 611 VRAM / 13 133 helper / 15 744 total).
* Chunking did not buy stability and did not cost it either: no GPU fault, reset or OOM in any arm.

**One answer-reproducibility finding, reported separately from the capacity results.** The *decoding* conversation's
1 000-token answer (temperature 0, same 209-token prompt, same start-to-start) was **not** byte-identical across
starts: `A-1` → `4d41d194…`, `B-1` → `e110fa86…`, while `C-1`, `B-2`, `C-2` and 9D's `A-2` all → `ecfc565d…`.
It is **not** a chunk-size effect — three different chunk settings share that one byte string, and `B-1` (8 192)
differs from `B-2` (8 192). It is start-to-start divergence at a near-tie, first visible at character 105, with all
variants equally correct-looking prose. 9D's cross-arm claim ("13 answers byte for byte the same") held for the two
starts it compared; with six starts in this workload the rate is 4/6. Inference, untested: the mixed
prefill+decode round composition changes with interleaving timing, and greedy verification is sensitive to that
batch shape. This is a caveat on future A/B work at this workload, not a reason to prefer any arm here.

## 5. Against the campaign's decision targets

| target | 8 192 | 4 096 |
|---|---|---|
| longest decode interruption ≤ 6 s | **missed** (13.4 / 13.5 / 16.7 s; inside the window 7.9–8.1 s) | **missed** (11.6 / 12.3 / 16.7 s; best in-window rep 5.97 s) |
| ≥ 80 % of baseline prefill throughput | **missed** (73–76 %) | **missed** (53–56 %) |
| ≥ 90 % preferred | missed | missed |
| no correctness regression | pass on needles/truncation; see the §4 reproducibility note | same |
| no memory regression, no GPU fault | pass | pass |

Neither configuration qualifies. `DS4_*` read-sharing controls were not touched, and the smaller chunks were reached
only through the load-time chunk flag, so no other scheduling variable moved.

## 6. Is O2 still justified? What these numbers change about its design

Yes — and 9F is the argument for it rather than against. O0 moves the pause floor from *one whole prompt* to *one
piece*, and the piece wall is where it stops: 13.5 s of the 16.7 s worst case at 8 192 is a single final piece, and
the seam that would let the decoder in costs ~3.7 s of prefill work. Buying responsiveness with seams is
uneconomic at 3.7 s each, and a mechanism that pauses under 6 s needs seams finer than any chunk that keeps the
prefill under 36 % slowdown. **What remains is 9E's O2: yield inside the read run, not between pieces.**

Three constraints this phase adds to that design:

1. **Profile the ~3.7 s seam before building on it** (½ day, one start, `MAYA_DS4_READ_PROF` plus a timer around the
   per-turn bookkeeping). If the cost is per *read turn* (9E noted each turn does its own VRAM query and expert-cache
   pass), then an O2 yield placed at turn ends inherits 3.7 s per yield and is dead on arrival; the yield must be
   inside the token loop, at a slice granularity whose cost is measured in milliseconds. If the cost turns out to be
   per *piece*, then O2's slices need a cheap re-entry that a piece boundary today does not have.
2. **The yield must be an obligation, not an opportunity.** 9F measured pauses longer than any piece: a seam lets
   the reader resume immediately, so O2 needs a fairness term (decode-conversation-waiting ⇒ next slice after the
   current one, or a bounded per-slice budget) rather than "the loop happens to return here".
3. **Aggregate throughput is the binding constraint, not the pause.** Both arms kept the two-decode round unchanged
   (§2) but lost 24–47 % of prompt throughput. 9E's ≥ 90 % retention target is plausible only if the yield costs a
   device sync and nothing else — that is an inference to be measured first, in the same profiling step.

Targets, restated on this evidence: the ≤ 6 s / ≥ 80 % pair is **not** reachable by configuration on this binary; it
needs O2's code change. 9E's < 1 s / ≥ 90 % pair is reachable in principle only if the yield seam costs ≲ 50–100 ms,
which 9F neither confirms nor refutes. Keep `--prefill-chunk` at 32 768 in the default configuration; do **not** ship
8 192 or 4 096 as a "responsiveness" setting: the honest description of the measured trade is a third to a half of
prompt throughput bought for a worst-case pause that stays 2–3 × above the target.

Estimated effort is unchanged from 9E (2–4 days for opt-in O2), **plus** the half-day seam profile above, which should
run first because it can invalidate the placement of the yield inside O2.

## 7. What went wrong in the harness, and what was done about it

* **`MAYA_DS4_READ_PROF=1`** went into all five starts' engine environments; the proof it reached the engine process
  is the profiler's own lines in each `engine.log` (the summary's `read_prof_env` field only records what was asked
  for). It is logging only — one stderr line per read turn with that turn's tokens and milliseconds — and it is
  identical in all three arms, so it cannot explain a difference between them.
* **Lost clocks in the first three starts.** The per-token clock is written under the request's *tag*
  (`phase9f-chunksweep.py:66`) — the keying 9D chose after ident-keying let one request overwrite another's clock —
  but `settle()` still gated on `r["_tid"] in RUN` (`:563`) and `itl_stats` looked up `RUN.get(rec["_tid"])` (`:113`).
  With tag-keyed rows neither matched, so `A-1`, `B-1`, `C-1` recorded `itl=None` for the decoding conversation and the
  probe correctly failed those arms rather than inventing a pause ("the decoding slot has no token clock at all").
  Both lookups now accept the tag (`RUN.get(rec.get("tag")) or RUN.get(rec.get("_tid"))`, and the same test in the
  gate), which is what `B-2`/`C-2` ran with. The chunk, memory, stability, retrieval and answer-hash columns of those
  three starts are unaffected and are used; only their pause column is empty, and 9D `A-2` stands in for the control.
* **One-shot start directories did their job.** The re-run of arm A pointed at the existing `A-1`; the runner refused
  to write a second engine's answers into it and exited in the same second, leaving the earlier evidence intact — so
  the discarded control is still on disk and nothing was overwritten.
* **Two harness flags added**, both measurement-only and used here: `MAYA_DS4_READ_PROF=1` injected into the arm's
  engine environment (one stderr line per read turn with its token count and wall time — the direct proof of what
  piece size each arm really used), and `--skip-solo` / `--skip-conc`, which kept the clocked re-runs inside the
  engine budget. `--skip-conc`/`--skip-solo` do not perturb the asym workload: `B-2`'s and `C-2`'s arriving answers
  are byte-identical to the full-phase starts'.
* **Runtime accounting**: 1 262 s of engine life over five starts vs the 20-minute ceiling; the 250 s of `A-1` is the
  overrun.

## 8. Untested / out of scope

* Chunk 2 048, 1 024 and 512: **extrapolated only** from the measured per-boundary cost, never run.
* Chunking at 256 K scale. This phase ran ~24 K prompts, because 9B/9C measured prefill per-token cost to be
  context-independent; a 256 K prompt would put ~8 boundaries' cost (~30 s) on top of a ~4 min prefill, i.e. a
  smaller relative loss and a proportionally larger absolute one. Not measured.
* Single-slot (no second conversation) long-prompt prefill under a small chunk — the per-boundary model says it pays
  the same ~3.7 s per seam, since the cost is not caused by the other conversation, but the phase did not measure a
  solo 24 K prefill. The solo phase here read 209 tokens (one piece in every arm).
* Where the ~3.7 s per seam goes (device sync? plan rebuild? expert-cache re-flow? per-turn VRAM query?).
* Whether the mixed prefill+decode batch shape is what moves the decoding conversation's bytes (§4).
* `DS4_BORROW`, `MAYA_DS4_READ_ROUNDS`, `MAYA_DS4_READ_SHARE`, `DS4_DRAFT_COST`, DSpark off, other drafter settings,
  four slots, EXL3: all fixed or untouched, as instructed.
* Whether an interruption under 6 s would feel responsive to a user: this phase measures the token clock, not
  perception.

## 9. Evidence

Rig: `~/phase9f/evidence/{A-1,B-1,C-1,B-2,C-2}/` — `start-summary.json` (identity, chunk asked/reported, per-piece
walls, per-repetition rows, clock stats, watch floors, log counts, failures), `engine.log` (with the read-turn
profiler lines), `answers/*.txt`, `tokens-clock.jsonl`, `config.json`, `engine-window-*.log`, telemetry `samples/`.
Run logs `~/phase9f/arm-{A,B,C,B2,C2}.log`.

iCloud mirror: `docs/hardware-validation/raw/phase9f-prefill-chunk/` (same six directories, 2.5 MB, plus the five run
logs). The control start's evidence stays where 9D put it:
`docs/hardware-validation/raw/phase9d-draft-cost-parallel/A-2/`.

Harness (this worktree, `tools/hardware-validation/`): `phase9f-chunksweep.py` (probe),
`phase9f-chunksweep.sh` (one chunk per start, `EXTRA=` passthrough), `phase9f-compare.py` (side-by-side table and
target verdicts). Re-run one arm:

```bash
ssh rig-01 'ARM=B IDX=2 EXTRA="--skip-solo --skip-conc" bash ~/phase9b/phase9f-chunksweep.sh'
python3 tools/hardware-validation/phase9f-compare.py \
    --arm A=docs/hardware-validation/raw/phase9d-draft-cost-parallel/A-2 \
    --arm B=docs/hardware-validation/raw/phase9f-prefill-chunk/B-2 \
    --arm C=docs/hardware-validation/raw/phase9f-prefill-chunk/C-2
```

Rig state at close: no engine or front end running, no watcher left, ports 8437–8439 free, `MemAvailable` 21.7 GiB
(the post-campaign resting level of 9C/9D), R9700 `vram_used` 57 MiB. Production configuration, installed binaries,
`~/phase9c/cfg-9c-par2.json` and all earlier evidence are untouched; nothing was committed, pushed or published.
