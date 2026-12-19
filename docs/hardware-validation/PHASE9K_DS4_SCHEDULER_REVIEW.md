# Phase 9K — independent source-level review of the DS4 concurrent prefill/decode scheduler (offline)

Offline phase, as authorised: no engine modification, no build, no hardware run, no SSH, no commits.
Worktree `kestrel-phase8b`, branch `integrate/phase8b-context-guidance`, HEAD `46513732`, uncommitted
9I delivery knobs in `serve/server.py`/`docs/SETTINGS.md` preserved (re-validated here: `Ran 105 tests … OK`).
Every line number below was read out of this pristine tree; every prior-phase number quoted was checked
against the report and, where it mattered, re-derived. `[measured]` = a phase's own instrumented number,
`[source]` = verified in this tree, `[estimate]` = arithmetic on measured constants, clearly labelled.

> **Revision (9L-A preamble).** An independent technical review of this document led to five corrections,
> applied in place: (i) ~4.8 GB/s is the *effective* expert-streaming rate (bytes ÷ piece wall, compute
> and synchronisation included); it does not establish a physical ceiling or path saturation — the
> incompatibility verdict is scoped to the measured configurations and stated assumptions (§0, §6).
> (ii) The O2′ description was incomplete: the installed `set_yield` callback is a hardcoded
> command-arrival lambda (`ds4_main.cpp:2519`); deadline-based yielding needs a new predicate body, not
> merely enabling the existing one (§5, row 4). (iii) Upstream ownership was wrong: `src/ds4/ds4_main.cpp`
> and `src/ds4/ds4_model.cu` both exist in upstream `f8cbd3e0` (v1.2.19) `[source]`; Kestrel's divergence
> is 8 files, +1 444/−209 (`ds4_model.cu` +1 164, `ds4_main.cpp` ±204) — engine-patch merge risk is real
> (§5, §8). (iv) The conservation statement is replaced by the exact per-piece formula, including the
> `kYocoMin` amplification edge, the untested `DS4_YOCO_CONE` path and the `first_mark` term (§3).
> (v) Evidence labels tightened throughout. The KEEP_LEND finding, the scheduler reconstruction, the
> YOCO tail mechanism and the 9J guard-substitution analysis stand unchanged.

## 0. Verdict

**NO-GO for a standalone scheduler patch — scoped to the measured configurations.** Under the measured
setup — chunk 4 096–32 768, cone off, the measured per-piece expert bytes, and the measured *effective*
expert-streaming rate of ~4.8 GB/s (bytes ÷ wall, including compute, synchronisation and borrow-back; a
physical ceiling was never measured) — no measured configuration met silence ≤ 6 s together with ≥ 80 %
prefill retention, and the byte model explains why the measured arms could not (§6). A scheduler change
cannot reduce bytes per run; byte-reducing configurations (`DS4_YOCO_CONE`, `DS4_PROMPT_LIGHT`) are
untested and could change this conclusion — measuring them is 9L-A's job, not this review's.

**GO for the sequenced plan instead** (§7): the config-only steps already half-banked in this tree
(`MAYA_DS4_READ_ROUNDS`, the 9I hold caps) plus the measurements that decide the rest (bandwidth headroom
on the engine's actual memory path; `DS4_PROMPT_LIGHT` viability). The scheduler yield (O2′) becomes GO
**only after** a byte-volume reduction (~2× sustained on the engine's real path, not a synthetic peak) is
demonstrated; as a latency-only lever it costs a third to a half of prompt throughput for ~1–2 s, and at
chunk 4 096 it cannot touch the tail piece at all — the 3 520-row remainder is a single chunk, and a
yield cuts only at a run's chunk boundaries (§5, row 4).

## 1. What was re-verified, and three corrections

Confirmed against source `[source]`: the whole 9G/9H-A scheduler trace (queue_turn, piece_due, read_turn,
round_turn, yield wiring, KEEP_LEND gate, yoco cut, flow paths, loop-guard sites, `_TAGGED`, keep-alive
sites, no `setvbuf`) is accurate to the pristine tree; 9I/9J's delivery findings are consistent with the
code; the uncommitted `LOOP_HOLD_MAX`/`THINK_RECLOSE_WAIT_MS` change is byte-identical by default
(`min(guard.hold, 64) ≡ guard.hold` since `loop_guard.py:282` already caps at `HOLD_MAX=64`).

Corrections this review adds:

1. **`DS4_PROMPT_KEEP_LEND` is dead code in the serve path — the "lend holds between pieces" conclusion
   (9H-A §5, repeated 9H-B §3) is wrong.** The keep fires only at `ds4_model.cu:25109`
   (`took == n && !run_end && whole != nullptr && keep_lend_on() && lend_hold(...)`), and `whole` is
   structurally null for every piece the serve loop feeds: `Model::feed_` calls
   `forward_chunks(..., nullptr, 0, 0, after)` (`ds4_model.cu:28983`; likewise `feed_mark_` 29004,
   `feed_marks_` 29038). The only caller passing a whole plan is `feed_part` (29122), used solely by the
   `--parts-check` test (`ds4_main.cpp:3914`). 9H-A's own §2 table agrees with the source and not with its
   prose: it shows a **room hand-back of 119–268 ms on every piece** — a kept lend prints none — and the
   "2 ms, 0 copies" re-take is simply the cheap re-borrow after each `borrow_end`. 9G §2.3's open question
   ("does the keep hold under two-slot pressure?") is answered from source, no hardware needed: it never
   runs here at all. Consequence: a real but small fix surface (§5.5, ~0.3 s/seam), and 9H-A/9H-B's
   "lend excluded as a cause" conclusion stands anyway (the numbers show the 3.5 s is bytes, not the borrow).
2. **9G's `+5.83 s completion term` is dead** — 9H-A §3 measured the completion path at 1–3 ms; the term
   was the tail piece's own run. The correct model is per-piece bytes ÷ lane rate, with the rate set by
   piece position (§3 below). 9G's `wall = k·3.52 s + n/1758 + 5.83 s` remains a fine *instrument* over
   9F's three arms but must not be used to price new seams (its `F` also silently assumes 4–8 K pieces;
   the byte model predicts `F` grows with run size — untested above 8 192).
3. **The 9H-A §4 holder attribution (`THINK_RECLOSE_HOLD`) was already corrected by 9I** — keep, and note
   the same phase left `MAYA_LOOP_HOLD_MAX=0` **never exercised live**: 9J's R1 ran the guard *off*
   (`MAYA_LOOP_GUARD=0`, per-request field absent, `hold_max=64` on every attestation line), not the knob.

## 2. The scheduler, reconstructed and verified `[source]`

One serve thread runs one event at a time (`evt::Engine`, `ds4_main.cpp:2645-2652`); a turn cannot be
preempted; lines (GEN/STOP) outrank turns and run between them.

| concern | where | what it does |
|---|---|---|
| slot admission (server) | `serve/server.py` FIFO units, `_sliced` 5617+ | `--parallel` units: both conversations hold a place; nothing queues at 2 slots |
| slot selection (engine) | `admit` `ds4_main.cpp:2576-2610` | best idle slot by prefix/restore reuse, else LRU; `seq_rid`, `seq_used` own it |
| read order | `read_line`/`read_bench` 2354-2359, `join_read` 2543, `promote_reads` 2560, `MAYA_DS4_READ_SLOTS` 2384 | round-robin a piece each; bench only matters with ≥ 2 concurrent reads |
| turn choice | `queue_turn` 3110-3135 | piece if `read_line` non-empty **and** `piece_due()`; else a round. Strict alternation piece/round at defaults |
| piece due | `piece_due` 2657-2661; `rounds` reset 3121 | `MAYA_DS4_READ_ROUNDS` (default 1) rounds between pieces; `MAYA_DS4_READ_SHARE` (default off) = time-share variant |
| piece size | `read_piece` 2379 = `prompt_chunk × pipeline_stages × MAYA_DS4_READ_PIECE` (=4096×1×1 in these runs); `feed_unit = max(chunk, max_context)` `ds4_model.cu:29069` | one piece = one `m.feed` = **one run**; the run's internal chunk == the same `chunk`, so a yield has **no internal boundary to cut at** — today's yield granularity equals the piece |
| piece turn | `read_turn` 2516-2534; `prompt_piece` 1926-2085 | `set_yield` installed **only when `alone`** (2519, predicate = a stdin line waiting; call site 3094 `read_turn(*a, alone ? ids : read_piece, alone)`); a yield ends the piece (`if (took < n) break;` 2053) and control returns to `queue_turn` |
| decode turn | `round_turn` 2737-2800 | prints `T` + `fflush` per token; DSpark verify rounds commit 1–5 tokens; Monitor STAT to stdout, dropped by `server.py:1530/1535` `_TAGGED` |
| run execution | `forward_chunks`→`run`, wait loop `ds4_model.cu:25025-25066` | polls workers idle every `DS4_RUN_POLL_MS` (50); **the only mid-run exits are STOP (`cancel`) and `yield_to`**, honoured at the next chunk every device reached (`halt_k`, `kYieldSlack=1` 1391, `fed_n` 25106) |
| expert streaming | `flow_push` 7562-7660, `flow_rest` 7704-7716 | per-run dedup (chunk bounds `b`), resident VRAM tier (2 611), staging layer-cache `c.lc` **within a run only**; helper-pool items: `it.hsrc` copied into staging by io, then DMA (7613-7617); pinned-RAM items DMA in place (7571-7608, `DS4_FLOW_COPY_DMA` is `in_ram`-only); prefetch candidates capped at `c.S + ring_n`, leftovers counted as `it_spec_unused` |
| prompt room borrow | `borrow_begin`/`borrow_end`, `lend_hold` gate 25109 | the prompt run borrows the VRAM expert-slot **tail** (model-global, not per-slot); streamed experts are DMA'd back to host at `borrow_end` (119–268 ms measured `[measured]`), i.e. **evicted at every seam**; `lend_hold` never fires here (§1.1) |
| GPU sync points | run wait loop (50 ms poll); `borrow_end` DMA+sync; `prompt_f16_check` sync (gated); round step waits (28–42 ms) | nothing else blocks; the `/health` canary (1 064 hits, max 6.2 ms `[measured]`) proves the process is idle during silences |
| DSpark | seeded at run end: `seed_drafter` `ds4_model.cu:25241` (`run_end && took==n && !kv_only && !part_run`); verify inside rounds (`observe_cost` `ds4_main.cpp:3082`, `DraftCost` 2882 — `DS4_DRAFT_COST` unset) | no coupling to piece scheduling; a yield/tail split does not touch draft state except that the drafter is seeded only at the read's true end |
| per-slot state | KV/rings/checkpoints per `seq`; `Prompt P` per Act; `bind(seq)` per turn | shared: the borrow (global tail slots), staging ring, expert slot tables, `DraftPolicy` stats, lookup suffix (`lk_owner`) |

**What prevents an eligible decoding slot from progressing** is exactly one thing: the other slot's piece
is one uninterruptible chunk-run occupying the single turn, and `queue_turn` hands the device straight back
to the reader after the single owed round. Nothing is skipped, stuck, buffered, or CPU-starved
(9H-A/9I/9J measured every alternative out). The fix surface is therefore: shorter runs (costs seams),
cheaper seams (bytes), or a mid-run exit that is honoured (the yield hook, wired only to `alone` today).

## 3. The final-piece slowdown: proven mechanism

`plan_chunks` (`ds4_model.cu:24628-24650`) `[source]`:

```
skip = min(n, n + after − keep)      // rows of this run that run KV-only past yoco_layer
keep = yoco_keep = (nl − yoco)·(win − 1) + win = 2668   for V4.1 (nl=40, yoco=20, win=128)
a    = skip ≥ kYocoMin(1024) ? skip : 0                 // a = 0 → EVERY row runs every layer
```

`after` (the read's remaining tokens) is passed by the serve loop at `ds4_main.cpp:2017`
(`m.feed(..., (int)(upto − P.done − n))`). Consequences, all matching measurement `[measured]`:

* **Middle pieces** (`after ≥ keep`): every row is KV-only past layer 20 — no deep-layer experts stream at
  all (`flow_next` skips them, 7719-7726) → 0.91–1.03 experts/token, 5.6–6.8 s.
* **The final piece** (`after = 0`): the last `keep` rows run all 20 deep layers; and because of the
  `kYocoMin` edge, a remainder shorter than `keep + 1024 = 3692` runs **all its rows** full width —
  the measured 3 520-token piece at 2.30 experts/token, 298–304 tok/s, 11.5–11.8 s (`keep ≈ 2 668`,
  taking `win = 128` from the model's sliding window — consistent with both measured behaviours: the
  3 520-row piece uncut at `skip < 1024`, the 4 094-row piece cut).
* **Deep-layer work per piece** `[source]` (cone off — `DS4_YOCO_CONE` is unset in every 9F–9J evidence
  record): a piece runs `n − a` of its rows through the 20 deep layers, with `a = skip` if
  `skip ≥ kYocoMin` else `0`, and `skip = min(n, n + after − keep)` (further lowered by `first_mark − keep`
  when a restore point precedes — the harness's marks sit at the read's end and the measured bytes match
  the formula without that term). A piece wholly before the last `keep` rows (`skip = n`) does zero
  deep-layer work; a piece straddling the keep window contributes `keep − after` rows; a piece containing
  the read's end contributes `min(n, keep)` rows — **except** when its `skip < 1024`, where it contributes
  *all* `n` rows: the `kYocoMin` edge is an amplification of up to +1 023 rows, not conservation (the
  measured 3 520-row tail: all 3 520 rows full width, 2.30 experts/token ✓). Rep 2's full-size 4 094-row
  last piece at 12.04 s confirms the other branch. So the read-wide sum is `keep` plus the edge
  amplification, and **splitting the tail moves deep-layer bytes between pieces and adds a hot-set
  re-stream per extra run; it cannot remove them** — except via the cone: `DS4_YOCO_CONE=1` replaces the
  edge with a per-layer ramp (`cone[il] = skip + (il − yl)(win − 1)`, bypassing `kYocoMin`), which would
  lower the tail's bytes; it needs `yoco_one_gpu()` (unverified for this rig's layer placement) and has
  never been run here — untested. The instruction "do not assume halving the final piece halves its
  latency" remains a theorem of the measured (cone-off) code.
* The lower bound for any single piece containing the keep rows is ≈ deep(keep)/4.8 GB/s ≈ 7 s
  `[estimate: 34.7 GB from 9H-B's byte split]` unless `keep` itself shrinks (§5.6) or the lane speeds up.

So the "≈ 3.7 s per boundary" (`F`) and the tail anomaly are one law: **wall = expert bytes ÷ lane rate**;
bytes per run = the run's routing hot set (re-streamed per run, dedup is per-run), plus deep-layer first
touches for the rows at the read's end. Repeated streaming ≥ 92 % of `F` is proven (9H-B §4 bound);
*which* eviction forces it is now answered for the seam case: `borrow_end` at every piece boundary
physically evicts the tail-slot experts (§2), and the VRAM resident tier (2 611 experts ≈ 19 GB) is far
smaller than the per-piece hot set (3 713–4 384 items ≈ 27–32 GB) `[measured]` — the resident tier is
2 611 experts ≈ 19 GB against 2 606.9 MiB left free at load, which is also why no residency fix fits.

## 4. Methodology review of 9F–9J

**Does disabling the whole loop guard represent setting its hold to zero?** For the measured quantity —
per-token delivery latency of these two streams — **yes, and it is proven, not assumed**: the guard
replays found 0 loops / 0 drops in all four streams, so the guard's only effect was the hold; hold 0
holds nothing; guard-off delivers identically. As a general equivalence, **no**: `MAYA_LOOP_GUARD=0` also
disables detection, penalty and the cut, so a genuinely looping answer under R1 streams forever, while
`MAYA_LOOP_HOLD_MAX=0` still ends/penalises at the same token (it only loses the right to retract ≤ 6
tokens). 9J's conclusion ("the starvation is the engine's") survives the gap untouched — but the knob
`MAYA_LOOP_HOLD_MAX=0` itself has **never run on hardware** (9J ran `hold_max=64` with the guard off);
9I covered it offline only. Bank it for the next run's arm.

Incorrect conclusions / confounds found (beyond §1's three corrections):

* 9F's byte-identity acceptance row is unreliable **between** starts at this workload: the near-tie at
  character 105 moves with batch composition (9F §4, 9H-B §2.2, 9J §10 — 4/6, then 19/28 majority).
  Keep byte-identity as a *within-arm / instrumentation-neutrality* check; between arms it must be
  "differences located and explained", which 9J §10 did do.
* 9J's n = 1 per arm throughput comparison (5.5 % apart vs a 2 % bound) — correctly declared unmeasurable;
  the cold-vs-warm 209-token decode prompt across its two repeats is the named confound.
* The ≥ 80 % retention target **still has no matched baseline**: every "baseline" is the borrowed 9D/9F
  chunk-32 768 run, and no start has ever read 24 K at chunk 4096 with nothing else running (9J §13.4).
* Unnecessary or dead: 9H-B's seam counters (gated on `whole != nullptr` — same dead gate as §1.1; the
  one-line fix is right but a 9H-B2 would change no conclusion); `MAYA_TURN_TRACE` in 9J (never printed —
  instrument defect, plus `TURN` is process-global and cross-talks under parallel — fix before reuse);
  9F's `B-2`/`C-2` re-run was only needed for its byte-controls, since 9G recovered the clocks offline.
* Missing evidence (cheapest first): live `MAYA_LOOP_HOLD_MAX=0`; `MAYA_DS4_READ_ROUNDS>1` and
  `MAYA_DS4_READ_SHARE` (existing, never exercised here); solo 24 K @ 4096; the lane bandwidth ceiling;
  `DS4_PROMPT_LIGHT` on this rig; `F` at piece sizes above 8 192.
* Correctly avoided: 9H-B2, four-slot sweeps, 256 K re-runs. The 9G provenance reconciliation of the
  borrowed control was right and fairly labelled.

## 5. Solutions, assessed

All latency effects are worst-case bounded-window client silence; all `[estimate]` rows use the measured
bytes and 4.8 GB/s. "Targets" = ≤ 6 s and ≥ 80 % of 1 060–1 109 tok/s.

| # | option | worst silence | prefill | VRAM | complexity | numerics | DSpark/slots | maintenance | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Balanced prefill partitioning (size pieces so walls equalise; small remainders merged or split) | ~7–9 s `[estimate: keep-conservation floor ≈ 7 s]` | worse (extra seams ≈ F each; merging a remainder makes one ~15 s piece) | 0 | med (piece sizing in `read_turn_next`) | none | fine | medium | **NO** — floor above target |
| 2 | Adaptive chunk sizing when a slot decodes | = today's 4 096 arm: 5.6–11.8 s | 52–56 % `[measured]` | 0 | low | none | fine | low | **NO** — measured |
| 3 | Deadline-based turn scheduling | unchanged (rounds already run at every boundary; deadlines only re-order a choice that is already made) | unchanged | 0 | low | none | fine | low | pointless |
| 4 | Cooperative decode inside a piece (O2′: install `set_yield` with a decode-waiting predicate, `ds4_main.cpp:3094`+2519; piece = `m` chunks via `MAYA_DS4_READ_PIECE` so a cut exists). A yield cuts only at the run's internal chunk boundaries (`halt_k`, `fed_n`): at chunk 4 096 the 3 520-row tail is one chunk and **cannot be cut** — the tail needs a smaller internal chunk, or #6c/#7 | full pieces ~5.6–6 s (from 5.6–7.4); **tail unchanged at 10.9–11.8 s at chunk 4 096**; with chunk 2 048 + 2× bytes: worst ~4 s `[estimate]` | ~75–80 % quiet (8 192 pieces), ~50–60 % under sustained contention `[estimate]` | 0 | **low–med** (~10–20 lines in the serve loop): the run-side machinery — ≤ 50 ms poll, `halt_k`, `fed_n`, piece break `:2053` — is production (STOP, alone-reads), but the installed callback (`ds4_main.cpp:2519`) is a hardcoded "a command arrived" lambda, so a deadline yield needs a **new predicate body** with its own state | none — the run boundary is a state the code already defines; `--parts-check` proves bit-identity of split reads | fine (drafter seeds at true read end only) | low, one hook | **NO standalone; GO after #7/#6c** |
| 5a | Expert residency (O1-lite: keep a piece's streamed set) | tail unchanged | would be ~90 % | wants 30.7–31.9 GB vs **2 567 MiB free** `[measured]` | — | — | — | — | **NO** — capacity impossible at 256 K×2 |
| 5b | Lend-gate fix (extend `lend_hold` to the `feed()` path, keyed on seq + contiguous `at`) | −0.27 s/seam only | +~7 % of `F` back | 0 (keeps what is already borrowed) | low (gate + `lend_unhold` on seq switch) | none (bookkeeping; GGUF-only guard exists) | fine | low | optional micro |
| 5c | Trim the oversized early prefetch (`it_spec_unused` = 4.7 % of all bytes, 11 % of the tail piece `[measured]`) | −0.2 s full / −1.4 s tail `[estimate from measured bytes]` | +2–5 % | 0 | low (cap `c.S+ring_n`) | none (dropped candidates are never picked) | verify draft-window coverage doesn't fall | low | optional micro |
| 6a | `MAYA_DS4_READ_ROUNDS=2..3` (existing) | unchanged | −1.5–2 % | 0 | **zero code** | none | more draft rounds exercised | none | **DO** — concurrent decode ~0.28 → ~0.6–1.2 tok/s `[estimate: rounds measured 28–42 ms, 1–5 tokens]` |
| 6b | `MAYA_DS4_READ_SHARE` (existing time-share) | unchanged (bursts, not shorter silences) | −share | 0 | zero code | none | fine | none | not for this target |
| 6c | `DS4_YOCO=2` / `DS4_YOCO_KEEP≈256-512` (existing; DeepSeek's own bounded replay) | tail → full-piece wall, ~5.6–6.8 s | +5–8 % (tail bytes ÷ ~5) | 0 | zero code | **shifts answers a little** (source's words) — fails the quality bar without an eval gate | fine | none | gate on eval, else no |
| 6d | `DS4_PROMPT_LIGHT=R` (existing opt-in: ≤ R-row experts of a chunk computed on the helper instead of copied; "~half the copies serve ≤ 8 rows") | scales with bytes removed, plausibly ~30–50 % `[estimate]` | same | 0 | zero code (config + measure) | **not bit-for-bit** (helper sums, join order) | needs helper pool (present) | none | **measure alongside #7** |
| 7 | Lane bandwidth: pin the helper pool and DMA its items directly (extend the `in_ram` DMA path at `flow_push`; precedent `DS4_FLOW_COPY_DMA` ≈ 1.4× on another rig) | all walls and `F` scale with rate; at 2×: full 2.8–3.4 s, tail 5.5–6.0 s `[estimate]` | ~2× solo too | pinned pool (host RAM, already reserved) | med (pin at `helper_open`; `it.hsrc` direct) | none — same bytes, same order | fine | med — `ds4_model.cu` is upstream-owned (Kestrel diff +1 164 lines): merge-conflict risk at the next sync | **the only lever that meets both targets; measure the ceiling first** |
| 8 | Mixed prefill+decode steps | — | — | — | high | high (batch-shape sensitivity is already visible at char 105) | breaks the family contract | high | **NO** |

## 6. Are the targets compatible on this hardware?

`[estimate, from measured bytes]` **Not at the measured effective rate of ~4.8 GB/s, under the measured
byte model, for any scheduler that does not reduce bytes per run.** Silence ≤ 6 s bounds every run's
expert bytes to ≈ 29 GB; a middle 4 096-row piece already streams 27–31 GB and a tail piece 57.7 GB, so
all pieces must be ≈ 4 096 or smaller **and** the tail's `keep` work must shrink or split — ≥ 6 runs per
24 K prompt, i.e. the measured 52–55 % retention, below the 80 % floor. Conversely ≥ 80 % retention
allows ≈ 1.5 seams per 24 K, whose pieces are ≥ 12 K rows ≈ 10 s+ walls. The pair closes only when bytes
per second roughly doubles (bandwidth, or `PROMPT_LIGHT`-style offload of the ≤ 8-row experts, or both):
at ~9.6 GB/s the 4 096 arm reads 24 K in ~20–21 s (~1 140 tok/s ≥ baseline) with a 5.5–6.0 s tail that
already fits the target; dropping the internal chunk to 2 048 (`READ_PIECE=4`) and adding O2′ (#4)
buys margin (worst ≈ 4 s, read ~25 s ≈ 960 tok/s ≈ 87 % `[estimate]`) — without a smaller internal
chunk O2′ cannot cut the tail at all, and without the byte reduction it gifts throughput for ~1–2 s.
The assumptions are stated where they bite: the effective rate holds across run sizes (measured only for
4–8 K pieces), bytes scale as measured with the cone off, and 4.8 GB/s is an effective rate, not a path
ceiling — 9L-A measures the ceiling and the byte-reducing knobs, any of which can move both walls.
Solo decode, 256 K × 2 capacity, slot isolation and
answer quality (same bytes, same order) are preserved by everything in the recommended path.

## 7. Smallest viable implementation (opt-in; defaults unchanged)

**Step 9L-A — config + the decisive measurement, no engine code (≈ 1 start + a bandwidth probe):**
1. `MAYA_DS4_READ_ROUNDS=3` and `MAYA_LOOP_HOLD_MAX=0` (the knob is in this worktree, default byte-ident,
   105 tests re-run green here) on the harness config `872b79884bc4aa2b`.
2. `rocm-bandwidth-test` (or a 1-start in-engine pinned-buffer DMA probe) on the R9700 link, plus one
   arm with `DS4_PROMPT_LIGHT=8` on the 9F arm-C workload.
3. Add the missing baselines: one solo 24 K @ 4096 repeat (the ≥ 80 % target's reference), and one
   live `MAYA_LOOP_HOLD_MAX=0` repeat (closes §4's gap).
   Acceptance: concurrent-decode rate ≥ 0.6 tok/s during reads; prefill within 2 % of the 4 096 arm;
   worst bounded-window silence unchanged (~11.7 s — expected, this step buys no latency).
   **Gate: proceed to 9L-B only if 9L-A demonstrates ≥ ~9 GB/s sustained on the engine's actual memory
   path (or LIGHT roughly halving the bytes); a synthetic peak alone does not satisfy this gate.**

**Step 9L-B — engine, conditional on the gate (one opt-in patch, two hunks):**
1. *Bytes*: pin the helper pool at `helper_open` and take the DMA-in-place branch in `flow_push`
   (`ds4_model.cu:7613`, mirroring the `in_ram && copy_dma` arms at 7584/7596); env `DS4_FLOW_HELPER_DMA=1`.
2. *Yield (O2′)*: `ds4_main.cpp:3094` —
   `read_turn(*a, alone ? a->r.ids.size() : read_piece, alone || decode_wait)` where
   `decode_wait = MAYA_DS4_DECODE_YIELD && answering && rounds == 0 && now_ms() − last_round_ms ≥ T`
   (T ≈ 4 000 ms). Run with `--prefill-chunk 2048` and `MAYA_DS4_READ_PIECE=4` (piece 8 192, cut
   granularity 2 048): the cut must be able to land inside the tail remainder (~15 % of the prompt,
   always shorter than 4 096), which a 4 096-granularity yield cannot do. The run ends at the next
   all-devices chunk (`halt_k`, `fed_n`), `prompt_piece` breaks the piece (`:2053`), `queue_turn`
   grants the round, the next piece re-enters with `P.done` kept. One yield per piece is inherent (the
   break ends the piece), so the seam rate is self-limited to one per T. Rollback: env unset (predicate
   false = today exactly) and chunk flags back to the arm defaults, or the shipped `e2e834d0…` binary.
3. Optional micro-levers 5b/5c only if the run still misses 6 s by < 1 s.

**Tests before hardware**: `--parts-check` with `--parallel 2` on the HIP build (it exists precisely to
prove a split read leaves the last row's logits and following greedy tokens bit-identical); the 105/114
serve suites; golden answer set; then the minimum experiment — **one start, 9F arm C workload, 3 asym
reps + 1 solo rep (~5 min engine)** scored with `phase9g-timeline.py recount/fit` and
`phase9j-analyze.py`: acceptance `F ≤ ~1.8 s`, worst bounded-window silence ≤ 6.0 s, prefill ≥ 80 % of
the new solo baseline, 0 silent boundaries, solo decode ≥ 46 tok/s, needles 3/3, floors 2 048 MiB / 8 GiB.

## 8. GO / NO-GO

* **NO-GO** — experimental scheduler patch alone (any of §5.1–5.4 at the measured effective rate and
  measured bytes): it cannot meet the target pair in any configuration measured so far (§6), and its
  honest price is 24–47 % of prompt throughput for a silence that stays above 6 s. This is established
  for the measured configurations from the code (`skip`/`keep` per-piece work with the `kYocoMin`
  amplification edge, per-run dedup, `borrow_end` eviction, `alone`-only yield whose callback is a
  hardcoded command check) and 9F/9H-B measurements; it is **not** a claim against hypothetical
  schedulers that reduce bytes per run (cone, light offload), which remain untested.
* **GO** — Step 9L-A (config-only, zero engine risk, banks the missing baselines and the bandwidth answer).
* **Conditional GO** — Step 9L-B's O2′ yield + helper-DMA patch, only after 9L-A demonstrates ~2× sustained
  byte throughput on the engine's real path; then it is the smallest change that reaches ≤ 6 s at ≥ 80 %,
  keeps DSpark, both slots, 256 K capacity and byte-identical answers. Maintenance is **not** free: both
  files it touches are upstream-owned — `src/ds4/ds4_main.cpp` and `src/ds4/ds4_model.cu` exist in
  `f8cbd3e0` (v1.2.19), and Kestrel's divergence there is +1 444/−209 across 8 files `[source]`; the
  yield hunk lands in the smaller-divergence file, the DMA hunk in the larger one.

**Unknowns carried**: lane ceiling (the one number that decides); `F` above 8 192-piece size; LIGHT's
numerical shift magnitude on this pack; helper-GPU compute headroom; whether the char-105 near-tie moves
under any of these knobs (answer-stability monitoring, not a gate).

Rig, binaries, configs and all earlier evidence untouched; nothing committed or pushed. New in this
worktree: this report only.
