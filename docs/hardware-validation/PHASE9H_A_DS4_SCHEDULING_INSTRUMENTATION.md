# Phase 9H-A — where a prompt piece's wall and a token's wait actually go (instrumented)

Offline + one instrumented engine build, three short starts on rig-01, 9F's arm C conditions exactly
(`deepseek-v4.1-flash-1214` Maya-XS pack, HIP build, `--parallel 2`, 262 144 a slot, `--prefill-chunk 4096`,
DSpark on, `DS4_DRAFT_COST` unset, `MAYA_GLM_P2P=0`, GPUs 0,1, `--reserve-mib 3072`). No production file, installed
binary, pack, or config was changed; nothing was pushed, committed, tagged or released; the rig is back as found
(§8). **No O1/O2 code was written and no 9H-B run was made.**

Verdict up front, each item measured:

| question (9H-A) | answer |
|---|---|
| Is the recurring ~3.5 s a prompt-room borrow? | **No.** The room is taken in **2 ms** with **0** RAM copies; it is extra expert bytes streamed inside the run — ~13-18 GB (~1 800-2 400 experts) of re-read per seam, which at the measured ~4.9 GB/s *is* the 3.5-3.8 s (§2) |
| What is the ~5.8 s "completion" overhead? | **Not a completion cost at all.** `prompt_end` + VRAM line + pictures + checkpoint + pin + first sample = **1-3 ms**. The ~5.4 s extra is the *last piece's own run*: it streams **2.30 experts a token** where a full piece streams **0.91-1.03** (§3) |
| Does that completion cost block eligible decoding? | **Yes, wholly.** The last piece is one scheduler turn of 10.9-11.5 s; the round after it is the decoder's only chance and it runs in 28-42 ms. There is no yield point inside a piece (§3.3) |
| Where did 9F C-2 repetition 3's missing burst go? | **Neither skipped nor undelivered.** Every round ran and wrote (C-1: 12/12, C-3: 5/5, zero rounds wrote nothing) and every token the engine wrote reached the client in **≤ 1 ms**. The burst was **held in the front end** by `THINK_RECLOSE_HOLD` (400 characters) which swallows the answer's first text after the thinking closes and releases it only when 400 characters have piled up — during a prefill that is one whole extra piece (§4) |
| Is `DS4_PROMPT_KEEP_LEND` live with two slots? | **Yes**: default on, in force between pieces (2 ms re-take, 0 copies); it is released only when the read ends (§5) |

Corrected headline numbers: **typical** interruption at a seam, chunk 4096, measured **5.62-6.60 s**;
**worst** inside a 24 K read measured **11.53 s** (the remainder piece, engine-side) and **12.22 s** as the client saw
it — up to **16.7 s** when the held token lands between two pieces, which is exactly 9F's 16.71 s (§6).

---

## 1. What ran, and what was instrumented

| start | engine life | what it carried | outcome |
|-------|-------------|-----------------|---------|
| `C-1` | 239.4 s | diagnostic exe + `MAYA_DS4_READ_PROF=1`, 3 × asym | rc=0; 3 needles HIT; min free VRAM 2 606.9 MiB |
| `C-2` | 137.8 s | same + the front end's `KESTREL_SSE_TRACE` stamps | **aborted by me** (I launched it with `cfg-9h.json`, not `cfg-9h2.json`, so it had no `DS4_FLOW_STATS`; its 77-token answer is still good front-end evidence) |
| `C-3` | 122.0 s | same + `DS4_FLOW_STATS=1` (`cfg-9h2.json`), 1 × asym | rc=0; needle HIT; 1 000-token answer clocked end to end |

* Running engine: `~/phase9h/maya-ds4-diag`, sha256 `92d8f4d1429dd329…`, read back from `/proc/<pid>/exe`
  and recorded in each start's `identity`; the validated binary (`~/phase9h/validated-maya-ds4`,
  `e2e834d0…`) was not executed and not modified. Banner: `ready 48 s, ctx 262144, conversations=2, chunk asked=4096
  reported=4096, draft_cost env=None, experts 2611/15744 in VRAM + 13133 helper, 3012 MiB free at load`.
* Cumulative engine runtime **499 s**, inside the 10-minute budget; `--max-engine-seconds` and `--max-probe-seconds`
  bounded every start. Gates held: MemAvailable ≥ 15 GiB before each start (21.8-23.6 GiB), GPU pool ≥ 60 GiB,
  stop floors 8 GiB / 2 048 MiB never approached (free VRAM bottomed at 2 606.9 MiB). No guard fired, no OOM kill,
  no GPU fault, `pack_changed` empty in all three. MemAvailable after the engine was gone: 22.78-23.59 GiB.
* **`DS4_PROF` stayed off** — its own banner prices its per-stage event records at 21-24 % of decode throughput, which
  is exactly the perturbation this phase could not afford. The added code is counters and `fprintf(stderr,…)` behind
  one `getenv` each (`MAYA_DS4_READ_PROF`, `DS4_FLOW_STATS`, `DS4_PROMPT_TRACE`), with **no new GPU synchronisation
  and no change to any decision**; the engine patch is kept whole in
  `raw/phase9h-a-scheduling/diagnostic-engine.patch` (53 + 25 lines over `ds4_main.cpp`, `ds4_model.cu`).
* Front-end trace (`raw/phase9h-a-scheduling/front-end-sse-trace.patch`, 3 hunks, `KESTREL_SSE_TRACE=1`): one stamp
  when the engine's `T` line is routed to its request's queue (`serve/server.py:_route`), one after the chunk built
  from it is written **and flushed** to the client. Applied to the harness tree copy only, and **reverted**: the rig's
  `serve/server.py` hashes `113100dc4306559d…` again, identical to before the phase.
* Analyzer: `tools/hardware-validation/phase9h-attrib.py` (`pieces`, `segments`, `completion`, `turns`, `flow`,
  `delivery`); its reconstruction of a read from the engine's turn walls matches the probe's own record of the same
  pieces to **0.0 ms** on every start, so the timelines below are not fitted, they are added up. Full tables:
  `raw/phase9h-a-scheduling/attribution-tables.txt`.

### 1.1 Instrumentation limits worth knowing before reading the numbers

* A `turn prof` line is printed **after** its turn, so its `reading=` field reports the state the turn *left behind*:
  a piece that empties the prompt reads `reading=0`. `turns` therefore finds a read by matching the piece walls to
  the probe's recorded `piece_ms`, not by that flag (this is what produced the 0.0 ms agreement).
* Every round is printed, even one that commits nothing, so "no line" means "no round", not "an unlogged round" —
  the distinction objective 3 needed.
* `delivery` pairs the two front-end series positionally *and* with an order-preserving join, because a single held
  token shifts a positional pairing without showing the hold; both readings are printed (§4).
* `DS4_FLOW_STATS`'s line prints the *files* rate in its own `GB/s` field; the analyzer's `GB a second` column is
  total bytes into VRAM over the run's wall, which is the figure the argument uses.

## 2. Objective 1 — the recurring per-piece cost is expert bandwidth, not the borrow

9F derived a fixed ~3.7 s per boundary from three aggregate rates; 9G called the same thing `F = 3.52 s` and left its
mechanism open, with prompt-room borrowing as the leading hypothesis. Direct measurement, chunk 4096, a 24 000-token
arrival beside a decoding conversation (`C-3`, `pieces`):

| piece | tokens | its turn | the run inside it | before its room was lent | RAM copies | before the layers started | the devices | the room handed back | wall outside the run |
|-------|--------|----------|-------------------|--------------------------|------------|----------------------------|-------------|----------------------|----------------------|
| 1 | 4 096 | 6 576 | 6 575 | 2 ms | 0 | 0 | 6 455 | 119 ms | 1 ms |
| 2 | 4 096 | 5 588 | 5 587 | 2 ms | 0 | 0 | 5 355 | 230 ms | 0 |
| 3 | 4 096 | 5 850 | 5 849 | 2 ms | 0 | 0 | 5 605 | 242 ms | 1 |
| 4 | 4 096 | 5 671 | 5 670 | 2 ms | 0 | 0 | 5 404 | 264 ms | 1 |
| 5 | 4 096 | 5 626 | 5 625 | 2 ms | 0 | 0 | 5 355 | 268 ms | 1 |
| 6 | 3 520 | **11 495** | 11 485 | 2 ms | 0 | 3 | 11 258 | 222 ms | 10 ms |

`C-1`'s three repetitions repeat the shape: full pieces 5.25-6.03 s (**1.28-1.41 ms a token**), remainder pieces
10.91-11.49 s (**3.02-3.20 ms a token**), wall outside the run 0-10 ms every time.

So, of a piece's wall: **99.98 % is inside the GPU run**; the borrow, the RAM arena, the plan and the head's wait are
**2-5 ms together**, and the room's hand-back is 119-268 ms and *the same for every piece*, remainder included — it
explains none of the 3.5 s and none of the 5.4 s tail gap. The expert streaming (`C-3`, `flow`) does explain it:

| run | tokens | its wall | ms a token | experts streamed | experts a token | GB into VRAM | GB a second | queued early, left unpicked | the compute waited for reads |
|-----|--------|----------|------------|------------------|-----------------|--------------|-------------|------------------------------|------------------------------|
| 1 | 4 096 | 6 573 | 1.60 | 4 233 | 1.03 | 31.1 | 4.73 | 649, 145 | 979 ms (15 %) |
| 2 | 4 096 | 5 585 | 1.36 | 3 742 | 0.91 | 27.3 | 4.89 | 636, 178 | 639 ms (11 %) |
| 3 | 4 096 | 5 847 | 1.43 | 4 000 | 0.98 | 29.3 | 5.01 | 623, 128 | 766 ms (13 %) |
| 4 | 4 096 | 5 669 | 1.38 | 3 755 | 0.92 | 27.4 | 4.83 | 620, 159 | 633 ms (11 %) |
| 5 | 4 096 | 5 623 | 1.37 | 3 713 | 0.91 | 27.1 | 4.82 | 612, 148 | 610 ms (11 %) |
| 6 | 3 520 | **11 481** | **3.26** | **8 099** | **2.30** | **57.7** | **5.03** | 849, 180 | 1 576 ms (14 %) |

**Measured:** every run moved bytes at the same **4.73-5.03 GB/s**, and each run's wall is those bytes divided by that
rate — the walls track GB with no residue. An expert is ~7.3 MB (30.9 GB / 4 212 in run 1).

**Attribution of `F` (measured inputs, one division — not a new measurement):** the same 24 000 tokens read as one
piece (9F arm `A-1`, chunk 32 768) cost 21.7 s at ~5 GB/s, i.e. ~108 GB ≈ **0.62 experts a token**; the same prompt
cut at 4096 cost 40.5 s and streamed ~1.0 experts a token. The difference, spread over its 5 seams, is
**~13-18 GB (~1 800-2 400 experts) of extra expert traffic per seam**, which at the measured lane rate is
**2.7-3.7 s** — the whole of 9G's `F`, with the ~3.6-3.8 s that 9F's three aggregate rates imply. Two independent
pairs of those rates agree: 8 192 → 4 096 gives 3.76 s, 32 768 → 8 192 gives 3.62 s.

**Not yet measured ([INFERENCE], and the one thing 9H-B should measure):** *which* eviction forces that re-read. The
lane is saturated (4.8-5.0 GB/s is the ceiling this rig's PCIe lane sustains), the explicit wait the compute paid for
reads is only 11-15 % of each run — the rest is streaming that the compute overlapped, so the cost is volume, not
stalling. Whether those 1 800-2 400 experts per seam are rows this same read already streamed (i.e. evicted at the
seam, candidate for a cheap fix) or genuinely different routes across the boundary (irreducible) is not distinguishable
from any line the engine prints today.

## 3. Objective 2 — the "completion" overhead is the remainder piece's own run

### 3.1 The completion path costs 1-3 ms, twice measured

`completion` on the prompt that ends inside a piece (`C-1`, three reads; `C-3`, one):

| prompt | last piece's wall | its run | the prompt's end | its VRAM line | its pictures | checkpoint | pin | first token | unexplained |
|--------|-------------------|---------|------------------|---------------|--------------|------------|-----|-------------|-------------|
| C-1 r1 | 11 492 | 11 482 | 1 ms | 0 | 0 | 1 ms | 0 | 0 | 9 ms |
| C-1 r2 | 11 459 | 11 449 | 1 | 0 | 0 | 1 | 0 | 0 | 9 |
| C-1 r3 | 10 909 | 10 900 | 1 | 0 | 0 | 1 | 0 | 0 | 8 |
| C-3 r1 | 11 495 | 11 485 | 1 | 0 | 0 | 1 | 0 | 0 | 9 |

**`prompt_end` + checkpoint + pin + the first sample = 2-3 ms, and only ~8-9 ms of the piece's wall is outside its
run.** 9G's `+ 5.83 s` completion term does not exist as a separate cost.

### 3.2 The corrected read model, closed against measurement

9G fitted `read wall = k·3.52 s + 24 000 / 1 758 + 5.83 s`. Using the two rates measured here instead —
full piece 1.28-1.60 ms/token, remainder piece 3.02-3.26 ms/token — the 24 000-token read is
`5 × ~5.7 s + ~11.5 s = ~40.0 s` against the 40.5-41.0 s actually measured (`C-1` 40.81/40.45/39.68,
`C-3` 41.0). **No unexplained term is left**, so the fit should now read
`read wall = Σ_pieces (tokens × rate(tokens, is_last_piece))`, with the last piece's rate set by its expert volume
(2.30/token where a full piece needs 0.91-1.03) — the same bandwidth law as §2, one more time.

Why the last piece streams 2.5× the experts per token is **not** established. Ruled out by measurement: it is not the
hand-back (222 ms, same as every piece), not `prompt_end`/checkpoint/pin/sample (2-3 ms), not the drafter's or answer's
extra row (1 row, and the first token samples in 0-1 ms), not the file/page-cache path (44 experts / 0.3 GB against a
full piece's 20 / 0.1 GB). Leading candidates, all testable by counters: exact routes replacing fused/estimated ones
at the read's end (its `queued early` figure is the only one that moves: 849 against 612-649); the answer-start and
DSpark priming rows folded into that last run; the layers' snapshot state for the next decode round.

### 3.3 It blocks the decoder outright, and there is no seam inside it

In `C-3` the decoding conversation's longest engine-side silence was 11.53 s, and its neighbours were 5.62-6.60 s;
the round that follows each piece ran in **28-42 ms** and wrote 1 token (5 rounds, 5 tokens for 6 pieces); no round
between the pieces failed to run (`C-1`: 12 rounds over 3 reads, 0 of them wrote nothing). A turn is a piece or a
round (`due=piece_due()`, `src/ds4/ds4_main.cpp:3140-3176`), never both, so the 11.5 s of the remainder piece is a
window in which an eligible, non-held, non-inflight decoding act (its flags read
`answering tok=… got=… cool=0 limit=1000` on every boundary line) is simply not stepped. The yield opportunity that
exists is **only at piece ends** — which is the argument for a cheaper seam, and the argument against any fix that
buys seams at 3.5 s each.

## 4. Objective 3 — the burst was neither skipped nor lost: the front end held it

`C-3` clocked all 1 000 tokens of the decoding answer against the front end's two stamps and the client's own clock:

| the wait | median | p95 | worst |
|----------|--------|-----|-------|
| engine wrote the line → the server wrote its chunk | 0.0 ms | 1.0 ms | **1.0 ms** |
| server wrote the chunk → the client saw it | 0.4 ms | 0.9 ms | **0.9 ms** |

and the same silences read out of each series independently (`delivery`):

| series | its silences of at least a second |
|--------|-----------------------------------|
| the engine wrote | 6.60 s at +6.0 s, 5.62 s at +12.6 s, 5.88 at +18.2, 5.70 at +24.1, 5.66 at +29.8, **11.53 at +35.5** |
| the server sent | **12.22 s at +6.0 s**, 5.88 at +18.2, 5.70 at +24.1, 5.66 at +29.8, 11.53 at +35.5 |
| the client saw | identical to the server's |

The order-preserving join names the difference: exactly **one** token sat between the two front-end stamps, its engine
line at +12.6 s and its chunk at +18.2 s — **5.62 s**; every other token joined in ≤ 0.10 s. Two of the engine's
silences were therefore *merged* into one client-visible silence of 12.22 s.

The mechanism is in the front end, and is a deliberate product rule: after DeepSeek's first end-of-thinking token,
`THINK_RECLOSE_HOLD` (`serve/server.py:728-774`, `MAYA_THINK_RECLOSE_HOLD`, default **400 characters**) holds the
answer's opening text back until 400 characters have accumulated, so that a *second* close can re-label it as
reasoning. In `C-3` the thinking closed at ~+6.0 s, right where the prefill's seams begin; with only ~1 token per
piece reaching the queue, 400 characters took two pieces to accumulate, and the release burst arrived at +18.2 s
(`' a' ' naive' ' split'` written at 6.015 s, `'-based'` at 18.235 s).

That closes 9G §3: **9F's 16.71 s silence (arm C, repetition 3) is the remainder piece 10.98 s plus the 5.66 s piece
before it, whose boundary token the hold swallowed** — not a stall after the prefill closed. Nothing was delivered
late by the transport, and no round was skipped. `C-2`'s 77 tokens confirm both stages again (0.0/1.0/1.0 ms and
0.2/0.7/0.7 ms).

**Consequences to carry forward.** (a) An interruption measured from a client is *up to one piece longer* than the
engine's own stall whenever the thinking closes near a seam, so 9C/9D/9F's client-side `itl_max` figures were biased
long by ~one piece in the affected repetitions (C-1: 12.12 s of 3 reps; C-3: 12.22 s; 9F: 16.71 s). (b) The honest
metric is engine-side turn walls, or client stamps taken with `MAYA_LOOP_HOLD_MAX=0` — **9I corrects this row: none of
these streams carried reasoning (`reasoning_chars = 0` in all 14 probes), so `THINK_RECLOSE_HOLD` never armed, and the
holder was the loop guard's retraction hold, replayed and identified in
`PHASE9I_STREAMING_DELIVERY_AUDIT.md` §3 and `raw/phase9i-delivery-audit/audit-tables.txt`.** (c) A user-facing fix
is possible (release the held text once it has waited, say, a second) and 9I made it that way: an opt-in bound on each
hold (`MAYA_THINK_RECLOSE_WAIT_MS`, `MAYA_LOOP_HOLD_MAX`), both defaulting to today's behaviour, so the trade stays a
product decision and not a silent patch.

## 5. Objective 4 — `DS4_PROMPT_KEEP_LEND` audit

* Default: **on** — only `DS4_PROMPT_KEEP_LEND=0` turns it off (`src/ds4/ds4_model.cu:2570-2585`, `keep_lend_on()`,
  one `getenv`).
* Activation: a piece keeps the room only when it consumed the whole of what it asked for and the read is not ending —
  `if (took == n && !run_end && whole != nullptr && keep_lend_on() && lend_hold(...))`
  (`src/ds4/ds4_model.cu:25116-25117`).
* Effective value in these starts: the default (the variable is absent from the engine's verified environment in all
  three `identity.env_verified` lists).
* **Does the lend survive between pieces with both slots occupied? Yes, measured**: pieces 2-6 of a read take their
  room in **2 ms** with **0** RAM copies and start the layers 0-3 ms later — a re-borrow would show as its own
  hundreds of milliseconds and a copy count, and shows neither. The room is handed back only when the read ends, in
  119-268 ms (94 experts). So the lend is *not* the source of the seam cost either; the cost is what the *next* run
  has to stream back in.

## 6. Corrected starvation numbers (bounded windows, censored cases marked)

Per 24 K prefill, chunk 4096, one conversation decoding 1 000 tokens beside it:

| measure | C-1 r1 | C-1 r2 | C-1 r3 | C-3 r1 |
|---------|--------|--------|--------|--------|
| prefill throughput, wall | 588 tok/s | 594 | 606 | 586 |
| decoding answer, whole-answer rate | 16.8 tok/s | 17.0 | 17.2 | 16.8 |
| decode tokens delivered inside the prefill window | 8 | 15 | 15 | 8 |
| the read's six piece walls (`read turn` lines) | 6.51/5.55/5.80/5.63/5.64/**11.49** s | 6.03/5.54/5.86/5.64/5.70/**11.46** s | 5.93/5.52/5.85/5.63/5.62/**10.91** s | 6.58/5.59/5.85/5.67/5.63/**11.50** s |
| longest silence the client saw | 12.12 s *(two pieces merged by the hold — censored as a single-stall figure)* | 11.46 s | 11.32 s | 12.22 s *(merged)* |
| min free VRAM / MemAvailable floor | 2 606.9 MiB / 21.8 GiB | same | same | 2 606 MiB / 22.1 GiB |

(For `C-3` the same six boundaries read off the client's clock as engine silences are 6.60/5.62/5.88/5.70/5.66/**11.53** s,
which is the same six walls plus the front end's jitter.)

Typical seam stall **5.6-6.6 s**; worst engine-side stall in a read **11.53 s**; worst client-visible stall
**12.22 s** measured, **16.7 s** as recorded in 9F when the swallowed token sits between two pieces. Corrected
feasibility against the ≤ 6 s objective, using the measured remainder-piece rate (3.0-3.3 ms/token) instead of 9G's
fit: even a chunk small enough that every *full* piece lands under 6 s leaves a remainder piece of the same token
count taking ~2.4× as long, and 9F measured the price of shrinking chunks (53-76 % of prefill throughput retained
at 8 192/4 096, both under the 80 % floor) — so **O2 cannot reach 6 s at an acceptable prefill cost, now by
measurement rather than extrapolation**. And because a seam *is* extra streamed bytes, **O1 as "more, smaller runs" is
the same lever as O2 and pays the same ~3.5 s per seam** — 9G's "O1 alone is spent" stands, for a sharper reason than
9G had.

## 7. Recommendation, and the next experiment (9H-B)

**GO for 9H-B**, narrowly scoped — the phase should measure one number and stop:

1. **Instrument (counters only, existing flow-stats path, no new GPU sync):** per run — experts demanded, experts
   already resident in the VRAM tier, and experts re-streamed **that this same prompt read had already streamed**
   (a per-read id set or range check), bytes per source, plus the wall of the hand-back and of the next run's refill.
   Per seam — whether the lend held and how many of the run's first 256 rows needed a re-read.
2. **One start**, chunk 4096, parallel 2, DSpark on: asym ×2 at 24 000 tokens **plus one rep at exactly 20 480
   tokens** (5 whole pieces, no remainder) — that single start separates *seam* cost from *last-piece* cost, which no
   existing evidence can do.
3. **Budget:** patch ~1 h, build ~5 min, engine ≤ 4 min, analysis ~30 min. Floors as here (2 048 MiB / 8 GiB).
4. **Acceptance:** the re-read counter accounts for ≥ 70 % of the ~13-18 GB per seam. *If it reports rows already
   streamed earlier in the same read*, the seam is eviction-driven and the fix is narrow: keep the expert tier (and
   the lend) across a seam, and yield there — that, not a smaller chunk, is what could put the stall under ~1 s at a
   few percent of prefill. *If it does not*, `F` is intrinsic to crossing a boundary on this hardware: then the honest
   product answer is chunk 32 768, a documented ~11 s worst-case interruption per long prompt, and the
   `THINK_RECLOSE_HOLD` interaction handled on its own merits.

Held separately, not part of 9H-B: the front-end hold that turns an 11.5 s stall into a 16.7 s one; the DSpark
byte-identity question 9F left open; any four-slot or context-size work.

## 8. Constraints kept, evidence, rig state

* Private integration worktree `kestrel-phase8b` (branch `integrate/phase8b-context-guidance`); no new worktree, no
  clone, no commit, push, tag or release; every new file is inside this project's iCloud tree.
* Production front end, installed engine, configs, packs, running services: untouched; no rebuild of the validated
  binary; no source change to the engine outside the two diagnostic files, which live here as a saved patch.
* Evidence (rig `~/phase9h/evidence/`, mirrored to `docs/hardware-validation/raw/phase9h-a-scheduling/`):
  `C-1/` (3 reps), `C-2/` (aborted start), `C-3/` — `engine.log`, per-window logs, `server.log` with the front end's
  stamps, `probes.jsonl`, `tokens-clock.jsonl`, `samples.jsonl` (0.5 s telemetry), `liveness.jsonl`, `status.jsonl`,
  `start-summary.json`, `config.json`, `answers/`, the two run logs, plus `diagnostic-engine.patch`,
  `front-end-sse-trace.patch` and `attribution-tables.txt`. Retrieved answers still hit their needles
  (`HIT(BUOY-1137)`) in `C-1` ×3 and `C-3`.
* **The instrumented engine is behaviour-neutral, checked on the bytes:** all four 1 000-token decoding answers across
  `C-1` ×3 and `C-3` hash `ecfc565dc20c13bf` — the same string 9F recorded for its uninstrumented arm `C` (and arm
  `B-2`) in all six of its repetitions. What does *not* reproduce is the **arriving** prompt's 5-token answer, which
  differs between repetitions of the *same* engine start (`40701c0faa276c07`, `cf65980fece880ba`, `a76d5cc2b767d5cc`,
  all three still hitting their needle): with two slots live, the reading slot's numerics depend on when the other
  slot's rounds are interleaved. 9F compared that byte string across arms; this says it is not stable across
  repetitions either, so it certifies "the instrumentation changed nothing", not "the run is reproducible".
* Rig restored: no engine or front-end process left, `serve/server.py` back to `113100dc4306559d…`, the harness tree's
  `src/ds4/*` at their committed hashes (`35f3c2832e87545c…`, `9055eaa56b63ac0d…`), pack unmodified,
  MemAvailable back to the box's idle 22.1 GiB. It was not rebooted, caches were not dropped, `sudo` was not used,
  and nothing outside these evidence directories was terminated.
