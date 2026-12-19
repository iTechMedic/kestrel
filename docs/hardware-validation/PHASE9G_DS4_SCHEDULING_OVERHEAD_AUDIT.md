# Phase 9G — DS4 parallel scheduling overhead and decode starvation (offline audit)

Audited 2026-12-19, offline. **Nothing was built, launched or changed on rig-01 for this phase**: the only new file is
the analysis tool `tools/hardware-validation/phase9g-timeline.py`, which reads evidence 9B/9C/9D/9F already left behind.
No engine ran, no context benchmark was repeated, no O1/O2 code was written, nothing was committed or pushed, production
and llm1 untouched.

Read first: `PHASE9C_1214_PARALLEL_256K.md`, `PHASE9D_DRAFT_COST_PARALLEL.md`, `PHASE9E_DS4_PREFILL_INTERLEAVE_AUDIT.md`,
`PHASE9F_PREFILL_CHUNK_COMPARISON.md`, and their raw evidence under `raw/phase9{c,d,f}-*`.

Tool, four offline modes (usage in its docstring):

```
phase9g-timeline.py timeline --run <start dir> [--rep N]   one repetition: client token clock on the same axis as the engine's read turns
phase9g-timeline.py recount  --run <dir> --run <dir> ...   one row per repetition, every figure bounded to its own prefill window
phase9g-timeline.py fit      --run <dir> ...               least squares over the pieces the engine timed: wall = F + tokens/rate
phase9g-timeline.py targets  [--keep 0.80]                 what per-run cost the two performance targets can tolerate
```

---

## 1. The five starts, and which control was borrowed

Phase 9F recorded **five** engine starts: `A-1`, `B-1`, `C-1` (first pass) and `B-2`, `C-2` (second pass). The
reproducibility comparison printed in `raw/phase9f-prefill-chunk/table-pause-clocks.md` has **six** columns-worth of data
because its arm A column is **not a Phase 9F start — it is Phase 9D's arm A start 2**
(`raw/phase9d-draft-cost-parallel/A-2`), carried over as the default-chunk control.

Provenance, row by row, from the two files' own values:

| row in `table-pause-clocks.md` | arm A value | source |
|---|---|---|
| `chunk the engine reported` | (blank) | 9D recorded no `chunk_reported` key at all — 9F added it |
| `ready (s)` | 48.0 | `A-2/start-summary.json: ready_s = 48.0` (9F's own `A-1` = 60.0) |
| `log counts` | `'prefill': 14` | `A-2`: `'prefill': 14` (`A-1`: 10) |
| `asym: prefill window (s)` | `[22.78, 21.03, 21.19]` | `A-2` asym rows, verbatim |
| `asym: tokens during prefill` | `[1, 1, 1]` | `A-2` asym rows, verbatim |
| `guard fired / stop reason` | `…no token clock inside the other slot's prefill (window 1797654878.237..1797654901.018)` | `A-2: stop_reason`, character for character |
| `harness failures` | 3 | the same three `A-2` repetitions |
| arms B, C | 294 / 359 liveness samples | `B-2` and `C-2` (this pass's own starts) |

So the six-start comparison is really: **five 9F starts + one borrowed 9D control**, and the borrowed cell is the control
for the headline row (`wall prefill 1109 tok/s = 100.0 %`), i.e. every retention percentage in 9F is computed against a
run from a different phase. It happens to be a fair control (same binary `e2e834d00ab5`, same config
`~/phase9c/cfg-9c-par2.json`, same prompt, 9F's own `A-1` agrees within its spread: windows 25.35 / 21.58 /
21.40 s vs the borrowed 22.78 / 21.03 / 21.19 s), but the generated table itself carries no such label.

9F's own §7 documents both the substitution (lines 38-42, "its interruption numbers are therefore taken from Phase 9D arm
A start 2") and the cause of the empty first-pass pause column (tag-keyed clocks against `_tid` lookups in
`phase9f-chunksweep.py:66/:113/:563`, fixed before `B-2`/`C-2`). What this phase adds is the reconciliation and two
corrections:

1. **The lost pause metrics of `A-1`, `B-1`, `C-1` are recoverable without a re-run.** Their `tokens-clock.jsonl` files
   survived intact; only the summary fields were lost. §4 recomputes all fifteen 9F windows offline, so the first pass no
   longer needs a stand-in for the chunk/prefill rows — and, unlike the borrowed control, with the in-flight rule applied
   (§4: a burst counts as a granted round only after ~1 s, because tokens already generated keep arriving past `t_send`).
2. **`table-pause-clocks.md` carries no label on its arm A column and its `pieces fed 0.0` / `piece sizes []` rows are
   empty-by-borrowing, not measurements of arm A.** Phase 9D recorded no piece timings at all (9F introduced
   `read_turns`/`piece_ms`); `A-1` itself records one piece per read — 25 326.6 / 21 573.3 / 21 381.1 ms for 24 000
   tokens. Anyone reading that table alone would conclude the default chunk read a 24 K prompt in zero pieces.
3. **The arm A stall figures in that table are clipped window lengths, not inter-token gaps** — see §4's last paragraphs.

---

## 2. The per-boundary overhead, measured

### 2.1 What the engine timed, piece by piece

`MAYA_DS4_READ_PROF=1` was set in every 9F start, so each read turn printed its own milliseconds
(`ds4_main.cpp:3095-3099`, stderr, therefore visible to the harness). From `raw/phase9f-prefill-chunk/*/engine-window-asym-r*.log`:

| arm | pieces per 24 K read | piece walls, seconds (all repetitions) | tail piece | rounds the decoder was granted |
|---|---|---|---|---|
| A, chunk 32 768 | 1 | 25.33 / 21.57 / 21.38 | = the piece | 0 of 0 boundaries |
| B, chunk 8 192 | 3 | 8.80 7.88 **13.56** / 8.00 7.89 **13.46** / 7.85 7.80 **13.32** | 7.6 K tokens, 13.3–13.6 s | 2 of 2 boundaries |
| C, chunk 4 096 | 6 | 5.95 5.56 5.85 5.67 5.66 **10.98** (rep 3) | 3.5 K tokens, 11.0–11.7 s | 4 of 5 boundaries |

### 2.2 The fit

`fit` over all 42 non-tail pieces of arms B and C (4 starts × 3 repetitions), model `wall = F + tokens/rate`:

```
pieces fitted: 42
  read rate            1758 tokens/s   (0.569 ms a token)
  cost per piece       3519 ms          (chunk size and depth: see the piece tables)
  piece residual       sd 337 ms, worst +1276 ms
  read completion cost 5825 ms mean over 12 last pieces (5453 … 6199 ms each)
```

The two constants reproduce every recorded window without further adjustment:

| arm | model `k·3.52 s + 24 000/1758 + 5.83 s` | measured read wall (TTFT) |
|---|---|---|
| A (1 piece) | 23.0 s | 21.4 / 21.6 / 25.3 s |
| B (3 pieces) | 30.0 s | 29.1 / 29.5 / 31.8 s |
| C (6 pieces) | 40.6 s | 39.9 / 40.5 / 42.0 s |

**The 3.7 s-per-boundary claim in 9F is confirmed as real**: the excess over the uncut read is `(k−1)·F` — B +6.7 s ≈ 2F,
C +16.8 s ≈ 5F. It is not a measurement artefact.

### 2.3 What the 3.5 s is *not* (measured)

* **Not KV depth.** In arm C the five 4 096-token pieces at cumulative depths 0 → 20 480 take 5.56, 5.66, 5.67, 5.85,
  5.95 s — flat to ±3 % while depth grows without bound. Depth does bite, but only later: the same engine reading
  261 716 tokens took 237.5 s alone (`phase9b-1214-specdec-256k/256k-2-summary.json`, 0.91 ms a token) and 438.3 s /
  471.3 s with both slots reading at once (`phase9c-1214-parallel-256k/par2-4-engine-window-phase3.log`, 1.68–1.80 ms a
  token) — 3 to 6 times dearer per token than these 24 K reads, which is a depth and contention effect the 24 K
  experiment cannot see and does not need to explain.
* **Not the decoding conversation stealing wall time.** In the arms where rounds did run, the window's wall exceeds the
  sum of its own pieces by 0.08–0.33 s in total (§4) — the whole of the interleaved decode work inside a 30–41 s read.
* **Not chunk-size inefficiency.** `F` comes out the same for 8 192-token and 4 096-token pieces (3.5 s each, sd 0.34 s
  over both), so the cost is per run, not per token and not per unit of batch granularity.
* **Not an unconditional per-run overhead either.** In the idle logs a read of 1 token costs `0.0 s` (24 such lines in
  the 9D/9F/9C logs; `phase9g-timeline.py reads`). A run only pays ~3.5 s when it has to re-establish the prompt path's
  borrowed room, not when that room was already kept.
* **Not expert-cache misses.** Every request line in these runs ends `expert cache 100.0 % hit`, so the CPU-lane experts
  were never re-fetched from disk during the pieces.

What is left, and it is where the source points: each run of chunks borrows VRAM room for the prompt path
(`borrow_begin`/`borrow_end`) and streams the CPU-lane experts it needs; `DS4_PROMPT_KEEP_LEND`
(`ds4_model.cu:2570-2581`, default on, `0` = hand back after every part) exists precisely to keep that lend **between the
parts of one prompt**, and the source documents the cost being paid when it does not hold: *"a run of chunks has a fixed
cost of its own, the CPU lane's experts streamed for it: a point near the prompt's tail read alone cost as much as the
rest"* (`ds4_main.cpp:1966-1968`). Whether the keep survives a second conversation's VRAM pressure is **not measured** —
`lend_hold()` is gated on `took == n && !run_end && whole != nullptr` (`ds4_model.cu:25109`), conditions the 9F evidence
cannot see. That single question is the whole of §6 and §7.

### 2.4 The second cost 9F did not separate: the read's completion, 5.8 s

The last piece of every read carries ~5.8 s beyond its tokens (12 of 12 measurements, 5.45–6.20 s), and it is paid by
every arm including the uncut control, so it is **not** boundary overhead — but it is inside one uninterruptible turn,
which makes it the binding constraint on the ≤6 s interruption target (§5.3). It coincides with the tail structure the
source warns about and with the first full forward of the prompt (`prompt_piece` finishing, then `start_answer`
sampling the first token inside the same turn, `ds4_main.cpp:2533`).

---

## 3. The 16.71-second silence (C-2, repetition 3)

The engine's own lines and the client's own SSE clock, on one axis (from `timeline`; alignment is to the engine's
second-granularity log stamps, ±1 s):

```
piece    tokens   wall ms   arrivals in the piece
    1      4096     5945.2   (burst of 1 at +5.98 s)
    2      4096     5562.1   (burst of 6 at +11.60 s)
    3      4096     5845.4   (burst of 3 at +17.49 s)
    4      4096     5667.1   (burst of 2 at +23.19 s)
    5      4096     5656.4   (nothing)
    6      3530    10980.1   (nothing)
window closes at +39.87 s; 661 arrivals in the next 12.56 s at 52.5 tok/s
```

* **Eligible: yes.** The decoding request held its place throughout — 13 content deltas arrived inside its own slot's
  39.87 s prefill window, and 661 more flowed at 52.5 tok/s the moment the read ended. It was never cancelled, never
  truncated, and its final line is `1000 generated in 58 392 ms … drafts 485 of 624 kept, DSpark 480 of 614`.
* **The silence is one skipped round plus one long piece, not a mystery gap.** Bursts land ~5.7 s apart (one per piece
  boundary) for four boundaries, then the fifth boundary delivers nothing and the 10.98 s tail piece follows: 23.19 →
  39.90 s = **16.71 s** ✓ the recorded `longest_silence_ms` = 16 678.8. Which boundary is silent varies by repetition
  (piece 1 in `C-2` rep 1, piece 5 in rep 3), i.e. it is not the last-boundary rule alone.
* **Not frontend buffering.** Three independent arguments: the engine flushes after every token line
  (`ds4_main.cpp:2195-2204`, `T %d` then `fflush(stdout)`, no `setvbuf` anywhere in `src/ds4` or `serve/server.py`); the
  frontend flushes after every SSE event (`server.py:8441-8442`, and 8461-8468 on the other path); and the client
  resumed at the *normal* 52.5 tok/s rather than in a released backlog — 16.7 s of withheld tokens (≈ 880 of them) would
  have arrived as a burst, not as 12.5 s of steady output. An 8 KiB `wfile` buffer cannot fabricate a stall longer than
  the token gap that filled it, and no tokens were being produced.
* **Open, and only one bit open:** did the fifth boundary's round fail to run, or run and commit nothing visible? The
  window's wall exceeds its piece walls by 0.21 s, which is ~4 rounds of ~50 ms or ~5 of 45 ms — arithmetic cannot tell
  4 from 5. The engine already measures per-round time and tokens (`dec_ms[n]`, `dec_tok[n]`,
  `ds4_main.cpp:3124-3132`) and prints them only in the Monitor line (`2793-2796`), which goes to **stdout**, where the
  frontend drops anything that is not a tagged protocol line (`server.py:1490`, `_TAGGED`; `:1503`). This is the one
  sub-question the next run can settle for nothing.

---

## 4. Recounted starvation metrics, with bounds and censoring

`recount` over the five 9F starts plus the two 9D starts that have clocks. Window = the arriving request's own read:
`[t_send, t_send + ttft]`. A round counts only if its burst starts more than 1 s after the window opens, because tokens
already in flight when the read began keep arriving for ~0.2–0.5 s past `t_send` (that is what made 9F's first-pass
guard fail: it demanded a clock *strictly inside* the window and arm A's only arrivals were in-flight ones).

| start | rep | window s | pieces (tokens) | piece walls s | tail ms | Σ piece s | rounds granted | arrivals in window | longest silence ms | step gaps p50/p95 | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A-1 | 1 | 25.35 | 24000 | 25.33 | 25 327 | 25.3 | 0 of 0 | 6 (6 in flight) | 25 340 | censored (0 gaps) | starved |
| A-1 | 2 | 21.58 | 24014 | 21.57 | 21 573 | 21.6 | 0 of 0 | 0 | 21 579 | censored (0 gaps) | starved |
| A-1 | 3 | 21.40 | 24010 | 21.38 | 21 381 | 21.4 | 0 of 0 | 0 | 21 404 | censored (0 gaps) | starved |
| B-1 | 1 | 31.78 | 8192,8192,7616 | 9.45 8.36 13.88 | 13 882 | 31.7 | 2 | 7 (0 in flight) | 13 900 | censored (0 gaps) | round at every boundary |
| B-1 | 2 | 29.90 | 8192,8192,7630 | 8.14 8.02 13.62 | 13 625 | 29.8 | 2 | 9 (3 in flight) | 13 641 | 0 / 8 063 | round at every boundary |
| B-1 | 3 | 29.52 | 8192,8192,7626 | 7.98 7.97 13.47 | 13 470 | 29.4 | 2 | 9 (3 in flight) | 13 484 | 0 / 8 010 | round at every boundary |
| B-2 | 1 | 30.32 | 8192,8192,7616 | 8.80 7.88 13.56 | 13 557 | 30.2 | 1 of 2 | 4 (3 in flight) | 16 737 | **censored (1 gap)** | one boundary silent |
| B-2 | 2 | 29.48 | " | 8.00 7.89 13.46 | 13 457 | 29.3 | 2 | 10 (1 in flight) | 13 469 | 0 / 7 935 | round at every boundary |
| B-2 | 3 | 29.07 | " | 7.85 7.80 13.32 | 13 319 | 29.0 | 2 | 8 (1 in flight) | 13 339 | 0 / 7 854 | round at every boundary |
| C-1 | 1 | 41.97 | 4096×5, 3520 | 6.77 5.71 5.97 5.79 5.80 11.72 | 11 720 | 41.8 | 4 | 15 | 11 721 | 0 / 6 822 | one boundary silent |
| C-1 | 2 | 41.17 | 4096×5, 3534 | 6.11 5.63 5.96 5.77 5.82 11.66 | 11 664 | 41.0 | 4 | 13 | 17 534 | 0 / 6 008 | one boundary silent |
| C-1 | 3 | 40.52 | 4096×5, 3530 | 6.00 5.60 5.89 5.71 5.73 11.38 | 11 376 | 40.3 | 4 | 13 | 17 155 | 0 / 5 929 | one boundary silent |
| C-2 | 1 | 41.33 | 4096×5, 3520 | 6.62 5.63 5.90 5.72 5.67 11.59 | 11 593 | 41.1 | 4 | 8 (3 in flight) | 12 311 | **censored (5 gaps)** | one boundary silent |
| C-2 | 2 | 40.77 | 4096×5, 3534 | 6.07 5.59 5.88 5.69 5.76 11.55 | 11 552 | 40.5 | 4 | 15 | 11 555 | 0 / 6 122 | one boundary silent |
| C-2 | 3 | 39.87 | 4096×5, 3530 | 5.95 5.56 5.85 5.67 5.66 10.98 | 10 980 | 39.7 | 4 | 13 | 16 679 | 0 / 5 888 | one boundary silent |

Phase 9D's four starts recount only partly: its clock file carries no request tag at all (only a thread id and a `t0`),
which is why its own guard reported "no token clock inside the other slot's prefill" — the harness could not match a
clock to a request — and clocks survived for only two of its six answers. Where they did, both read windows were
starved the same way arm A is: `A-2` rep 3 — window 21.19 s, 1 arrival (in flight at open), 0 rounds granted, longest
silence 21 169 ms; `B-2` rep 3 (`DS4_DRAFT_COST=1`) — window 21.16 s, 1 arrival, 0 rounds granted, 21 152 ms. The
remaining four windows have no clock and are reported as censored, not as zero.

That matters for 9F's headline row. 9D's own summary for the arm A windows it did time carries
`"note": "fewer than 5 gaps: no stall figure quoted"`, yet the borrowed control in `table-pause-clocks.md` prints
`LONGEST STOP (ms, mean) 21674.733 / worst 22790.9` for those same runs. Those figures are the **clipped window length**
(a starved window whose only arrivals were in-flight tokens), not a measured inter-token gap: 22 790.9 ms against a
22.78 s window, and the recomputation of the one clock that survived gives 21 169 ms against a 21.19 s window. Quote them
as "no token at all for the whole read", which is what they are, and not as a latency distribution.

Recomputed `longest_silence_ms` matches the harness figure in all six windows where 9F recorded one
(`B-2`, `C-2`: 8/16 737.3, 10/13 469.3, 8/13 339.2, 8/12 311.0, 15/11 554.8, 13/16 678.8 → identical to ±0.4 ms).
Censoring to carry forward: **all three arm A windows** (no round at all, 0–6 arrivals, gaps unmeasurable),
**`B-2` rep 1** (1 round, 4 arrivals) and **`C-2` rep 1** (5 gaps) — p50/p95 step gaps from these are not
measurements. Note p50 = 0 ms everywhere: rounds deliver tokens in bursts (DSpark keeps ~1.6 tokens per round:
485 kept of 624 offered), so p50 inter-token latency is meaningless under contention and only the bounded-window longest
silence and p95 carry information.

Consequences for 9F's decision row: the measured interruption ceiling is *the tail piece plus at most one silent
boundary* — 21.4–25.3 s (A), 13.3–16.7 s (B), 11.6–17.5 s (C) — and chunk shrinking moves the ceiling only as far as
`F + tail` lets it, which is why C is barely better than B despite 17.5 s of extra fixed cost.

---

## 5. Source trace, and O1/O2 against the measurements

### 5.1 The path, with the switches that actually matter

* One serve thread, one event, one turn at a time; a turn cannot be preempted (`ds4_main.cpp:2645-2648` comment,
  `kTurn` at `3135`).
* Which turn runs next: `queue_turn` (`3105-3133`) — if a prompt is reading and either nobody is answering or a piece is
  due, the read gets the turn; otherwise a decode round. With nothing set (`MAYA_DS4_READ_PIECE` 1 chunk-stage a piece,
  `READ_ROUNDS` 1 round between pieces, `READ_SHARE` unset = "off" per the comment at `2371-2373`) this is strict
  alternation piece/round, which is what §3's bursts show.
* `piece_due()` (`2657-2661`) counts rounds since the last piece; `rounds` resets after each piece (`3121`).
* A turn's piece is one `prompt_piece` call (`2516-2534`, loop at `1956-1961`), bounded by the chunk, the model's feed
  unit, and the next restore point (`upto`, `1964-1965`).
* Rounds are cheap and never overlap a piece: window wall − Σ piece walls is 0.01–0.02 s in arm A (where no round runs
  at all), 0.08–0.18 s in arm B and 0.17–0.33 s in arm C, where 2–4 rounds did run. The interleaved decode work is a
  few per cent of a read, never seconds.

### 5.2 A yield mechanism already exists — and is wired backwards for this case

`Model::set_yield(std::function<bool()>)` (`ds4_model.hpp:309`, `ds4_model.cu:29129`) is polled inside the chunk-run wait
loop (`ds4_model.cu:25032`), and a yielding run **ends at a chunk every device has reached, keeping the chunks before it
read** (`1383-1392`, `25103-25106`, `fed_n`), sharing the Stop machinery and `kYieldSlack = 1`. No new GPU
synchronisation is needed to cut a read short — the plumbing is production code, used for `STOP`.

But the serve loop installs it only when the read is **alone**: `read_turn(*a, alone ? a->r.ids.size() : read_piece,
alone)` (`ds4_main.cpp:3094`) and `if (yield) m.set_yield(...)` (`2519`), the callback being "a stdin line is waiting".
So when a second conversation is decoding — exactly the starvation case — the read piece cannot yield at all; and even
when it is installed, the cut can only land on a chunk of the run, which for the default 32 768-token chunk and a 24 K
prompt does not exist. 9F's arm A behaviour (0 rounds in 21–25 s) is this, not an accident of timing.

### 5.3 Reassessed: O1 (chunk size) and O2 (chunk-boundary yield)

Both targets — interruption ≤ 6 s and ≥ 80 % (preferably ≥ 90 %) of the uncut prefill throughput — reduce to the same
two measured constants, because cutting a prompt into `k` runs costs `(k−1)·F` extra and bounds the longest
uninterruptible stretch at `F + chunk/rate` (plus the tail piece, which is one run of `F + n_tail/rate + 5.8 s`).
`targets` prints it for the fitted `rate = 1758 tok/s`, `tail = 5.83 s`:

| per-run cost `F` | 24 K prompt, stop ≤ 6 s, retain ≥ 80 % | same at ≥ 90 % | 256 K prompt, ≥ 80 % | 256 K, ≥ 90 % |
|---|---|---|---|---|
| 0.25 s | 3 runs, chunk 8 000, stop 4.8 s | ✓ | 26 runs, chunk 10 038, stop 6.0 s | ✓ |
| 0.50 s | 3 runs, chunk 8 000, stop 5.1 s | ✓ | 27 runs, chunk 9 666, stop 6.0 s | ✓ |
| 1.00 s | 3 runs, chunk 8 000, stop 5.6 s | ✓ | 30 runs, chunk 8 700, retain 84 % | ✗ |
| 1.25 s | 3 runs, chunk 8 000, stop 5.8 s | ✗ | 32 runs, chunk 8 156, retain 80 % | ✗ |
| 1.50 s | 4 runs, chunk 6 000, retain 82 % | ✗ | ✗ | ✗ |
| 2.0–3.0 s | ✗ | ✗ | ✗ | ✗ |
| **3.52 s (today)** | **✗ no cut meets both** | ✗ | ✗ | ✗ |

* **O1 alone is spent.** It is a one-knob way of buying `chunk/rate` at the price of `k·F`, and with `F = 3.52 s` no
  point on that curve satisfies both targets — exactly what 9F measured (53 % retention for a 16.7 s ceiling). It stays
  useful only as an *instrument*: chunk 4 096 is the finest boundary the current code can be made to honour, and its
  measured `F` is the number to attack.
* **O2 is necessary but not sufficient, and its shape changes.** The change is small (pass a yield predicate that also
  means "another conversation has not had its round this turn" instead of `alone`, `ds4_main.cpp:3094` + `2519`); the
  engine side exists. But every yield ends a run, so each yield costs `F`: today a boundary every 4 096 tokens means 5
  extra runs on a 24 K prompt, 17.6 s of the 40.6 s read — measured, that is arm C's 53 % retention. The same code at
  `F = 1.0 s` gives a 5.6 s ceiling at 91 % retention. **O2 is worth writing only together with, or after, a reduction
  of `F`.**
* **The tail must be handled in whichever design wins.** Its 5.8 s of completion work sits inside the last piece's turn
  (`prompt_piece` → `start_answer` at `ds4_main.cpp:2533`), so even an ideal per-chunk yield cannot get a 24 K read's
  worst interruption below ~11 s unless the completion work is either cut short by the same yield or overlapped.
* **The silent boundary is a scheduling bug worth fixing on its own** (one boundary per read yields no token, §3), and it
  is worth 5–6 s off the measured ceiling in arm C for a few lines.
* **Nothing in 9E's list of hazards is triggered by what is proposed here**: KV slots stay per-conversation (the yield
  keeps chunks read, `fed_n`), the family contract that prefill and decode never share a step is preserved (the cut hands
  the turn over, it does not merge steps), and DSpark state is per-request. What it does touch: the lend/recent-slot
  behaviour (`ds4_model.cu:12771`, `15027`, `19375`) — keeping a prompt's room is documented to *disable the recent-expert
  copy* while held, which is a decode-side optimisation, so an over-eager keep can slow the decoding conversation. That
  is a measured-able risk, not an assumed-safe one.
* **Upstream or Kestrel?** The piece/round scheduler, the read-line bench, the yield hook and `DS4_PROMPT_KEEP_LEND` are
  all in `src/ds4/*`, i.e. Kestrel's own DS4 engine (9E reached the same conclusion; nothing in the trace runs through
  upstream llama.cpp paths).

---

## 6. The profiling patch (designed, not applied)

Goal: attribute the 3 519 ms per run, and settle the silent-boundary question, with **no added GPU synchronisation** and
one engine start. Four points, all reusing counters the engine already keeps:

1. **Per-piece GPU time** — in `read_turn` (`ds4_main.cpp:2520-2527`) take `Stats p0 = m.stats()` before `prompt_piece`
   and call the existing `prof_line(p0, m.stats())` (`248-300`, `DS4_PROF`) after, under `read_prof`. Two counter reads
   per piece; `prof_line` already prints GPU ms by stage, CPU-lane wait, helper stream waits, attention and Engram splits.
   *Expected finding*: either `CPU-lane wait`/`grouping + lane fetch` carrying ~3.4 s (the re-stream hypothesis, hence the
   lend) or `between layers`/sync carrying it (the pipeline-ramp hypothesis).
2. **Per-run identity** — one stderr line per run inside `prompt_piece` (`1956` loop head): tokens it was asked for, its
   `upto` cut, `feed_unit`, whether `borrow_begin` had to borrow, and `lend_held`'s state. Settles how many runs a piece
   really is and whether the keep held: the difference between `k` runs and `k+1` runs, and whether `whole != nullptr`
   held at `ds4_model.cu:25109`.
3. **Per-round outcome** — print, under `read_prof`, `round_turn`'s existing `dt` and `busy_n − n0`
   (`ds4_main.cpp:3126-3131`) as `round: request N, x tokens in y ms`. Settles §3's open bit (skipped versus silent) and
   gives round cost for free.
4. **Route the totals we already have to stderr** — the Monitor's STAT line with `turns_text()`
   (`dec_tok_n`/`dec_ms_n`/`pp_tok_n`/`pp_ms_n`, `2415-2428`) currently goes to stdout (`2796`) and is dropped by the
   frontend's tag filter (`server.py:1490`, `1503`): no evidence line in any phase-9 directory has ever carried them.
   Writing the same text to stderr beside it makes the piece/round split per conversation visible per 8 tokens, with no
   new counters.

Cost: ~25 lines, one recompile of the HIP target, no behaviour change when `MAYA_DS4_READ_PROF` is unset (all four are
inside `if (read_prof)` or the existing `DS4_PROF` gate). Rollback: delete the patch or run the shipped
`e2e834d00ab5` binary; the harness already fails closed if the running executable's SHA-256 is not the recorded one, and
the phase-9C/9D/9F harness keeps per-start directories, so an instrumented run cannot contaminate old evidence.

---

## 7. Recommended next experiment — Phase 9H (≈ 25 minutes of engine time)

**9H-A, attribute `F`** (no rebuild if `DS4_PROF=1` already prints the read window; otherwise + the §6 patch, +1 build):
arm C conditions (chunk 4 096, parallel 2, 262 144 ctx, DSpark on, `DS4_DRAFT_COST` unset), 3 repetitions of the 9F
asymmetric workload, `DS4_PROF=1` + the §6 lines. Output: `F` split into CPU-lane streaming / synchronisation / ramp /
bookkeeping. Budget 10 min.

**9H-B, test the lend hypothesis by switch, not by code:** the same workload with `DS4_PROMPT_KEEP_LEND=0` against the
default, 2 repetitions each, chunk 8 192 (three pieces, so the contrast is ×2). If `F` grows with `=0`, the keep is
already partly working and the remaining cost is elsewhere; if `F` is unchanged, the keep is not holding under two-slot
pressure and the fix is in `lend_hold`'s gating (`ds4_model.cu:25109`) — the smallest maintainable change, opt-in.
Budget 15 min. Same memory gates as 9F (≥ 2 048 MiB free discrete VRAM, ≥ 8 GiB MemAvailable, abort on breach, verify
recovery after shutdown); report `expert cache` hit rate and per-slot decode rate, since a kept lend is documented to
disable the recent-slot copy.

**Acceptance criteria for a candidate fix (measured, not argued):**

| criterion | threshold | how |
|---|---|---|
| per-run read cost | ≤ 1.0 s (from 3.52 s, sd 0.34) | `fit` on the new piece lines |
| longest bounded-window interruption | ≤ 6.0 s at 24 K, tail piece included | `recount` |
| prefill throughput | ≥ 90 % (floor 80 %) of the same binary uncut | `wall prefill` both arms |
| single-slot decode | no regression against 55.5–55.6 tok/s | 9F's solo probe |
| dual-slot 256 K capacity | unchanged, one 9G-scale confirmation only | reuse the 9C harness, not a new sweep |
| correctness | byte-identical answers across arms; 3/3 needles; 0 truncations, 0 OOM | existing harness checks |
| silent boundaries | 0 windows with a boundary that yields no round | `recount` rounds-granted column |

Then, and only then, the O2' yield (predicate covering waiting rounds + the tail piece), whose value the §5.3 table shows
is contingent on `F` reaching ≤ 1.0–1.5 s.

---

## 8. Objectives, and what is still only inferred

Against 9F's targets: ≤ 6 s interruption is **not** met today (measured 11.6–25.3 s depending on arm and window);
≥ 80 % prefill retention is met only by not chunking at all (arm B 73 %, arm C 53 %); solo decode unchanged
(55.5/55.6 tok/s) and DSpark, answer bytes, needle hits, context capacity and memory floors were preserved in every arm.
The two targets can coexist on this hardware — the arithmetic in §5.3 says so — **but only below a per-run read cost of
about 1.0 s (24 K, 90 %) or 1.25 s (256 K, 80 %)**, i.e. after roughly two thirds of today's boundary cost is removed.
No scheduling redesign reaches them while `F` is 3.5 s.

*Measured in this phase:* all five 9F starts and the two usable 9D starts recounted and cross-checked against the
recorded figures (identical where recorded); `rate = 1758 tok/s`, `F = 3519 ms` (sd 337 ms), completion cost 5 825 ms
(12/12); the flatness of per-piece cost against KV depth to 20 480 tokens; rounds' total share of the read windows
(0.21–0.33 s); the piece-by-piece attribution of every silence in arm C; the client-side proof that nothing was buffered;
the exact provenance of 9F's borrowed control and of its three first-pass guard failures.

*Inferred, not measured:* that `F` is the prompt path's borrow/lend and CPU-lane re-stream (the source says a run of
chunks pays exactly that; the numbers do not yet name it); that the keep does not hold under two-slot pressure; whether
the silent boundary is a skipped round or an unproductive one; whether the 5.8 s completion cost is the first full
forward, the checkpoint, or the pipeline's tail.

*Untested:* every intermediate context between 32 K and 256 K under parallel 2 (out of scope, unchanged from 9C); four
slots; DSpark-off; EXL3; any yield installed while a decode is waiting (the code path exists but has never run here);
`DS4_PROMPT_KEEP_LEND=0`; the §6 patch.

Nothing in this phase touched production, llm1, upstream, GitHub, or the rig.
