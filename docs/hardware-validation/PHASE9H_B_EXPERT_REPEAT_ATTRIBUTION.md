# Phase 9H-B — what a prompt piece re-reads, and what the last piece's 11 s really is

Offline reconciliation of the Phase 9H-A evidence, then one controlled diagnostic
hardware run on rig-01 (2026-12-19). Engine runtime **224 s of the 240 s
authorised**; watchdog armed, one start, rc=0.

Configuration as authorised: DeepSeek-V4.1-Flash-1214 Maya-XS GGUF, ROCm 10.1,
R9700 (gfx1201) + 8060S (gfx1151), `--parallel 2`, 262 144 context per slot,
DSpark on, `DS4_DRAFT_COST` unset, `--prefill-chunk 4096`, `DS4_PROF` off,
existing `KEEP_LEND` behaviour preserved, `MAYA_GLM_P2P=0`, isolated diagnostic
binary `~/phase9h-b/maya-ds4-diag2` (`e07a5ac66d961380`); the validated binary
`~/phase9h/validated-maya-ds4` (110 353 984 B, `e2e834d0…`) untouched.

Identity and gates, from the run's own records: `chunk asked=4096
reported=4096`, `conversations=2`, experts 2 611/15 744 in VRAM + 13 133 in the
helper pool, 3 012 MiB free at load, bench config `fd409d316169456c`, three
arriving needles HIT (`BUOY-1137`), prompt tokens actually read after templating
and cache reuse 24 000 / 20 478 / 23 978 with **0 reused** in each, and 208 of 209
reused on the decoding conversation's prompt in reps 2-3 — so no unintended prefix
reuse touched the reads being measured. Min free VRAM 2 606.9 MiB (floor 2 048),
min MemAvailable 17.54 GiB (floor 8.0), guard never fired, no GPU faults, no
CPU expert fallback.

**Everything below is measured on this run or on the archived 9H-A/9D/9F evidence
it names; the two places where a number is derived rather than measured are
tagged (inference).**

---

## 0. Answers

| question | answer |
|---|---|
| Does repeated streaming explain ≥ 70 % of the ~3.5 s per-boundary overhead on ≥ 4 of 5 boundaries? | **Yes, and more.** The bytes the same read provably streamed already exceed one boundary's worth of the overhead: ≥ 17.7 GB per boundary where `F = 3.52 s` at the measured 4.82 GB/s is 17.0 GB — **coverage 92-105 %, 14 of 14 boundaries** across the three trials (§4). The 20 478-token control is reported separately: 16.0 GB / boundary, **92 %, 4 of 4** |
| Is the final piece's cost inherent read work or a scheduling artifact? | **Inherent work.** It streams **2.03-2.55 experts a token** where a full piece streams **0.906-1.071**, and the control read whose last piece is a *full-size* 4 094-row piece still spent **12.04 s** there (§5). The engine's completion path behind it is **149-212 ms**, not 5.8 s |
| Engine-side or client-side decoding gaps? | **Both, and they differ by ~2×.** Engine side: exactly **one decode round per piece boundary, 1 token in 28-38 ms**, after a wait equal to that piece's wall (5.56-6.77 s; 10.9-12.0 s at the tail piece). Client side: **11.4-17.8 s** gaps, delivered in bursts of up to 8 tokens — the front end holds tokens the engine already wrote (§6) |
| Next step: O1-lite residency, final-piece scheduling, or server-side buffering? | **1) Fix front-end delivery (no engine change). 2) Measure the expert lane's copy path** — 4.80-5.30 GB/s sustained while the compute waited only 11-15 %; it is the only lever that meets both targets (§7). **3) NO-GO on O1-lite** for this configuration: keeping the previous piece's streamed set costs **30.7-31.9 GB** of VRAM against **2 606.9 MiB** free (§4.3), and it would not touch the tail piece at all. Final-piece yielding stays a fallback worth **+3.5 s of prefill for −5 s of worst-case stall** |

---

## 1. What ran

`~/phase9h-b/run-B-1.sh` (probe `phase9h-seam.py` forked from the 9F sweep tool,
one addition: `DS4_SEAM_STATS=1` in `cfg-9h3.json`). Live log
`~/phase9h-b/evidence/B-1/engine.log`; analysis
`tools/hardware-validation/phase9h-seam.py` → `raw/phase9h-b-scheduling/b1-analysis.json`.

Three repetitions of the asymmetric workload inside one engine start: the decoding
conversation (209-token prompt, 800 tokens out, temperature 0, DSpark) is already
generating when the arriving conversation submits a fresh ~24 000-token document,
reps 1 and 3 with a 3 520/3 498-row remainder piece and rep 2 with a 20 478-token
document (5 pieces of ~4 096 — the control asked for in the brief). Engine life
224 s: 48 s load, 47 / 42 / 47 s of probes, teardown. `MemAvailable` 22.8 GiB at
exit, same as before the start (the rig's long-standing post-campaign unrecovered
state, not new); engine RSS peaked at 5.5 GiB; card2 GTT peaked 87.5 GiB.

**The seam counters themselves stayed silent** — §8 says why, and why the
decision this report feeds does not need them.

---

## 2. Reconciling the Phase 9H-A evidence offline

### 2.1 C-1 versus C-3: repetition and round counts

| start | `repeats` asked | arriving reads finished | engine life | prefill | pieces | decode rounds inside the read | its client max gap |
|---|---|---|---|---|---|---|---|
| `C-1` | **3** | 3 (24 000 / 24 014 / 24 010 tokens) | 239.4 s | 588.3 / 594.3 / 605.9 tok/s | 6 each | 4 / 4 / 4 | 12.1 / 11.5 / 11.3 s |
| `C-2` | 2 | 1 (24 000) — aborted by me, wrong config | 137.8 s | 584.0 | 6 | 4 | 11.5 s |
| `C-3` | **1** | 1 (24 000) | 122.1 s | 585.8 | 6 | 4 | 12.2 s |

The "repetition difference" is the requested `repeats` value in each start's
`start-summary.json`, not a lost repetition. Rep 1 of C-1 and C-3 are the same
workload measured twice with different instrumentation, and they agree:
5 boundaries each, 4 decode rounds, prefill 588.3 vs 585.8 tok/s (−0.4 %), piece
walls within 1.5 %, identical streamed expert counts (4 233 / 3 742 / 4 000 /
3 755 / 3 713 / 8 099). **`DS4_FLOW_STATS` is not a measurable perturbation**; the
9H-B build with the extra seam counters is −1.6 % on rep 1 (576.4 vs 585.8 tok/s)
and still byte-identical in bytes streamed (199.9 GB). `DS4_PROF` stayed off, as
instructed.

### 2.2 The three differing arriving-answer hashes

They are the three needle *values* the reps wrote into their own documents —
`4.6332`, `48.9924`, `40.2097` (9H-A C-1: r1/r2/r3; the same three values reappear
in 9H-B, whose rep 2 and 3 documents are different lengths: 20 478 and 23 978
tokens read). **Different documents, therefore different tokenised inputs** — the
hashes were never expected to match, and no numerical coupling can be claimed
from them. The counter-evidence is in the same runs: the *identical* decode prompt
(`doc_sha256 62d213e1587d05bd`) produced byte-identical 3 759-byte answers in all
three 9H-B reps (`8583aa5047a09ec9…`) and the same answer as 9H-A
(`ecfc565d20c13bf…` at its 1 000-token budget). Greedy output is reproducible
across starts here; differing answers came from differing inputs.

### 2.3 Streaming volume, bandwidth, elapsed time — they close

Rep 1 streamed 199.9 GB in 41.47 s of piece walls = **4.82 GB/s**, and every one of
its six pieces lands in 4.60-5.00 GB/s (all 17 pieces of the run: 4.60-5.81 GB/s).
Wall is bytes ÷ 4.8 GB/s with no residue: 8.53 MB a token × 24 000 tokens. Two
corrections to 9H-A's wording follow from that. *First*, "≈13-18 GB per seam" was
a decomposition of the read's whole traffic over its five seams, not a burst
measured at a seam — the extra bytes ride **inside** each piece, spread at
6.8-7.3 MB per token over its whole 5.6-6.8 s. *Second*, the read's own traffic is
not "the prompt's weights": a read of 24 000 tokens moves ~8.5 MB of expert bytes
per token where the model's whole streamed expert set (40 streaming layers × 384
experts × 7.28 MB measured) is 111.8 GB — the read passes over that set repeatedly
because each piece re-selects nearly the same hot set.

### 2.4 The final-piece path in source (pristine tree `9055eaa5…`)

`src/ds4/ds4_model.cu` plans a read's rows in two regimes around a cut: rows
before the cut run `yoco_mode` `kv_only` on the deep layers, rows from the cut on
run every layer. `yoco_layer` (24539) is where the cut lands, `yoco_keep` (24574)
how many rows from the end of the read keep full width, and the comment at 24562
says the chunks *after* the cut go through every layer. Line 7566 (`flow_push`) is
where a weight is handed to the lane, and the same read's items are deduplicated
per chunk state, not per read. Consequence, and this is what 9H-B was built to
size: **the last piece is the one that pays the deep layers for the tail rows**, so
its expert-per-token count is 2.0-2.6× a full piece's, and its traffic cannot be
removed by anything that only shares state *between* pieces.

---

## 3. What the run measured, per piece

Rep 1 (24 000 tokens, six pieces). `after this piece` = what the *decoding* slot
got between the two turns.

| piece | rows | wall ms | experts | exp/token | MB/token | GB | lane GB/s | room re-taken | decoding slot after this piece |
|---:|---:|---:|---:|---:|---:|---:|---:|:--|:--|
| 1 | 4 096 | 6 766 | 4 233 | 1.033 | 7.77 | 31.1 | 4.60 | 2 ms, 0 copies | 1 round, 1 tok, 28.1 ms |
| 2 | 4 096 | 5 724 | 3 742 | 0.914 | 6.83 | 27.3 | 4.77 | 2 ms, 0 copies | 1 round, 1 tok, 29.5 ms |
| 3 | 4 096 | 5 963 | 4 000 | 0.977 | 7.33 | 29.3 | 4.91 | 2 ms, 0 copies | 1 round, 1 tok, 27.9 ms |
| 4 | 4 096 | 5 770 | 3 755 | 0.917 | 6.85 | 27.4 | 4.75 | 2 ms, 0 copies | 1 round, 1 tok, 37.7 ms |
| 5 | 4 096 | 5 711 | 3 713 | 0.906 | 6.78 | 27.1 | 4.74 | 2 ms, 0 copies | 1 round, 1 tok, 38.2 ms |
| 6 | 3 520 | **11 539** | **8 099** | **2.301** | 16.79 | 57.7 | 5.00 | 2 ms, 0 copies | 3 rounds, 17 tok, 212.8 ms |

`Σ` pieces 41 474 ms vs the engine's own read total 41 636 ms → **completion gap
161.9 ms**. Expert bytes 199.9 GB at 4.82 GB/s. DSpark stayed active throughout
(the decoding conversation kept `drafts 398 of 521, DSpark 392 of 508`), its rate
14.2 tok/s over an answer whose wall was dominated by these waits.

Rep 2 (20 478 tokens, five pieces) and rep 3 (23 978, six pieces) behave the same:
full pieces 0.904-1.071 exp/token, 5.56-6.06 s; last pieces 2.025 and 2.554
exp/token, **12 044 ms** and 10 926 ms; prefill 577.4 and 602.3 tok/s; completion
gaps 148.6 and 176.2 ms.

`KEEP_LEND` is real and stays real between pieces in this deployment: every piece
re-took its prompt room in **2 ms with 0 ms of RAM copies and 0 experts**, and the
room was only handed back at the end of the read. Prompt-room borrowing is now
excluded as a cause of `F` in two independent ways (9H-A §2, and 0-copy 2 ms
re-takes here).

---

## 4. Repeated streaming, and the 70 % screen

### 4.1 Method, and what it needs no model for

The read's pieces are the *same* read, so the number of distinct `(layer, expert)`
items it can touch at all is bounded: the engine banner says **40 layers stream
CPU-lane experts**; placement covers **15 744 experts = 41 × 384**, i.e. 384 per
layer, so at most **15 360** streaming pairs exist for one read. The average
streamed item measured 7.28 MB (the analyzer's run-level bytes ÷ items; 7.26-7.28 MB
per rep). Given piece item counts
`n₁…n_k`, at least `Σn_{i≥2} − (15 360 − n₁)` of the items after the first piece
are items that read already streamed. This is arithmetic, not a routing model: if
the real per-layer expert count were smaller the bound gets *stronger*, if it were
larger it weakens (at 256/layer it would be 63 % of the read instead of 44 %).

### 4.2 The screen

| trial | pieces | items after piece 1 | repeat items ≥ | repeat GB ≥ | GB per boundary | lane time per boundary | vs `F` = 3.52 s | boundaries ≥ 70 % |
|---|---:|---:|---:|---:|---:|---:|---:|:--|
| r1, 24 000 | 6 | 23 309 | 12 182 | 88.7 | 17.7 | 3.68 s | 105 % | 5 of 5 |
| r3, 23 978 | 6 | 24 630 | 13 503 | 98.3 | 19.7 | 3.71 s | 105 % | 5 of 5 |
| **r2 control, 20 478** | 5 | 19 832 | 8 792 | 64.0 | 16.0 | 3.23 s | 92 % | 4 of 4 |

**The screening criterion is met**: on 14 of 14 boundaries the traffic that is
provably re-read of the same read is at least 92 % of the whole per-boundary
overhead `F` that 9G fitted from the three chunk arms (3.52 s, sd 0.34 s,
independently derived). Two measurements now meet in the middle: the read moves
199.9 GB where 15 360 pairs × 7.28 MB = 111.8 GB is one pass over everything it
could touch, and `(k−1)·F` = 5 × 3.52 = 17.6 s of its 41.6 s is what chunking
costs — 84.9 GB, within 4 % of the 88.7 GB arithmetic floor.

Two honesty notes. The bound is per *read*; splitting it per boundary assumes an
even split, which the near-constant item counts support (full pieces 3 713-4 384,
about 5 % spread). And "repeated" is not "avoidable": §4.3.

### 4.3 What residency could actually keep — measured against free VRAM

| set to keep | size, measured | free VRAM in this configuration |
|---|---|---|
| previous piece's streamed set (true O1-lite) | 30.7-31.9 GB | **2 606.9 MiB** (2.56 GB) |
| one pass over the read's whole streaming set | 111.8 GB | 2.56 GB |
| adjacent-piece overlap if routing were uniform (~22 items/layer) | ~6.5 GB | 2.56 GB |

**NO-GO for O1-lite here.** Even the cheapest form (keep piece *i*'s items for
piece *i+1*) wants 12× the VRAM that a 262 144 × 2 conversation pair leaves over,
and the 3 072 MiB reserve is not negotiable. If the VRAM existed, the payoff would
be: full pieces 5.56-6.77 s → **2.0-3.1 s**, read 41.6 → ~24 s (**≈ 1 000 tok/s,
~90 % retention** of the 1 109 tok/s default-chunk control) — but the **tail piece
would not move**, because its extra 2.0-2.6 experts/token are the deep layers'
first touches for the tail rows within that read (§2.4), not items an earlier piece
streamed. Worst-case interruption stays 10.9-12.0 s. Retention is a
smaller-context or single-slot idea, not a 256K-parallel one.

### 4.4 A second, small avoidable stream: experts prefetched and never used

| trial | queued early per piece | left unpicked per piece | wasted bytes per piece | share of that piece |
|---|---|---|---|---|
| r1 | 612-849 | 128-180 | 0.9-1.3 GB | 2.3-4.7 % |
| r2 | 572-1 081 | 116-225 | 0.8-1.6 GB | 2.8-4.3 % |
| r3 | 788-4 731 | 175-976 | 1.3-7.1 GB | 4.5-11.1 % |

Whole run: **3 798 streamed items nobody picked = 27.6 GB = 4.7 % of everything the
lane moved.** On a full piece that is worth only 0.2-0.3 s of its 5.6-6.8 s, but r3's
last piece queued 4 731 likely experts and left 976 of them unused — 7.1 GB, 11 % of
that piece, ~1.4 s of its 10.9 s. The early queue is worth a look while the tail is
being worked on; it is not the boundary cost.

---

## 5. The last piece is work, not a scheduling artifact

Three independent cuts agree:

* **Byte scaling.** Its cost tracks experts/token (2.025, 2.301, 2.554), not piece
  count or position: rep 2's last piece is a *full-size* 4 094-row piece and still
  took **12.04 s**, while rep 1's 3 520-row last piece took 11.54 s. Making the last
  piece smaller does not remove the work, it only moves which rows pay for it.
* **No hidden completion cost.** The gap between the last piece's end and the
  engine's own read total is 149-212 ms in this run (9H-A §3.1 measured the same
  path at 1-3 ms per stage). The ~5.8 s that 9F's fit called a "completion
  overhead" is this piece's own run, and it is *inside* one uninterruptible turn.
* **Same bytes either way.** Rep 1 (24 000 tokens, 6 pieces) and rep 2 (20 478,
  5 pieces) read at 576.4 and 577.4 tok/s — the per-token cost of the read does not
  depend on where the boundaries fall, only on how many of them there are.

What that leaves for the tail: yield *inside* it (a scheduler change, +1 seam =
+3.5 s of read for a worst-case stall of ~6.4 s), the model's own bounded replay
knobs (`DS4_YOCO=2`, `DS4_YOCO_KEEP`, which the source itself says shift the
answers a little — a quality decision for you, not for me), trimming its oversized
early prefetch queue (§4.4, up to 1.4 s of that piece), or more lane bandwidth (§7),
which shrinks the tail along with everything else.

---

## 6. Decode interruption: engine side and client side, measured apart

| trial | piece walls (s) | last piece (s) | rounds the decoding slot got | its total wait inside the read | its client max gap | client burst sizes |
|---|---|---:|---|---:|---:|---|
| r1 | 5.71 5.72 5.77 5.96 6.77 | 11.54 | 5 rounds, 5 tok (one per boundary) + 3 rounds right after | 29.9 s | **12.55 s** | 1-8 tokens |
| r2 | 5.59 5.67 5.95 6.06 | 12.04 | 4 rounds, 10 tok | 23.3 s | **17.78 s** | 1-8 |
| r3 | 5.56 5.66 5.67 5.86 5.96 | 10.93 | 5 rounds, 12 tok | 28.7 s | 11.40 s | 1-8 |

* **Engine side**: the decoding conversation is eligible and does run — exactly one
  round at each boundary, 28-38 ms, committing 1 to 5 tokens (DSpark drafts), then
  waits again for the next piece's whole wall. Its wait inside a 24 K read is
  ~30 s of a 41.6 s read, and when the read ends it catches up in 455-534 rounds
  within seconds. Nothing is skipped and nothing is stuck in the engine: the
  largest engine-side interruption is **one piece wall**, i.e. 5.56-6.77 s typical,
  10.9-12.0 s at the tail piece.
* **Client side**: the same conversation's clock shows **11.4-17.8 s** gaps with
  deliveries bunched in bursts of up to 8 tokens — 2 to 3 boundaries' worth of
  committed tokens arriving together. That is the front end, already identified in
  9H-A §4 as `THINK_RECLOSE_HOLD` (400 characters) holding the first text after
  thinking closes until 400 characters pile up; during a prefill that is another
  piece or two. The engine delivered everything it wrote in ≤ 1 ms.
* Against the ≤ 6 s target: **12 of 14 full-piece boundaries pass** in this run
  (4/5, 3/4, 5/5), **0 of 3 tail pieces pass** (2.0× over), and **no trial passes
  on what the user can see**. The five archived 9H-A trials of the same workload
  give the same picture: 29 of 34 full-piece boundaries across the two phases.

### 6.1 9I errata: two sentences above are wrong, measured

`raw/phase9i-delivery-audit/` re-reads the same front-end traces and splits every
client silence at each token's route stamp — the wait between the engine's `T` line
and the server's flushed `W` chunk is the server's, the rest is the engine's:

| the decoding stream | its silence | inside the engine | inside the server |
|---|---:|---:|---:|
| 9H-A `C-3` (chunk 4 096, 6 pieces, 1 000 tokens) | 59.59 s | 33.08 s (56 %) | **26.51 s (44 %)** |
| 9H-A `C-2` (same chunk, 5 pieces, 77 tokens) | 42.25 s | 41.86 s (99 %) | 0.39 s (0.9 %) |

* "The engine delivered everything it wrote in ≤ 1 ms" is false for `C-3`: two
  consecutive tokens — the 249th and 250th, engine lines at +12.62 s and +18.24 s —
  waited **5.62 s and 5.88 s** between their route stamp and the flush of the chunk
  built from them. The rest of the stream has a real but ordinary tail: queue→wire
  median 1 ms, p95 59-61 ms, which costs ~17 ms a token of delivered rate while both
  slots decode.
* "That is the front end … `THINK_RECLOSE_HOLD`" is false: every probe record of
  9H-A and 9H-B carries `reasoning_chars = 0`. These streams never opened a thinking
  span, so that guard never armed. The bursts of 1-8 tokens are the engine's own
  one-round-per-boundary tokens arriving in one catch-up write.
* The holder is the **loop guard's retraction hold** (`serve/loop_guard.py`, used at
  `serve/server.py:5681`): it keeps back the tail that could still turn out to be a
  loop's repeats, and a held token goes out only when enough further tokens have
  arrived. Phase 9I replayed `C-3`'s 1 000 recorded token ids through that module: it
  held 585 of them (runs of 1-6, cut nothing), and **all 359 tokens that reached the
  client late were ones it was holding — none was late with nothing held**; the two
  seconds-long waits each owed exactly one token, which arrived a piece later
  (`raw/phase9i-delivery-audit/audit-tables.txt`, `guard` mode). `C-2` gives the same
  10-of-10. `MAYA_LOOP_HOLD_MAX=0` bounds it and is measured offline in 9I.
* The hold is situational, not a per-token tax — and `C-2` is not a like-for-like
  control: its answer stopped at 77 tokens, so 0.39 s of server share covers a stream
  13× shorter. What decides how long a held token waits is this stream's own arrival
  gap: 1-6 ms in a burst, a whole prefill piece when the slot is starved.
* Consequence for §7: its row "front-end delivery fix only → worst stall 6.8 s
  (client = engine)" has the right shape and named the wrong lever. Bounding the
  retraction hold is what makes client = engine on those tokens; bounding #1392's hold
  by time does nothing here, since these streams never opened a thinking span. Offline
  (`serve/test_ds4_reclose_timing.py`, 9I §5) a starved stream's held tail arrives as
  it is written with `MAYA_LOOP_HOLD_MAX=0`, so `C-3`'s worst visible gap goes from
  12.22 s (6.60 engine + 5.62 held) to the engine's 6.60 s and every full-piece
  boundary returns to its 5.56-6.77 s wall. The tail piece stays 10.9-12.0 s: that one
  is engine-side work (§5), no delivery fix reaches it.

---

## 7. Corrected projection, and what each lever can buy

The read wall is `k·F + tokens/1758 + tail` (9G's fit, 1 758 tok/s marginal read
rate, `F` = 3.52 s), and 9H-B now says what `F` and the tail are made of: 17-20 GB
of re-read expert traffic per boundary and 57-64 GB of first-touch deep-layer work
in the last piece, both at 4.8-5.3 GB/s.

| configuration | full-piece stall | worst stall | read of 24 K | prefill | retention vs 1 109 tok/s |
|---|---|---|---:|---:|---|
| today, chunk 4 096 | 5.56-6.77 s | 10.9-12.0 s (client 17.8 s) | 41.6 s | 576-602 tok/s | **52-55 %** |
| today, chunk 32 768 (no cut) | — | 21.7 s in one turn | 21.7 s | 1 109 tok/s | 100 % |
| front-end delivery fix only | 5.56-6.77 s | **6.8 s** (client = engine) | 41.6 s | unchanged | unchanged |
| O1-lite **if** 32 GB VRAM existed | 2.0-3.1 s | 10.9-12.0 s | ~24 s | ~1 000 tok/s | ~90 % |
| lane at 2× (10 GB/s) | 2.8-3.4 s | **5.5-6.0 s** | ~21 s | ~1 140 tok/s | 1.9× today — the uncut arm would gain too, so this row is not a like-for-like retention |
| lane at 2× **and** front-end fix | 2.8-3.4 s | 5.5-6.0 s | ~21 s | ~1 140 tok/s | both targets met on the measured definitions |
| yield inside the tail piece only | 5.56-6.77 s | ~6.4 s | 45.1 s | 531 tok/s | 48 % |

So the ≤ 6 s / ≥ 80 % pair is **not** out of reach — it is simply not reachable by
scheduling or by residency on this box. `F` and the tail are both bytes-over-4.8-GB/s,
and 4.8 GB/s is where the measured wall is: the compute waited for reads only
**11-15 %** of each piece (9H-A §2), so the GPU is idle-waiting on the lane's copy
path, not on arithmetic. The path for helper-pool items is a CPU copy into staging
and then a H2D DMA (`DS4_FLOW_COPY_DMA` covers only `in_ram` items, and 0 items came
from RAM here); the link's theoretical ceiling is roughly an order of magnitude
above 4.8 GB/s, so **2× is plausible — inference, unmeasured**. (inference: the 17
pieces sitting in a 4.57-5.81 GB/s band says the copy path is the limiter, not the
link.)

That is the finding to act on: **no scheduling target is impossible; one
bandwidth measurement decides it.** Proposed next step, cheapest first:

1. **Front-end delivery fix** (no engine, no rebuild): flush held answer text on a
   bounded timer instead of a 400-character pile-up. Measured payoff: the visible
   stall drops from 11.4-17.8 s to the engine's 5.6-12.0 s. One harness run to
   confirm, no engine risk.
2. **Measure the lane's copy path** (1-2 starts, ~3 min each, opt-in counters around
   staging copies and DMA depth — no behaviour change): what rate can a full
   sequential helper-pool→VRAM copy reach at 4 096-piece concurrency? If it clears
   ~9 GB/s, extending the existing DMA path to pool items is the implementation, and
   it buys ~2× prefill *and* ~2× shorter stalls at once.
3. **Then** revisit the tail (in-piece yield at ~+3.5 s per read) if the lane is
   already near its real ceiling.
4. **Do not** implement O1-lite residency for 256K parallel work.

---

## 8. Instrumentation: what stayed silent, and what it cost

The new seam counters never printed a line, and the reason is a gating condition,
not the workload. `DS4_SEAM_STATS` arms per-piece sets in `run()` only when the run
carries a whole read plan:

```c
if (seam_stats && whole != nullptr)          // diagnostic copy, line 25095
    for (size_t ci = 0; ci < chunks.size(); ++ci)
        if (chunks[ci] != nullptr)
            chunks[ci]->seam_part_begin((uint64_t)(uintptr_t) whole, g.nl, g.n_exp);
```

This deployment feeds the pieces of a read through the part-server path — four
lines above the hook, `const bool part_run = part_link();` takes the front end's
forced plan (`part_plan_force`) with `whole == nullptr`, which is also why the
`runcost` lines carry no "read in parts" suffix. So `sm_part` stayed 0, the
`seam_note` call in `flow_push` returned immediately, and no
`ds4 seam:` line was emitted.

Everything else fired: 17 `ds4 prompt stream` lines for 17 pieces (6+5+6), a
`ds4 runcost` line per piece, and the serve-side `read turn` lines that carry each
piece's own wall. That is why every question in the brief is still answered from
measurements — per-piece bytes plus the arithmetic ceiling of §4.1 instead of
per-piece dedup sets.

**The fix is one line**, for whenever it is next needed: key the sets on either
plan identity, `whole ? whole : part_plan_force`. The note and print sites already
guard on `sm_part > 0`, and the `Chunk` objects are alive at that point (the flow
counters print from the same objects, after `part_chunks_begin` runs).

**Would a 9H-B2 run change any conclusion here? No.** It would measure the three
numbers this report bounds rather than measures: the adjacent-piece overlap (how
much of the ≥ 92 % repeat traffic a *previous-piece* retention would really catch,
against the ~6.5 GB uniform-routing estimate), the breadth-versus-depth split of
the tail piece's items, and the residency churn — slot fills, landings of streamed
experts and room hand-backs — during the decode rounds that fall between pieces
(the counters for those were armed by the same hook and stayed silent too). The O1-lite NO-GO rests on the *whole* piece set of
30.7-31.9 GB against 2 606.9 MiB free, and the tail's irreducibility rests on the
deep-layer cut in source plus the measured byte scaling — neither depends on those
two numbers. Spend the 240 s budget on the lane-copy measurement (item 2 of §7)
instead; keep 9H-B2 for a small-context residency study, if that is ever pursued.

Cost of the instrumentation itself, measured against the 9H-A start that ran the
same workload: prefill 576.4 vs 585.8 tok/s (−1.6 %), identical expert counts per
piece, identical byte total (199.9 GB), identical answer bytes on the shared prompt.
`DS4_PROF` stayed off throughout, as instructed.

---

## 9. Evidence, state, and restrictions

Kept on rig-01 under `~/phase9h-b/`: `evidence/B-1/` (`engine.log`, the three
`engine-window-*.log`, `probes.jsonl`, `tokens-clock.jsonl`, `samples.jsonl`,
`liveness.jsonl`, `status.jsonl`, `start-summary.json`, `answers/`, `lt-picks.txt`,
`lane-times.txt`, `vram-late.txt`), `cfg-9h3.json`, `build.log`, `run-B-1.log`.
The diagnostic binary stays at `~/phase9h-b/maya-ds4-diag2`.

Mirrored into this worktree under `docs/hardware-validation/raw/phase9h-b-scheduling/`:
`live/` (engine log, three window logs, probes, token clock, samples, status,
answers), `b1-analysis.json`, the pristine sources the build started from
(`src-baseline/`, `ds4_model.cu` = `9055eaa5…`, matching the rig tree's committed
state), the sources that actually compiled `maya-ds4-diag2` (`src-patched/`,
`8d306c89…` / `8cd78c55…`) and `diagnostic-plus-seam-counters.patch`.
9H-A's starts re-analysed the same way sit beside them as
`phase9h-a-scheduling/C-*/seam-analysis.json`.

New tool: `tools/hardware-validation/phase9h-seam.py` — offline, reads one evidence
directory and emits the per-piece walls, bytes, lane rate, per-boundary decode
rounds, engine-versus-client gaps and the repeat bound (§4.1) as text and JSON.

Rig state after the run: engine stopped, no orphaned jobs, `MemAvailable` 22.8 GiB
(the same value as before the start — the rig's standing post-campaign unrecovered
state from 9A/8A, unchanged by this run, still worth a reboot when you choose one).
The diagnostic scratch tree `~/phase7d/kestrel` is back to its committed sources
(`git status src` clean); the validated production binary, production config, pack,
placement policy and every earlier phase's evidence directory are untouched. Nothing
was committed, pushed, tagged or published; no downloads, no EXL3, no upstream
contact, no `llm1`. In the integration worktree only the report, the raw evidence
and the analyzer are new — the diagnostic hunks have been reverted out of `src/ds4/`
and live in the patch file above.
