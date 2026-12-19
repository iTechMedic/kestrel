# Phase 9I — what holds a streamed token between the engine and the client

Offline phase, as authorised: **no engine was started, no engine source was touched, nothing was committed or pushed,
no production file or config was changed.** It reads evidence 9H-A and 9H-B already left on disk, corrects what that
evidence now shows to be wrong, changes one delivery-layer file in the integration worktree (`serve/server.py`,
48 insertions over 7 deleted lines), and validates it with existing and new tests.

Everything measured here lives in `raw/phase9i-delivery-audit/audit-tables.txt`, produced by
`tools/hardware-validation/phase9i-delivery-audit.py` (modes `hold`, `lag`, `gaps`, `guard`, `pieces`); that tool reads
a start's own `server.log` (`KESTREL_SSE_TRACE` stamps), `tokens-clock.jsonl` and `probes.jsonl`, and imports
`serve/loop_guard.py` itself — nothing in it needed a run.

## 0. Answers

| Question | Answer |
|---|---|
| Was 9H-B's attribution right? | Its traffic correction (§2.3) stands. Its two front-end sentences were wrong and are corrected in 9H-B §6.1: the engine did **not** deliver everything within 1 ms, and `THINK_RECLOSE_HOLD` was **not** the holder. |
| Why does a ~6 s engine gap look like 11-18 s to a client? | The loop guard's retraction hold (`serve/loop_guard.py`, applied at `serve/server.py:5681`): it keeps the answer's tail that could still turn out to be a loop's repeats, and a held token is settled by *further tokens arriving*. While the other slot reads a prompt, the decoding slot gets ~1 token per prefill piece, so one owed token costs a whole piece: 5.62 s and 5.88 s measured. |
| How much of the client's waiting is the server's? | **26.51 s of 59.59 s (44 %)** in `C-3`; 0.39 s of 42.25 s (0.9 %) in `C-2`. The wire itself is 0.4 ms median / 0.9 ms max, everywhere. |
| Does every late token belong to a hold? | Yes, in both starts: **359 late of 359 held; 0 late with nothing held** (`C-3`), **10 of 10** (`C-2`). |
| What changed? | Two opt-in bounds on the delivery layer's two holds: `MAYA_LOOP_HOLD_MAX` (new) and `MAYA_THINK_RECLOSE_WAIT_MS` (new, for the thinking-on streams this campaign never exercised). Defaults leave behaviour byte-identical. |
| Validated? | `Ran 105 tests … OK`: the 5 new hold tests, 14 existing #1392 timing tests, the whole loop-guard suite and the DeepSeek tool-call block suite. |
| Next | One 9J start, two arms, three repeats, ~212 s of engine time (§7). No hardware ran in 9I. |

## 1. What the recorded evidence says (measured)

The two stamps 9H-A left in `server.log` bracket exactly the region in question: `T` is taken **after** the engine's
token line has been put on its request's queue (`front-end-sse-trace.patch`, `_route`) and `W` **after** the chunk built
from it was written *and flushed*. A client's silence between its own tokens therefore splits three ways, and only the
first part is the engine's:

```
silence = (T[next] − W[this])   engine said nothing of this request
        + (W[next] − T[next])   the server had the token and had not written it
        + (client − W[next])    the wire
```

| the decoding stream | its silence | engine | server | wire |
|---|---:|---:|---:|---:|
| `C-3` chunk 4 096, 6 pieces, 1 000 tokens | 59.59 s | 33.08 s (56 %) | **26.51 s (44 %)** | ≤ 0.9 ms |
| — during the arriving read (tokens 0-252) | 34.02 s | 20.00 s | 14.02 s | |
| — after it (tokens 253-999, both slots decoding) | 25.57 s | 13.08 s | 12.49 s | |
| `C-2` same chunk, 5 pieces, 77 tokens | 42.25 s | 41.86 s (99 %) | 0.39 s (0.9 %) | ≤ 0.9 ms |

Per token, `C-3`: queue→wire median **1 ms**, p95 **59 ms**, p99 **87 ms**, max **5.879 s**; wire→client median 0.4 ms.
Exactly two tokens exceeded a second — the 249th (5.616 s) and the 250th (5.879 s) — and each was written at the same
instant the *next* token of its own request was queued.

## 2. Corrections carried, and the missing counters

* **9H-B §2.3** (written earlier this phase) already separates the aggregate repeated-expert traffic from per-boundary
  traffic and keeps "doubling the lane's bandwidth halves the read" as an unmeasured hypothesis. Unchanged.
* **9H-B §6.1** (new) corrects the two sentences that this phase refuted: *"the engine delivered everything it wrote in
  ≤ 1 ms"* and *"that is the front end … `THINK_RECLOSE_HOLD`"*.
* **9H-A §4 consequence (b)** now points at the right escape hatch (`MAYA_LOOP_HOLD_MAX=0`, not
  `MAYA_THINK_RECLOSE_HOLD=0`).
* **`DS4_SEAM_STATS` never printed a line** and the reason is a gate, not the workload (`9H-B` §8): the per-piece sets
  are armed only `if (seam_stats && whole != nullptr)`, and the parallel scheduler calls `run()` without a whole-read
  plan, so `whole` is null for every piece of a chunked read. The one-line correction is to arm on `seam_stats` alone
  and index the counters by the piece's own chunk state instead of the read plan's; it is kept in
  `raw/phase9h-b-scheduling/diagnostic-plus-seam-counters.patch`. Per 9I's brief it was **not** re-run just to collect
  those numbers, and no O1-lite decision in 9H-B depends on them.

## 3. The mechanism, identified without a run

Replay `C-3`'s 1 000 recorded token ids through `serve/loop_guard.py` — the production module, the production ids:

| | `C-3` (1 000 tokens) | `C-2` (77 tokens) |
|---|---:|---:|
| tokens the guard held back at some point | 585 | 29 |
| longest held run / stretches | 6 / 222 | 3 / — |
| loops detected and cut | 0 | 0 |
| tokens that reached the client late (> 2 ms) | 359 | 10 |
| …of which the guard was holding | **359 (100 %)** | **10 (100 %)** |
| …late with nothing held | **0** | **0** |
| held, gone within 2 ms (its successor was already there) | 226 | 19 |

`LoopGuard.hold` = `min(det.hold, HOLD_MAX=64)` (`serve/loop_guard.py:279`), and `serve/server.py:5681` sends only
`produced[:len(produced) − guard.hold]`. So a token is released when `hold` *further* tokens have arrived. That single
rule explains every number in §1: in a burst the successor is there within a millisecond (median 1 ms, mean 16.7 ms,
p95 61 ms while both slots decode); when the slot is starved to one token a piece the successor is 5.6-5.9 s away; and
this answer was a numbered list — repetitive enough that the guard watched a 1-6 token tail for 585 of its 1 000
tokens, and never found a loop (96 tokens of exact repetition are needed to call one).

Four other suspects are excluded by the evidence, not by reasoning:

* **`THINK_RECLOSE_HOLD` (#1392)** — all 14 probe records of 9H-A and 9H-B carry `reasoning_chars = 0`; no thinking span
  closed, so the hold never armed. Its releases are also 400-character piles, and these releases were single tokens.
* **The logprob look-ahead** (`serve/server.py:2206`, `2256`: with logprobs asked a token waits for its `LP` line and is
  released by the next line) — no harness in this campaign requests logprobs, so `want_lp` was false.
* **Socket backpressure** — a flush that blocked on the client would also show here, but the stream carried ~150 bytes
  in a 5.6 s window; the kernel buffer cannot fill, and the client's own stamps are 0.4 ms behind the flush.
* **The server being CPU/GIL-busy** (its other thread tokenizing the arriving 24 K prompt): `liveness.jsonl` gives
  131.5 and 142.2 host ticks/s (1.31-1.42 cores) across the two hold windows against 132.1-133.5 in comparable windows
  with no hold, and 195.4-204.0 while both slots decoded. It was waiting, not computing.

**Where the ceiling is.** The delivery layer cannot wake itself: every release check runs inside the generator step
that an arriving token (or a `None` heartbeat, ~10 s apart) triggers. So a *time* bound on a hold is honoured at the
next arrival, not at the deadline — enough for the #1392 hold, whose text keeps arriving, and the reason 9J must
measure the heartbeat cadence alongside. Only dropping the hold removes the wait entirely, which is what
`MAYA_LOOP_HOLD_MAX=0` does.

## 4. The change (opt-in, defaults unchanged)

`serve/server.py`:

* `LOOP_HOLD_MAX = max(0, int(os.environ.get("MAYA_LOOP_HOLD_MAX") or loop_guard.HOLD_MAX))` (line 751), used at the
  one place the guard's tail is withheld: `while sent < len(produced) - (min(guard.hold, LOOP_HOLD_MAX) if not closed else 0)`.
  `0` streams every token as the engine writes it. The guard still *detects* a loop and still penalises or ends the
  answer at the same token; it only loses the right to drop copies already sent — the trade `HOLD_MAX` itself already
  makes once a copied block is longer than 64 tokens. `hold = 0` is not a new state: the soft-close path already runs it.
* `THINK_RECLOSE_WAIT_MS` (line 741) bounds #1392's 400-character hold by time from its first held character, releasing
  at the next thing that reaches the guard — a token or a heartbeat (`"ping"`). What it releases stays the answer's, as
  text beyond the size bound already does; a second close after that is reported, not undone. Default `0`: size decides,
  as before. This is the lever for thinking-on streams, which every probe here was not.
* Both are documented in `docs/SETTINGS.md` ("How long the server may hold back streamed text"), with
  `MAYA_THINK_RECLOSE_HOLD` documented beside them for the first time.

Nothing else moved: no model computation, sampling, expert routing, DSpark, chunk size or scheduler behaviour.

## 5. Offline validation (measured)

```
$ python3 -m unittest serve.test_ds4_reclose_timing serve.test_loop_guard serve.test_deepseek_tool_block
Ran 105 tests in 33.029s
OK
```

`serve/test_ds4_reclose_timing.py` (19 tests) runs the real `Service` over a scripted engine that pauses between
tokens, so a hold's cost is timed as it moves through the guard, parser, stop scan and tool loop a live turn uses. Its
four new `GuardHold` cases are simulated streams — no engine, no GPU — and they assert what a client sees:


| Case, with 0.35 s of silence inside a starved stream | Result |
|---|---|
| default: chunks delivered after the silence | ≥ 2 — the held copies came with the token that settled them |
| `MAYA_LOOP_HOLD_MAX=0`: chunks after the silence | exactly 1 — only the token written after it was late |
| answer text, both settings | identical, character for character |
| looping answer, both settings | the guard ends it before its last token in both; the retraction is the only difference (62 characters held vs 190) |
| shipped default | `LOOP_HOLD_MAX == loop_guard.HOLD_MAX` (64): the path 9H-A measured is the path a user gets |

**Expected effect, labelled.** From `C-3`'s recorded stamps, with nothing held its 26.51 s of server silence goes to
about zero and the worst visible gap falls from 12.22 s to the engine's 6.60 s, returning each full-piece boundary to
its 5.56-6.77 s wall (inference from measured pieces, not a live run). The post-prefill tax (mean 16.7 ms a token, p95
61 ms while both slots decoded) is what the cap removes in steady two-slot decode; its effect on delivered tokens/s is
inference until 9J measures it. What no delivery change touches: the tail piece's 10.9-12.0 s wall (9H-B §5: it is
deep-layer byte traffic, not scheduling), and the engine's piece walls themselves.

## 6. Remaining limitations after 9I

1. The engine still stops the decoding slot for a whole piece; 12 of 14 full-piece boundaries sit at 5.56-6.77 s and the
   tail piece at 10.9-12.0 s (9H-B §6). O1/O2 remain unimplemented, as instructed.
2. With the hold cap at `0`, a looping answer's cut no longer retracts the copies already sent (bounded by `hold`, ≤ 64
   tokens, on answers the guard actually cuts). That is why the default is unchanged and the value is a deployment call.
3. The delivery layer's bounds fire on arrivals, not on a clock (§3's ceiling).
4. The seam counters stay dark until the one-line gate fix in §2 is built.

## 7. 9J: the one hardware run that closes this (designed, not run)

Engine: the validated production binary (no rebuild), 1214 Maya-XS, ROCm 10.1, R9700 + 8060S, ctx 262 144, parallel 2,
DSpark on, `DS4_DRAFT_COST` unset, chunk 4096 — 9F arm C exactly. Server: the harness tree copy with the 9I change and
`KESTREL_SSE_TRACE`, reverted afterwards as 9H-A did; `MAYA_TURN_TRACE=1` (existing, `docs/SETTINGS.md`) to price the
arriving request's own preparation marks; a `/health` canary at 100 ms in the harness to measure whole-process
responsiveness without touching the engine.

* **R0** defaults (today). **R1** `MAYA_LOOP_HOLD_MAX=0` (+ `MAYA_THINK_RECLOSE_WAIT_MS=250`, to see the thinking-on
  path once). Workload: the 24 K asymmetric arrival, one decoding peer, three repeats, chunk 4096, greedy, no prefix
  reuse. Same 2048 MiB free-VRAM and 8 GiB MemAvailable floors and the same cumulative watchdog.
* **Runtime**: ~62 s load + 3 × ~50 s ≈ **212 s** engine time, ~6 min wall per arm.
* **Acceptance**: (i) in R1 the client's worst inter-token gap ≤ the engine's own worst full-piece wall + 100 ms,
  measured off `turn prof`; (ii) prefill throughput within 2 % of R0 (this is a delivery-only change: a bigger delta is
  a red flag, not a win); (iii) answers byte-identical between arms and against the 9H-A recordings; (iv) reasoning and
  tool-call separation unchanged (already covered offline, re-checked on the live stream once); (v) the canary proves
  whether the arriving request's preparation blocks the process — the one mechanism 9I could not settle offline.
* Then decide, on measured numbers, whether to also fix the tail piece (engine-side) and whether `MAYA_LOOP_HOLD_MAX=0`
  should be the default for concurrent serving.

## 8. State

Production front end (`serve/server.py` on the rig, `113100dc4306559d…`), installed engine, configs, packs, placement
policy and running services: untouched, as no command touched them. Earlier phases' evidence directories are untouched;
new in this worktree: this report, `raw/phase9i-delivery-audit/`, `tools/hardware-validation/phase9i-delivery-audit.py`,
`serve/test_ds4_reclose_timing.py`, the two knobs in `serve/server.py`, the `SETTINGS.md` section, and the corrections
in `PHASE9H_A…` §4 and `PHASE9H_B…` §6.1. No commits, no pushes, no tags, no upstream contact, no downloads, no EXL3,
no `llm1`.
