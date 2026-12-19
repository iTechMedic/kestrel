# Phase 9L-C — GGUF helper prefill and the cone+rounds combination

Date: 2026-12-19. Rig: rig-01 (ROCm 10.1, R9700 gfx1201 + Radeon 8060S gfx1151), binary
`e2e834d00ab5c0c4…` (verified per start), DSpark, 2 slots × 262 144, chunk 4096, asymmetric 24 K
workload, guard on / hold 64, thinking off, P2P untouched — the Phase 9L-B configuration throughout.
Evidence: `raw/phase9la-bandwidth-config/LA-C1-1/`, `LA-C2-1/` (+ `LA-C1-1.out`, `LA-C2-1.out`).
Hardware runtime: **355 s of the 720 s budget** (C1 109 s failed start, C2 246 s; C3 not run —
forbidden by C1's outcome, §4). No commits, no engine changes, no pack changes (`pack_changed: false`
both starts), rig clean afterwards (0 stray processes, 26 GiB MemAvailable).

## 1. Review corrections applied before any hardware (§1 of the mandate)

**9L-B's "provably config-proof" was premature and is corrected** in `PHASE9L_B_YOCO_AND_LIGHT.md`
§6.6: no *tested* configuration closes the gap, but `DS4_HELPER_PROMPT` — a GGUF-compatible mechanism
the review pointed at — was untested at report time. The other four qualifications, all applied:
the 7.2 GB/s figure is an *observed transfer rate* with the limiting component unidentified; the
cold≈warm solo result *suggests* chunk-processing overhead without establishing the mechanism; the
cached-prompt discovery is scoped by historical evidence (§3 below); two repeats demonstrate observed
behaviour, not guarantees.

**The cached-prompt claim, verified against history:** B0-1 r2's decode prompt was cached 208/209 and
its read ran "alone" as one full turn — the discovery explains that class of repeat. But **LA-C-1's
decode prompt was cache-COLD (cached=0, six pieces)** and still produced 35 tokens vs B's 12, so the
discovery does **not** explain 9L-A's C-1 variance; that spread remains session-state (cold pacing,
draft-policy history) without an established mechanism. 9L-A §6.2 corrected accordingly.

**The 351-vs-350 streaming discrepancy — resolved offline from existing evidence.** Every second
repeat's *wire trace itself* holds 351 content chunks for 350 engine tokens: the server flushes one
trailing `"\n\n"` content delta at stream end (a **buffered release** — not SSE framing, not an
empty/metadata event, not a role/finish event, not token→text decoding). The client counted it
correctly. The real bug was the analyzer: `stream()` associated wire groups to requests by
*size-nearest*, so r2's 351-chunk group lost to r1's 350-chunk group and every "wire" figure of every
second repeat had been r1's stamps. Fixed (association is now by the probe's own time window, size as
tie-break; `tools/hardware-validation/phase9j-analyze.py`), with regression tests
(`test-phase9j-join.py`, 6/6, alongside `test-phase9la-window.py` 9/9). Re-running the fixed analyzer
over the 9L-B evidence, engine / wire / client maximum silences separately:

| start | repeat | engine | wire | client | delivery added |
|---|---|---|---|---|---|
| B0-2 | 1 / 2 | 11.12 / 10.81 | 11.12 / 10.81 | 11.12 / 10.81 | 0 / 0 s |
| B1-1 | 1 / 2 | 10.42 / 9.97 | 10.42 / **11.28** | 10.42 / **11.28** | 0 / **+1.31 s** |
| B3-1 | 1 / 2 | 11.37 / 10.87 | 11.40 / 10.87 | 11.40 / 10.87 | +0.03 / 0 s |

B1 r2's 11.28 s client silence is **real**: the server's own wire clock shows it — the delivery layer
(guard hold + reclose at one piece boundary) added 1.31 s on top of the engine's 9.97 s. It is kept in
the record; engine and client maxima are reported independently from here on, and the corrected
full-window metric (`tok_s_full_window`) is retained.

## 2. Offline eligibility audit — `DS4_HELPER_PROMPT` (before hardware)

Source locations verified independently: `hp_want`/`hp_active()`/`hp_layer_ok()` at
`src/ds4/ds4_model.cu:1996-2036` (as cited); mutual exclusion at 4530-4534
(`prompt_helper_conflict`); helper-expert setup at 17398-17440 (`hp_slot`/`hp_n`/`hp_base` at
17408-17413, `hp_vs_dev` at 17426-17436); the prompt implementation `hp_ensure`/`hp_launch`/`hp_join`
at 18334-18497; runtime activation line at 18401 ("helper CUDA%d prompt path ready"); execution and
synchronization at 18474-18497 (`hp.jobs`/`hp.rows`/`launch_ms`, event-sync + result copy-back); the
close-time stats line at 18503-18505 — reached on shutdown because the front end quits the engine
gracefully with QUIT (`ds4_main.cpp:1486`), so the counters land in `engine.log`. Per-chunk gating:
`hpp = mi == 0 && hp_layer_ok(...)` (22164), `hp_on = hp_active()` (22423), and `use_hp` *excludes*
helper-owned experts from the copy list (`host_list`, 22430) and points their virtual slots at the
helper pool (22443) — the mechanism is real transfer avoidance, not a relabel.

Every `hp_active()` condition against this rig: `hp_want` (config-injected, `/proc`-verified),
`prompt_light() <= 0` (LIGHT off), `helper_id >= 0` (8060S is CUDA1), `helper_n > 0` (pool holds
13 133 experts), **`pk.gguf` — this pack qualifies** (unlike LIGHT's `fmt != MXFP4` gate, which the
IQ1_S/IQ2_XXS `expert_layout_mx` layout fails), `!rh_lead` (no `DS4_RHELPER`), `devs.size() == 1`
(helper is stripped from the layer devices by `helper_parse`), `!chunk_par()` (`DS4_LANE_PARITY` off
by default, ds4_gguf.cu:522), `!helper_dead` (helper live). Per-layer `hp_layer_ok`: `hp_n > 0` (pool
ownership sets it), `hp_base`/`hp_vs_dev` allocated at load under `hp_want`, `nm == 1`, `n_cls == 1`,
not MTP — all hold for this single-GPU-per-layer GGUF run. Memory: scratch is sized per chunk
(`hp_ensure`, host-mapped on the integrated helper — "zero-copy unified"); at C=4096 roughly a few
hundred MiB on the helper plus pinned host — both ample here. **No repack, no device change, no
placement change is required.** Verdict: *structurally eligible* → C1 authorized.

**`DS4_HELPER_DIRECT` inspected separately, not enabled:** it is a *decode*-path optimization — when a
layer has zero CPU-lane experts (`hp_all_covered`), the lead GPU waits on `helper_flags` and reads
`helper_res` directly, skipping the CPU bounce (`hd_want`, 2001, 2034-2037). It interacts with the
prompt path not at all (different phase, different structures) and its eligibility is per-layer
partial here; out of scope for a prefill phase.

## 3. C1 — GGUF helper prefill: eligible, activated, and **broken; C3 forbidden** (109 s)

Gates: config carried `DS4_HELPER_PROMPT=1`, `/proc`-verified; new `--forbid-engine-env` gate proved
LIGHT, HELPER_DIRECT, cone and rounds *absent* (gate negatives tested: a missing arm key and a
forbidden key both abort before any engine start, no evidence dir).

The path initialized — `ds4: helper CUDA1 prompt path ready (chunk 10, zero-copy unified,
DS4_HELPER_PROMPT)` — and executed: `prompt: 40 jobs, 1401 expert-rows, launch 80.5 ms, wait 98.3 ms`
at close. So the 8060S *can* compute helper-owned experts locally, and the plumbing works, on 10-row
chunks.

Then every read larger than the warm-up failed — **explicitly**. The **warm-up prompt (10 tokens)
sized the scratch first**, and `hp_ensure` refuses to grow (`ds4_model.cu:18334-18338`): `ds4: CUDA0's
part of a run of chunks failed: DS4_HELPER_PROMPT: chunk size grew past 10` appears 6 times in the
start log, each followed by the front end's own `the engine reported an error: DS4_HELPER_PROMPT:
chunk size grew past 10` and `done: 0 tokens in N s (0.0 tok/s) (error, cancel=False)` — six requests,
six explicit errors, zero completion tokens. The read-turn lines *did* keep reporting full progress
(`read turn: request 2 alone, 24006 of 24006 read (5878.2 ms)`, `24000 of 24000 read (2832.2 ms)` —
24 K rows "read" in 2.3–5.9 s against a 39–55 s floor), but that is a misleading progress line, not a
request that reported success. Consequences, all caught by the harness's correctness gates (7
failures, rc=1): solo24k needle missed, both asym arriving needles missed, both decode clocks empty —
all five probe answers were **empty** (`answer_chars: 0`, `completion_tokens: 0`, `finish: null` in
`probes.jsonl`), so the needles missed because nothing was generated, not because generation was
wrong. No GPU fault, no OOM, no fallback; VRAM/floors normal (the helper scratch never grew).

**Correction (2026-12-19, release-prep review): this arm does not demonstrate silent corruption, and
the earlier draft of this section said it did.** No evidence in `LA-C1-1` shows a corrupted
generation — the failed requests generated *nothing*. What the evidence supports, distinguished:

| # | finding | status | evidence |
|---|---|---|---|
| 1 | **Helper scratch allocation defect** — `hp_ensure` sizes the scratch to the first chunk seen and refuses to grow it, so a 10-token warm-up makes every larger chunk fail | **real engine defect**, init-order dependent | `engine.log` (6× the failed-run line); `ds4_model.cu:18334-18338` |
| 2 | **Misleading read-progress accounting** — the read-turn line reports `N of N read` after the chunked run failed | **real, but a log-line defect**: the request's own result is the error, not the line | `engine.log` (the `read turn:` lines interleaved with the errors) |
| 3 | **Engine error propagation** — the failed run ends the request with an `ERR` line; the front end logs it and bills zero tokens | **works** | `engine.log` (`the engine reported an error`, `done: 0 tokens … (error, cancel=False)`); `serve/server.py:2074-2077`, `6394-6402` |
| 4 | **HTTP 200 streaming responses with empty answers** — the SSE headers and keep-alives go out before the engine errors, so the status stays 200 while the answer is empty | **true at the HTTP-status level** | `probes.jsonl` (http 200, `answer_chars: 0`, `finish: null`); `server.log` keep-alive lines before each error |
| 5 | **Explicit error event to the client** — the streaming path writes `data: {"error": {"type": "server_error", "message": "DS4_HELPER_PROMPT: chunk size grew past 10"}}` followed by `[DONE]` when the engine's error arrives after the stream started; a non-streamed request gets a 422 `engine_error` | **yes — the client is told** | `serve/server.py:8487-8491` (streamed), `582-631` + `7532` (422 path) |

The harness did not *record* that error event: `phase9la-hold.py`'s stream parser reads only content,
finish, usage and timings out of each chunk and ignores an `error` chunk, which is why `probes.jsonl`
shows `finish: null` with no error field. That is a recording gap in the phase tooling, not client
silence.

**Classification: incompatible — explicit engine error with zero generated tokens; not silent
corruption.** Two things go upstream: (a) the init-order-dependent scratch sizing (defect 1), and
(b) the read-progress line that marks a failed run's rows as read (defect 2) — misleading, but the
request itself fails loudly and the failure is numerically *safe*: nothing wrong is ever presented as
an answer. **C3 (helper+cone+rounds) is therefore not run** — the mandate forbids it when C1 is
incompatible, and an arm whose every large read errors measures nothing. No substitution was made.
Transfer-volume and helper-overhead measurements (jobs/rows/wait were captured: 98.3 ms of sync on
1 401 rows) cannot be extended to the 4096-row regime the arm was meant to measure.

## 4. C2 — cone + rounds together: **both improvements coexist and compound** (246 s)

`DS4_YOCO_CONE=1` + `MAYA_DS4_READ_ROUNDS=3`, everything else baseline; both keys `/proc`-verified,
LIGHT/HELPER_PROMPT/HELPER_DIRECT proven absent. Two valid warm repeats (overlap 40.4 / 39.6 s;
prefix reuse 0 rows both repeats — the 24 K reads evicted the decode prefix between repeats, unlike
B1's 208; both reads fully queued, six pieces, so comparability holds).

| measure | B0 baseline | B1 cone | B3 rounds | **C2 both** |
|---|---|---|---|---|
| concurrent prefill tok/s | 609 / 623 | 625 / 644 | 610 / 606 | **603 / 614** |
| retention vs 1060 ref | 57 / 59 % | 59 / 61 % | 58 / 57 % | **57 / 58 %** |
| tail piece s | 10.81 / 10.36 | 10.07 / 9.74 | 10.81 / 10.36 | **10.07 / 9.91** |
| tokens in window | 11 / 12 | 12 / 12 | 19 / 20 | **43 / 41** |
| full-window tok/s | 0.272 / 0.301 | 0.295 / 0.301 | 0.470 / 0.499 | **1.064 / 1.036** |
| active-span tok/s | — | — | — | 1.41 / 1.37 |
| max silence engine / client | 11.12 / 11.12 · 10.81 / 10.81 | 10.42 / 10.42 · 9.97 / 11.28 | 11.37 / 11.40 · 10.87 / 10.87 | **10.10 / 10.10 · 9.95 / 9.95** |
| silence > 1 s | 6 gaps | 6 | 6 | 6 gaps, ~38.6 s cum |
| needles / termination | ✓ length | ✓ | ✓ | ✓ length, both repeats |
| arrive answer | 40701c0f… | same | same | **same** |
| decode answer vs B0 | — | 232/292 chars | 232/292 chars | 339 / 75 chars (FP reorder) |
| faults / OOM / fallback | none | none | none | none (log_counts identical to B0-2) |
| VRAM floor card1 / card2 | 2607 / 343 MiB | — | — | 2607 / 343 MiB; MemAvailable ≥ 21.5 GiB; RSS ≤ 5.44 GiB |

The mechanisms multiply as the source suggests: the cone shortens piece walls *and* keeps piece
count at six, rounds=3 grants three decode rounds per piece boundary — shorter boundaries arrive more
often *and* each pays out triple, giving 43 tokens against B0's 11 (3.9×) at 1.06 tok/s full-window.
No new regression: prefill retention unchanged, delivery adds nothing (engine = wire = client to
≤ 1 ms), the cone's tail gain survives (−7 %). Solo decode was not re-measured in C2 (arm scope;
baseline 55.5 / 55.3 tok/s stands — rounds and cone act on reads, and B3 measured solo unchanged).
Two repeats; not a universal guarantee.

## 5. Consolidated comparison

| configuration | prefill tok/s | retention (1060) | tokens/window | full-window tok/s | max silence (client) | verdict |
|---|---|---|---|---|---|---|
| 9F reference (chunk 1024) | 848 | 80 % | — | — | 6.0 s | the target |
| 9L-B B0 baseline (chunk 4096) | 609 / 623 | 57 / 59 % | 11 / 12 | 0.27 / 0.30 | 11.12 / 10.81 s | reference |
| B1 cone alone | 625 / 644 | 59 / 61 % | 12 / 12 | 0.30 / 0.30 | 10.42 / 11.28 s¹ | −7 % tail |
| B3 rounds alone | 610 / 606 | 58 / 57 % | 19 / 20 | 0.47 / 0.50 | 11.40 / 10.87 s | 1.7× tokens |
| **C1 helper prompt** | — | — | — | — | — | **incompatible: explicit error, empty answers** |
| **C2 cone + rounds** | **603 / 614** | **57 / 58 %** | **43 / 41** | **1.06 / 1.04** | **10.10 / 9.95 s** | **best practical** |
| C3 helper + cone + rounds | not run — forbidden by C1 | | | | | |

¹ B1 r2's client figure is the corrected, real +1.31 s delivery stall (§1).

## 6. The eight questions, directly

1. **Can the 8060S compute GGUF helper experts locally during prefill here?** Yes in principle — the
   path activates, executes (40 jobs / 1 401 expert-rows / 98.3 ms wait on the chunks it survived),
   and is GGUF-eligible with no repack. But on this rig's real request order it is **broken**: scratch
   sized by the first (warm-up) chunk, every larger chunk fails — with an explicit engine error and an
   empty answer (§3), though the read-progress line still prints the rows as read.
2. **Does it reduce transfer volume or relocate the bottleneck?** Undetermined — the mechanism does
   exclude helper-owned experts from the copy list (source-verified), but the explicit failures make any
   4096-row measurement meaningless. Unanswerable without an engine fix.
3. **Do cone + rounds preserve both improvements?** Yes, and they compound: tail −7 % preserved,
   in-window tokens 43/41 (3.9× baseline, 2.2× rounds-alone), full-window ~1.05 tok/s, delivery clean.
4. **Best practical multi-agent experience among tested configs:** **C2 (`DS4_YOCO_CONE=1` +
   `MAYA_DS4_READ_ROUNDS=3`)** — a token every ~0.95 s on average instead of every 3.5 s, no
   correctness or floor regressions, zero resource cost. Caveat: worst single silence still ~10 s.
5. **Remaining gap vs targets:** max silence 9.95 s vs ≤ 6 s (missed by ~4 s — the tail read turn,
   ~10 s, unshorn by any configuration); concurrent prefill 614 vs ≥ 848 tok/s (missed; 58 %); solo
   decode 55.3 vs ≥ 46 ✓ met; 2 × 256 K capacity ✓; correctness ✓ (answer reorder observed, needle ✓).
6. **Remaining configuration-only mechanisms?** Of the mechanisms in this engine that touch this
   bottleneck, all are now evaluated: cone ✓, rounds ✓, combination ✓, chunk size (9F), draft cost
   (9L-A), LIGHT ✗ (format gate), HELPER_PROMPT ✗ (broken), HELPER_DIRECT (decode-path only — could
   be probed in a *decode-latency* phase, not this bottleneck), P2P (frozen by mandate),
   `DS4_HELPER_CHECK`/`DS4_YOCO_KEEP` (diagnostics/parameters of paths already tested). A C1 retry
   with a ≥ 4096-token warm-up could isolate defect (a) — that changes the workload protocol and needs
   explicit authorization; it would not fix defect (b).
7. **Is an engine scheduler patch justified?** **Yes — this phase exhausted the configuration space
   with the silence target unmet.** The binding constraint is measured and consistent across 9L-A/B/C:
   one non-yielding ~10 s tail read turn.
8. **Smallest falsifiable change:** a deadline-based yield *inside* a read turn (9K §O2′): after each
   row-group (say 512 rows) of a read chunk, let the scheduler run pending decode rounds before
   continuing, capped so the turn still finishes. Falsification: if with a ≤ 1 s yield granularity the
   client max silence stays ≥ 8 s — plausible, since the tail's expert bytes alone take ~8 s at the
   observed 7.2 GB/s and the silence is *within* one turn's row loop, not between turns — or if
   concurrent prefill retention drops below the 57 % baseline, the proposed benefit is falsified and
   the direction dies.

## 7. Recommendation

Adopt **C2** as the practical configuration for multi-agent streaming on this rig (it is a
configuration change to the rig's serve config — deliberate, not done here). Next phase: the bounded
read-turn yield investigation of §6.8, as engine work, behind its own falsification test; optionally
a decode-latency phase for `DS4_HELPER_DIRECT`, and an upstream bug report for the HELPER_PROMPT
scratch-growth defect and the misleading read-progress line (§3) — if (a) is fixed upstream, C1
becomes re-testable with the same harness.

## 8. Cleanup and accounting

Rig restored: engines stopped by the probe's teardown, 0 stray processes, pack unmodified, no
production config touched, no commits. Hardware runtime: **355 s** (C1 109 s + C2 246 s) of 720 s;
C3's ~250 s deliberately unused. Offline work (audit, analyzer fix, 15 regression tests, gate
negatives) consumed no hardware time.
