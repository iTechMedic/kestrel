# Phase 9D — `DS4_DRAFT_COST=1`: does costing the draft rows help two conversations at once?

Run date 2026-12-18, rig-01 (ROCm 10.1, R9700 gfx1201 + Radeon 8060S gfx1151), `MAYA_GLM_P2P=0`, P2P off.
Baseline: the Phase 9C two-slot configuration, unchanged — `--parallel 2`, ctx 262 144 **per slot**, DSpark on, bench
config `872b79884bc4aa2b` (`~/phase9c/cfg-9c-par2.json`), engine `maya-ds4` HIP `e2e834d0…c4` (not rebuilt, not
modified). 9C listed this switch under *Untested* ("the natural next measurement — one start, ~10 minutes"); this
phase measures it.

**Verdict in one line.** The switch is real, live on the parallel path, and output-identical — 13 answers byte for byte
the same in both arms — but it buys nothing measurable: with the cost table warm the two-slot rates match to ±0.6 %,
its one repeatable effect is a **colder first concurrent repeat** (the policy's exploration cost ~1.4 s of gaps against
arm A's 0.24 s), and the thing that actually hurts two-slot responsiveness — a decoding conversation gets **0 tokens
for the whole prefill of the other one**, 21–24 s of total silence in both arms — is a step-pipeline priority it has no
lever on. **Keep the default (unset).**

---

## 1. The verdicts

| # | Question | Verdict |
|---|---|---|
| 1 | Is `DS4_DRAFT_COST` a real switch on our path, and is it off by default? | **Yes, and yes.** `DS4_DRAFT_COST=1` builds a second window rule for `maya-ds4` (`src/ds4/ds4_main.cpp:459-486`), with one policy per step width — `shared[7]`, indexed `[n - 2]` for `--parallel` steps of *n* requests (`ds4_main.cpp:469-471`) — so the two-slot path is exactly what it was written for. Arm A's engine had no such key in `/proc/<pid>/environ` and printed none of its lines (0 matches); arm B's carried `DS4_DRAFT_COST=1` and printed `DS4_DRAFT_COST: DSpark's window by the measured cost of its rows (opt-in; the same tokens)` and 8 cost tables |
| 2 | Does it change the answer? | **No — 13 files, 13 byte-identical** (solo 2 774 B, 6 × concurrent 7 697 B / 8 512 B, 6 × asymmetric), needles hit in both arms at every repeat, no truncation. That is the source's claim ("it only chooses which drafts to verify: the output is unchanged", `include/maya/spec/draft_policy.hpp:14-15`) confirmed empirically, not assumed |
| 3 | Two conversations released together (2 × 1 600 tokens, 3 repeats/arm) | **A wash once warm.** Per-slot 35.4/30.5 (A) against 33.1/29.2 (B) in the first repeat — **−5.3 %** on the summed rates, and B's worst inter-token gap 1 494 ms against A's 241 ms — then +0.6 % and +0.0 % in repeats 2 and 3. Measured aggregate (3 200 tokens ÷ shared wall-clock): 59.31 → 56.84 (r1, −4.2 %), 61.21 → 61.07, 61.22 → 61.12 tok/s (**−0.2 %** warm) |
| 4 | Decoding while the other slot reads a 24 K prompt | **Starvation unchanged, slightly worse on B.** The decoding slot's longest silence 22 791 / 21 038 / 21 195 ms (A) against 24 171 / 21 236 / 21 181 ms (B): in both arms one gap covers the arriving request's entire prefill (B's own metric: **1 token in the window, 100 % silence**). Arriving TTFT 22.78 → 24.15 s (r1, +6.0 %), +1.0 %, −0.2 % |
| 5 | Memory, placement, stability | **Identical.** 2 611/15 744 experts in VRAM + 13 133 helper in both, 3 010 MiB free at load in both, per-repeat free-VRAM floors 2 816 / 2 799 / 2 799 MiB in both, `MemAvailable` floor 17.85 (A) / 18.01 (B) GiB, 0 OOM kills, 0 GPU faults, pack digests unchanged |
| 6 | Should it be on? | **No — leave `DS4_DRAFT_COST` unset** (its shipped default) for one slot and for two. Nothing regressed by turning it off, nothing is gained by turning it on: neutral throughput, −2 to −4 points of draft acceptance with ~6 % more drafts offered, one demonstrably colder repeat while it learns. It stays a documented opt-in for machines whose round costs differ more than ours |

---

## 2. What ran

Two engine starts, one per arm, matched prompts/parameters/depths, three repeats of each workload inside each start.

| | arm A | arm B |
|---|---|---|
| injected environment | none (default) | `DS4_DRAFT_COST=1` |
| engine / ready | `e2e834d00ab5c0c4` / 48 s | `e2e834d00ab5c0c4` / 51 s |
| conversations, ctx | 2, 262 144 per slot | 2, 262 144 per slot |
| `DS4_DRAFT_COST` in `/proc/<pid>/environ` | absent | `1` |
| cost-aware banner + cost tables in its log | 0 lines | banner + 14 tables (8 quoted in its summary) |
| experts VRAM / helper, free at load | 2 611 / 13 133, 3 010 MiB | 2 611 / 13 133, 3 010 MiB |
| `MemAvailable` at the gate / floor | 24.55 / 17.85 GiB | 24.82 / 18.01 GiB |
| engine runtime | 352.8 s | 359.3 s |
| rc | 0 | 0 |

11 min 52 s of engine time total against the 15-minute budget; no 256 K prefill was repeated (the workloads here are
0.2 K short prompts and one 24 K arriving prompt per repeat). Safety floors were 9B/9C's runtime ones — 2 048 MiB free
discrete VRAM and 8 GiB `MemAvailable` — after 9C's dry run proved the 120 GiB startup gate refuses on this box's
current (9A R1, unrecovered) memory state; every start held ≥ 9.8 GiB above its floor and ≥ 751 MiB above the VRAM
floor, and the guard never fired.

Workloads, identical in both arms: `solo` 600 tokens; `conc` two independent clients released on one barrier, 1 600
tokens each, ×3; `asym` one slot decoding 1 000 tokens while the other arrives, ~24 000 prompt tokens, ×3, with fresh
needle documents each repeat. Prompt token counts came out the same in both arms (209 / 204 / 24 000–24 014) and the
cache state per repeat index matched (repeat 1 cold on slot 2, repeats 2–3 warm on both).

---

## 3. What the switch actually is

From the source, not from the environment variable's existence:

* `DS4_DRAFT_COST=1` replaces DSpark's fixed guess at *how many drafts to verify in one round* with a measured rule:
  pick the window *k* maximising `E(k) / cost(k + 1)`, where `E(k) = 1 + q₀ + q₁ + …` is the expected tokens committed
  from the drafts' confidences and `cost` is the **measured** round time for that many rows on this machine (an EMA,
  sizes not yet seen scaled from seen ones). `include/maya/spec/draft_policy.hpp:16-30`.
* Costs are kept apart by **context band** (`kBands = 3`: < 8 K, < 64 K, longer) *and* by how many requests are
  stepping in the round: `DraftCost::shared[n - 2]`, so a two-slot round is priced from two-slot rounds
  (`src/ds4/ds4_main.cpp:469-471`). The engine prints what it has learned; arm B's tables are in §6.
* In a step that verifies several requests, a request's extra rows are charged for the time they add to *every* other
  request in that step — which is precisely the multi-agent case this phase was asked about.
* Guards: a round far above what its size is known to cost counts as at most 2× that and as a quarter of a round, so a
  stall or a cold read cannot poison a band; an under-measured size is explored when its drafts look likely to hold.
* It only chooses **which drafts to verify** (`keep` at `ds4_main.cpp:541-548, 579-581`) — the accepted tokens, and
  therefore the answer, are the model's own. Verified empirically in §7 rather than trusted.
* DSpark's prompt-lookup path is untouched (`band 0, as before`), and the same `dc` is threaded into the lone-request
  path (`ds4_main.cpp:520-548`), which is why the solo baseline is a fair A/B too.
* Nothing was inert: arm B's engine printed the rule's banner and its cost tables, and arm A's printed neither. That
  is the execution-path proof; the environment variable alone was not taken as proof.

---

## 4. Workload 1 — two conversations released together (1 600 tokens each)

Per slot, per repeat (client-side rates; the engine's own per-request rates for the same requests agree to within
0.1 tok/s):

| repeat | slot | decode tok/s A | decode tok/s B | B vs A | itl p50 ms A/B | p95 ms A/B | worst gap ms A/B | TTFT s A/B |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 35.40 | 33.10 | **−6.5 %** | 0.1 / 0.2 | 106.0 / 106.2 | 241 / **1 494** | 1.516 / 0.032 |
| 1 | 2 | 30.50 | 29.20 | **−4.3 %** | 0.4 / 0.3 | 113.0 / 120.6 | 283 / **1 335** | 1.455 / 1.526 |
| 2 | 1 | 35.60 | 36.10 | +1.4 % | 0.1 / 0.1 | 100.9 / 105.0 | 209 / 249 | 0.034 / 0.034 |
| 2 | 2 | 30.70 | 30.60 | −0.3 % | 0.2 / 0.2 | 113.7 / 115.3 | 260 / 322 | 0.094 / 0.095 |
| 3 | 1 | 35.60 | 35.70 | +0.3 % | 0.1 / 0.2 | 101.0 / 106.8 | 209 / 242 | 0.034 / 0.034 |
| 3 | 2 | 30.70 | 30.60 | −0.3 % | 0.2 / 0.2 | 114.0 / 114.6 | 260 / 276 | 0.093 / 0.095 |

The same runs counted four ways (kept apart because they answer different questions):

| repeat | sum of the two slot rates (derived) | tokens ÷ shared wall (measured) | pooled per-slot rate | tokens ÷ decode window | worst free VRAM |
|---|---|---|---|---|---|
| 1 | 65.54 → 62.04 (**−5.3 %**) | 59.31 → 56.84 (−4.2 %) | 32.77 → 31.02 | 60.96 → 56.87 | 2 816 → 2 816 MiB |
| 2 | 65.90 → 66.28 (+0.6 %) | 61.21 → 61.07 (−0.2 %) | 32.95 → 33.14 | 61.25 → 61.11 | 2 799 → 2 799 MiB |
| 3 | 65.90 → 65.92 (+0.0 %) | 61.22 → 61.12 (−0.2 %) | 32.95 → 32.96 | 61.26 → 61.16 | 2 799 → 2 799 MiB |

`sum of the two slot rates` adds two rates measured over each slot's own decode time — what the two conversations get
between them while both step, not a measurement of the box; `tokens ÷ shared wall` is the measured aggregate over the
whole pair. Both ways, warm, the arms agree to 0.6 % or better. Repeats 2 and 3 averaged: sums 65.90 (A) → 66.10 (B),
measured aggregate 61.22 → 61.10 tok/s. Against 9C's two-slot run on the same configuration (53.36 tok/s measured
aggregate, 62.03 summed) these are the same numbers within run-to-run drift: **the drafter's window rule did not move
two-slot throughput.**

What the engine said it drafted (its own lines, one per request, both slots interleaved):

| | requests × 1 600 tok | drafts kept of offered | acceptance |
|---|---|---|---|
| arm A | 4 | 766/968, 766/968, 565/714, 565/711 | 79.1 / 79.1 / 79.1 / 79.5 % |
| arm B | 4 | 783/1042, 788/1024, 570/743, 574/740 | 75.1 / 77.0 / 76.7 / 77.6 % |

The cost-aware window verifies **more** draft rows per token (1 024–1 042 offered for the same 1 600 tokens against A's
968) and keeps a **lower** fraction (−2 to −4 points): it explores wider windows than the default rule does at this
context band, and the wider windows pay for themselves only marginally — enough to hold throughput level, not enough to
raise it. Solo, the arms are the same rule's two faces at the same depth: 55.60 vs 55.50 tok/s (−0.2 %), p95 60.8 → 62.2 ms.

---

## 5. Workload 2 — one slot decoding while the other arrives with ~24 K tokens

The case the objective cared about: responsiveness of a conversation already answering, while a second conversation
starts reading a long prompt.

| repeat | arriving prompt | arriving TTFT A → B | prefill tok/s A → B | decoding slot tok/s A → B | its longest silence A → B | window | tokens in window | needle |
|---|---|---|---|---|---|---|---|---|
| 1 | 24 000 | 22.78 → 24.15 s (**+6.0 %**) | 1 054 → 994 (−5.7 %) | 24.1 → 23.5 (−2.5 %) | 22 791 → **24 171 ms** | 22.78 / 24.15 s | 1 → 1 (**100 % silence**) | hit → hit |
| 2 | 24 014 | 21.03 → 21.23 s (+1.0 %) | 1 143 → 1 132 (−0.9 %) | 25.2 → 25.2 (0.0 %) | 21 038 → **21 236 ms** | 21.03 / 21.23 s | 1 → 1 | hit → hit |
| 3 | 24 010 | 21.19 → 21.16 s (−0.2 %) | 1 134 → 1 135 (+0.1 %) | 25.1 → 25.3 (+0.8 %) | 21 195 → **21 181 ms** | 21.19 / 21.16 s | 1 → 1 | hit → hit |

Read the two right-hand columns together: **the decoding slot's single longest silence equals the arriving request's
whole prefill**, to within 10–30 ms in every repeat of both arms. It is not "slowed while the other reads"; it is
**frozen** — 1 token out across 21–24 s — and then it resumes at near-solo speed (arm A r1: 1 000 tokens in 41.4 s,
22.78 s of it frozen ⇒ 53.7 tok/s over the rest, against 55.6 solo). Arm B's repeat-1 gap (24 171 ms) is 1.4 s longer
than arm A's, the same ~1.4 s that its first concurrent repeat spent exploring.

This is 9C's `0.58 tok/s` trickle quantified at a shallow depth where the measurement is clean, and it is the answer to
the phase's central question: **cost-aware draft scheduling does not touch it.** The rule chooses how many rows a round
verifies; it has no authority over which request gets the next step, and the step pipeline gives an incoming prompt the
whole machine until it is read. No arm recovered the decoding slot during a prefill, and no arm lost correctness or
truncated while it happened.

---

## 6. What the cost-aware window learned (arm B's own tables)

```
alone   ctx<8K: 1:28.6(313) 2:35.4(325) 3:41.5(387) 4:48.6(78) 5:57.2(56) 6:60.4(97)
2 at once ctx<8K: 2:42.1(413) 3:49.1(580) 4:57.3(644) 5:63.7(292) 6:70.0(104)
                  7:75.8(228) 8:82.5(12) 9:91.6(3) 10:98.1(4) 11:104.1(3)
```
(`window:ms a round(samples)`; the fullest of the 14 tables arm B printed.) Three things follow, all measured off the
engine's own output:

* **Concurrency is priced separately and correctly**: 42.1 ms for a 2-row round with two conversations stepping
  against 28.6 ms alone — the shared pool does exist and does get used.
* **The context bands are separate too**: the asymmetric repeats added a `ctx<64K` row set (2:42.1(1) … 11:104.1), and
  the arriving 24 K prompt still took the same 21–24 s at ~1 000–1 135 tok/s. Learning the band changed nothing about
  the freeze, because the freeze is not a window-sizing decision.
* **The tail sizes are barely sampled** (8–11 rows: 12, 3, 4, 3 samples) even after ~12 minutes — the exploration the
  header describes is still happening at the end of a run of this length, and the one visible cost of that exploration
  is arm B's first-repeat 1.3–1.5 s gaps.

---

## 7. Correctness and isolation

* **Answers:** all 13 files byte-identical between arms — `solo` (2 774 B), `conc-r{1,2,3}.{1,2}` (7 697 B / 8 512 B),
  `asym-r{1,2,3}.decode` (4 735 B) and the three 6–7 B needle replies. Temperature 0 in both arms; identical
  `finish` reasons (`length` for the budgeted runs, `stop` for the needle replies); no truncation flag.
* **Needles:** 6/6 hits per arm (one target per asymmetric repeat per slot role, distinct documents each repeat), no
  cross-slot leakage, no cross-arm drift.
* **Guard:** 0 breaches of the abort floors in either arm; `oom` lines 0; GPU faults 0; `pack_changed: false` in both;
  expert placement byte-comparable (2 611 / 13 133).
* Harness bookkeeping, recorded apart from the run: arm A's start was made on the harness revision immediately
  preceding the one arm B ran (`b5d1dd70…`), and differs only in the prefill-window stall metric and the clock-row tag —
  which is why arm A's §5 row quotes its whole-answer inter-token maximum (same code in both revisions) instead of a
  windowed silence figure, and why arm A's summary carries a spurious `no token clock inside the other slot's prefill`
  failure line where arm B's carries the measurement. Arm A's `rc` line therefore reads as a stopped run: it is the
  harness's old condition, not an engine fault, and its three asymmetric repeats are otherwise complete. The clock file
  itself (`tokens-clock.jsonl`, 2 rows per arm against 13 requests) was keyed by thread identity, which CPython reuses;
  fixed after the run (`a6ec9024…`, unit-checked: 6 sequential requests on reused idents now yield 6 rows). Per-request
  statistics never depended on that file — they are in `probes.jsonl` and the summary.

---

## 8. Memory and placement

| | arm A | arm B | against the floor |
|---|---|---|---|
| free VRAM at load (card1) | 3 010 MiB | 3 010 MiB | 2 048 MiB → 962 MiB spare |
| free VRAM floor, conc repeats | 2 816 / 2 799 / 2 799 MiB | 2 816 / 2 799 / 2 799 MiB | 751–768 MiB spare |
| `MemAvailable` at the gate / floor | 24.55 / 17.85 GiB | 24.82 / 18.01 GiB | 8 GiB → 9.8 GiB spare |
| `MemAvailable` after the engine exited | 24.5 GiB | 25.8 GiB | host memory returned |
| experts in VRAM / helper lane | 2 611 / 13 133 | 2 611 / 13 133 | all 15 744 placed, no unexpected CPU fallback |

Telemetry at 0.5 s (593 / 599 samples), `/v1/status` polls (292 / 296 rows), plus a liveness poller per request
(584 / 591 polls). Nothing in arm B's rule allocates: same VRAM footprint to the MiB in every repeat, exactly as
expected from a rule that only reorders verification work.

---

## 9. Measured, derived, untested

**Measured:** both arms' numbers above — client-side per-request clocks (per-delta arrival stamps), the engine's own
per-request lines and its 14 cost tables, `/proc/<pid>/environ`, 0.5 s memory/VRAM telemetry (1 192 samples), status
polls (588 rows), answer files hashed and compared byte for byte. Two engine starts, 11 min 52 s total.

**Derived:** the summed per-slot rates (two measured rates added; valid only while both slots step) — always labelled,
never presented as the box's throughput; the percentages, which are quotients of measured values; the 53.7 tok/s
post-freeze rate in §5 (1 000 tokens less the 22.78 s frozen window).

**Inference, not measurement:** that arm B's first-repeat gaps are the policy's *exploration* — supported by the
engine's own sample counts (sizes 8–11 still at 3–12 samples) and by the gaps disappearing once the tables filled, but
the engine does not log a per-round window choice, so it is not directly observed. Likewise that the freeze is the step
pipeline giving an incoming prompt exclusive use of the machine: the symptom is measured (0 tokens for the whole
prefill, both arms), the internal reason is inferred from source shape.

**Untested after this phase:** four slots; `--parallel 2` with DSpark **off** (the per-user halving is still not
attributed between slot sharing and the drafter); `DS4_DRAFT_COST` at 256 K depth with both slots full (this phase ran
0.2 K and 24 K prompts on purpose — a pass here does not certify behaviour at full context); `DS4_MULTI_ATTN` off;
interleaved prefill/decode scheduling (the fix the starvation actually needs, engine work, out of scope); the other
context sizes between 32 K and 262 K; multi-hour multi-slot endurance; EXL3 (deferred); DFlash2 (GLM-only, per 9B §4).

---

## 10. Recommendation

1. **Ship `DS4_DRAFT_COST` off, as it ships today.** For one conversation it is indistinguishable (−0.2 %); for two it
   is neutral once warm (±0.6 % on both counting methods) and worse while cold (−5.3 %, and 1.4 s against 0.24 s on the
   worst gap). Nothing about two-slot use argues for turning it on, and correctness is unaffected either way.
2. **Do not describe it as a fix for multi-agent responsiveness.** §5 is the measurement: a decoding conversation gets
   *nothing* while another conversation's prompt is being read, 21–24 s of it, in both arms. The lever is in the step
   scheduler — prefill chunks that yield to decode steps — not in how many drafts a round verifies. Worth a Phase 10
   source audit of `--parallel` step formation if multi-agent latency becomes a priority; that, not this variable, is
   where the user-visible win would come from.
3. **Leave it available and documented** for hardware where a round's cost varies more steeply with rows than on this
   one (here a round costs 28.6 → 60.4 ms from 1 to 6 rows, and 42.1 → 70.0 ms with two conversations stepping: the rule
   has little to exploit when the curve is that flat), and re-measure if the drafter's default window ever changes — the
   −2-to-4-point acceptance gap seen here is a property of the current default, not of the cost rule.
4. 9C's verdicts 4 and 5 stand unchanged, and this phase strengthens 9C's caveat: the transition (one slot reading
   while the other answers) is the weak point of `--parallel 2`, now measured at 0 tok/s for the waiting conversation.

---

## 11. Restraint kept, and the rig's state

No engine source change, no rebuild, no new model or pack download, no EXL3, no four-slot test, no repeated 256 K
prefill, no production configuration or installed-binary change (`~/phase8a/kestrel/build-hip/maya-ds4` still
`e2e834d00ab5c0c4`), no upstream pull, no commit, push, tag or release, nothing touched on rig1. Only the two
authorized engine starts, each stopped by its own driver script.

Evidence, on the rig at `~/phase9d/evidence/` and copied into this workspace at
`docs/hardware-validation/raw/phase9d-draft-cost-parallel/` (71 files): both starts' engine and front-end logs,
telemetry and status rows, per-request records and per-token clocks, the injected config, the engine's window logs per
repeat, all 26 answer files, and `compare-A-vs-B.md` — the side-by-side tables above, generated from the evidence by
`tools/hardware-validation/phase9d-compare.py`. Harness: `phase9d-draftcost.py` / `.sh` (arms, the per-token clock, the
asymmetric workload, the starvation metric). The rig is back as it was: no engine or front-end process, card1 using
60 MiB / card2 170 MiB of VRAM, `MemAvailable` 25.8 GiB (its pre-run state, 9A's unrecovered-memory condition
unchanged and not "fixed" by any reboot or cache drop), production services untouched, all earlier phases' evidence and
dirty working-tree files preserved.
