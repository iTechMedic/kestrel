# Phase 9C — DeepSeek-V4.1-Flash-1214 (Maya-XS GGUF): two conversations at once, 262 144 tokens each

Run date 2026-12-18, rig-01 (ROCm 10.1, R9700 gfx1201 + Radeon 8060S gfx1151), `MAYA_GLM_P2P=0`, P2P off.
Baseline: the winning Phase 9B configuration (DSpark on, DFlash2 not applicable — it is GLM-only).

**Verdict in one line.** Two conversations, each at 99.8 % of its own 262 144-token window, read and answered at the
same time from one engine start, all six needles retrieved with no cross-conversation leakage, and the second full
context cost **8 MiB of VRAM and nothing measurable in host RAM** — but every user gets about half the decode rate,
and two 256K prompts filled together take 8 minutes instead of 4.

---

## 1. The five verdicts

| # | Question | Verdict |
|---|---|---|
| 1 | Two-slot startup at `--parallel 2`, ctx 262 144 **per slot** | **Pass, at almost no cost.** Ready in 60.0 s (9B single slot: 78 s). Free VRAM at load **3 010 MiB** vs 3 016 single: the second slot's rings + KV (0.25 GB) came straight out of the experts' room — 37 experts (0.26 GB) moved to the CPU lane, all 15 744 still placed, expert cache 100 % hit |
| 2 | Concurrent short-request performance | **Pass, with a real per-user cost.** 2 × 1 600 tokens decoded with 43.4 s of true decode overlap; per slot **32.2 / 29.8 tok/s** (−49.7 % / −53.5 % against 9B's 64.11 single-slot at 32K); the two slots' rates sum to **62.03 tok/s** — a derived figure, two measured rates added — against 9B's 62.39 measured on one conversation at the same depth (−0.6 %); the *measured* aggregate over the shared decode window is 53.36 tok/s, which also charges the lone-slot tail to the window (§4). The box's throughput is conserved; each user's rate halves. TTFT 6.3 s / 12.5 s |
| 3 | Two simultaneous **full** 256K conversations | **Pass — measured, not projected.** 261 702 and 261 720 templated tokens (99.831 % / 99.838 % of the window) sent at the same instant, both read (`0 reused + 261 720 read`, counts matching the client exactly), both answered `finish=stop`, **6/6 needles retrieved** across the two contexts, no truncation, no eviction, no sliding window. Wall 480.0 s vs 237.5 s for one (9B). VRAM floor 2 601 MiB, `MemAvailable` floor 16.75 GiB, 0 OOM kills, 0 GPU faults |
| 4 | Everyday multi-agent coding use | **Usable, with two sharp caveats.** (a) each conversation decodes at ~30 tok/s while two are active — half of solo; (b) a conversation that finishes its prompt while the other is still prefilled decodes at a trickle — the slot that finished reading first managed **0.58 tok/s for 24 tokens** while the other's 261 702-token prompt was still being read. Steady state (both read, both decoding) is fine; the transition is not |
| 5 | Recommended, experimental, or unsupported? | **Experimental — recommended for trial, not the default.** Everything the hardware has to offer is there (no memory-headroom problem, no cross-slot leakage, the box's throughput conserved), but the per-user halving and the read-vs-decode starvation are user-visible, and two quality checks fail — identically in both slots, and at one slot too (§7). Ship it as a documented opt-in, keep single-slot as the default |

**What these five verdicts cover:** capacity, scheduling, memory and isolation - whether two whole contexts can run
together and at what cost. The two quality checks the run failed (§7) are recorded apart from them: they reproduce at
one slot exactly as at two, so they weigh neither against parallel slots nor for them.

---

## 2. What ran

Worktree `kestrel-phase8b`, branch `integrate/phase8b-context-guidance`, HEAD `46513732` (the same HEAD 9B was run
against; the dirty files are 9A/9B's reports and campaign tools, all preserved untouched). Engine
`~/phase8a/kestrel/build-hip/maya-ds4` `e2e834d0…140aec` — not rebuilt, not modified; pack and model digests unchanged
(`pack_modified: false` in every start summary). No commits, no pushes, no production config touched.

The arm is 9B's own config with exactly three edits (`tools/hardware-validation/cfg-9c-par2.json`,
sha256 `872b7988…eec142`, derived from 9B's `e21c4d7c…`):

```diff
 --reserve-mib 3072 --ablate …/DeepSeek-V4.1-Flash-1214-refusal-direction.gguf --ablate-default off --dspark on
+--parallel 2
-port 8433 → 8434   ·   note: phase 9C parallel-2 arm
```

Harness `tools/hardware-validation/phase9c-par2.py` (`1b399d8b…a98f0`, byte-identical to the copy on the rig) with
`phase9c-par2.sh`; two independent clients, two independent conversations, one engine start per arm.
Evidence: `~/phase9c/evidence/` on the rig (left in place), mirrored in
`docs/hardware-validation/raw/phase9c-1214-parallel-256k/`.

| Start | What it established | Engine time | rc |
|---|---|---|---|
| dry run | 120 GiB gate refused with 23.4 GiB available → the gate works; the run then used 9B's relaxed floors (see §8) | — | — |
| `par2-1` | slots, placement and DSpark live; the harness's own overlap gate fired: 17.7 s of client overlap < the 20 s needed to *prove* parallel decoding, so the numbers were rejected | 130.5 s | 1 (gate) |
| `par2-2` | 22.4 s overlap, but only 10.4 s of it inside decode — too thin to report | 110.6 s | 0 |
| `par2-3` | generations raised to 1 600 tokens: 44.8 s of decode overlap, engine line `1 conversations running`, both slots drafting | 156.8 s | 0 |
| `par2-4` | **the report run**: phase 2 confirmed (43.4 s decode overlap) → headroom gate passed → both slots filled to 99.8 % concurrently → reuse/isolation pair | 636.8 s | 1 (§7 checks only) |

Engine testing time across the four starts: **17.2 minutes** (the 45-minute budget covered engine time; wall clock ran
longer because the harness needed two fixes between starts — both found before an engine run was spent on them).

Live log paths were published per start: `~/phase9c/evidence/par2-<n>/engine.log` and `…/server.log`.

---

## 3. Phase 1 — what the source and the loader actually do

Read-only; four questions, each answered from the source or the loader's own lines.

1. **Two independent full contexts, not a divided budget.** `src/ds4/ds4_main.cpp:138` (`--parallel N (--serve: N
   conversations at once)`), and the loader says it in as many words:
   `ds4: --parallel 2: 2 conversations at once, each its own rings and KV (0.25 GB more VRAM for the other 1, from the
   experts' room)` — and `CUDA0 layers [0, 42] + head: … caches 0.50 GB, 3010 MiB free` (2 × 0.25 GB).
   Each slot gets the full `--max-context`; the front end mirrors it: `the engine's places: 1 -> 2 (0 in use)`.
2. **Incremental cost.** 0.25 GB of VRAM per extra slot (rings + KV, taken from the experts' room, so the reserve is
   held by moving experts instead of by shrinking context); GTT unchanged in principle (the expert pool is shared);
   the host helper pool is a fixed 98.0 GB reservation at load, independent of slot count. Measured (§5) confirms and
   tightens this: the second *full* context cost 8 MiB of VRAM and −0.5 GiB of host availability — nothing per-slot.
3. **DSpark drafts for every conversation; no fallback.** Both slots report their own draft counters in the same start
   (`drafts 797 of 995 kept` / `500 of 653`), and the engine keeps `GEN rid=<id>` per conversation
   (`ds4_main.cpp:33`, `:902` `seq_count() > 1` → `READY … stop multi=1`). One thing does *not* apply here: the
   cost-aware draft window that co-plans the 16 draft rows across conversations
   (`DS4_DRAFT_COST`, `ds4_main.cpp:459-472`) is **off by default** ("opt-in until measured on GPUs") and is not in
   our environment, so each conversation plans its own drafts. Multi-row attention is fused per step
   (`a multi step's attention for all its rows in one launch a step, 10.5 MB a GPU (DS4_MULTI_ATTN)`).
4. **Placement does change, slightly and by design.** To keep the same 3 072 MiB reserve with the second slot's KV
   resident, the loader moves experts to the CPU lane: **2 611 experts in VRAM (19.61 GB), 13 133 on the helper
   (93.7 GB)**, versus 2 648 / 13 096 in 9B. That is 37 experts (0.26 GB) more on the CPU lane — the designed
   offload tier of the Maya-XS pack, not an unexpected fallback: `100.0 % of the routing the layer devices' VRAM leaves
   over`, `expert cache 100.0 % hit` on every request, no `fallback` lines beyond the standard placement text.

Go/no-go: no fundamental incompatibility, no unsafe allocation → launch authorised.

---

## 4. Phase 2 — two distinct requests, genuinely simultaneous

Same engine start, warm-up request discarded, then both clients released at the same wall-clock instant.
Temperature 0, 1 600-token budgets, distinct prompts (CSV-report failure modes vs heat-pump diagnostics), both
`finish=length` (i.e. both really generated the full budget).

| | slot 1 | slot 2 | both, and how it is counted |
|---|---|---|---|
| prompt read | 197 tok in 6.25 s (31.5 tok/s) | 193 tok in 12.52 s (15.4 tok/s) | — |
| time to first token | 6.25 s | 12.52 s | — |
| decode, per slot | 1 600 tok in 49.64 s = **32.23 tok/s** | 1 600 tok in 53.69 s = **29.80 tok/s** | the two rates sum to **62.03 tok/s**: arithmetic on two measured rates, valid only for the time both slots were stepping |
| aggregate, measured | — | — | **53.36 tok/s** = 3 200 tokens ÷ the 60.0 s window from the first answer's first token to the last answer's last token; that window includes the tail in which only one slot was still answering, so it is a floor, not the co-decoding rate |
| engine's own view | `1 conversations running` (the other was still decoding) | `0 conversations running` (finished last) | — |
| DSpark | 797 of 995 drafts kept = 80.1 % | 500 of 653 kept = 76.6 % | 9B single-slot: 87.5 % |
| front end | `in_flight: 2` for 550 of 564 one-second polls, `serving: 2` (the engine's place count) all run | | |

Proof of overlap is three-fold, not assumed: both requests sent at one instant (`t_send` identical to the
millisecond), 43.38 s of overlapping *decode* window, and the engine's own `1 conversations running` annotation on the
first request's completion line. The repeat (`par2-3`) gives 35.74 / 26.52 tok/s and 44.77 s of decode overlap — the
split between slots moves, the sum does not (62.26 there).

Against 9B, with the two ways of counting kept apart: the *sum of the two measured per-slot rates* is 62.03 tok/s
against 9B's 62.39 measured on one conversation at 262K (−0.6 %) and 64.11 at 32K (−3.2 %) - a derived quantity
compared against measured ones, which is what "two users get the box's whole throughput between them" means here.
The *measured* aggregate over the decode window is 53.36 tok/s, and the gap between the two figures is the lone-slot
tail, not lost speed. The draft acceptance rate drops from 87.5 % to 76–82 % with two conversations
drafting [inference: the drafter and the verifier now share the step pipeline, and each conversation plans alone].
Memory floor during this phase: 2 603 MiB free VRAM, `MemAvailable` 17.9–19.6 GiB.

---

## 5. Phase 3 — two conversations at 99.8 % of a 262 144-token window

Two deterministic documents (seeds 9101 / 9307, 8 385 / 8 389 lines), each sized against the live tokenizer until it
fitted its slot with room for output; the same three-needle + cross-fact question as 9B, with **different** needle
values and a different ledger sum per slot, so an answer that crossed slots is detectable.

| | slot 1 | slot 2 | 9B single slot |
|---|---|---|---|
| templated prompt | **261 702 tok = 99.831 %** | **261 720 tok = 99.838 %** | 261 716 = 99.837 % |
| engine's count | `0 reused + 261 702 read` | `0 reused + 261 720 read` | identical to client |
| prefill | 471.29 s = **555.3 tok/s** (−49.6 %) | 438.25 s = **597.2 tok/s** (−45.8 %) | 237.5 s = 1 102.1 tok/s |
| aggregate prefill, both together | **1 090 tok/s** (523 422 tok / 480.0 s) | | −1.1 % vs single |
| time to first token | 479.31 s | 438.29 s | 237.5 s |
| decode | 24 tok in 0.66 s = **36.17 tok/s** (alone, `0 conversations running`) | 24 tok in 41.71 s = **0.58 tok/s** (`1 conversations running`) | 62.39 tok/s |
| DSpark at depth | 13 of 16 drafts kept | 13 of 18 kept | 16 of 16 kept |
| generated / finish | 24, `stop`, truncated false | 24, `stop`, truncated false | 17, `stop` |
| needles (1 % / 50 % / 98 %) | 95.6733 ✓ 2.9786 ✓ 79.6138 ✓ | 43.5652 ✓ 1.7925 ✓ 56.9045 ✓ | 3/3 ✓ |
| other slot's values in the answer | none | none | — |

**Why the second slot's decode reads as 0.58 tok/s:** its prompt finished reading first, and its 24 answer tokens then
stepped while slot 1 was still consuming 261 702 tokens of prompt. Prefill and decode share one step pipeline; the
reader takes the large share of each step, so the waiting conversation trickles — the engine marks exactly that state
on the line (`1 conversations running`). Both requests still completed at ~480 s. Aggregate prefill is conserved
(555 + 597 ≈ the 1 102 a lone conversation gets, −1 %); what is not conserved is latency: 1.8–2.0 × TTFT.

**Reuse / isolation pair, run afterwards in the same start** (each slot re-asked about its own document):
`261 190` and `261 208` tokens reused from the prefix cache, TTFT **7.64 s / 15.01 s**, and each answered its own
98 % needle (79.6138 / 56.9045) — two independent contexts, and each slot's cache stayed its own, in one engine.

### Memory (936 telemetry samples at 0.5 s across the 480.0 s window; floors never approached)

| | phase 3, two slots | 9B, one slot | margin against the abort floor |
|---|---|---|---|
| card1 (R9700) VRAM used, peak | 29.32 GiB | 29.31 GiB | — |
| card1 free, minimum | **2 601 MiB** | 2 609 MiB | floor 2 048 MiB → **553 MiB spare**; the second full context cost **8 MiB** |
| card2 (8060S) GTT, peak | 87.49 GiB | 87.24 GiB | +0.25 GiB of the 124 GiB ceiling (`amdgpu.gttsize=126976`) |
| card2 VRAM | 0.17 GiB used / 339.6 MiB free | same | its load is GTT, not VRAM |
| engine RSS, peak | 7.53 GiB | 7.43 GiB | +0.10 GiB |
| `MemAvailable`, minimum | **16.75 GiB** | 16.22 GiB | floor 8 GiB → 8.75 GiB spare; two prompts drew no more host memory than one |
| free VRAM at load | 3 010 MiB | 3 016 MiB | −6 MiB for the second slot's rings + KV |
| guard | not fired; `oom_kill 0`; no GPU reset or fault in any log | | |

The host side is flatter than 9A's projection assumed: `MemAvailable` after load 20.27 GiB and the floor during two
concurrent 261.7K prompts 16.75 GiB — 3.5 GiB for *both* prompts, where 9B measured 3.2 GiB for one. The prompt-read
cost is per-engine, not per-conversation [measured here; the mechanism is inference].

---

## 6. Phase 9B (one slot) vs Phase 9C (two slots), same box, same build, same DSpark

| Measure | 9B single slot, 262K | 9C two slots, 262K each | Δ |
|---|---|---|---|
| engine ready | 78 s | 60 s | −23 % |
| free VRAM at load | 3 016 MiB | 3 010 MiB | −6 MiB |
| experts in VRAM / on CPU lane | 2 648 / 13 096 | 2 611 / 13 133 | 37 moved to the CPU lane |
| contexts held at once | 1 × 261 716 | 2 × 261 7xx (99.83 %) | 2× |
| prefill, per conversation | 1 102 tok/s | 555–597 tok/s | −46 % / −46 % |
| prefill, aggregate | 1 102 tok/s | 1 090 tok/s | −1.1 % |
| TTFT for a full-context prompt | 237.5 s | 438–479 s | +84 % / +102 % |
| decode, per conversation | 62.39 tok/s | 32.2 / 29.8 (short prompts); 36.2 (last one at depth, 24-tok sample) | ≈ −50 % |
| decode, per-slot rates summed (derived) | 62.39 tok/s (one conversation, measured) | 62.03 tok/s (32.23 + 29.80) | −0.6 % |
| decode, aggregate measured over its window | 62.39 tok/s (the same figure, one slot) | 53.36 tok/s (3 200 tok ÷ 60.0 s, lone-slot tail inside) | not like-for-like: one window held one slot at the end |
| DSpark acceptance | 87.5 % (32K) · 100 % (262K) | 76.6–81.9 % (short) · 72–81 % (24-tok samples at depth) | −6 to −11 pts |
| needle retrieval | 3/3 | 6/6 across two contexts | unchanged |
| cross-fact arithmetic at depth | failed (611 vs 582) | failed in **both** slots (1457 vs 1428; 1037 vs 1014) | unchanged, now n = 3 |
| free VRAM at the floor | 2 609 MiB | 2 601 MiB | **−8 MiB** (headroom down by 8 MiB; the second whole context cost that much) |
| GTT peak | 87.24 GiB | 87.49 GiB | +0.25 GiB |
| `MemAvailable` floor | 16.22 GiB | 16.75 GiB | +0.53 GiB |
| repeat of the same document | 7.13 s first token | 7.64 s / 15.01 s, each slot its own | unchanged per slot |
| whole start recorded | 339 s | 636.8 s | +88 % |

---

## 7. The two quality checks this run failed - kept separate from the capacity result

Nothing here modifies §1's verdicts or §5's measurements: what follows is about what the model *said* in those
contexts, not about whether two whole contexts ran together. The capacity and memory findings stand on their own.

* **Retrieval is intact at 99.8 % utilization in both conversations simultaneously** — six values asked for, six
  returned exactly as written, in the right slot, all at temperature 0. No answer contained the other conversation's
  needle or ledger value: no cross-slot leakage in either direction, and the reuse pair proves each slot kept its own
  261K context afterwards.
* **Multi-fact arithmetic at depth still fails, in both slots.** Slot 1 answered `47*31-29=1457`, slot 2
  `61*17-23=1037`: the product is right, the third term is dropped from the result, in its own displayed working, in
  both conversations. Same failure as 9B (`611` for `582`), so n = 3 now. Retrieval is not the cause — every input
  fact was quoted correctly in the same answer. It is an instruction-following / arithmetic failure at full context.
* **The invented-needle check failed as an omission, not a hallucination or a leak.** Each slot was asked, in one
  message, for its own BUOY-3781 reading *and* for exactly `NO-SUCH-NOTE` about a BUOY-9999 line its document never
  contained. Both answered only the first part (`79.6138`, `56.9045`) and said nothing about BUOY-9999. It did not
  invent a reading, and it did not import the other conversation's; it dropped the second instruction. The harness
  counts that as a failure (`rc=1`), which is the right outcome to surface for a coding agent that may act on a
  partial answer at full context.
* These two quality items are why verdict 5 says *experimental*, not *recommended default*: they reproduce with two
  slots and they are invisible to the user.

---

## 8. Measured, derived, untested

**Measured:** every number in the tables above, from four engine starts with 0.5 s telemetry (936 samples in the phase-3
window), engine-side request lines, `/v1/status` polls at 1 s (564 rows), and client-side per-request timestamps.
Safety floors used were 9B's runtime ones — 2 048 MiB free discrete VRAM and 8 GiB `MemAvailable` — after the dry-run
proved the 120 GiB startup gate refuses on this box's current (unrecovered, 9A's R1) memory state; every start held
≥ 8.7 GiB above its floor, and 9B's §7 established that the helper's fixed 98 GB pool reservation is what the 120 GiB
figure stands in for.

**Derived arithmetic (marked where used):** the 62.03 tok/s "two slots' decode" is the sum of two measured per-slot
rates and is never a measured aggregate; the measured aggregates are 53.36 tok/s (3 200 tokens over a 60.0 s decode
window, lone-slot tail included) and 1 090 tok/s of prefill (523 422 tokens over 480.0 s, both slots' prompts whole).
The percentages against 9B are quotients of measured values, sometimes of a derived figure against a measured one, and
the row says which.

**Untested:** four slots; `--parallel 2` with DSpark *off* (so the per-user halving is not attributed between slots and
the drafter); DFlash2 (GLM-only, per 9B §4); the cost-aware shared draft window `DS4_DRAFT_COST=1`, which the source
says exists precisely for this case and which would be the natural next measurement — one start, ~10 minutes;
`DS4_MULTI_ATTN` off; every context size between 32K and 262K (a pass at 99.8 % does not certify the intermediate
sizes individually); sustained multi-hour multi-slot operation, cancellation under load, and the prefix cache under
slot churn; EXL3 (deferred).

---

## 9. Restraint kept, and the rig's state

No engine source change, no rebuild, no new model, no EXL3 run, no context ladder, no upstream pull, no publication
change, no commit/push/tag, no production config or service touched (the run used port 8434 and its own directories
under `~/phase9c/`), all existing evidence and dirty files preserved, nothing on the rig deleted. rig1 untouched.

After the campaign (`00c-rig-state-after.txt`): no engine or front end of ours running; card1 57 MiB used / 0 % busy,
card2 161 MiB / 0 % busy; `MemAvailable` 24.5 GiB (as before the run); `oom_kill 0`; engine binary sha256 unchanged;
pack unmodified. 9A's R1 is still open and slightly worse, as expected after any campaign: `nr_gpu_reclaim`
93 157 685 KiB (88.8 GiB) of the 131 GiB held by the GPU page pool at idle — a reboot clears it, and until it does,
the 120 GiB startup gate cannot pass on this box. That is a host-hygiene item, not a parallelism finding.
