# Phase 9L-B — warm baseline, YOCO cone, and the arms the preflight refused

Authorised configuration-only hardware phase (≤ 1200 s cumulative), continuing 9L-A's rig and workload:
rig-01, ROCm 10.1, R9700 gfx1201 (all layers) + 8060S gfx1151 helper (no layers), DeepSeek-V4.1-Flash-1214
Maya-XS GGUF, DSpark on, 2 slots × 262 144, `--prefill-chunk 4096`, the 9F/9J asymmetric 24 K workload,
guard on with hold bound 64 (attested per request), `DS4_DRAFT_COST` unset, thinking off, binary
`e2e834d00ab5c0c4…` verified from `/proc` every start. No engine was modified or rebuilt; nothing installed;
no commits; no prior evidence touched. Labels: `[measured]` / `[source]` / `[estimate]` / `untested`.

## 1. Methodology corrections made before this campaign (review point 1)

- **Two honest window rates.** The old `tok_s_in_window` was the *first-to-last active-span* rate and
  excluded surrounding starvation; LA-B-1's real full-window rates are 12/40.68 = **0.295** and
  12/39.85 = **0.301** tok/s, not the 0.47/0.48 quoted. The probe now reports `tok_s_full_window`
  (tokens/window_s — charges leading and trailing starvation) and `tok_s_active_span` (the old figure,
  kept under the historical key too). 9L-A's report was recalculated offline from its stored evidence.
  Regression tests: `tools/hardware-validation/test-phase9la-window.py` — 9 tests (zero tokens, one token,
  sparse burst, long leading/trailing silence, zero-length window, the LA-B-1 reproduction, and the
  caller's key-compatibility behaviour) — all pass.
- **7.2 GB/s attribution corrected.** The ceiling is `[measured]`; the bottleneck stage (SoC fabric,
  upstream port, DMA path) is **not identified** — 9L-A's report now says so.
- **Concurrency is now proven, not assumed** (found by B0-1 below): every asym repeat must show its decode
  answer overlapping the read's prefill window by ≥ 20 s, and the decode prompt carries a per-repeat nonce
  so it can never be fully prefix-cached.

## 2. Mandatory offline preflight (review point 2) — what it decided

| item | finding |
|---|---|
| config injection | proven end-to-end: the arm variable rides the bench config's `env` (the engine's environment is `start_command`'s, not the shell's), `--expect-engine-env` refuses a config without it, and `verify_engine` checks every declared pair against `/proc/<pid>/environ` — C-2 (9L-A) and B1/B3 (here) carried their keys into the live engine |
| negative test | `--expect-engine-env DS4_YOCO_CONE=1` against the unmodified `cfg-9j.json` aborted with *"the bench config's engine env reads DS4_YOCO_CONE=None"* before any engine start, creating no evidence directory `[measured]` |
| env names/aliases | `DS4_YOCO_CONE`: plain `getenv`, no `MAYA_` alias (ds4_model.cu:24593) — exact name used; `MAYA_DS4_READ_ROUNDS`: read by that name (ds4_main.cpp:2382); `DS4_PROMPT_LIGHT`: `ds4_env` tries `MAYA_`-prefixed first (ds4_model.cu:8016) |
| cone activation conditions | all hold on this rig `[source+evidence]`: `yoco_mode` defaults 1; `keep` is the default formula (no `DS4_YOCO_KEEP`, mode≠2) = (nl−yl)·(win−1)+win ≈ 2 668 with win=128; `yoco_one_gpu()` true (the helper carries "no target layers" in every load log); `yl>0` — the measured kYocoMin edge (tail piece ≈ 2× a full piece) exists only when the skip machinery is live; cone construction for the 3 520-row tail: skip = 3 520+0−2 668 = 852 ≥ win → `cone[0]=852>0`, non-empty cone |
| **LIGHT eligibility** | **refused before hardware**: `light_ok` requires `L0.lay.fmt != gg::kFmtMXFP4` and documents the path for "an EXL3 pack in place" (ds4_model.cu:8007-8030). This pack is a GGUF whose IQ1_S/IQ1_S/IQ2_XXS experts are laid out by `expert_layout_mx`, which *sets* `fmt = kFmtMXFP4` (ds4_model.cu:3746, 3787; the load line "PCIe lane: CUDA0 IQ1_S/IQ1_S/IQ2_XXS" is in every engine log). `DS4_PROMPT_LIGHT=8` would reach `/proc` and the path would still be silently dead — running B2 would measure the baseline. 1214 EXL3 is deferred (HEAD commit). **B2: untestable on this pack, refused by preflight, zero hardware spent on it.** Mutual exclusion (`DS4_HELPER_PROMPT`, ds4_model.cu:4531) moot; config verified not to carry it |
| duration estimates | load ≈ 50 s + warm-up + size-build + reads + 2 repeats + teardown: B0 233–297 s, B1 221 s, B3 223 s actual — all inside their `--max-engine-seconds` with no skipped repeats |

## 3. What B0-1 discovered (kept, not deleted)

B0-1 (297 s, rc=1) ran the cold+warm solo pair and two repeats. Its solo pair is the campaign's decisive
measurement on the chunking question; its r2 exposed the concurrency hole: the decode prompt was
near-fully prefix-cached from r1 (208/209), decode started at ttft 0.041 s and finished its 350 tokens at
≈ 5.94 s — just as the read was sent at t = 6 s — so the engine saw no reader and no answerer and ran the
read "alone" as one 24 014-row, 49.5 s turn, and the window recorded 0 tokens. The piece-size consistency
check caught it. **Scope of this discovery, verified against the historical evidence (9L-C review): it
explains the B0-1-r2 class of repeats (alone-turn, zero in-window tokens). It does NOT explain 9L-A's
35-vs-12 C-1 variance: C-1's decode prompt was fully cache-cold (cached=0), its read was piece-split like
B's, and its 35 tokens against B's 12 remain attributed to session state (cold read pacing, draft-policy
history) without an established mechanism.** The probe was fixed (nonce + overlap gate: the nonce's
~7-row miss delays the decode answer past the read's start, and once the read splits, the starved decode
stays alive across it — overlaps of 39–41 s attested) and B0-2 re-ran the concurrent phase clean.

## 4. Results — directly comparable table

All arms: same start recipe, warm concurrent repeats, n = 2 each unless noted. Rates: prefill = engine
read-turn aggregate; decode-during-read = **full-window** (tokens/window_s) with active-span in
parentheses; silence = engine clock (client matched to ±1 ms except the noted artifact).

| metric | **B0 warm baseline** | **B1 cone=1** | **B2 light=8** | **B3 rounds=3** |
|---|---|---|---|---|
| arm verified in engine /proc | n/a (defaults) | `DS4_YOCO_CONE` ✓ | refused offline | `MAYA_DS4_READ_ROUNDS` ✓ |
| solo 24 K prefill tok/s (cold / warm) | 436.9 / 446.5 · 424.1 (cached=0 both warm) | 437.3 | — | 434.7 |
| solo 24 K read wall | 54.9 / 53.8 · 56.6 s | 54.9 s | — | 55.2 s |
| concurrent prefill tok/s | **595.0 / 610.5** | **613.9 / 623.8** | — | **592.9 / 602.2** |
| retention vs 9F reference (1 060) | 56.1 / 57.6 % | **57.9 / 58.9 %** | — | 55.9 / 56.8 % |
| retention vs matched warm solo (435 avg) | 138 % *(pieces beat the one-run read — see §6)* | 142 % | — | 137 % |
| decode tok/s during read — full window | **0.268 / 0.276** | 0.307 / 0.311 | — | **0.987 / 0.802** |
| decode tok/s during read — active span | 0.34 / 0.35 | 0.38 / 0.39 | — | 1.34 / 1.07 |
| tokens delivered per read window | 11 / 11 | 12 / 12 | — | **40 / 32** |
| max streaming silence — engine clock | 11.12 / 10.81 s | **10.42 / 9.97 s** | — | 11.37 / 10.87 s |
| max silence — client-visible (9L-C corrected clocks) | 11.12 / 10.81 s | 10.42 / **11.28 s**¹ | — | 11.40 / 10.87 s |
| cumulative silence > 1 s | 40.34 / 39.33 s | 39.13 / 38.53 s | — | 40.12 / 39.54 s |
| full-piece walls | 5.50–6.09 s | 5.48–5.96 s | — | 5.47–5.97 s |
| **final piece (3 520/3 534 rows)** | **11.07 / 10.76 s** | **10.36 / 9.94 s (−7 %)** | — | 11.34 / 10.84 s |
| read wall | 40.10 / 39.10 s | 38.88 / 38.33 s | — | 39.86 / 39.35 s |
| effective expert-stream rate | 4.5–5.6 GB/s `[est, 9H-B bytes ÷ walls]` | tail ≈ 5.6 (≈ 7 % fewer bytes, same rate) | — | ≈ baseline |
| min VRAM free / MemAvailable | 2 606.9 MiB / 20.47 GiB | 2 607.0 MiB / 20.40 GiB | — | 2 606.9 MiB / 20.53 GiB |
| needles / answers | 2/2; solo sha `023d8f46171b…` | 2/2; solo sha **identical to baseline** | — | 2/2; solo sha **identical to baseline** |
| termination | decode `length` 350/350, arrive `stop`, no marker cross-contamination | same | — | same |
| prefix reuse accounting | decode nonce ⇒ every repeat's decode read queues behind the read (overlap 41.0/39.8 s attested) | 39.1/38.5 s | — | 40.5/39.9 s |
| repeats counted | 2 (+1 valid from B0-1: 0.266) | 2 | 0 | 2 |

Liveness canaries: ≤ 8 ms all starts; no OOM, no GPU fault, no fallback, no skipped repeats; floors never
approached. ¹ The 351-vs-350 chunk question is resolved (9L-C): every second repeat wrote one extra
*content* chunk — the server flushes a trailing `"\n\n"` delta at stream end (a buffered release, not SSE
framing, not an empty/metadata event) — and the analyzer's size-nearest wire association had been reading
the previous repeat's group. With the association fixed, B1 r2's client 11.28 s is **real**: the server's
wire clock itself shows it (+1.31 s over the engine's 9.97 s at one piece boundary — guard hold/reclose
delay), while B0-2 and B3 client maxima match their engine clocks to ≤ 26 ms. Engine and client silences
are reported independently from this phase on; two repeats per arm demonstrate observed behaviour and are
not universal performance or quality guarantees.

## 5. Acceptance criteria (unchanged after seeing results)

| target | verdict |
|---|---|
| max silence ≤ 6 s | **not met in any arm** — best 9.97 s (B1 tail piece); rounds does not touch it (11.4 s worst) |
| concurrent prefill ≥ 848 tok/s (80 % of 1 060) | **not met** — best 623.8 (58.9 %, B1) |
| solo decode ≥ 46 tok/s | **met**: 55.1 (9L-A, same binary/config) and 59.3 measured this phase when a decode ran unconstrained (B0-1 r2) |
| no correctness regression | **met**: 6/6 needles, zero cross-slot markers, and the 24 K prompt's answer is **byte-identical** under cone and under rounds (`023d8f46171b…`) — the predicted bit-movement did not change this read's answer; decode shas differ only by the harness nonce |
| 2 slots × 256 K capacity | **met** (loaded every start; no config change) |
| no GPU faults / OOM / unexplained fallback | **met** (floors held with ≥ 559 MiB / 12.4 GiB margin; canaries ≤ 8 ms) |

Matched warm-baseline retention, reported separately as required: against the *warm solo* 24 K read
(424–447 tok/s), the concurrent arm reads **faster** (137–142 %) — the piece-split read re-borrowing
experts per piece beats the one-run read at chunk 4096. That is a fact about the chunking, not evidence
of scheduler health: the reference that matters stays the 9F 32 768-chunk number (1 060), where every arm
sits at 56–59 %.

## 6. Conclusions (the six questions)

1. **Largest measured improvement: `MAYA_DS4_READ_ROUNDS=3` (B3)** — 3.3× the tokens delivered during a
   read (36 vs 11; 0.895 vs 0.272 tok/s full-window) for ≤ 1.4 % prefill and zero code. The cone (B1) is
   second: −7 % tail piece, +2–3 % concurrent prefill. Neither reaches an acceptance target; both are
   free.
2. **Does YOCO_CONE reduce the final-piece penalty? Yes, partially.** The 3 520-row tail fell 11.07/10.76
   → 10.36/9.94 s (−7 %), consistent with its skipped rows leaving later layers `[source]`, but it stays
   ~1.7× a full piece and ~4 s above the 6 s target: the cone ramps what the skip can cut, it cannot
   shorten the one-turn structure of the tail read.
3. **Does PROMPT_LIGHT materially reduce transfer requirements? Unknown on this pack — untestable.**
   `light_ok`'s format gate excludes GGUF/MXFP4-layout packs by construction (ds4_model.cu:8028); the
   1214 EXL3 quant that would make it eligible is deferred. No hardware time was spent pretending
   otherwise.
4. **Do additional decode rounds improve practical responsiveness? Yes, within reads.** A waiting user
   sees ~1 token/1.1 s instead of 1/3.7 s while the 24 K prompt streams, at ~1 % prefill cost. But the
   worst-case gap is unchanged (~11 s): rounds are granted *between* pieces, and the tail piece is a
   single uninterruptible turn — rounds cannot fix the one metric the acceptance target measures.
5. **Does a combined setting warrant a follow-up experiment? Yes for B1+B3.** They act on disjoint
   quantities (tail-piece bytes/wall vs inter-piece round grants), neither regressed anything, and one
   gated start (~220 s) measures the combination. B2 cannot join any combination until an eligible pack
   exists.
6. **Is engine development justified by the remaining gap? The gap survived every configuration that was
   TESTED — it is not yet config-proof.** No *tested* setting moves the max silence below ~10 s or
   retention above ~59 %, and the binding constraint is identified: the **final read turn** — ~3.5 K rows
   plus logits and draft taps streaming ~57 GB of experts in one non-yielding turn, which no tested knob
   shortens (cone −7 %, rounds structurally excluded, chunk size already at its measured optimum per 9F,
   transfer path already at 4.5–5.6 GB/s against an observed 7.2 GB/s transfer rate whose limiting
   component is unidentified). **One GGUF-compatible mechanism was missed at report time: `DS4_HELPER_PROMPT`
   (in-place helper prefill for static helper-owned experts, ds4_model.cu:1996-2035) — it is not excluded
   by the format gate that kills PROMPT_LIGHT and was untested when this sentence was written.** Phase
   9L-C evaluates it. The 9K §O2′ direction (a deadline yield *inside* a read turn, or splitting the tail)
   remains the only visible route to ≤ 6 s if the configuration space comes back empty, and even it must
   beat arithmetic: at the observed 7.2 GB/s the tail's bytes alone take ~8 s unless the byte count falls
   further. Engine work would be justified **as a bounded investigation of tail-turn schedulability**, not
   as a promise of ≥ 80 %; and per 9L-A §8, observed bandwidth remains no one's authorization.

## 7. Runtime accounting and rig state

| start | wall | counted |
|---|---|---|
| B0-1 (cold+warm solo pair ✓, r1 ✓, r2 invalid — the discovery above) | 297 s | yes |
| B0-2 (fixed harness, 2 valid repeats) | 233 s | yes |
| B1 cone | 221 s | yes |
| B3 rounds | 223 s | yes |
| B2 | refused offline | 0 s |
| **total** | | **974 s of 1 200 s** |

No aborted starts, no withdrawn arms this phase; every arm variable was `/proc`-attested or the start
refused. Rig restored and verified: no engine or front-end processes, MemAvailable 27.2 GiB, nothing
installed, no production config touched, no commits. Evidence: `raw/phase9la-bandwidth-config/LA-B0-{1,2}`,
`LA-B1-1`, `LA-B3-1` (+ `.out` files); harness: `phase9la-hold.py` (window metrics, nonce, overlap gate,
`solo24k-reps`), `phase9la-run.sh` (B0/B1/B2/B3 arms), `test-phase9la-window.py`, `cfg-9la-b1.json` on the
rig.

Stop. Results reported; no engine implementation authorized or performed; awaiting the next decision.
