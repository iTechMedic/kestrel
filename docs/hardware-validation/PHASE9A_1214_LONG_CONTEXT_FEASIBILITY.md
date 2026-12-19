# Phase 9A: DeepSeek-V4.1-Flash-1214 (Maya-XS GGUF) — feasibility of 131072 and 262144 context — rig-01, ROCm 10.1

Audit date: 2026-12-18. Read-only: no engine was started, nothing was downloaded, no production file or rig
config was changed, nothing was pushed. The rig was touched only by read commands (`free`, `/proc`, `/sys`,
`cat`, `grep`, `--help`).

What this file is: the Phase 9A feasibility audit the objective asks for — context allocation, KV cache,
compression, scratch, expert pools and host memory; projected requirements at 32 768 / 65 536 / 131 072 /
262 144; hardcoded vs configurable limits; whether model and engine support 128K/256K without architectural
changes; and the Phase 8A reserve violations accounted for at the higher contexts. §8 proposes the Phase 9B
matrix and stops for approval.

Source tree audited: `../kestrel-phase8b` (branch `integrate/phase8b-context-guidance` @ `46513732`) — the
line Phase 8A qualified (§1 "which line this qualifies") with Phase 8B's context guidance on top. `file:line`
citations are that tree. Engine: the HIP `maya-ds4` build `e2e834d0…` that 8A ran (no rebuild is needed or
done). Rig state read live: rig-01, 2026-12-18 19:48-19:55 local.

## 1. Verdict

**FEASIBLE without architectural changes at both 131072 and 262144 — GO for Phase 9B, with two named gates.**

- The **model** reaches 1 048 576 positions as published: the pack's own `ds4.txt` carries
  `max_position_embeddings 1048576` (and `rope_scaling.original_max_position_embeddings 65536`,
  `factor 16.0` — YaRN to 1M). 256K is a quarter of the trained reach.
- The **engine** has no context cap: `--max-context` parses to `int64_t` (`ds4_main.cpp:4231`,
  `ds4_model.hpp:29`), no literal 65536/131072/262144 gate exists anywhere in `src/ds4`, positions are
  int64/int with every `uint16_t` a payload type, the top-k segment table covers 64×16384 = 1 048 576
  (`ds4_kernels.cuh:249`, `ds4_model.cu:22642`), and graphs are compiled off on HIP
  (`ds4_model.cu:26527` "(HIP: no graphs this cut, the hooks stay inert)"). The same engine has already run
  `--max-context 262144` on AMD/HIP on other packs (`docs/ds4-skip-unpicked.md:37`, `docs/EXL3_HIP.md:36`).
- **Nothing in the front end clamps it either** (§6 of the setup audit): an asked `--context 131072/262144`
  is honoured verbatim into the config (`maya.py:3185`, `:11275`), only warned about — past the measured
  line with the warning that says nothing has ever run this pack there (`maya.py:11535-11542`).
- **Memory is not the binding constraint.** Every context-scaled structure lives on the layer card and
  grows at a measured-and-formula-agreeing 920 B/position (§2); at 262144 that is ~0.24 GiB of the
  R9700's 31.9 GiB, absorbed by handing ~24 of 15 744 experts to the APU helper, whose pool has 4.7 GB of
  headroom. The host adds essentially nothing per context (§3).
- The two real unknowns are **time, not space**: prefill/indexer cost above 65 536 (R2) and retrieval
  *quality* past the measured 65 090-token depth (R4). Both are exactly what the Phase 9B matrix measures.

## 2. Where a context byte goes: the context-scaled structures, on this rig's split

All device allocation is `cudaMalloc` on the layer device that owns the source layer; on this rig's plan
all layers 0-42 + head live on CUDA0 (the R9700), so **every KV byte is layer-card VRAM**; the 8060S helper
holds expert pool only ("no target layers", `ds4_model.cu:17300`), never KV. Capacities are fixed at load
from `o.max_context` (`ds4_model.cu:4832`); overflow is a hard refusal, never growth (`:24746`).

| structure | file:line | size law | this pack | domain |
|---|---|---|---|---|
| compressed KV rows (MLA-style latent, HCA-compressed, FP4 E2M1 codes + E4M3 scales) | cap `ds4_model.cu:4832`, alloc `:5245`, row bytes `:6031`/`ds4_kernels.cuh:26-37` | `cap=(ctx+r−1)/r+1` rows × 288 B = **288/ratio B/token** per KV source | 4 sources (layers 2, 8, 14 at ratio 2; layer 20 at ratio 1 — pack `kv_source_layer_ids`, `compress_ratios`) | layer-card VRAM, acct `d.caches` |
| DSA index keys (FP4-packed, ix_hd=128) | `:5247`, `ik_rb=80 B` | **80/ratio B/token** per source, same cap | same 4 sources | layer-card VRAM, `d.caches` |
| sliding-window rings | `:8467` (`kKvFp8`) | `win × 528 B` per layer, **fixed** | win=128 → ~2.9 MB total | layer-card VRAM, `d.caches` |
| decode-window indexer scores | `:5169,5175` | `16 × (ctx+64) × 4 B` | 64 B/token | VRAM, `d.scratch` |
| candidate block-max `d.bm` | `:5179`, `:12636` | `16 × ((ctx+64)/8+64) × 4 B` | 8 B/token | VRAM |
| top-k scratch `tks` | `:5176-5178`, `:22640-43` | steps of 16 384 tokens, saturates at 1M ("0.5 MB a device at 256K") | ~KB | VRAM |
| chunk-path indexer scores | `:6132-6137`, `AI` rule `:6260` | self-limited to ~64 MB (`AI` shrinks with ctx) | 34-50 MB peak | VRAM, prompt acct |
| per extra conversation (`--parallel`) | `alloc_seqs` `:11906-11981` | each seq gets its **own full-context** `368/ratio` B/token + rings + partials | ~0.24 GiB per extra seq at 256K | VRAM, from the experts' room |

**The formula closes on the two measured plan lines.** Σ over the 4 KV sources of (288+80)/ratio =
**920 B/token**, plus the fixed ~2.9 MB of rings:
32 768 → 33.1 MB and 65 536 → 63.3 MB, against the engine's own
`caches 0.03 GB` (`~/phase8a/evidence/ctx32768-1/engine.log:28`) and `caches 0.06 GB`
(`ctx65536-1/engine.log:28`). One formula, both anchors, to the rounding of the plan line.
(`maya.py:837` `DS4_KV_BYTES = 1126` is the setup's planning upper bound over this family — ~20 % above
this pack's 920 + fixed.)

**Expert pools and where the context sits against them** — placement spends *live* free VRAM measured after
weights/caches/scratch are already allocated (`ds4_model.cu:9106,9132,9230`):
`expert_room = max(0, free − (reserve_mib + late_measured)) × vram_experts` (`keep_b` `:10773`;
`:9237`), so context bytes are subtracted before experts are placed *by being allocated first*. The pool
that receives what doesn't fit is the helper's `cudaMalloc` in GTT — a fixed `MAYA_DS4_HELPER_GB=98` env
(decided at setup: `maya.py:11356-11374`, GTT ceiling from `mem_info_gtt_total + mem_info_vram_total`,
i.e. `ttm.pages_limit`; rig-01 boots `32505856` pages = 124 GiB, read live today) — filled to 93.3/98.0 GB
at 65 536 with **all 15 744 experts placed** (2 680 VRAM + 13 064 helper = 15 744 exactly; CPU lane 0.0 %).

**Scratch is chunk- or ring-bounded, not context-bounded.** A single 262 144-token prompt prefills in chunks
(≤ `kMaxChunk` 32 768 rows, `:1367,:6184-6213`; production chunk 32 768) reusing the same buffers; the
1 200 MB staging ring is sized by link speed and free-VRAM room, not prompt length
(`ds4_prompt_mem.hpp:40-44`); logits/sampler are `kWin`-row fixed (`:5222`). The one host structure that
wants the whole prompt at once is the layer-major pinned state `c.lm_state`
(`ds4_model.cu:23618-23667`, ≈ `hc·dim·4` ≈ 82 KB/row → **~21.5 GiB pinned for a full 262K prompt**, dims
from the pack: hc=4, hidden=5120 — *inferred from the formula, not measured*), and it is **off on this rig**:
`lm_begin` requires `devs.size()==1` **and** `need>0` where `need` counts CPU-lane experts without RAM
copies (`:23626-23636`) — and this config places every expert (§3 of 8A, and the placement arithmetic
above). Keep it off by gating on the CPU-lane share (§8).

**Prefix reuse** (the `cached_tokens 64578` of 8A's warm rung) is *in-place continuation* of the live
conversation's VRAM KV (`:12215`), not a separate growable pool; host-side conversation slots exist only
with `MAYA_DS4_SLOT_KEEP=1` (pageable RAM, ~0.2 GB/slot at 256K, LRU into `<pack>/slots` capped 16 GB,
`ds4_main.cpp:964-997`, `ds4_model.cu:12231-12238`). Off in the validated config.

## 3. Projected requirements at 32 768 / 65 536 / 131 072 / 262 144

Measured figures are 8A's own starts (identical binary, pack, `--reserve-mib 3072`, `MAYA_GLM_P2P=0`,
`seqs 1`); projections apply the §2 formulas plus 8A's measured placement bill (7 experts and 4 MiB of plan
for the whole 32K→64K doubling). All single sequence, one conversation.

| | 32 768 (measured) | 65 536 (measured) | 131 072 (projected) | 262 144 (projected) |
|---|---|---|---|---|
| plan caches line (CUDA0) | 0.03 GB | 0.06 GB | ~0.12 GB | ~0.24 GB |
| plan free VRAM (CUDA0) | 3016 MiB | 3012 MiB | ~3004-3012 MiB | ~2990-3012 MiB |
| experts on card | 2687 / 20.15 GB | 2680 / 20.10 GB | ~2665-2672 | ~2640-2660 |
| helper pool filled | 13 057 / 93.2 GB | 13 064 / 93.3 GB | ~93.4 GB | ~93.5-93.6 GB (≤ 98.0 ✓) |
| helper GTT peak | 86.99 GiB | 87.04 GiB | ≈ 87 GiB | ≈ 87 GiB |
| free-VRAM floor, ladder | 2515.61 MiB | 2511.60-62 MiB | ~2.4-2.5 GiB | ~2.4-2.5 GiB |
| host `MemAvailable` floor | 16.00 GiB | 15.68-16.44 GiB | ≥ ~15 GiB | ≥ ~15 GiB |
| engine RSS peak | 7.57 GiB | 7.58-7.62 GiB | +≤0.3 GiB pageable (arrays, slots if on) | ditto |
| first token, `fit` prompt | 25.5 s | 46.3-46.5 s | ~95-130 s | ~190-380 s (R2) |
| decode at top | 75.2 tok/s | 73.5-74.3 tok/s | ~70-75 | ~66-74 tok/s |

Why the host floor barely moves: context adds no host bytes of its own (KV is device-side, §2); the floor
is the 98.0 GB helper pool + 9 GB engine margin + ~7.6 GiB RSS on 124 GiB, all context-independent. The
delta 65 536→262 144 on the layer card is +0.18 GiB of caches, which placement recovers by moving ~24 more
experts into the helper's 4.7 GB of remaining headroom. GTT is unchanged because the pool is one static
allocation. Even the worst-case keep-aside growth is plan-bounded: `vram_late.hpp` caps the figure at
`min(1024 MiB, tot/4)` (`:24-31`), so the free-VRAM floor cannot fall below ≈ plan − 1024 MiB ≈ **2.0 GiB**
from a keep-aside cause at any context.

Prefill/TTFT estimates: linear part at 8A's own 1 400 tok/s plus the indexer's quadratic term (the scoring
sweep per chunk covers all prior positions; `maya.py:832` names the consequence — "a full prompt there reads
slowly: the indexer's work grows with the square of its length"). At 65 536 the quadratic term had not yet
bitten (prefill *rose* to the top of the window, 1399-1409 tok/s), so the bracket is honest only as a
bracket; the 9B ladder measures the curve at every rung. Decode: attention per query is bounded
(topk 512, candidate blocks ≤ 2048×8, window 128), only the indexer scoring is linear in position — the
measured 32K→64K decode cost was −0.9…−1.7 tok/s, so 256K extrapolates to −4…−9.

## 4. Hardcoded limits vs configurable limits

**Hardcoded, by design, none binding at ≤ 262 144:** geometry gate `hd==512, ix_hd==128, k_exp≤8, hc≤8`
(1214 passes — `ds4_model.cu:4188`); top-k segments cover exactly 1 048 576 positions
(`ds4_kernels.cuh:249`); prefill chunk cap 32 768 rows (`kMaxChunk` `:1367`); position types int64/int,
largest ctx-scaled products fit int32 with ≥8× headroom; HIP build has no graph capture tables at all.
There is **no engine-side context cap, clamp or assert to raise — nothing to change to reach 256K**.

**Configurable (and what 9A changes: none of them):** `--max-context` (any value; setup/server/engine all
honour an asked value — `maya.py:3185`, `serve/server.py:1371-1373`, `ds4_main.cpp:4231`);
`--reserve-mib` (3072, the validated setting — keep); `MAYA_DS4_HELPER_GB` / `MAYA_DS4_WARM_CAP_GB`
(static 98/14 — keep); `DS4_RING_MB=auto`; `MAYA_DS4_SLOT_*` (prefix-slot caps); `MAYA_DS4_GRAPHS`
(no-op on HIP); `MAYA_VRAM_LATE_MB` (keep-aside off-switch); the UMA cap headroom
(`MAYA_DS4_UMA_HEADROOM_GIB`, default `max(8 GiB, RAM/10)`); `--parallel` (each extra conversation buys a
full second context — out of scope, R7); kernel `ttm.pages_limit` (124 GiB today — keep, verify post-boot).

**Guidance constants (the only repo-side change any of this implies, *after* 9B measures):**
`DS4_HIP_SAFE_CONTEXT`/`DS4_HIP_MEASURED_CONTEXT` (`maya.py:855/861`) and the two-branch setup warning
(`:11515-11542`). Moving the measured line up touches the ten `TheAmdContextCeiling` tests in
`tools/test_setup_ds4.py` enumerated in the setup audit (§5) — names, not edits: no repo change is part of
Phase 9A.

## 5. The Phase 8A reserve violations, accounted for at the higher contexts

8A measured two shortfalls against `--reserve-mib 3072`, at both contexts: the plan lands **60 MiB under
the ask** (3012/3016 free), and the in-run floor lands **~556-560 MiB under the ask** (2515.6/2511.6).
8A §9 established the mechanism: the reserve is a sizing target — placement fills to `keep_b` and the start
then allocates into what the plan left (the `vram-late.hpp` figure, 448 MiB measured). Nothing at either
distance failed, warned, or printed a `short of the … reserve` line (0 WARNING lines in all seven logs).

Reading the rig's saved records again for this audit corrected two figures in 8A's own accounting — both
corrections *improve* the 128K/256K projection:

1. **The learned keep-aside did not grow with the window in 8A's evidence.** 8A §3/§5/§7 quote
   `late ctx 32768 → 352 MiB` against 448 at 65 536, and §5 called that 96 MiB "the only quantity measured
   here that scales with the context". All seven `vram-late.txt` files the campaign left — mtimes inside
   their own starts, one line each, correct per-context keys — read **448 at 32 768 as well as 65 536**
   (`~/phase8a/evidence/ctx32768-1/vram-late.txt`, checked for every start; `grep 352` over the rig's
   evidence finds nothing; the superseded pilot read 128, Phase 7E's history reads 192/224/384/448). The
   after-plan allocation is context-independent across the measured range; the 96 MiB growth and its
   sequence-cache inference are retracted. What scales with the context is the plan's `caches` line.
2. **The `caches` line does change between the two contexts** — 8A §5 said its only cache entry "does not
   change"; the two engine logs quote `caches 0.03 GB` vs `caches 0.06 GB` (lines :28 of the two logs
   above). The §2 formula explains both numbers exactly (920 B/token × the four sources' ratios + fixed
   rings), which is why the projection table can quote it as a law rather than an extrapolation.

Accounted at the new contexts, with the corrections: the ask-60-MiB shortfall is placement granularity in
`keep_b`, context-independent; the in-run ~500 MiB is the measured late figure, context-independent over
32K-64K and plan-bounded at 1024 MiB even if it behaves differently at 256K; the context's own new cost is
+60 MiB (128K) / +181 MiB (256K) of caches, absorbed by expert handoffs that the helper pool takes with
room to spare. **Expected violations at 128K/256K: the same ~60 and ~560 MiB — no new mechanism, and no
line printed.** 9B verifies by floor measurement at every rung, not by argument.

## 6. Does anything need an architectural change? No — the change list is zero code

- Model: 1M positions published (`max_position_embeddings 1048576`, YaRN×16 over 65 536); DSA indexer
  (`index_topk 512`) and candidate blocks (`2048×8`) keep per-query attention work bounded at every length;
  the HCA compressor is what makes the cache 920 B/token instead of tens of KB.
- Engine: accepts `--max-context` unbounded; all ctx-scaled allocations fit; HIP graphs off; chunked
  prefill bounds device residency per request; refuse-don't-truncate at the boundary (`:24746`;
  `serve/server.py:5059-5070`).
- Front end / server / config: warn-past-measured guidance already handles "asked for 131072/262144"
  honestly (`maya.py:11535-11542` — the 8B/C wording); nothing clamps.
- What is genuinely unmeasured for *this* pack: every context past 65 536. The 262 144 precedents in this
  repo are other packs on other rigs (1017 GGUF UD-Q8_K_XL and the EXL3 route, both on 256 GB-RAM AMD
  boxes). This box's 124 GiB with the 98+9 GB pool math is what 9B must confirm at the top rungs.

## 7. Risk register (what 9B must gate on)

| # | risk | state | gate in 9B |
|---|---|---|---|
| R1 | **rig-01 today does not have its RAM back**: idle box, 23.7 GiB `MemAvailable` of 124, no engine running, userspace RSS 0.3 GiB, slab/GTT/tmpfs negligible; 8A's samples show full recovery (133.2 GB decimal) at every *inter-start* load, so the failure to recover is specific to after the campaign's last starts; cause unidentified without root | campaign-blocking today | reboot first; refuse to fork the first start unless `MemAvailable` ≥ 120 GiB; sample until recovery after every exit and record any unrecovered MiB |
| R2 | prefill super-linear from the indexer's quadratic scoring above 65 536 (model-doc'd at 512K/1M, `maya.py:832`); 256K TTFT bracket 190-380 s | the headline unknown | per-rung TTFT + prefill tok/s reported at every size; a rung that misses 480 s fails the rung, not the box |
| R3 | `lm_state` pinned ~21.5 GiB at a full 256K prompt **if the CPU lane ever hosts an expert** (this rig placed 15 744/15 744, CPU lane 0.0 %) | armed-off | after load, parse the plan: refuse to run a ladder unless VRAM+helper placed all 15 744 and CPU-lane share is 0; abort the start on any nonzero CPU-lane share |
| R4 | retrieval *quality* at depths past the measured 65 090 (trained to 1M, demonstrated to 65K) | unknown | needles at 1/50/98 % at every rung and level (8A's design, which was 133/133 exact) |
| R5 | keep-aside at 128K+ unknown (rows are ctx-keyed, fresh rows start empty) | bounded by kCap 1024 | free-VRAM stop raised to **2048 MiB** (predicted floor ≥2.4 GiB: a breach is a new mechanism, not scaling) |
| R6 | GTT/ttm boot arg missing after a BIOS/driver change → helper `cudaMalloc` fails loudly | read 124 GiB today | boot gate re-reads `pages_limit` and GTT totals |
| R7 | several conversations at ≥128K each buy a full second context (`:11957-59`) | out of scope | 9B is `seqs 1`; say so in the verdict |
| R8 | 512K/1M expectations: the same file says 512K/1M "cost VRAM from the expert cache … read slowly" | not this phase | 9A answers only 128K/256K; the table stops at 262 144 |

## 8. Proposed Phase 9B — progressive matrix at 64K, 96K, 128K, 192K, 256K (pending approval)

**Harness: the Phase 8A runner, extended — not rewritten.** `tools/hardware-validation/phase8a-longctx.py`
takes `--ctx` and sizes every rung as a fraction of it; `--max-probe-seconds` (2400 s default) and
`--max-engine-seconds` (5400 s) already bracket even R2's worst rung. The Phase 9 deltas are: per-level
configs cloned from `cfg-8a-65536.json` differing in the single `65536` value; a boot gate (reboot,
`ttm.pages_limit` read-back, `MemAvailable` ≥ 120 GiB, engine binary sha `e2e834d0…`, pack digests
`42b9dbfe…/08d55d64…/44fb8ea9…/47d1565a…`); the R3 placement/CPU-lane gate parsed from the plan line; the
R5 2048 MiB free-VRAM stop; a post-exit RAM-recovery gate (R1); and the campaign driver's fail-closed
serial schedule, same arms under `~/phase9a/` with the same hard-linked shards and fresh learned state.
No rebuild, no download, no production change — the 8A arm pattern again (~0.85 GB of arm bytes).

**One start = the 8A ladder at the level's ctx**: `short`, six cold rungs 0.25/0.5/0.75/0.9/0.965/`fit`
(each a fresh seeded document, needles `BUOY-1137/2459/3781` at 1 %/50 %/98 % of *that* document — the
retrieval-at-multiple-positions column), `overflow` (must be refused 400 with its own count, never cut),
`reuse` (the warm prefix, `cached_tokens` recorded cold-vs-warm apart), `smoke7`, 0.5 s memory sampling
throughout; greedy, thinking off, `seqs 1`, `MAYA_GLM_P2P=0`, `--reserve-mib 3072`. Same seed 8001: the
64K level re-runs documents 8A already answered, tying the new campaign to the old line-for-line.

| level | starts | per-start (est.) | level wall (est.) | what it adds |
|---|---|---|---|---|
| 65 536 | 1 | 6-9 min | ~10 min | tie control (same documents as 8A; new harness) |
| 98 304 | 2 | 10-14 min | ~30 min | one step past measured; prefill-curve midpoint |
| 131 072 | 2 | 13-20 min | ~45 min | the first "128K" claim |
| 196 608 | 2 | 18-30 min | ~60 min | prefill super-linearity check |
| 262 144 | 2 | 24-45 min | ~90 min | the "256K" claim, `fit` ≈ 261 752 tokens |
| guard demo (one level ≥128K) | 1 | + ladder | ~25 min | prove the 2048 MiB stop fires, as 8A's start 6 proved its guard |

**Estimated total: ≈ 3.5-4.5 h wall** (≈ 2.7-3.4 h engine + boot gate + per-start RAM-recovery waits),
R1's reboot included. A staged variant answers the headline sooner: **run 64K + 128K×2 first ≈ 45-60 min**,
and only then spend 96/192/256 (~2.5 h) — recommended, because R2/R4 are the two measurements that can
fail cheap and early.

**Configured capacity vs demonstrated usable capacity**, per level, as the objective asks: *configured* =
what the engine reports back and the server enforces (`/v1/models meta.n_ctx` == `--max-context`, read by
the runner today as `reported_context`, and the 400's named count) — a config fact, true at any level the
fork survives. *Demonstrated* = the deepest rung whose prompt was read whole (`prompt read:` count == the
API's), answered `finish=stop` with room left ≥ the 384-token budget, 3/3 needles exact, no degradation
line, no guard tripped, in **both** starts of that level; a level whose `fit` answers but whose 0.965 rung
misses a needle is demonstrated *one rung lower*, and the report says so per level. The published guidance
(`DS4_HIP_MEASURED_CONTEXT`) then moves to the demonstrated line only — and to the ten
`test_setup_ds4.py` tests named in §4 as the follow-up change set.

## 9. Recommended next experiment

Run the staged Stage-1 first: **reboot rig-01, pass the boot gate, then one 65 536 tie-control start
and two 131 072 starts** (≈ 45-60 min wall). It settles, at minimum cost, the three things nothing else
in this file can answer: that the extended runner and gates work; the prefill/indexer curve at the first
doubled window (R2); and whether retrieval holds at 131 072-token depth (R4) — plus whether the rig's RAM
recovery (R1) survives a clean campaign. Its go/no-go decides whether the remaining ~2.5 h for
96/192/256 are spent.

## 10. Constraints kept, as asked

No production file changed (the main `kestrel` worktree and every other worktree untouched); no model
downloaded; nothing rebuilt (source audit only — the rig's `--help` output was read, no engine started);
no hardware experiment run (read-only commands over SSH only); nothing pushed, no commits made — this
file is written uncommitted into the existing iCloud project structure at
`docs/hardware-validation/` of `../kestrel-phase8b`, beside the report it continues; all existing worktrees
and evidence preserved (the corrections in §5 quote the saved files, changing none of them).
