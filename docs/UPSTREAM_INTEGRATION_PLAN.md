# Upstream integration plan — Kestrel `ae5eb3c5` → `upstream/main`

Read-only investigation, 2026-12-12. Nothing was merged, rebased, pulled into the working tree,
committed or pushed; no implementation file was modified. Working-tree state at the end of this
investigation is identical to its state at the start (`git status --porcelain` = 23 entries, HEAD
unchanged), and the corrective patch plus its new files are backed up outside the repo (§1.2).

Method: git history and source only (`git log`, `git show`, `git diff <base>..<side>`, `read`).
Three read-only subagents covered P2P/split transport, numerics/reproducibility, and ROCm/build/tests;
their load-bearing claims were re-checked against the source, and the two that did not hold are
corrected in §5.4 and §4 (H1 path) with the evidence that replaces them.

## 0. Integrated 2026-12-12/13 (what actually went in)

The plan below is the investigation that preceded it; this is the state after the integration.

* Branch `integrate/upstream-7feea0ab` from the checkpoint `28439ce7`; `upstream/main` `7feea0ab` merged with
  `git merge --no-ff`-equivalent staging, five `maya.py` collisions resolved as recommended in §5.2, Maya→Kestrel
  naming kept as the merged tree had it. No push.
* **Exactness pins** written by the HIP GLM setup and owned by it (`maya.py:6304-6310`, `6427-6440`):
  `MAYA_GLM_HIP_SPLIT_HELPER=0`, `MAYA_GLM_PF_OUT_FP16=0`, `MAYA_GLM_PF_X_QUANT=0`,
  `MAYA_GLM_PREFILL_F16_MOE=0`, plus `MAYA_GLM_RDNA_GEMM=0` only where every card in the config has
  hipBLASLt tuning tables of its own (elsewhere the built-in WMMA GEMMs are the only GEMM stock ROCm runs for
  that architecture, and pinning there would break a working configuration instead of protecting one).
  `--env` at a setup re-enables any of them; both AMD docs and `docs/SETTINGS.md` carry the rows.
* **Peer-path defects the merge brought in, fixed locally** (review §, Part 3 of the merge review):
  D1 `mtp_head_split` latched a half-built transport after any partial init failure
  (`src/core/glm_window.cu:2194-2237`, new `hd_broken_` at `include/maya/core/glm_model.hpp:401-402`), the same
  function's abandoned-helper-pass ordering (`src/core/glm_window.cu:2256-2264`), D2 the skipped join on the
  caller's early return (`src/core/glm_fast_path.cu:8662-8668`), D3 the mailbox publish fencing the payload
  *before* the barrier (`src/kernels/cuda/glm_fast.cu:5232-5242`, now the order `glm_hip_mailbox.cu:205-207`
  already used), D4 head-split resources never released (`src/core/glm_model.cu:721-734`). All four are
  upstream-reportable; none was validated on hardware (see §12 open items).
* **Installer defects from the merge review fixed with tests**: the helper layout's `--tp 1` / `--threads on`
  can no longer be reverted by `keep_args` (`maya.py:10509-10514`), and a GGUF's kept `--tp` is clamped to the
  GPUs chosen now (`maya.py:10485-10489`).
* **Tests**: `tools.test_r9700_strix_regressions` grew from 10 to 13 (helper layout over a kept `--tp`, GGUF
  width clamp, the HIP config pins including the stale-pin-on-card-change case);
  `serve.test_telemetry.AmdNames` expectation updated to upstream's new gfx-target naming fallback.
* **Methodology**: `tools/hardware-validation/khv-parity.py` gained a `gate` mode - two arms may only be compared
  when the engine's own plan lines agree (`vram_slots`, RAM-tier slots, the environment it was handed). See
  `docs/upstream-drafts/H4-start-to-start-greedy-divergence.md` for what it found on the archived logs.

## 1. Recorded state

### 1.1 Refs

| Role | Value |
| --- | --- |
| Working branch | `sync1212` @ `ae5eb3c5` — "Kestrel 0.2.4" |
| Fork remote | `origin` = `https://github.com/iTechMedic/kestrel.git` |
| **Upstream remote** | **`upstream` = `https://github.com/mw00/project-maya.git`**, default branch `main` |
| Upstream tip before fetch / after fetch | `c3aeeefd` → `7feea0ab` (`v1.2.14`; `v1.2.13` also new) |
| **Merge-base `HEAD`…`upstream/main`** | **`c3aeeefd`** — "tests: follow #1655's new Q5_K_XL shard checksum…" |
| Divergence | 125 commits on our side, **83 incoming** (67 first-parent) |
| Tags | `v1.2.12` and `kestrel-v0.2.4` are in `HEAD`; `v1.2.13`, `v1.2.14` are incoming |

`git fetch --prune upstream` was the only state-changing command used; it touched refs under
`refs/remotes/upstream/*` and the two new tags, never the working tree or index.

### 1.2 Preserved corrective patch (uncommitted)

| Artefact | SHA-256 (first 16) | Content |
| --- | --- | --- |
| `/tmp/kestrel-corrective.patch` | `d68514094bd2d2b15c1fa17f` | 12 files, 249 insertions / 109 deletions vs `ae5eb3c5` |
| `/tmp/kestrel-corrective-untracked.tgz` | `339f31dba18d41ea80f45d88` | `include/maya/core/glm_p2p_slots.hpp`, `tests/glm_p2p_slots_test.cpp`, `tools/test_r9700_strix_regressions.py`, `tools/hardware-validation/` |

Plus `docs/hardware-validation/` (8 reports + 157 raw artefacts, 3.5 MB), `docs/HARDWARE_TEST_RUNBOOK.md`
and the five validation reports, all untracked.

> **These two `/tmp` files are history, not an instruction.** Both patches' payloads are merged in this tree
> (`include/maya/core/glm_p2p_slots.hpp`, `tests/glm_p2p_slots_test.cpp`, `tools/test_r9700_strix_regressions.py`,
> `tools/hardware-validation/`), and the `/tmp` copies themselves were never in git. Where §3 says "re-apply the
> corrective patch", read it as what was done at the time; nothing needs re-applying from `/tmp` today.

**Method note that matters below**: diffs must be taken against the merge-base `c3aeeefd`, not between
`HEAD` and `upstream/main`. The latter conflates our fork's own 125 commits with upstream deletions —
that is how the `MAYA_MM3_HAS_MMQ` blocks came to look "removed by upstream" (§5.4).

## 2. Incoming commit inventory (83)

Counts are of commits in `c3aeeefd..upstream/main`; a commit is listed once, under its dominant effect.

| Category | # | Representative commits |
| --- | --- | --- |
| GPU memory management | 7 | `b919e2d1` PLE table prefault, `897ac49e` skip redundant `q8_rows`, `ac58f5ce` separate non-P2P cross-GPU transfer streams (Ling), `176ab40e` answer-ring slot re-fed every replay, `3479f4d1` Monitor counts APU carve-out **and** GTT, `e2651d14` absorb parked experts / keep-warm, `43194dc8` helper H2D copy-in on its own stream |
| GLM split-window execution | 12 | `110b54a8` same slot layout with `--draft off`/`on` + router-first peer wakeup, `aca025a7` deterministic static-profile refill after prefill lending, `b87b8b6e` vectorised peer mailbox + 2-pass graph-safe mHC + window graphs, `20819dd7` `block_sum_128` race fix + `kda_win` 0-ULP, `e2651d14`, `62edae4c` auto `MTP_CHAIN` on lead+helper, `8d7f81de` sleep-backoff event waits + `KDA_BAK_PARALLEL`, `e0a9e6be` q8_1 activation staging + head split |
| P2P transport and synchronisation | 5 | `3a7817ee` coherent GPU-to-GPU peer **mailbox** (new transport), `7810ff72` parallel T-token peer router, `9d2da4d2` 128-bit mailbox + bit-exact take-two attention, `d9626234` register the shared prompt buffer on the lead **before** the helper maps it, `01058454` `peer_abort` uses a standard atomic fence (MSVC) |
| Expert placement and residency | 6 | `aca025a7` (also above), `b9cd874f` auto discrete-lead + integrated-helper split, `f57ce662` hy4 heterogeneous lead+helper split, `c6519db7` bound load-time quantisation threads, `bd76059f`/`48c70c9a` `--tp` that cannot split: warn and fall back |
| Numerical correctness and reproducibility | 6 | `15e2c7a1` **DS4 deferred-q-rotation race** (39-75 % of identical greedy requests answered with another layer's text), `20819dd7` race in new HIP KDA code, `176ab40e` stale ring slot (1 GSM8K question in 50 flipped), `aa265098` `--graphs-check` fails **VACUOUS** instead of printing IDENTICAL for two eager runs, `e870fb0d` match T=1 FMA order in `moe_down_dedup`, `d023f841` 0-ULP padded MLA |
| RDNA 3.5 / RDNA 4 kernels | 14 | `b9cd874f` RDNA3/4 WMMA GEMMs, `f796b37a` WMMA MLA split attention + LDS `mla_out` + BF16 router GEMV, `2f5355de` vectorised KDA prep/out + XOR-swizzled 2-block/WGP GEMM + LDS IQ2_S down LUT + 24K Halo prefill window, `3266d1f6` 16-warp LDS IQ2_XXS gate/up for T=1 helper routes, `e950bda7` FP16 WMMA grouped IQ prefill, `1b89898d` 8-wave BM=128 grouped IQ prefill (0-ULP), `d023f841` MLA WMMA2 + 32-head INT8 latent (2.26×), `f5b92a8a` zero-idle-warp `moe_down`, `068e0f5d`/`bf5ea0bc` hy4 RDNA3 WMMA prefill + graphs, `7ecd8f66` gfx1100 gains the gfx1151 paths |
| ROCm compatibility | 8 | `83f0998d` gfx90a wave64 target, `2bdada79` HIP vision encoder build on Linux (`-DCMAKE_HIP_COMPILER`, `--fresh`), `1e45e8f4` setup checks rocBLAS Tensile files, `d3f8a2dd` `test_hip_archs.py` for gfx90a, `a13f99e2` HIP no-op stubs so `MAYA_DS4_GRAPHS` compiles on HIP (#1590), `4b75a801` non-HIP inline stubs, `3fe8d12e` tolerate non-UTF-8 `product_name`, `3479f4d1` APU/Thunderbolt reporting |
| Performance optimisation (other engines / CUDA) | 17 | `5bf96bcc` DS4 approximate draft verification (opt-in), `737e6c1e` DS4 decode windows as CUDA graphs (opt-in), `1c591884` DSA indexer scores on tensor cores, `a2d06464` multi-block DSA top-k, `cd9c898d` Volta rows-attention tier, `823d65be` per-row top-k copy-back, `45c924d8` Arc B580 decode, `315adc2e`/`43e68265` Intel toolchain, `cc7cef23`/`32acc802` graph launch hooks |
| Build and regression tests | 8 | `1571412d` build the tiny models before the PLE checks, `dff99fe7` `row_top` cases, `45376478` Python 3.12 ExitStack, `8f1b2768` Intel line tables, `3fc27aef` disk/HF-token/download preflight, `35902b3d` AMD multi-GPU picker, `ffe1a305`/`7feea0ab` wire `--vram-reserve-mib` / `--reserve-gb` |
| Docs / setup wording | ~0 residual | `b5dc4d84`, `9ea674b7`, `8e0ab859`, `fe30bf82`, `7dff3904`, releases |

**Structural headline for this rig:** upstream's dominant HIP direction in this cycle is *not* a faster
layer split. It is **discrete card as lead + the APU as an expert/helper peer** (`b9cd874f` GLM,
`f57ce662` hy4), fed by a new **coherent host-memory mailbox** (`3a7817ee`, `9d2da4d2`, `b87b8b6e`) and
by HIP graphs, with the layer split demoted to a fallback. That is the same machine we benchmarked
(R9700 lead + 8060S helper over a 7 GB/s link) and it is where the throughput in the release notes is
(CHANGELOG v1.2.14: hy4 decode up to 79 tok/s, +69 %/77-84 %; hy4 prompt 9.8× at 8K).

## 3. Our hardware findings vs upstream

| Finding | Upstream status | Evidence |
| --- | --- | --- |
| **H1** — `MAYA_GLM_P2P=1` silently corrupts generations on the split | **NOT FIXED (confirmed none).** The peer-hop code is byte-identical between `ae5eb3c5` and `upstream/main` | `git diff ae5eb3c5 c3aeeefd -- src/core/glm_window.cu` empty; the incoming diff's hunks jump `@@ -1396,7 +1605,7` → `@@ -1803,44 +2012,80`, skipping both hop blocks (`fast_window_layers` peer branch at baseline 1489-1494, `win_pipe_part` at 1711/1745). `01058454`'s fence change is the mailbox `abort_flag` in `remote_experts.cpp`, not the hop. `d9626234` is the out-of-process helper's shared *prompt* buffer, a different mechanism. No vendor/arch gate on `enable_peer_cached`, no setup or doc change (the SETTINGS.md warning row is identical in baseline) |
| **H4** — greedy answers not reproducible start to start | **NOT FIXED (confirmed none), and upstream treats it as accepted.** No commit in the range touches `vram_slots` or `src/core/vram_late.hpp` (`git log -S vram_slots` → 0; `git log -- src/core/vram_late.hpp` → empty). `docs/RELEASE-CHECKS.md:116-121` records `"answers_vary": true` — "greedy answers are not the same on every start (measured: 1 to 3 of the 3 requests differ between two starts of one build)" | See §9.2 for what upstream *does* offer (existing pinning knobs) and §9.3 for the narrower determinism work that landed |
| **ROCm 7.2 hipBLASLt runtime death on the split** (`dequant launch: no kernel image is available` at request 2) | **NOT FIXED.** Detection is configure-time only and unchanged; the Lt call site still never drains its error; the Lt path still wins over the new RDNA GEMMs | `cmake/hip_backend.cmake:103,111-116` unchanged apart from the gfx90a list; `src/prefill/gemm.cu` byte-identical `HEAD`↔`upstream/main` (`try_hipblaslt()` :268-318 returns `true` on success with no `cudaGetLastError()`); `src/kernels/cuda/glm_prefill.cu:2622,2699` `if (S->lt && ldx == Kd) { … return; }` sits *before* `glm_hip_rdna::use_rdna_gemm(...)`; `maya.py:6203-6208` still writes `MAYA_HIPBLASLT_TUNING` tables, and `tools/hip/` ships `gfx1151-glm-hipblaslt-100202.txt` / `gfx1201-…` matching our distro's hipBLASLt 1.2 |
| …and `1e45e8f4` (setup Tensile check) | **Does not cover it.** `rocm_tensile_missing()` scans **rocBLAS** directories only (`lib/rocblas/library`, `lib64/…`, `core-*/lib/rocblas/library`, `$ROCBLAS_TENSILE_LIBPATH`), never `lib/hipblaslt/library`, and only warns | `maya.py:1354-1392` at `upstream/main`; its test `LinuxRocmTensileTests` asserts rocBLAS behaviour only |
| **82 pre-existing CTest failures + 3 crashes** | **NOT FIXED; the causes are environmental and unchanged upstream.** Only one new test guard exists in the whole range (`q4_gpu_test_row_top_device`, `cmake/qwen4moe.cmake:833`) | `q4_gpu_test_tiers_w*` abort on `q4::error: cannot open bench/qwen4moe/q4tiny-full.gguf` and `tests/qwen4moe/gpu/test_tiers.cpp` is identical both revisions; the 39 `q4_gpu_test_*_w*` failures and the `getpid()` compile error at `tests/qwen4moe/gpu/test_backend.cpp:401` (→ 4 `Not Run`) are unchanged; `glm_model_big_*`, `iq_fixture_*`, 6 `maya_py_test_*` need numpy (`tools/glm_big_fixture.py:13`, `tools/iq_fixture.py:34`); the 12 `glm_dsa_*` need `gguf-py` with the documented escape `MAYA_GLMD_FIXTURES_OPTIONAL=1`; the 14 `Not Run` are `EXCLUDE_FROM_ALL` by design (`CMakeLists.txt:767,798,806,820`) |
| **APU saturation, R9700 under-used** (8060S `gpu_busy_percent` pinned 100 %, R9700 median 73 %) | **ADDRESSED STRUCTURALLY, not by rebalancing the layer split — and it will engage on this rig by default.** `b9cd874f` picks discrete-lead + integrated-APU expert-helper on `--layer-split auto` when there are exactly 2 devices, `g_.mhc()`, **the pack is not EXL3** (`!std::ifstream(pack_dir + "/exl3.txt").good()`), `MAYA_GLM_HIP_SPLIT_HELPER` unset-or-nonzero, and: APU total > discrete total × 1.5, discrete free ≥ 12 GiB, and (if both bandwidths are known) discrete bw > APU bw × 1.4 — then `RemoteExperts::preflight()` must succeed (`src/core/glm_model.cu:2295-2344`). Our rig satisfies the numeric rules (124.5 GiB > 31.86 × 1.5; 640 > 256 × 1.4) and **our GLM pack is not EXL3**: `~/models/maya-glm-s24-f16ee4ba50d8/Maya-S24/pack/` has `native_experts.txt`, `index.txt`, `vram-late.txt`, **no `exl3.txt`** (checked on the host). Its `blk.*.hc_*` tensors indicate `mhc()` is on [inference — confirm against the engine's startup line]. The layer split's free-VRAM midpoint rule is untouched | `git show upstream/main:src/core/glm_model.cu` lines 2295-2344; host `ls` of the pack dir; §7 of `REGRESSION_RESULTS.md` for the layer-split utilisation |
| **DS4 helper memory requirements** (`MAYA_DS4_HELPER_GB` / `MAYA_DS4_WARM_CAP_GB` have no default and setup never writes them) | **UNCHANGED — our derivation is still the only one.** Upstream documents both (`docs/SETTINGS.md:2001-2003`), the engine requires both (`src/ds4/ds4_model.cu:15879-15933`: "no default size", `err = "DS4_HELPER needs DS4_WARM_CAP_GB=…"`), and `grep` finds neither name in upstream's `maya.py` | Our patch derives them from real APU/host capacity; nothing to re-apply from upstream |

## 4. What upstream *did* fix that we should care about

| Commit | Why it matters here |
| --- | --- |
| `15e2c7a1` | A real silent-corruption race in DS4 (`DS4_FIN_FOLD`+`DS4_KV_ONE`+`MAYA_DS4_ATTN_OL`: the split's finish read `q` before `wq_b` wrote it) — "another layer's text, 39-75 % of identical greedy requests", 200 requests now 0 differ, GSM8K unchanged 48/50. Same failure *signature class* as H1 (correct tokens, wrong content, nothing reported), different path. Strengthens the H1 hypothesis that AMD split paths lack a completion proof, and it is one more reason to re-run our parity suite after a merge |
| `20819dd7` | `block_sum_128` missing-barrier race in the *new* HIP KDA kernel — non-determinism introduced and fixed inside this cycle. Every "0-ULP exact" claim in the new HIP kernels is a per-commit assertion, several only true after a later fix |
| `aca025a7` | Static-profile synchronous refill: lead/helper expert partition no longer drifts across prompts, drafting modes or async DMA timing (`glm_fast_path.cu:7358`, `glm_prefill.cu:2341`). Directly useful to §9.2's methodology, and a falsifiable input to the H4 question |
| `110b54a8` | `hip_split_match_slots`: identical NextN + expert-pool slot layout with `--draft off` and `on` → bit-identical answers across drafting modes on the HIP split. Removes one confound we hit (`dfq0` batched vs `dfq1` pipelined were "coherent but not identical") |
| `aa265098` | `--graphs-check` now fails **VACUOUS (rc 1)** when the replayed stretch ran zero graphs. The pattern our own validation needed: a parity check must prove it exercised the path |
| `d9626234` | Register the shared prompt exchange with `cudaHostRegister` on the **lead before** the helper maps it (opposite order gave `cudaErrorInvalidValue` on Strix Halo + RTX 5090) |
| `2bdada79`, `a13f99e2`, `4b75a801` | Linux HIP build fixes we would otherwise re-hit: `-DCMAKE_HIP_COMPILER` + `hip_toolchain()` env + `--fresh` for the vision encoder; no-op `graphs_*` stubs so `maya-ds4` compiles on HIP; non-HIP inline stubs keep CUDA/SYCL green |
| `bd76059f`, `48c70c9a` | A `--tp` the pack's shapes cannot split now warns with the reason and the widths that fit, falling back to the layer split; error only under `MAYA_DS4_TP_ERROR=1`. Affects the two-GPU DS4 configs our setup writes |
| `3479f4d1` | Monitor shared-memory reporting counts the APU carve-out **and** GTT — our 8060S readings were hard to interpret partly because of this |

## 5. Conflict and overlap analysis

### 5.1 Textual overlap (three-way base `c3aeeefd`)

Hunk post-image ranges from `git diff -U0 c3aeeefd` (ours = working tree) vs
`git diff -U0 c3aeeefd..upstream/main`, intersected per file. 31 files changed on both sides.

| File | our hunks | upstream hunks | **overlapping** | verdict |
| --- | --- | --- | --- | --- |
| `maya.py` | 175 | 49 | **5** | manual merge, see 5.2 |
| `serve/telemetry.py` | 6 | 25 | 12 | fork-local (not our patch); re-resolve with the rebrand sweep |
| `src/ds4/ds4_model.cu` | 83 | 49 | 4 | fork-local, not our patch — but `15e2c7a1`/`a13f99e2` land here, review the 4 regions by hand |
| `tools/intel_src_pass.py` | 9 | 32 | 5 | Intel port line table; re-run its check after merging |
| `src/ds4/ds4_main.cpp` | 65 | 6 | 2 | fork-local |
| `serve/web/monitor.js`, `serve/web/models.js`, `docs/qwen4moe/PARITY.md`, `serve/test_telemetry.py` | 2-27 | 3-97 | 1-2 | rebrand/label collisions, mechanical |
| `src/core/glm_window.cu` | 11 | 33 | **0** | auto-merge textually; semantic check required (5.3) |
| `src/core/glm_model.cu` | 6 | 19 | **0** | same |
| `src/core/glm_fast_state.hpp` | 3 | 9 | **0** | same |
| `src/ds4/ds4_iq.cu` | 38 | 3 | **0** | same |
| `src/ds4/ds4_kernels.cu` | 12 | 38 | **0** | same |
| `src/ds4/ds4_pcie.cuh` | 1 | 3 | **0** | same |
| `CMakeLists.txt` | 4 | 7 | **0** | same |

So the corrective patch itself is textually clean against upstream everywhere **except** `maya.py`.

### 5.2 The five `maya.py` collisions

| Region | Our side | Upstream side | Nature |
| --- | --- | --- | --- |
| ~1344-1370 | new `hip_helper_layout()`; `hip_reserve_mib()` changed to "APU-only keeps 1024, mixed keeps 3072" | new `rocm_tensile_missing()` inserted between `rocm_devices_missing` and `apu_margin_gb` (`1e45e8f4`) | adjacent insertions + a docstring rewrite — keep both, no semantic clash |
| ~1483 | rebrand string in the ROCm SDK error path | `choose_hip_gpus()` inserted directly above `check_hip_pc` (`35902b3d`), and `check_hip_pc` gains an `ik2=` parameter | text only, plus **the GPU-order convention note in 5.3** |
| ~2595-2620 | rebrand strings in `check_pc` help text | `min_cc` moved after `S.gpus()`, `qwen4_min_cc(found)`, `check_hip_pc(a, text_only=False, ik2=True)` (`4e46a8b7`, `35902b3d`) | text only |
| ~10329-10398 | **our DS4 helper env generation** (`MAYA_DS4_HELPER*`, budgets) inside `set_up_ds4` / `write_config_ds4` | `check_build_disk_space()` + `preflight_download()` inserted into `set_up_ds4` (`3fc27aef`) | **the one real semantic neighbourhood**: both restructure the DS4 setup flow. Merge by hand, then re-run the 10 Python regression tests |
| ~15167 | rebrand of the banner and `.venv` message | banner gains Qwen4/Inkling 2/Ling names (`b5dc4d84`) | text only |

### 5.3 Semantic (non-textual) risks

1. **GPU enumeration order.** Our derived `MAYA_DS4_HELPER=<index>` is an index into `pc["gpus"]`
   (`helper_idx = next(i for i,g in enumerate(pc["gpus"]) if hip_unified_memory(g))`). Upstream's new
   `choose_hip_gpus()` reorders the *picker* (discrete first, then APU, largest VRAM first). If the
   order that reaches the config changes, the derived index silently points at the wrong device.
   Post-merge: assert the derived index against the engine's own view (`hipInfo`, or the engine's
   `helper … CUDA<n>` startup line) on the real rig, and add the ordering case to
   `tools/test_r9700_strix_regressions.py`.
2. **Three peer consumers, one transport abstraction.** Upstream adds two more users of
   `enable_peer_cached()`: `e0a9e6be`'s `mtp_head_split` (raw `cudaMemcpyPeerAsync` on `h->hd_s_`,
   `glm_window.cu` ~2186-2231, ordered by `hd_pin_ = !(enable_peer_cached(h,dev) && enable_peer_cached(dev,h))`
   and **no event handshake at all**) and the mailbox path (host-memory, different mechanism, and it
   *does* have a completion handshake). Our `P2pSlotTable` + published transport decision covers
   `win_pipe_part` only. After a merge the peer surface is larger than what our patch guards.
3. **A merge silently changes this rig's topology.** `MAYA_GLM_HIP_SPLIT_HELPER` defaults on and our GLM
   pack clears every gate (§3): after a merge, a `--layer-split auto` config stops being a layer split
   and becomes discrete-lead + APU expert-helper, printing
   `glm hip split: auto-selected lead CUDA… (MAYA_GLM_HIP_SPLIT_HELPER=0 to disable)`. Every
   benchmark and parity number from §8 onward must state which topology it ran on, and the exactness
   baseline must pin `MAYA_GLM_HIP_SPLIT_HELPER=0` explicitly rather than inherit the default.
4. **Intel line table.** `8f1b2768` re-baselines `tools/intel_src_pass.py`'s `LINE_PATCH`/`KEEP_AMD`
   line numbers including `src/ds4/ds4_iq.cu` (2097→2100, entries at 3/515/533/2172/2201/2207/2525) —
   the file our patch edits. Re-run the `intel_src_pass` check after merging any DS4 change.
5. **`20819dd7` proves new HIP code can ship with a barrier race.** Post-merge parity must be re-run on
   hardware, not inherited from the v1.2.12 measurement.

### 5.4 Corrections to two claims this investigation initially produced

* *"Upstream removes our `MAYA_MM3_HAS_MMQ` blocks."* **False.** `git diff c3aeeefd -- CMakeLists.txt`
  shows them as pure additions (three `+` blocks, no `-`), and upstream's CMakeLists hunks are at
  410 / 640 / 694 / 947 / 2622 / 2785 / 2795 — none near 1576-1681. They survive a merge untouched.
  The artefact comes from diffing `HEAD` against `upstream/main` instead of against the merge-base.
* *"H1 exercises the batched hop at ~1697-1713."* **Not as recorded.** Our H1 arms ran
  `MAYA_GLM_WIN_PIPE=1` (`docs/hardware-validation/PEER_PATH_DEFECT.md`:11-13, configs `cfg-dfq1/2`),
  i.e. the **pipelined** `win_pipe_part` hop — the branch our transport-decision patch does cover.
  The batched `fast_window_layers` hop (baseline 1489-1494) is a *second*, still-unguarded consumer
  reachable with the pipelined window off; it stays on the work list (§9.1, §10), but it is not H1's
  path and the H1 evidence does not need reinterpreting.

## 6. Our fixes: necessary, superseded, or needing adaptation

| Our change | Status after merge | Why |
| --- | --- | --- |
| `include/maya/core/glm_p2p_slots.hpp` + quarantine, `[src][dst]`-keyed slots, fail-closed teardown | **Still necessary** | Upstream keeps `p2p_slot_buf[16]` keyed by `src_dev` only and `free_p2p_buf` frees unconditionally after `cudaSetDevice`, `(void)`-casting every error (upstream `glm_window.cu:110-121`) |
| Published transport decision (`glm_fast_state.hpp` per-slot record, producer publishes, consumer obeys) | **Still necessary** | Upstream calls `get_p2p_buf` independently on the producer and the consumer; a producer-side allocation failure that the consumer's later call survives leaves the consumer peer-reading an uninitialised buffer — the exact silent class H1 belongs to |
| `DeviceGuard` + early-return device restoration in `forward` / `step` / `forward_pipeline` | **Still necessary** | No RAII guard anywhere upstream; the scattered `cudaSetDevice` calls are unchanged |
| `MAYA_DS4_HELPER_GB` / `MAYA_DS4_WARM_CAP_GB` derivation, topology-aware `helper_idx`, stale-key migration (`_pop_bases`) | **Still necessary** | Upstream still has no default and no setup-side writer (§3) |
| `amd_gpu_limit_gib(drm_root=…)` sysfs-injectable detection | **Still necessary** (testability) | untouched upstream |
| Removal of `DS4_PROMPT_LIGHT` / `DS4_PROMPT_LIGHT_FILES` / `EXL3_WMMA_GFX12=1` from generated defaults | **Still necessary; and now insufficient** | `MAYA_DS4_PROMPT_LIGHT` is fork-local (0 hits upstream), so no conflict — but §7 lists **five default-ON approximate switches arriving from upstream**, so "our defaults are clean" must be restated as a post-merge invariant, not a property of the patch |
| `tests/glm_p2p_slots_test.cpp`, `tools/test_r9700_strix_regressions.py` | **Still necessary**, extend per §10 | nothing equivalent upstream |
| `CMakeLists.txt` `MAYA_MM3_HAS_MMQ` HIP blocks | **Survives** (5.4) | no upstream overlap |
| Docs (`SETTINGS.md`, `KESTREL_LINUX_AMD.md`) | Expect textual collisions on rebrand strings | mechanical |
| Anything "superseded upstream" | **None identified.** Upstream fixed none of the six findings in §3 | — |

## 7. Non-exact numerical defaults arriving with v1.2.13/v1.2.14

The quality-safety question. **Default ON and not claimed bit-identical** (all apply to gfx1151/gfx1201
unless noted):

| Switch | Commit | Gate for validation |
| --- | --- | --- |
| `MAYA_GLM_HIP_SPLIT_HELPER` (auto lead+helper) | `b9cd874f` | `=0` for the A/B baseline; `=1` measured separately. "Same quality" claim only, no bit identity for the split |
| `MAYA_GLM_PF_OUT_FP16` (prompt expert outputs over the wire in FP16) | `afc4fa05` | `=0` in exact arms. No exactness claim found (`include/maya/core/remote_experts.hpp:109-115`, `src/core/glm_prefill.cu:3396-3403`) |
| `MAYA_GLM_PF_X_QUANT` (q8-quantised x on the prompt wire) | `afc4fa05` | `=0` in exact arms (`remote_experts.hpp:116-122`) |
| `MAYA_GLM_RDNA_GEMM` (built-in WMMA/FP16 dense GEMMs replacing hipBLAS) | `b9cd874f`/`afc4fa05` | BF16→FP32 accum path claims exact; the FP16 TN GEMM rounds operands (`include/maya/kernels/glm_hip_rdna.hpp:13-15,26-27`) |
| `HY4_LAT16` (F16 latent rows + FP16 helper wire), flipped ON on AMD/HIP | `068e0f5d` | `=0` in exact arms (`src/hy4/hy4_model.cu:2049-2057`) |
| `HY4_SPLIT_HELPER`, auto `HY4_ATTN_SUB`, Q8_0 request wire | `f57ce662`, `bf5ea0bc` | parity unproven; pin with `=0` for A/B |
| `MAYA_GLM_WIN_GRAPH` (window HIP graphs, ON on HIP/Linux) | `b87b8b6e` | launch mechanism only, but a graph replay that silently covers nothing is exactly the failure `aa265098` was written to catch — keep the VACUOUS-style guard in mind |

**Default ON with explicit 0-ULP / bit-for-bit claims** (accepted, still re-measured): `MLA_W2_32H`
(`d023f841`), take-two attention defaults (`9d2da4d2`), HIP KDA/MoE kernels (`f796b37a`, `2f5355de`,
`20819dd7`, `1b89898d`, `e870fb0d`), `DS4_IQ_RDNA_PF` (`068e0f5d`), `MAYA_Q4_PLE_PREFAULT` /
`MAYA_Q4_GPU_VERIFY_TOP` (`b919e2d1`, `823d65be`).

**Off by default, approximate if enabled — keep off during validation:** `MAYA_DS4_FLY_WINDOW`
("changes the answers", `src/ds4/ds4_fly.hpp`), `MAYA_GLM_DSA_SCORE_TC` ("greedy answers change",
worst rel L2 7.69e-4, MTP acceptance ~61 % at ≥126 k), `MAYA_GLM_ROWS_ATTN` on sm_70/72 (rounding, not
bit-for-bit). Exact-if-enabled: `MAYA_GLM_DSA_SELECT_MB`, `MAYA_GLM_MTP_HEAD_SPLIT`(+`_CHECK`),
`MAYA_GLM_KDA_BAK_PARALLEL`, `MAYA_DS4_GRAPHS` (verified by `--graphs-check`).

## 8. Recommended integration order

Nothing here is executed by this document; it is the order to run when the integration is authorised.

0. **Freeze and prove the baseline.** `git tag`-less snapshot: keep `/tmp/kestrel-corrective.patch`
   (§1.2), record `ae5eb3c5`, `c3aeeefd`, `7feea0ab`, and re-run the 10 Python + 7 C++ regression tests
   plus `git diff --check` so the pre-merge state is green on record.
1. **Sync branch, not `main`.** Create `sync1214` from `sync1212`, merge `upstream/main` (7feea0ab)
   into it. Keep the merge commit pure: no corrective patch, no rebrand fixes hidden inside it.
2. **Resolve `maya.py` by hand** in the five §5.2 regions, in this order: `hip_helper_layout` /
   `rocm_tensile_missing` adjacency → `choose_hip_gpus` + `check_hip_pc` signature → `check_pc`
   `min_cc` block → **`set_up_ds4`** (upstream's disk/download preflight must run *before* our helper
   budget derivation, which needs the final GPU list) → banner strings. Then the mechanical
   Maya→Kestrel sweep across `serve/`, `docs/`, `PARITY.md`.
3. **Re-apply the corrective patch** (`git apply /tmp/kestrel-corrective.patch`, untar the new files).
   Expected clean except `maya.py`; `MAYA_MM3_HAS_MMQ` needs nothing (5.4).
4. **Static checks:** `git diff --check`, `intel_src_pass` check, and a grep gate that no approximate
   switch appears in a generated default or example config (extend
   `tools/test_r9700_strix_regressions.py` with the §7 list).
5. **Build both arches** on the Linux host exactly as before (`gfx1151;gfx1201`, distro ROCm 7.2 *and*
   `/opt/rocm-10.1`), capture logs, compare warning sets to `BUILD_RESULTS.md`.
6. **Host-only + device regression**, per GPU and both visible: `glm_p2p_slots_test`, the 10 Python
   tests, the kernel-parity subset.
7. **Runtime correctness with exact arms pinned** (§9.2 env block), P2P off (`MAYA_GLM_P2P=0`,
   `MAYA_GLM_HIP_SPLIT_HELPER=0`), plus the **one-command hipBLASLt discriminator**: same split config
   with `MAYA_HIPBLASLT_TUNING` unset / `--prefill-gemm blas`. That arm has never been run and it is
   the only thing that turns the §3 hipBLASLt root-cause chain from "static + shim evidence" into a
   confirmed cause.
8. **Then** measure the new topology (`MAYA_GLM_HIP_SPLIT_HELPER=1`), §11 P0.
9. Upstream issues H1/H4 (`docs/upstream-drafts/`) filed only after 7 reproduces on v1.2.14 binaries.

## 9. Correctness strategy

### 9.1 Fail-safe posture for the peer path, pending H1

* `MAYA_GLM_P2P` stays **off**: default in code (`is_p2p_enabled()` reads the env, unset ⇒ off),
  never written by setup, and unchanged upstream. No generated or example config may set it — keep that
  as a test assertion, not a convention.
* Treat it as *opt-in experimental* in the docs, next to the existing SETTINGS.md:98 caveat, with a
  pointer to the reproducer: on this rig it is **silent wrong answers**, and it is also **9.6-12.6 %
  slower** (`PERFORMANCE_RESULTS.md`), so there is no performance argument for exposing it.
* The fail-safe property to add is cheap and belongs upstream: the engine already prints a
  `pcie 7.4 GB (ram 7.40, …)` accounting line for the hop. Make the hop **self-checking** — a cheap
  per-window sequence/tag written by the producer into the peer buffer and verified by the consumer,
  loud-on-mismatch (abort to staged transport and say so) — so the transport cannot silently differ
  from the decision. That is the same "prove the path you claimed" idea as `aa265098`, applied to the
  hop, and it is what H1's three unguarded consumers need regardless of which one corrupts.
* Extend our guard to the batched `fast_window_layers` hop and to `mtp_head_split`'s copies (§5.3.2)
  before either is presented as safe.

### 9.2 Deterministic numerical-validation methodology

Arms differ in exactly one variable; every other degree of freedom is pinned by the launcher, not by
memory of the last run:

```sh
# pinned, identical for A and B
MAYA_GLM_VRAM_GB=<fixed>            # slot count independent of free VRAM at load — the key knob
MAYA_GLM_RESERVE_MB=<fixed>         # and --vram-reserve-mib in the config
MAYA_GLM_POOL_GB=<fixed>
MAYA_GLM_SAME_ANSWERS=1 MAYA_GLM_FIXED_MOVES=1 MAYA_GLM_REPEATABLE=1
MAYA_GLM_MTP_FIXED=1 MAYA_GLM_WIN_PROV=<same>
MAYA_GLM_P2P=0 MAYA_GLM_HIP_SPLIT_HELPER=0            # exactness arms: topology pinned to the split
MAYA_GLM_PF_OUT_FP16=0 MAYA_GLM_PF_X_QUANT=0 MAYA_GLM_RDNA_GEMM=0
MAYA_GLM_WIN_GRAPH=0                                   # no graph replay in the exactness arms
MAYA_HIPBLASLT_TUNING=                                 # unset: hipBLASEx path, no Lt Tensile module
temperature=0, top_p=1, seed=13, fixed prompt set + fixed token counts, one process per arm,
no other engine on the box (khv-bench-quiet.sh enforces it), order alternated
```

Measurement, not inference:
1. **Log the plan, not just the answer.** Every start prints its layout (`vram_slots`, RAM-tier slots,
   free MiB per device). Assert they are equal across arms before comparing any token.
   `MAYA_GLM_VRAM_GB` is verified to work the way §9.2 assumes (`src/core/glm_fast_path.cu:1508-1516`:
   "behave like a card with n GB — the cap counts everything this process already holds on the device",
   and `:8706-8709` says the prompt path and the layer-split search size from the same number before the
   pool is carved). Caveat, from the same lines: `used = total - free` is **device-wide**, so a
   co-tenant's VRAM still enters the number — the pin only makes the plan stable on a quiet box.
2. **First-divergence, not whole-answer equality:** `MAYA_GLM_DUMP_LOGITS` bit-for-bit logit dumps and
   compare token-by-token, so a divergence names a position and a layer instead of "5 of 10 differ".
3. **VACUOUS guard:** a parity run must prove it exercised the claimed path — `--graphs-check`'s
   `graphs_launched` pattern; for hops, the peer-call counter (our interposer) or the engine's own
   `pcie … (ram …)` line, with the shim's 4× throughput caveat attached.
4. **Repeat, don't trust:** ≥3 starts per arm, and a same-build control arm. A difference between
   builds is only meaningful when the same build compares equal to itself.

### 9.3 On the H4 root cause — explicitly not closed

What we measured (`NUMERICAL_PARITY.md`:188-199): `vram_slots` 10 795 / 10 774 / 10 753 against CUDA0
free 3 110 / 3 394 MiB, differing answers at fixed positions, and **one** token-identical pairing, the
one with equal `vram_slots`. That is a correlation across three starts, not a demonstrated mechanism.
Unexcluded alternatives, each testable:

* async expert refill / residency drift *during* a run — `aca025a7` claims to remove exactly this on the
  HIP helper path; if the merge kills the variance, the load-time sizing story is incomplete;
* page-cache warmth changing which experts are resident when greedy ties break (the box had ~102 GiB
  resident before any engine start);
* drafter/acceptance state (MTP vs DFlash2 arms differ), and batched-vs-pipelined window shape (fixed as
  a confound by `110b54a8`);
* a genuine tie in the logits where two placements produce equal scores.

The `MAYA_GLM_VRAM_GB` arm in §9.2 is the discriminator: pin it and, if start-to-start divergence
disappears, placement is confirmed as the mechanism; if it persists, it is not, and the reproducer in
`docs/upstream-drafts/` must say so rather than keep the current explanation.

## 10. Required post-integration regression tests

**Host-only, fast, in CI:** `glm_p2p_slots_test` (7 cases incl. quarantine stress from F2) · the 10
Python tests in `tools/test_r9700_strix_regressions.py` · **new**: helper-index derivation under
upstream's `choose_hip_gpus()` ordering (discrete-first) and after a topology change · **new**:
"no approximate switch in any generated or example default config", covering the §7 list plus our old
three · **new**: `set_up_ds4` merge test — upstream's download preflight must not reorder or drop the
helper env block, and stale-key migration must still fire · `git diff --check`.

**On the Linux/ROCm host:** full CTest with the environment fixes applied (numpy+gguf-py venv,
`make_tiny_gguf.py --variant all --check tests/qwen4moe/tiny_manifest.json`, explicit build of the
`EXCLUDE_FROM_ALL` targets) so the 82-failure baseline stops masking real regressions; per-GPU and
dual-visible kernel parity; the split smoke test; the hipBLASLt discriminator arm (§8.7).

**Numerical:** A-vs-B golden parity per §9.2 on the pinned exact configuration, plus a same-build
control; then the same suite with `MAYA_GLM_HIP_SPLIT_HELPER=1` treated as a *new topology*, reported
separately.

**Peer path:** only after §9.1's self-check exists — hop sequence verification, 26-request slot reuse,
3 teardown cycles, SIGINT mid-generation, fault watch (all already scripted in
`tools/hardware-validation/khv-df3.sh`, with the interposer removed from throughput arms).

## 11. Prioritised performance roadmap for this rig

Measured context: OCuLink is the hard ceiling (7.0-7.1 GB/s measured per direction; a token's hop is
65 536 B ≈ 9 µs against a 125 ms decode token), the **8060S is the saturated device** (`gpu_busy_percent`
pinned 100 vs R9700's median 73), and local copy bandwidth is 105.9 GB/s (APU) vs 270.1 GB/s (R9700).
Our patch is throughput-neutral; nothing here is a gain yet.

| P | Item | Commits | Expected effect / how to measure |
| --- | --- | --- | --- |
| P0 | **Measure the topology switch that arrives by default**: discrete-lead + APU expert-helper vs the layer split we validated | `b9cd874f`, `9d2da4d2`, `7810ff72`, `e2651d14`, `43194dc8`, `62edae4c` | It targets exactly the imbalance we measured (the APU stops executing layers and holds cold experts), and our pack clears every gate, so this is not opt-in work — it is the merge's default. Measure decode + prompt tok/s, TTFT, per-device `gpu_busy_percent`, hop bytes/token, and answer parity, as two named topologies (`MAYA_GLM_HIP_SPLIT_HELPER=0` vs unset), never averaged together |
| P0 | **Fix or avoid the hipBLASLt split death** | none upstream | Blocking any split measurement: unset `MAYA_HIPBLASLT_TUNING` (→ hipBLASEx) or `--prefill-gemm blas`, then measure the cost of that choice; the durable fix is draining the producer's error at `src/prefill/gemm.cu:268-318` so the real failure is named, and proposing the Lt-vs-RDNA-GEMM ordering upstream |
| P1 | **RDNA kernels claimed 0-ULP**: WMMA MLA split attention, LDS `mla_out`, BF16 router GEMV, XOR-swizzled GEMM, LDS IQ2_S down LUT, 24K Halo prefill window, BM=128 grouped IQ prefill | `f796b37a`, `2f5355de`, `1b89898d`, `d023f841`, `20819dd7` | The credible *exact* wins on both arches. Adopt, then re-run parity before believing the release numbers (5.3.5) |
| P1 | **T=1 helper-route IQ2_XXS gate/up kernel** (designed for exactly our helper decode shape) | `3266d1f6` | Helper-route decode throughput on the APU; measure with the helper topology from P0 |
| P2 | **Host-overhead pair**: sleep-backoff event waits, `KDA_BAK_PARALLEL` | `8d7f81de` | Claims output-neutral; our decode is APU-bound with the host spinning on events, so worth a controlled arm |
| P2 | **Setup/diagnostic gains**: Tensile check, Monitor carve-out+GTT, `--reserve-gb` wiring | `1e45e8f4`, `3479f4d1`, `ffe1a305` | Not speed, but they make the numbers legible on an APU box |
| P3 | **Approximate switches as measured options**: `MAYA_GLM_PF_OUT_FP16`, `PF_X_QUANT`, `DSA_SCORE_TC`, `DS4_FLY_WINDOW` | `afc4fa05`, `1c591884`, `5bf96bcc` | Only ever behind a measured quality gate (GSM8K + our golden set + logit divergence positions). Never in a default. `DSA_SCORE_TC`'s own docs say greedy answers change and acceptance drops at long context |
| P3 | **DS4 CUDA graphs** (`MAYA_DS4_GRAPHS=1`) with `--graphs-check` | `737e6c1e`, `aa265098`, `176ab40e` | Opt-in, off on HIP by stubs (`a13f99e2`); evaluate only if the DS4 runbook stage runs at all |
| P4 | **Peer hop (`MAYA_GLM_P2P`)** | none | Deprioritise: measured 9.6-12.6 % *slower* than staged here, and corrupt (H1). The mailbox transport (`3a7817ee`) is the direction with a completion handshake; the memcpyPeer hop is not where the win is |

## 12. Draft upstream reports (local, unpublished)

* `docs/upstream-drafts/H1-peer-hop-silent-corruption.md` — reproducer, evidence table, why the peer
  branch provably engaged, what upstream's current code still lacks.
* `docs/upstream-drafts/H4-start-to-start-greedy-divergence.md` — the three-start layout table, the
  explicit statement that the mechanism is not established, and the `MAYA_GLM_VRAM_GB` discriminator.
* `docs/upstream-drafts/repro/h1-peer-hop.sh`, `docs/upstream-drafts/repro/h4-placement-replay.sh` —
  self-contained scripts using only the project's own launcher and `maya_golden`.

Nothing in §12 is filed or pushed; upstream issues are not created.
