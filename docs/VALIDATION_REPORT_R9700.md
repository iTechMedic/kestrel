# Validation report — Strix Halo 8060S + R9700 changes (validation pass)

Scope: review of the uncommitted diff (`ae5eb3c5` → worktree: `maya.py`,
`examples/kestrel-ds4-r9700-8060s.json`, `src/core/glm_model.cu`,
`src/core/glm_window.cu`, `src/ds4/ds4_iq.cu`, `src/ds4/ds4_kernels.cu`,
`src/ds4/ds4_pcie.cuh`). Methods: full Python suite differential vs pristine
HEAD, three read-only review passes (GLM P2P/pipeline, DS4 kernels/guards,
maya.py/env liveness), static numerics audit. **No implementation files were
modified in this pass.** New files: this report,
`docs/VALIDATION_ROCM_STRIX_R9700.md` (hardware procedure).

## Verdict

| Area | Result |
| --- | --- |
| Python regressions vs HEAD | **none** (failure sets byte-identical; all failures environmental) |
| `maya.py` helper_env | **2 confirmed bugs — fresh helper-layout setups will not start (BUG A)** |
| GLM P2P / device-context fixes | correct; 1 teardown-sync race + 3 unfixed same-class device restores |
| gfx12 guard normalization | clean, functionally neutral on ROCm ≥ 6.2 |
| "lossless" optimization claims | **3 of the shipped defaults are not bit-identical**; 1 flips a kernel never tested on R9700 |

## 1. Test results

Environment: macOS 27.2 arm64, Python 3.12, no ROCm/hipcc/Docker →
**C++/HIP build and all GPU checks could not execute here** (§4).

Full suite = 113 files / 1,670 tests, run per-file on the patched worktree and
on a pristine `ae5eb3c5` checkout (`git archive`), after installing missing
deps (`jinja2`, `numpy`, `regex`).

| Result | Count |
| --- | --- |
| Files fully passing | 89 / 113 (identical both trees) |
| Failing test IDs | **identical** between trees (diff = only randomized tmp-dir names in one parameterized subtest) |
| Regressions caused by the diff | **0** |

### Reported macOS failures — root causes (all environmental / pre-existing)

| Category | Files | Cause |
| --- | --- | --- |
| `/private/var` vs `/var` temp-path resolution | `test_maya_hip` (7), `test_setup_ds4` (3), `test_ds4_vision_pack` (1), `test_hy4_pack_gguf` (1), `test_ds4_drafter_from_gguf` (4) | macOS `tempfile` lives behind a symlink; tests assert unresolved paths |
| Missing `llama.cpp` gguf-py (`third_party/`) | `test_glm_{dsa_,}oracle`s, `test_glm_dsa_slice_oracle`, `test_iq_fixture`, `test_iq_pack`, `test_iq_pack_glm_dsa`, `test_maya_g53_halo_defaults`, `test_maya_glm53_setup`, `test_maya_glm_dsa` | needs `setup.py` clone or `MAYA_GGUF_PY` |
| Runner convention | `test_refresh_ds4_profile` | passes when run from `tools/` (verified OK) |
| No tests / platform guards | `test_metal_serve`, `test_mm3_serve`, `test_qwen4moe_ple` | exit 5, `NO TESTS RAN` |
| Pre-existing product/test mismatch (fails at HEAD too) | `test_qwen4moe_fitq` (3), `test_qwen4moe_hw_scripts` (1), `test_setup_ik2_small` (2 KeyError), `test_setup_intel` (1), `test_setup_qwen4moe` (7) | unrelated to this diff |
| Python 3.12 parse limit | `test_setup_hy4` | `SyntaxError: too many statically nested blocks` at `tools/test_setup_hy4.py:1694`, present at HEAD |

## 2. Confirmed bugs (fix before merge)

### BUG A — FATAL: helper-layout configs refuse to start
`write_config_ds4` (`maya.py:10336-10349`) sets `MAYA_DS4_HELPER=1` but never
`MAYA_DS4_HELPER_GB` or `MAYA_DS4_WARM_CAP_GB`. The engine
(`src/ds4/ds4_model.cu:16681-16686`: *"DS4_HELPER=… and DS4_HELPER_GB=… go
together"*; `:16714-16719`: *"DS4_HELPER needs DS4_WARM_CAP_GB"*; abort at
`:4050`) returns setup failure. `maya.py` contains zero occurrences of
`HELPER_GB`/`WARM_CAP` (grep-verified); the example JSON has both
(`KESTREL_DS4_HELPER_GB: "100"`, `KESTREL_DS4_WARM_CAP_GB: "14"` —
`examples/kestrel-ds4-r9700-8060s.json:21-22`), only the setup path omits
them. Any fresh `--setup` on an R9700+8060S PC with the helper layout produces
a config whose engine exits before load. Fix: add `HELPER_GB` (APU expert
pool, e.g. from `hy4_apu_gib`/`apu_margin_gb`) and `WARM_CAP_GB` to
`helper_env`. No unit test covers this — add one asserting the required trio.

### BUG B: `MAYA_DS4_HELPER="1"` is a device id, not a boolean — wrong card on 3+ GPUs
`ds4_model.cu:16679` parses it via `strtol` as a **visible-GPU index**
(`0..ndev-1`). With exactly 2 GPUs sorted discrete-first it names the APU —
correct. With 3+ GPUs (e.g. 2 discrete + APU, allowed by `--gpus`), visible
index 1 is the *second discrete card*; the APU sorts last
(`maya.py:1646`). Use `str(len(gpus) - 1)`. Masked today by BUG A.

### Note — "lossless" is not accurate for several defaults (see §3)
`maya.py:10328` comment says *"lossless defaults"*; `DS4_PROMPT_LIGHT` /
`DS4_PROMPT_LIGHT_FILES` are annotated *"Not bit for bit"* in the engine
(`ds4_model.cu:7745`, `:7768`), and `DS4_INDEX_TC_GFX12` changes summation
order (`docs/KESTREL_LINUX_AMD.md:152-155`). Fix the comment or drop the
non-identical keys from the layout defaults per the user's no-quality-change
requirement.

## 3. Numerical-preservation audit (per optimization)

| Change | Bit-identical? | Quality evidence | Verdict |
| --- | --- | --- | --- |
| `hip_reserve_mib` all-vs-any | n/a (setup) | behavior change is the intended fix; all call sites/mocks checked (`test_setup_ling.py:599,606` etc.) | PASS |
| `amd_gpu_limit_gib` APU-node preference | n/a | falls back to old max; APU edge (carve-out ≥ 8 GiB) still dominated correctly | PASS |
| `--tp 1`/`--threads on` + helper env trio | `HELPER_GB`/`WARM_CAP_GB` **missing (BUG A)**; `FLOW_HELPER`, `ROUTE_FUSE`, `DECODE_TRIM`, `LANE_SPIN_US`, `RING_MB`, `STREAM_PRIO` read & exact (`ds4_model.cu:1422, 4318, 4290, 11237, 6191, 4086`) | — | BLOCKED by A |
| `DS4_PROMPT_LIGHT=64` / `_FILES=64` | **No** (`ds4_model.cu:7745` "Not bit for bit: the helper's sums and the order they join the lead's differ") | measured R9700+8060S layout | violates "no change" unless user accepts |
| `EXL3_WMMA=1`, `EXL3_WMMA_GFX12=1`, `MAYA_DS4_HELPER_EXL3`, `AHEAD_EXL3` | Yes (exact) | read at `exl3.cu:4190,4197`, `ds4_model.cu:16687,1952` | PASS |
| `DS4_INDEX_TC_GFX12=1` (now in setup **and** example json) | **No** — "last bits differ" (`docs/KESTREL_LINUX_AMD.md:152-155`); CHANGELOG:835 merged **#1097 "untested on our side"** | none on real gfx12 silicon | RISK — activate only after §4 indexer parity + golden run |
| `ds4_iq.cu fused_on()` default ON for gfx1200/1201 (`ds4_iq.cu:3060-3071`) | **No** — int8 activations per-32 + int8-requantized weights (`src/prefill/moe_fused_rdna4.cu:5-9`); parity test is tolerance-based (rel. L2 ≈ 2e-3, `tests/hip/prefill_fused_parity.cpp:176-191`), never equality | perplexity-unchanged measured on **gfx1151 only** (CHANGELOG #643, :1757-1763: "the exact words of a greedy answer can differ") | quality-changing default flip for gfx1201 IQ packs (EXL3 excluded via `supported()`, `moe_fused_rdna4.cu:731-737`) — needs R9700 perplexity/golden proof or scope back to gfx1151 |
| `RESIDENT_TOPK` removal (example json) | restores exact answers | engine default = off = exact (`ds4_kernels.cu:4507`); dashboard re-adds only via opt-in Turbo (`serve/models.py:1862,1884-1912`) | PASS — but docs stale: `docs/KESTREL_LINUX_AMD.md:~142` still ships `RESIDENT_TOPK "3"` in this example's env block; `examples/README.md:76-80` says "Remove that line" (line no longer exists). Also example keeps `--reserve-mib 1024` while a fresh mixed setup now writes 3072. |
| `glm_model.cu` device-restore hunks | math untouched | restore covers all three exits in the touched window (`glm_model.cu:2454-2465`); cannot mask `err` | PASS, see §5 leftovers |
| `glm_window.cu` P2P `[src][dst]` | math untouched | bounds (`dev<16` guards `:101,122-123`), grow-free-then-realloc (`:1720-1744`), per-row destructor coverage via part `dev_` (`glm_fast_path.cu:5452-5458`, `glm_model.cu:642,667`) | PASS, one race below |
| gfx12 guard normalization (`ds4_kernels.cu:1298,1374,2448-2470`; `ds4_pcie.cuh:48-50`) | no compiled-behavior change on ROCm ≥ 6.2: clang predefines **both** `__gfx1201__` and family `__GFX12__` (LLVM `AMDGPU.cpp`, `amdgpu-macros.cl`; CMake defines none — `cmake/hip_backend.cmake:124` verified) | closes a real hole only on ROCm < 6.2 (outer guard matched lowercase, inner gfx12 branch matched only family) | CLEAN (cosmetic on supported toolchains) |

## 4. Not executable on this host (Linux ROCm required)

No `hipcc`/ROCm/Docker on macOS → build, ctest GPU set, kernel parity, golden
tokens, and every perf number are **untested**. Procedure prepared:
`docs/VALIDATION_ROCM_STRIX_R9700.md` — dual-arch build
(`gfx1151;gfx1201`), ctest set + `hip_expert_kernel_bench --parity-only
--sweep`, 1-GPU and 2-GPU handoff/staging checks, `maya_golden --capture/
--check` for A-vs-B greedy identity plus a `MAYA_DS4_PREFILL_FUSED=0/1`
on-vs-off delta, stability loop. Note for CI: `hip_prefill_fused_parity`
**fails (exit 1) instead of skipping on GPU-less machines**
(`tests/hip/prefill_fused_parity.cpp` — `SKIP 77` only covers "GPU present,
unsupported arch"); gfx12 WMMA indexer/attention parity (`ds4_index_score_tc`,
`ds4_gguf_test`) are not ctest-registered — manual runs required.

## 5. Before/after benchmarks (prepared, run on the PC)

Built on the repo's own harness (procedure + metric table in
`docs/VALIDATION_ROCM_STRIX_R9700.md` §5):
`python3 maya.py --bench --compare ae5eb3c5 --bench-rounds 3` (alternating A/B,
decode tok/s + prompt tok/s @2k/8k); long-prompt & 8k-decode runs with
`DS4_PROF=1` (helper wait ms, `helper_fb`, `helper_dead`); per-GPU VRAM via
`rocm-smi --showmeminfo` sampling; APU pool/headroom from engine pool log lines +
`MemAvailable`; OCuLink raw link (`lspci LnkSta`, `rocm-bandwidth-test`) and
weight-transfer proxy (cold `--mmap-experts` load time). Swap off during runs.
Go/no-go table in the doc §7.

## 6. Residual code risks (fix recommended, not blocking)

1. **Teardown race**: `free_p2p_buf` (`glm_window.cu:101-120`) syncs only the
   buffer's owning (src) device; the grow path (`:1722-1727`) proves both sides
   need draining — the dst device's queued `cudaMemcpyPeerAsync` reads
   (`:1755`) can touch freed memory during teardown. Add
   `cudaSetDevice(dst)+cudaDeviceSynchronize()` per non-null entry (or drain
   via `win_crew_stop` + explicit dst sync).
2. **Same-class device-restore leftovers** the diff didn't cover:
   `glm_model.cu:2416-2417` (`ev_h2d_` creation failure returns on
   `split_next_->dev_`), `:2468-2470` (tail-logits `GM_CHECK` after
   `cudaSetDevice(split_next_->dev_)`), and `step()` `:2379/2381`.
3. `enable_peer_cached` P2P path is `MAYA_GLM_P2P`-gated and the
   `forward_pipeline` hop uses stream 0 — legal under UVA, but an unchecked
   `cudaStreamWaitEvent`/D2H pair (`glm_model.cu:2447-2450`, pre-existing).
4. `MAYA_DS4_HELPER` layout is order-sensitive while `hip_helper_layout`
   checks are order-insensitive: an externally reordered `gpu` list inlines the
   wrong helper id (low risk; derive id from the APU's position, which also
   fixes BUG B).
5. `hip_reserve_mib([])` → 3072 (harmless, matches old behavior).

## 7. Handoff checklist for Neon

- [ ] BUG A: add `MAYA_DS4_HELPER_GB` + `MAYA_DS4_WARM_CAP_GB` to `helper_env`
      (+ unit test asserting the engine-required trio)
- [ ] BUG B: `MAYA_DS4_HELPER` = APU's visible index, not `"1"`
- [ ] Decide §3 quality deltas vs the "no quality sacrifice" constraint:
      `DS4_PROMPT_LIGHT(_FILES)`, `DS4_INDEX_TC_GFX12`, gfx1201 fused-prefill
      default; fix the "lossless defaults" comment either way
- [ ] Doc sync: `docs/KESTREL_LINUX_AMD.md:135-148`, `examples/README.md:76-80`,
      example `--reserve-mib`
- [ ] §6.1 dst-side sync in `free_p2p_buf`; §6.2 leftover device restores
- [ ] Run `docs/VALIDATION_ROCM_STRIX_R9700.md` on the hardware and fill §7
