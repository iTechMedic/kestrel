# Regression results on physical hardware

Trees compared, built on the target (`rig-01`, Fedora 45, distro ROCm 7.2 / clang 22,
`CMAKE_HIP_ARCHITECTURES=gfx1151;gfx1201`):

| Tree | Content | Build dir |
| --- | --- | --- |
| **A** | pristine baseline `ae5eb3c5` | `~/khval/A` → `~/khval/hip-A` |
| **B** | corrected working tree (patched) + its new regression tests | `~/khval/B` → `~/khval/hip-B` |

Identical configure recipe, identical environment, same host, same models. Raw logs in `raw/`.

## 1. Compilation — PASS (both trees)

| Check | A | B |
| --- | --- | --- |
| Configure (`gfx1151;gfx1201`) | OK (`raw/cfg2-A.log`) | OK (`raw/cfg2-B.log`) |
| Engine binaries | `maya` 86.9 MB, `maya-ds4` 112 MB | `maya` 86.9 MB, `maya-ds4` 112 MB |
| Compiler errors | 1 | 1 — **identical** |
| Compiler warning lines | 13 524 | 13 460 |

The single error is pre-existing and unrelated to the patch: `tests/qwen4moe/gpu/test_backend.cpp:401`
uses `getpid()` without `#include <unistd.h>`. It reproduces byte-for-byte in A and B, so the target
`q4_gpu_test_backend_w{16,32,64}` is missing in both trees. No other TU failed; both `gfx1151` and
`gfx1201` code objects are present in every device-code object (176 objects checked, 0 missing
either ISA).

## 2. New / targeted C++ regression test — PASS

```
ctest -R glm_p2p_slots   (tree B)   → 100 % tests passed, 0 tests failed out of 1     (#138)
ctest -R glm_p2p_slots   (tree A)   → no matching tests (exit 8, as expected)
```
Host-only, runs on Linux without a GPU, and passed both as a direct binary and through CTest.

## 3. Python regression tests — PASS

`tools.test_r9700_strix_regressions` on Linux (native glibc/CPython, not Rosetta): **10/10 OK**.
This includes the APU sysfs-capacity detection and the DS4 helper-layout derivation, both of which
cannot be exercised on the macOS source host.

Real-hardware helper derivation (`raw/ds4-helper-derivation.txt`), `hip_helper_layout` with
`--gpus 0,1`: helper index **1** (the APU, matching HIP enumeration), APU capacity **112.5 GiB**
(driver-reported 124.5 GiB), derived `MAYA_DS4_HELPER_GB=98`, `MAYA_DS4_WARM_CAP_GB=14`, sum
**112 ≤ budget**, reserve **3072 MiB** — hardware-derived, not hard-coded.

## 4. Device-specific tests — PASS, identical in A and B

Each of the four HIP tests was run three ways (`HIP_VISIBLE_DEVICES` = `0`, `1`, `0,1`):

| Test | A(0) | A(1) | A(0,1) | B(0) | B(1) | B(0,1) |
| --- | --- | --- | --- | --- | --- | --- |
| `hip_expert_cache_staging` | Passed | Passed | Passed | Passed | Passed | Passed |
| `hip_handoff` | Passed | Passed | Passed | Passed | Passed | Passed |
| `hip_glm_handoff` | Passed | Passed | Passed | Passed | Passed | Passed |
| `hip_device_selftest` | Passed | Passed | Passed | Passed | Passed | Passed |

`100 % tests passed, 0 tests failed out of 4` for all six runs
(`raw/ctest-dev-{A,B}-{0,1,0\,1}.txt`).

## 5. Numerical kernel-parity subset — PASS, identical in A and B

`ctest -R "parity|iq1_s|hip_intrinsics|glm_model_test"` → **8/8 passed** in both trees
(`raw/ctest-parity-{A,B}.txt`): `hip_intrinsics`, `iq1_s_parity`, `glm_hc_parity`, `glm_kda_parity`,
`glm_ffn_parity`, `glm_dsa_parity`, `glm_layer_parity`, `glm_model_test`.

These are the on-device bit/tolerance comparisons of the dequant + attention + expert kernels, so the
patch does not disturb kernel-level numerics on either ISA.

## 6. Full CTest suite — no patch-introduced failure

| Tree | Registered | Failed | Passed |
| --- | --- | --- | --- |
| A | 418 | 82 | 80 % |
| B | 419 | 82 | 80 % |

* Registered-test delta: the only test present in B and absent in A is **`glm_p2p_slots_test`** — and
  it passes.
* **The failing test-name sets are byte-identical** (`comm` of the two FAILED lists: no entries
  "only in B", none "only in A"). Every one of the 82 failures is pre-existing on this host/toolchain.
* Failure kinds: 62 `Failed`, 17 `Not Run` (dependents of an unbuildable fixture), 14 of them because
  the executable was never built (the `ds4_*` CPU tests and `env_report/env_switch/stall_watch/idle_gate`
  targets need CMake options this configure did not enable).
* **Three of them crash rather than fail**: `q4_gpu_test_tiers_w16`, `_w32`, `_w64` end `Subprocess
  aborted***Exception` in 0.05-0.16 s, in both trees, and left core dumps
  (`/var/lib/systemd/coredump/core.q4_gpu_test_tie.*.zst`, 14:19). An abort is worth reporting
  separately from a wrong expectation even when both trees do it: the qwen4moe tier tests die on
  `gfx1151`+`gfx1201` before they can assert anything. Pre-existing (A and B identical), not touched
  here.
* Grouped causes visible in the lists: hipBLASLt is absent from the distro ROCm install
  (`hipblaslt_table_list_test`, plus the hipBLASLt-backed prefill tests), 14 not-built executables,
  and model/fixture-dependent GPU tests (`iq_fixture_gen`, `native_expert_parity_fixture`,
  `glm_model_big_*`, `glm_dsa_*`, `q4_gpu_test_attn_*`, `maya_py_test_*`).

**Conclusion:** the patch introduces no compilation regression, no CTest regression and no kernel
parity regression on `gfx1151` + `gfx1201`, and its new P2P slot test passes on the real hardware
toolchain.

## 7. Two-GPU split runtime — BLOCKED by a pre-existing defect

With the layer split active (`gpu [0,1]`, `MAYA_GLM_SPLIT=24`) the engine dies **at the second
request that arrives in the same process**, in both trees, identically:

```
[p2p-shim] hipMemcpyAsync #15000 bytes=7536640 kind=3
dequant launch: no kernel image is available for execution on the device
→ engine exit code 1
```

| Arm | Result |
| --- | --- |
| B, `MAYA_GLM_P2P=0`, 3 GiB reserve | crash at request 2 (A: same) |
| B, `MAYA_GLM_P2P=0`, `--prompt-cache 0` | crash at request 2 |
| A, `MAYA_GLM_P2P=0`, same config | crash at request 2 — **identical message and shim profile** |
| B, single GPU (APU `gfx1151` only, no split) | **8 requests + streaming request, no crash** |

The failure therefore requires the two-GPU split, is independent of the patch, and is independent of
the prompt cache and of the VRAM reserve. Request 1 runs normally on the split
(`layer split across GPUs [0, 1] (24)`, 64 tokens at 28.4 tok/s, expert cache 83.9 % hit, and
`hipMemcpyPeerAsync=0` under `MAYA_GLM_P2P=0`, i.e. the host-staging transport as intended).

### Root cause — measured, third-party sticky error

Three independent measurements settle it:

1. an `LD_PRELOAD` interposer around `hipLaunchKernel` counted **14 202 launches and 0 failures** in
   a crashing process — no kernel launch fails, ever;
2. the same interposer recorded ~100 failing `hipModuleGetFunction` calls, `err=500`, whose names are
   Tensile/hipBLASLt GEMM solutions (`Cijk_Alik_Bljk_HSS_BH_MT64x32x8_SE_…`) — the shapes named by
   the host's `MAYA_HIPBLASLT_TUNING` tables;
3. `dequant_bf16.cu.o` contains both ISA code objects, so "no kernel image" was never literally true
   for the kernel blamed.

`dequant launch:` is printed by `src/kernels/cuda/dequant_bf16.cu:294`, `:326` and `:344`, which call
`cudaGetLastError()` **after** their own launch without draining a pending error first. hipBLASLt
leaves `hipErrorNoBinaryForGpu` in the thread's last-error slot when a Tensile module for the
requested solution is missing (distro ROCm 7.2 ships `libhipblaslt.so.1.2` without those modules, and
hipBLASLt itself ignores the failure); the dequant check is the first engine-side consumer after that
call, prints a misleading message and `std::exit(1)`s the whole engine.

* Why only the second request: hipBLASLt is entered only when `MAYA_HIPBLASLT_TUNING` is set
  (`src/core/glm_prefill.cu:2491`, `:2606`; table load `src/prefill/gemm.cu:133`), and the solution
  resolved depends on the GEMM shape. Request 1's prompt arrives as one large chunk (big-M solutions
  exist here); the first *tail* chunk is small and resolves the missing small-tile solution
  (`src/prefill/gemm.cu:393-401`, `:413-421`).
* Why only with a split: a short continuation is batched only on a split — `min_n` is 8 single-GPU and
  32 on a split (`src/core/glm_prefill.cu:5396-5398`); APU-only runs route short continuations through
  the token path and never produce the missing shape. Consistent with the APU-only run above.
* Confirmed by the control: the **production binary** (same host, same `MAYA_GLM_SPLIT=24`,
  `lib_dirs=/opt/rocm-10.1/lib`, hipBLASLt 1.4 with matching Tensile modules) ran **8 requests + a
  streaming request with no error** (`raw/` run `prod101`). Same host, same models, same config.

### Proposed correction (not applied here — A must stay pristine and this is pre-existing)

Drain the error at the producer: `(void)cudaGetLastError();` immediately after a *successful*
hipBLASLt call (`src/prefill/gemm.cu:393-421`, and after `S->lt->f16(...)` / `io.lt->f16(...)` at
`src/core/glm_prefill.cu:2453`, `:2518`, `src/core/glm_prefill_dsa.cu:295`), or equivalently drain
before each guarded launch — the idiom already exists in the tree at `src/kernels/cuda/fused_gr.cu:338`.
The same misattribution risk exists at ~20 further fatal `cudaGetLastError()`/`cudaDeviceSynchronize()`
exit sites in the GLM path (`iq_kernels.cu:25`, `kv_stream.cu:16`, `elementwise.cu:121`,
`quantize_act.cu:234-308`, `rope.cu:87`, `sampler.cu:534`, `gr.cu:399`, `dequant_s2.cu:46`, …), so the
producer-side drain is the durable fix. A host whose hipBLASLt lacks the table's kernels can also be
validated as-is by unsetting `MAYA_HIPBLASLT_TUNING`, which routes the dense projections through plain
hipBLAS.

Consequence for this validation: the affected arms are re-run on trees built against the **production
`/opt/rocm-10.1` stack** (see `BUILD_RESULTS.md`), where the split runs; the distro-ROCm arms are
reported as environment-blocked rather than as passed.

## 8. Split runtime with the production runtime — PASS, A and B

Same configs, `lib_dirs = ["/opt/rocm-10.1/lib"]`: eight long requests plus a streaming request on
A and on B, with `MAYA_GLM_P2P` 0 and 1. No crash, no engine error line, no HIP error, every request
answered; the second-request death of §7 does not appear. Answers are compared in
`NUMERICAL_PARITY.md` (A and B identical, 8/8).

## 9. Slot-reuse stress — PASS

`khv.py run` against `cfg-mix1.json` (`MAYA_GLM_P2P=1`), one engine process: 8 long (256-token) plus
18 short prompts, 24 new tokens each, back to back. 26/26 answered, `median decode 12.16 tok/s`,
stream request after them fine, exit 0, no `glm_window: p2p` failure line.

## 10. Repeated in-process teardown — PASS, no leak

Three start → answer → stop cycles of the same binary and config (`khv.py cycles`):

| cycle | stop rc | stop seconds | residual R9700 `used` / `gtt_used` | residual 8060S `used` / `gtt_used` |
| --- | --- | --- | --- | --- |
| 1 | 0 | 4.1 | 59 953 152 / 12 435 456 | 154 972 160 / 17 268 736 |
| 2 | 0 | 4.2 | 59 953 152 / 12 435 456 | 154 972 160 / 17 268 736 |
| 3 | 0 | 4.0 | 59 953 152 / 12 435 456 | 154 972 160 / 17 268 736 |

Byte-identical residuals across cycles, i.e. nothing accumulates — this is the property the bounded
quarantine in `include/maya/core/glm_p2p_slots.hpp` must not break (a quarantined slot is held on
purpose, once, rather than freed under a possibly-live peer reader). Both request hashes repeat in
every cycle, so teardown and reload are also deterministic.

## 11. Interrupted request — PASS

`khv.py sigint`: SIGINT to the engine 20 s into a 5 112-token request that had already streamed 701
tokens. Engine exited 0 after 25.5 s of shutdown, no fault; a fresh engine answered the next request
(7.5 tok/s, coherent text). No poisoned device state carried over.

## 12. Fault watch — clean

`journalctl -k --since 14:40` contains **zero** `amdgpu` lines over the whole runtime window: no GPU
reset, no page fault, no hang. The interposer's counters agree: `launch_failures=0` over 132 k–500 k
launches per run.

## 13. Non-exact optimisations stay off — PASS

The engine echoes every `MAYA_GLM_*` variable it picked up at start-up; across all arms of this
validation the list contains no `EXL3_WMMA_GFX12` and no `DS4_PROMPT_LIGHT*`. On the generation side
the Linux run of the ten new regression tests passed 10/10, including
`test_helper_env_omits_non_exact_defaults` and
`test_example_config_is_valid_json_without_lossy_or_unvalidated_defaults`.

## 14. `MAYA_GLM_P2P` did not engage in any of the runs above — documented, runbook corrected

Zero `hipDeviceCanAccessPeer`, `hipDeviceEnablePeerAccess` and `hipMemcpyPeer*` calls in every
instrumented run, and the engine's own accounting keeps reporting the hop as
`pcie 7.4 GB (ram 7.40, disk 0.00)`. The reason is structural, not a fault of this rig: both peer
call sites sit on the split's pipelined window, which needs a DFlash drafter and
`dflash_pipelined()` (two GPUs require `MAYA_GLM_WIN_PIPE=1`) — see `NUMERICAL_PARITY.md` and the
precondition now written into `docs/HARDWARE_TEST_RUNBOOK.md` stage 5. Stage 5 as previously written
would have "passed" while testing nothing.

The peer path is therefore validated in two other ways: standalone over the interconnect with byte
verification (`PERFORMANCE_RESULTS.md` §1), and on the engine with a DFlash2 drafter — see
`PEER_PATH_DEFECT.md` for what that showed.

## 15. DS4 helper derivation on the real topology — PASS (derivation), NOT TESTED (runtime)

`tools/hardware-validation/ds4-helper-check.py` (CPU only: sysfs plus the engine's own helpers, no
engine, no model file) re-derives the helper budget the way `write_config_ds4` does and checks it
against every constraint the engine's parser imposes (`src/ds4/ds4_model.cu`, `helper_parse`):

```
AMD GPUs in driver order: [('card0', 'gfx1201', 31.86, 124.0), ('card1', 'gfx1151', 0.5, 124.0)]
APU at visible index 1; layer devices [0]; apu_gb=112.5 GiB, host RAM 125.0 GB
derived: MAYA_DS4_HELPER=1 MAYA_DS4_HELPER_GB=98 MAYA_DS4_WARM_CAP_GB=14
headroom beside pool+warm: 13.0 GB (maya's own rule keeps max(8 GB, 10 % of RAM) = 12.5 GB free)
RESULT: PASS
```

* The APU is found at visible index **1** by `hip_unified_memory` (arch `gfx1151`), with the discrete
  R9700 at index 0 as the only layer device — the topology-aware selection, not a hardcoded id.
* `helper_parse`'s constraints all hold: `0 < 98 ≤ 1024`, plain integer strings (its `strtod` tail
  check would reject `98.0`-style values), `DS4_WARM_CAP_GB ≥ 0`, the helper index inside
  `0..ndev-1`, the helper **not** among the layer devices, and `98 + 14 ≤ int(112.5)`.
* The budget is capacity-derived, not copied from an example: `apu_gb` = 125 GB RAM − 12.5 GB margin,
  under the 124 GiB `ttm.pages_limit` GTT cap, so pool plus warm cache leave 13.0 GB for the system —
  above maya's own 12.5 GB margin rule. `examples/kestrel-ds4-r9700-8060s.json` names 100 / 14, two
  GiB more aggressive than this machine's own derivation, and still inside every limit.
* **HIP's enumeration matches the derived index**, checked against the engine rather than `hipinfo`
  (not installed): the start-up line reads `glm fast: CUDA0 VRAM before the expert pool: 3.39 of
  31.86 GB in use`, and 31.86 GiB is the R9700 — so ordinal 0 is the discrete card and 1 the APU, the
  same order sysfs reports and the same index the config writes.

What this does **not** cover: the helper at runtime — pool commit against a live 338 GB expert stream,
allocation refusal when the APU is tight, and re-derivation after a topology change under load. The
pack and the disk are on this host, but a load that size was out of scope for a validation that must
not disturb the machine; it is a stage of the DS4 runbook, not a gap in the patch.

## 16. The same robustness arms on the peer branch that actually engaged — PASS (lifecycle)

Sections 9-11 ran before it was known that `MAYA_GLM_P2P` was inert in them (§14), so none of them
exercised the peer transport. They were repeated with the split verified inside the pipelined window
(`--dflash` with `MAYA_GLM_MTP_DECODE=0`), driver `tools/hardware-validation/khv-df3.sh`, raw
`raw/dflogs/df3.log` plus `run-dfs.json`, `run-dfs0.json`, `cycles-dfc.json`, `sigint-dfsig.json`.
These arms load the peer-call interposer on purpose — it is what proves the branch is entered — so
their rates are **not** throughput (see `PERFORMANCE_RESULTS.md` §2 on what the shim costs).

| arm | what it does | result |
| --- | --- | --- |
| `dfs` | 8 long + 18 short requests back to back on live peer slots (26 requests, one process) | **PASS** — every request answered, exit 0, no HIP error, median 8.98 tok/s (interposer) |
| `dfs0` | the same against the staged transport | **PASS** — exit 0, median 10.91 tok/s |
| `dfc` | three start → answer → stop cycles with the peer hop live | **PASS** — stop `rc=0` in 4.5-4.9 s each; residual GPU memory **byte-identical in all three cycles**: R9700 `used` 59 953 152 / `gtt_used` 12 435 456, 8060S 154 972 160 / 17 268 736 |
| `dfsig` | `SIGINT` 20 s into a 4 096-token generation on the peer path | **PASS (liveness)** — engine exit 0 after 13.9 s, memory released; a fresh engine started and answered (`restart_ready: true`) |
| fault watch | `journalctl -k` over the whole window | **clean** — 0 `amdgpu` lines; VRAM back to the 59 953 152 B idle baseline after the last arm |

What that separates, and it is the distinction this patch turns on: the peer transport's **lifecycle**
is sound on this hardware — allocations, slot reuse across 26 requests, teardown with byte-identical
residuals after each of three cycles, and interruption leave nothing pinned and fault nothing. Its
defect (H1) is in the **content** of what crosses, not in the ownership or lifetime of the buffers.
`dfsig`'s after-restart answer is itself corrupted (`P…PPOnlyOnlyOnlyOnly` where the prompt asks for
`PONG`), which is H1 again rather than a recovery failure: the restarted engine served the request.

**Not exercised on hardware**: the quarantine path in `include/maya/core/glm_p2p_slots.hpp` needs a
device-side allocation or selection failure to trigger, and none occurred in any arm here. It is
covered host-side by `tests/glm_p2p_slots_test.cpp` (seven cases) and by the stress harness properties
kept in that suite; on this rig it stayed at zero quarantine events.
