# ROCm validation: Strix Halo 8060S + R9700 (OCuLink)

Hardware validation procedure for the Strix Halo (gfx1151, 128 GB unified) +
Radeon AI PRO R9700 (gfx1201) eGPU changes (helper layout in `maya.py`,
gfx12 guards in `src/ds4/ds4_kernels.cu` / `src/ds4/ds4_pcie.cuh`, fused-prefill
default in `src/ds4/ds4_iq.cu`, P2P / device-context fixes in `src/core/`).
The Python-side changes were validated on a dev box; none of the HIP kernels or
the dual-device runtime can run there (macOS, no ROCm). Run everything below on
the target PC.

Commands in copy-paste stage form: `docs/HARDWARE_TEST_RUNBOOK.md` (transfer, device/peer check,
build, ctest, P2P off/on, helper layout, A/B parity, benchmarks). This file holds the criteria.

Baseline (A) = git ref `ae5eb3c5` (Kestrel 0.2.4, pre-change; currently also `HEAD`, the patch is
uncommitted - transfer it with `git archive HEAD`, see the runbook §0).

Candidate (B) = the patched working tree (after the pass-2 corrective work: fused
prefill default reverted to gfx1151-only, helper env carries hardware-derived
`MAYA_DS4_HELPER_GB`/`MAYA_DS4_WARM_CAP_GB`, exactness opt-ins removed from the
example config).

## 0. Host prerequisites

- Linux with ROCm 7.2.x (`MAYA_HIP_ALLOW_ROCM6=1` only if stuck on ROCm 6; the
  fused int8 prefill needs the MMQ path, see `docs/AMD_MAYA.md`).
- eGPU enumeration: `rocminfo | grep gfx` must list both `gfx1151` and
  `gfx1201`; the R9700 must NOT be first in `HIP_VISIBLE_DEVICES` order unless
  intended (setup order = lead card first; helper layout assumes it).
- OCuLink link health: `sudo lspci -vvv | grep -A4 LnkSta` for the R9700:
  expect `Speed 16GT/s, Width x4` (PCIe 4.0 x4, ~6.5-7 GB/s practical).
  A fallback to x1/x2 or 8GT/s invalidates every transfer number below.
- `rocm-bandwidth-test` available (ROCm examples) for the raw PCIe figure.
- Swap off during all timed runs (mid-decode swap faults present as a hard
  drop to ~7 tok/s): `sudo swapoff -a` (and keep zram off), restore after.

## 1. Build both trees

From the repo root of each tree (adjust `/opt/rocm` and the llama.cpp path):

```sh
cmake -S . -B build-hip -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
  -DMAYA_ENABLE_HIP=ON -DMAYA_ENABLE_CUDA=OFF \
  -DMAYA_PREFILL_MMQ=ON -DMAYA_NATIVE_EXPERTS=ON \
  -DMAYA_GGML_DIR=<path>/third_party/llama.cpp \
  '-DCMAKE_HIP_ARCHITECTURES=gfx1151;gfx1201'
cmake --build build-hip -j "$(nproc)"
```

Build the test/bench targets as well (or `-DMAYA_BUILD_TESTS=ON`). A build
error in `ds4_kernels.cu` / `ds4_pcie.cuh` at B is the first guard defect
signal; both trees must compile warning-clean on the same toolchain.

## 2. On-device kernel checks (B, then A for anything that differs)

`docs/AMD_EXPERT_KERNELS.md` §Reproduce, run from the repo root:

```sh
export LD_LIBRARY_PATH=/opt/rocm/lib
build-hip/hip_expert_kernel_bench --parity-only --sweep   # bit-identity, types 16/18/22
build-hip/hip_expert_kernel_bench                          # GB/s vs dispatch
build-hip/hip_expert_kernel_bench --shared
build-hip/glm_ffn_parity  --selftest
build-hip/glm_layer_parity --selftest
build-hip/glm_model_test  --selftest
build-hip/iq1_s_parity
build-hip/hip_intrinsics
LD_LIBRARY_PATH=/opt/rocm/lib ctest --test-dir build-hip --output-on-failure \
  --timeout 60 -R '^(glm_(hc|kda|ffn|dsa|layer)_parity|glm_model_test|hip_intrinsics|hip_(glm_handoff|glm_prefill_attention|handoff|device_selftest|prefill_mmq_parity|expert_cache_staging)|iq1_s_parity)$'
MAYA_GLM_HC2=1 build-hip/glm_hc_parity --selftest
MAYA_GLM_HC1=1 build-hip/glm_hc_parity --selftest
```

Pass: every parity comparison byte-identical q8_1 / bit-identical FP32 (max
abs error and relative L2 both zero). These are the checks that catch a wrong
`__gfx1201__` guard routing RDNA4 to a wave32 kernel shape.

`hip_glm_handoff` + `hip_(device_selftest|prefill_mmq_parity|expert_cache_staging)`
with both GPUs visible exercise the P2P / device-context paths in
`glm_window.cu` / `glm_model.cu`; run once per-GPU alone and once with both:

```sh
HIP_VISIBLE_DEVICES=0,1 LD_LIBRARY_PATH=/opt/rocm/lib \
  ctest --test-dir build-hip --output-on-failure --timeout 120 \
  -R '^hip_(glm_handoff|handoff|device_selftest|expert_cache_staging)$'
```

## 3. Model setup for the target layout

```sh
./kestrel.sh --setup --model DeepSeek-V4.1-Flash-1017 --ds4-quant exl3-2.25 \
  --gpus <R9700>,<8060S>          # lead card first (there is no --exl3 flag: the quant
                                  # is --ds4-quant, the model name is the release name)
```

The B-tree setup must write (check `maya-ds4.json` afterwards):

- args `"--tp", "1"` and `"--threads", "on"` (helper layout, not `--tp 2`);
- env `MAYA_DS4_HELPER=<the APU's visible index>` - 0 when `rocm-smi`/HIP
  numbers the 8060S first, 1 with the R9700 first (compare with `"gpu"`:
  the helper index is its position in that list, the engine's `DS4_HELPER`
  counts visible devices the same way). The engine's start log must name the
  APU (gfx1151) as the helper, never the R9700;
- env `MAYA_DS4_HELPER_GB=<n>` and `MAYA_DS4_WARM_CAP_GB=<m>`, both present
  (the engine's `helper_parse` refuses a helper without them), derived from
  this PC: with the default kernel GTT cap (~half of RAM) expect about
  `n = usable - min(14, usable/8)`, `m = min(14, usable/8)` where usable =
  `min(RAM - max(8, RAM/10), ttm.pages_limit)`; with `ttm.pages_limit` raised
  to the 128 GB reference figure expect ~`n=98, m=14`. The engine must accept
  the values at start (pool line in the log) and `n + m` must not exceed the
  driver's GPU memory cap;
- env `MAYA_DS4_HELPER_EXL3=1`, `MAYA_DS4_AHEAD_EXL3=1`, `EXL3_WMMA=1`;
- env `MAYA_VRAM_RESERVE_SETUP_MB=3072` (discrete lead present - NOT 1024);
- nowhere in the config: `EXL3_WMMA_GFX12`, `KESTREL_DS4_RESIDENT_TOPK`,
  `DS4_INDEX_TC_GFX12`, `DS4_PROMPT_LIGHT`, `DS4_PROMPT_LIGHT_FILES` (all opt-in
  only now):

```sh
python3 - <<'EOF'
import json, os
cfg = json.load(open(os.environ.get("DS4_CFG", "maya-ds4.json")))
env = cfg["env"] if "env" in cfg else {}
for banned in ("EXL3_WMMA_GFX12", "RESIDENT_TOPK", "INDEX_TC_GFX12", "PROMPT_LIGHT"):
    assert not [k for k in env if banned in k], banned
print("env clean; helper:", {k: v for k, v in env.items() if "HELPER" in k or "WARM" in k})
EOF
```

Also verify the topology-change path (pass-2 finding S1): rerun
`./kestrel.sh --setup --gpu <R9700>` (one GPU) over the helper config, then start
the engine. Expected: no `MAYA_DS4_HELPER*` lines left in `"env"` and the
engine starts. A startup abort naming `DS4_HELPER` is finding S1 (a leftover
`MAYA_DS4_HELPER_GB` without `MAYA_DS4_HELPER`); record it, then restore the
helper config (`--gpus <R9700>,<8060S>`).

Same checks for `examples/kestrel-ds4-r9700-8060s.json` (hand-maintained).
A-Python sanity (no GPU needed): `python3 -m unittest tools.test_maya_hip
tools.test_setup_ds4 tools.test_r9700_strix_regressions` must pass on the
Linux box exactly as on macOS.

## 4. Numerical quality (greedy token identity)

Use the repo's own harness; the machine captures its own golden set (it is
never shipped):

```sh
# A: reference answers (also becomes the go-forward set for this PC)
python3 tools/maya_golden.py --config maya-ds4.json --capture
# B: must replay token-for-token
python3 tools/maya_golden.py --config maya-ds4.json --check
```

Repeat for the GLM config if that model is installed. Expectations:

- `--check` exit 0 = decode answers bit-identical A vs B. Any diff names the
  request and token; a diff on B alone is a regression.
- Fused prefill on RDNA 4 is now **opt-in**: at B, `fused_on()` defaults ON for
  gfx1151 only (`src/ds4/ds4_iq.cu:3051-3071`), so the plain `--check` above
  runs the FP16 tiles on the R9700 and MUST be bit-identical with A. The
  fused int8 path on gfx1201 is measured as a separate opt-in experiment with
  the same build, env only:

  ```sh
  MAYA_DS4_PREFILL_FUSED=1 python3 tools/maya_golden.py --config maya-ds4.json --check   # vs the default capture
  ```

  A difference there is NOT a bug (int8-quantised prompt experts, same
  tradeoff already accepted on gfx1151) but it IS a quality delta the user
  must knowingly accept before turning it on in a config: record the
  first-diff token count per request and grade answer quality manually on
  3 prompts. Until then the default stays FP16 and §5 prompt numbers are
  taken with the default (FUSED unset on the R9700 path).
- Speculative decode stays exact (`--dspark on` with bit-level acceptance per
  `docs/KESTREL_LINUX_AMD.md`); read `dspark` accept rates from the engine log
  - a collapsed accept rate means a quality-visible defect even with
  identical final tokens.
- Full-expert quality: since `KESTREL_DS4_RESIDENT_TOPK` is removed at B, B's
  capture IS the full-quality reference; if A ran with `RESIDENT_TOPK=3`,
  expect A-vs-B differences *in B's favour* and re-capture at B.

## 5. Performance: before/after benchmark

The built-in A/B runner alternates the two builds on identical model files,
config and learned files, exactness first, then speed:

```sh
python3 maya.py --bench --compare ae5eb3c5 --bench-rounds 3   # a git ref (needs .git), or
python3 maya.py --bench --compare ~/kestrel-A --bench-rounds 3  # a built Kestrel folder
# result line -> maya-bench.txt: decode tok/s (3 questions), prompt tok/s @2k and @8k
```

Record per run, alongside the bench output (log lines the engine prints):

| Metric | Source |
| --- | --- |
| decode tok/s, prompt tok/s 2k/8k | `maya-bench.txt` result line |
| prompt speed at long context | server request at 32k+ prompt; `glm stat:`/`ds4:` prefill lines in engine log |
| VRAM per GPU during run | `watch -n5 rocm-smi --showmeminfo vram --csv >> mem-A.csv` |
| APU RAM pool + headroom | engine log expert-pool line (`glm fast:` / `ds4:` pool sizes), `MemAvailable` |
| OCuLink raw bandwidth | `rocm-bandwidth-test` (host<->R9700) before the engine starts |
| OCuLink weight traffic | cold-start `--mmap-experts` load time A vs B; log `expert pool` timing |
| helper behaviour | `DS4_PROF=1` engine stderr: `helper per window ... waiting for the request X ms`, `helper_held`, `helper_fb`, `helper_dead` |
| fallback health | zero `helper_dead=1`, zero `helper_fb` growth during the run |

Procedure per build: one `--bench --compare` pass (alternating, rounds>=2) for
the speed table, then one long-prompt + one 8k-decode manual run with
`DS4_PROF=1`, `rocm-smi` sampling, and `dmesg -w` watching for amdgpu page
faults. Compare:

- decode tok/s: B >= A (helper layout should raise it; `DS4_PROMPT_LIGHT` is
  no longer shipped by default, so enable it as an explicit opt-in row if its
  speed is to be measured at all).
- prompt tok/s: B >= A on gfx1201 with the FP16 default; the fused-ON
  opt-in gets its own row, clearly marked non-default.
- cold load time: B <= A (EXL3 ahead-read); a big increase means the OCuLink
  pull path regressed (check `pull_clock` guard). Light-prompt-files is
  opt-in only, off for these numbers.
- VRAM: R9700 free >= 3072 MiB still held after pool fill (reserve fix).
- swap faults / `helper_dead`: zero, else the config change is unsafe.

## 6. Stability

- 39+ back-to-back requests (1.8-4K prompts) as in `docs/AMD_MAYA.md` §Two
  GPUs, on the B helper layout; zero errors, no growing `helper_fb`.
- Repeated start/stop: `free_p2p_buf`/pool teardown must not leak -
  `rocm-smi` used VRAM after engine exit returns to baseline each cycle
  (3 cycles). The teardown drains every peer reader
  (`cudaSetDevice(dst); cudaDeviceSynchronize()` per non-empty `[src][dst]`
  slot, then `dev`) - watch for a teardown HANG or `amdgpu` reset in `dmesg`
  during these cycles, and run the GLM split-window config with `MAYA_GLM_P2P=1`
  too (it owns the p2p slot table), including a stop while a window is in
  flight.
- Teardown residual: leak or intended quarantine? The slot table is
  fail-closed - if selecting or syncing a peer device fails it quarantines
  that `[src][dst]` slot and keeps the buffer rather than risk freeing memory
  a peer may still be reading (`include/maya/core/glm_p2p_slots.hpp`,
  `free_owned()` / `drain_and_free_locked()`). Read the log first:
  - no `glm_window: p2p ... failed` line -> used VRAM must return to the
    per-cycle baseline exactly; anything left is a real leak (defect).
  - a `glm_window: p2p ... failed` line -> a residual of exactly
    `kPipeSlots x hc x n_embd x 4` bytes (~2 MiB per pair at hc=4, n_embd=4096)
    per named pair is the intended bounded outcome, NOT a leak. Record the pair
    and the failing op; it is a driver/topology finding, not a teardown defect.
  A residual that grows cycle over cycle, or one with no matching p2p failure
  line, is a defect either way.
- Interrupt mid-request (SIGINT) with a live helper: no wedge, GPU recovers.

## 7. Go/no-go table (fill in, attach to the report)

| Check | A | B | Pass |
| --- | --- | --- | --- |
| build clean (both archs) | | | |
| ctest GPU set + parity sweep bit-identical | | | |
| handoff/selftest 1-GPU and 2-GPU | | | |
| setup config emits tp1/helper-index/derived GB+warm/reserve 3072 | n/a | | |
| no RESIDENT_TOPK / INDEX_TC / PROMPT_LIGHT in config or example | n/a | | |
| topology-change: helper->single leaves no HELPER env, engine starts (S1) | n/a | | |
| golden tokens A==B (dspark exact, FP16 prefill default) | | | |
| fused-prefill opt-in ON-vs-OFF token delta documented | n/a | | |
| decode tok/s B>=A | | | |
| prompt tok/s B>=A (FP16 default) | | | |
| cold load B<=A | | | |
| helper_fb/helper_dead zero | n/a | | |
| stability 39 requests + teardown leaks + P2P teardown hang check | | | |
