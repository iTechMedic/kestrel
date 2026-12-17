# Hardware test runbook — Strix Halo 8060S + R9700 (OCuLink)

Copy-paste stages for the physical ROCm host. Criteria and rationale live in
`docs/VALIDATION_ROCM_STRIX_R9700.md` (referred to below as "the procedure"); this file only fixes the
exact commands against the repo's real entry points (`maya.py` / `kestrel.sh`, CMake, `tools/`).

Build A = baseline `ae5eb3c5` (Kestrel 0.2.4, == current `HEAD`).
Build B = the patched working tree (the corrective work, P2P slot table, opt-in defaults).
Nothing here is committed: A comes from `git archive HEAD`, B from the working tree.

Run every stage in order. A stage that cannot run (missing model, missing second GPU) is recorded as
`not executed` in the procedure's §7 table, never as a pass.

---

## 0. Transfer the working tree (macOS source host)

Both trees are produced from the repo root; the commands were verified here (A: 2778 entries,
B: 2623 files, 43 MB each, no `.venv`/`__pycache__`/`.git`/AppleDouble entries).

```sh
cd "Library/Mobile Documents/com~apple~CloudDocs/Coding Projects/kestrel"   # repo root
git rev-parse HEAD                          # expect ae5eb3c56372bc626a6b938d56a1e58c6e89e735

# A: pristine baseline, exactly HEAD
git archive --format=tar HEAD | gzip > /tmp/kestrel-A.tgz

# B: working tree INCLUDING the new untracked implementation/test files
COPYFILE_DISABLE=1 git ls-files -co --exclude-standard -z \
  | tar --null -T - -czf /tmp/kestrel-B.tgz

# sanity: the new files really are inside B
tar -tzf /tmp/kestrel-B.tgz | grep -E "glm_p2p_slots|test_r9700_strix_regressions|HARDWARE_TEST_RUNBOOK"

scp /tmp/kestrel-A.tgz /tmp/kestrel-B.tgz <user>@<strix>:~/
```

Optional provenance bundle (84 MB, lets the host re-run `git diff ae5eb3c5`):
`tar czf /tmp/kestrel-git.tgz .git && scp /tmp/kestrel-git.tgz <user>@<strix>:~/`

Iterate on later edits with one incremental sync instead of a new tar:

```sh
rsync -a --files-from=<(git ls-files -co --exclude-standard) ./ <user>@<strix>:~/kestrel-B/
```

On the Linux host:

```sh
mkdir -p ~/kestrel-A ~/kestrel-B
tar -xzf ~/kestrel-A.tgz -C ~/kestrel-A
tar -xzf ~/kestrel-B.tgz -C ~/kestrel-B
cd ~/kestrel-B && git status 2>/dev/null || echo "no .git (expected unless kestrel-git.tgz was copied)"
# maya.py imports jinja2, and the host's system python has none: an interpreter of our own, so a test-only
# dependency never touches the box's system python or anything production runs on
python3 -m venv ~/venvs/kestrel-test && ~/venvs/kestrel-test/bin/pip install jinja2
~/venvs/kestrel-test/bin/python -m unittest tools.test_r9700_strix_regressions   # 16 tests, must pass before any build
```

Model files are not transferred: the setup downloads them (stage 6), and `--llama-dir` /
`-DMAYA_GGML_DIR` point at a local llama.cpp checkout if the box has one (otherwise CMake fetches the
pinned commit and the box needs network).

---

## Stage 1 — ROCm devices, link health, peer access

```sh
rocminfo | grep -E "gfx(1151|1201)"                       # both architectures present
rocm-smi --showid --showmeminfo vram --csv                # device order + 32 GB on the R9700
rocm-smi --showtopo                                       # the two cards' link type (expect PHB/PXB over OCuLink)
sudo lspci -vvv | grep -A4 LnkSta | grep -i "16GT/s"      # R9700 at PCIe 4.0 x4; x1/x2 or 8GT/s stops stage 8
rocm-bandwidth-test                                       # raw host<->R9700 figure (expect ~6.5-7 GB/s)
sudo dmesg | grep -iE "amdgpu.*(reset|page fault|gpu hang)" | tail   # clean baseline, no pre-existing faults
sudo swapoff -a                                            # off for every timed stage (see procedure §0)
```

Pass: both archs visible, link at `16GT/s Width x4`, bandwidth ≈ 6.5-7 GB/s, no amdgpu faults before the
engine runs. Peer access itself is proven in stage 3 by `hip_glm_handoff` / `hip_handoff` (the engine
enables it in `enable_peer_cached()`, `src/core/glm_window.cu:126`, and logs
`glm_window: p2p ... failed` on any refusal).

## Stage 2 — dual-architecture compilation (B first, then A)

```sh
export LD_LIBRARY_PATH=/opt/rocm/lib
for T in ~/kestrel-B ~/kestrel-A; do
  cmake -S "$T" -B "$T/build-hip" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH=/opt/rocm \
    -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
    -DMAYA_ENABLE_HIP=ON -DMAYA_ENABLE_CUDA=OFF \
    -DMAYA_PREFILL_MMQ=ON -DMAYA_NATIVE_EXPERTS=ON \
    -DMAYA_BUILD_TESTS=ON -DMAYA_WERROR=ON \
    '-DCMAKE_HIP_ARCHITECTURES=gfx1151;gfx1201'
  cmake --build "$T/build-hip" -j"$(nproc)" 2>&1 | tee "$T/build.log"
done
grep -iE "error|warning" ~/kestrel-B/build.log | head      # expect empty
```

Notes: `MAYA_PREFILL_MMQ=ON` is mandatory for a HIP build (CMake aborts without it,
`CMakeLists.txt:76`); `MAYA_BUILD_TESTS` defaults ON only when `tests/CMakeLists.txt` and `bench/micro`
exist, so pass it explicitly; a local llama.cpp adds `-DMAYA_GGML_DIR=<path>`.

Pass: both trees build warning-clean with the same toolchain. A compile error in
`src/ds4/ds4_kernels.cu` / `src/ds4/ds4_pcie.cuh` / `src/core/glm_window.cu` at B is a guard defect —
stop, capture the error, do not continue.

## Stage 3 — CTest

```sh
cd ~/kestrel-B
LD_LIBRARY_PATH=/opt/rocm/lib ctest --test-dir build-hip --output-on-failure --timeout 600 \
  | tee ctest-B.txt
# the host-only P2P slot-table suite (no GPU needed; it must pass everywhere)
LD_LIBRARY_PATH=/opt/rocm/lib ctest --test-dir build-hip -R '^glm_p2p_slots_test$' --output-on-failure
# the on-device parity / device-context subset (procedure §2)
LD_LIBRARY_PATH=/opt/rocm/lib ctest --test-dir build-hip --output-on-failure --timeout 120 \
  -R '^(glm_(hc|kda|ffn|dsa|layer)_parity|glm_model_test|hip_intrinsics|hip_(glm_handoff|glm_prefill_attention|handoff|device_selftest|prefill_mmq_parity|prefill_fused_parity|expert_cache_staging|expert_kernel_parity)|iq1_s_parity)$'
# peer access / device-context paths, once per GPU alone and once with both
for V in 0 1 0,1; do
  echo "== HIP_VISIBLE_DEVICES=$V"
  HIP_VISIBLE_DEVICES=$V LD_LIBRARY_PATH=/opt/rocm/lib \
    ctest --test-dir build-hip --output-on-failure --timeout 120 \
    -R '^hip_(glm_handoff|handoff|device_selftest|expert_cache_staging)$'
done
# expert kernel bit-identity sweep (docs/AMD_EXPERT_KERNELS.md §Reproduce)
build-hip/hip_expert_kernel_bench --parity-only --sweep
build-hip/hip_expert_kernel_bench
MAYA_GLM_HC2=1 build-hip/glm_hc_parity --selftest
MAYA_GLM_HC1=1 build-hip/glm_hc_parity --selftest
```

Repeat the ctest subset at A and diff the two failing sets; only the same environment-dependent
exclusions may differ. Pass: every parity comparison byte-identical q8_1 / bit-identical FP32.

## Stage 4 — P2P-disabled smoke (reference behaviour)

`MAYA_GLM_P2P` gates the split-window peer copies (`src/core/glm_window.cu:90-96`); unset or `0` = pinned
host staging. Stages 4 and 5 must use the same GLM config that splits layers across both GPUs.

**Precondition, or stage 5 tests nothing.** Both peer call sites (`glm_window.cu:1504` `win_run`,
`:1772` `win_pipe_part`) live on the split's *pipelined* window, and that needs a DFlash drafter
(`dflash > 0`, `src/core/glm_model.cu:1724`) and `dflash_pipelined()` to hold
(`include/maya/core/glm_dflash.hpp:30`): false with one part, false for a model without
hyper-connections, and with **two** GPUs false unless `MAYA_GLM_WIN_PIPE=1` (it defaults on from
three parts up). A pack set up with the default MTP drafter therefore never reaches
`enable_peer_cached()`, and a stage-5 run then "passes" while `MAYA_GLM_P2P` changes nothing at all.
Set up with `--dflash` and export `MAYA_GLM_WIN_PIPE=1` for both stages 4 and 5 (stage 4 must keep
the same window pipeline, with staging as its transport), and confirm the path is live before
trusting any parity result:

```sh
python3 maya.py --config maya.json --bench 2>&1 | grep -E "pcie [0-9.]+ GB \(ram"
```

With the peer transport engaged the hop bytes must stop being accounted as `ram`; if they keep
going through `ram`, the flag is inert for that run and stage 5 measures nothing.

```sh
cd ~/kestrel-B
./kestrel.sh --setup --model glm-maya-s --gpus <R9700>,<8060S> --no-start   # lead card first
export MAYA_GLM_P2P=0
python3 maya.py --config maya.json --bench --bench-smoke 2>&1 | tee smoke-p2p-off.log
DS4_PROF=1 python3 maya.py --config maya.json --bench 2>&1 | tee bench-p2p-off.log
grep -ciE "glm window: p2p|peer access|CUDA error|hipError" smoke-p2p-off.log   # expect 0
```

Then capture the reference answers with the host-staging transport:

```sh
python3 tools/maya_golden.py --config maya.json --capture
```

Pass: clean run, no P2P error lines, golden set captured. If this fails, nothing downstream is
meaningful — the P2P work is not the suspect, the base split is.

## Stage 5 — P2P-enabled parity + stress

**Result on rig-01 (8060S + R9700, OCuLink x4): this stage FAILS.** With the peer branch reached
the generations turn into repetition garbage, while the staged arm on the same pipelined window
answers correctly - different answers than `MAYA_GLM_P2P=0`, different from one run to the next, with
no HIP error and no kernel fault. `MAYA_GLM_P2P=1` on AMD is broken until
`docs/hardware-validation/PEER_PATH_DEFECT.md` is resolved. Judge this stage by **answer coherence
against the staged arm**, never by the peer counters alone: a run where the flag is inert also
"passes" on counters.

```sh
cd ~/kestrel-B
export MAYA_GLM_P2P=1
# 5a. numerical parity against the stage-4 capture (bit-identical expected)
python3 tools/maya_golden.py --config maya.json --check 2>&1 | tee p2p-parity.log
# 5b. 39+ back-to-back requests (docs/AMD_MAYA.md §Two GPUs) with the engine up
dmesg -w > /tmp/dmesg-p2p.log &                      # in another terminal, or: (dmesg -w &) 
python3 maya.py --config maya.json --bench 2>&1 | tee bench-p2p-on.log
grep -c "glm_window: p2p" bench-p2p-on.log           # expect 0; a non-zero count names the failing op
grep -E "pcie [0-9.]+ GB \(ram" bench-p2p-on.log     # the positive control: the hop must not stay on ram
grep -iE "amdgpu.*(reset|page fault|hang)" /tmp/dmesg-p2p.log
```

5c. teardown / leak cycles (procedure §6, read the quarantine rule first):

```sh
rocm-smi --showmeminfo vram --csv > vram-idle.csv     # per-cycle baseline
for i in 1 2 3; do
  MAYA_GLM_P2P=1 python3 maya.py --config maya.json & sleep 45
  kill -INT %1; wait
  sleep 10; rocm-smi --showmeminfo vram --csv >> vram-after.csv
done
grep -c "glm_window: p2p" bench-p2p-on.log
```

Pass: `--check` exit 0; zero `glm_window: p2p` lines; no amdgpu reset; VRAM returns to the idle baseline
every cycle. A residual **with** a `glm_window: p2p ... failed` line and a size of
`kPipeSlots x hc x n_embd x 4` B (~2 MiB per named pair) is the intended fail-closed quarantine —
record the pair and the op, it is not a leak (procedure §6). A growing residual, or one with no p2p
failure line, is a defect: stop and capture `dmesg`, the log, and the cycle numbers.

5d. interrupt mid-window: start a long generation, `kill -INT` while it decodes, confirm the process
exits, the GPU returns to idle and a following run reproduces the same tokens.

## Stage 6 — DS4 helper layout

```sh
cd ~/kestrel-B
./kestrel.sh --setup --model DeepSeek-V4.1-Flash-1017 --ds4-quant exl3-2.25 \
             --gpus <R9700>,<8060S> --no-start          # lead card first, helper = the APU
python3 - <<'EOF'
import json, os
cfg = json.load(open(os.environ.get("DS4_CFG", "maya-ds4.json")))
env, args = cfg.get("env", {}), cfg.get("args", [])
assert args[args.index("--tp") + 1] == "1", "helper layout must keep --tp 1"
want = {"MAYA_DS4_HELPER", "MAYA_DS4_HELPER_GB", "MAYA_DS4_WARM_CAP_GB",
        "MAYA_DS4_HELPER_EXL3", "MAYA_DS4_AHEAD_EXL3", "EXL3_WMMA", "MAYA_VRAM_RESERVE_SETUP_MB"}
missing = want - set(env)
assert not missing, f"missing helper env: {sorted(missing)}"
assert env["MAYA_VRAM_RESERVE_SETUP_MB"] == "3072", env["MAYA_VRAM_RESERVE_SETUP_MB"]
n, m = int(env["MAYA_DS4_HELPER_GB"]), int(env["MAYA_DS4_WARM_CAP_GB"])
print("helper idx", env["MAYA_DS4_HELPER"], "pool", n, "warm", m, "n+m", n + m)
for banned in ("EXL3_WMMA_GFX12", "RESIDENT_TOPK", "INDEX_TC_GFX12", "PROMPT_LIGHT"):
    assert not [k for k in env if banned in k], banned
print("env clean")
EOF
```

Start it and read the engine's start log: it must name the **APU (gfx1151)** as the helper, never the
R9700, and accept the pool line without an abort (`helper_parse` refuses a helper whose `_GB` is missing).
`n + m` must not exceed the driver's GPU memory cap for this box (`docs/VALIDATION_ROCM_STRIX_R9700.md` §3
derives the expected ~`n=98, m=14` with `ttm.pages_limit` raised to the 128 GB figure).

Topology change (finding S1): rerun `./kestrel.sh --setup --gpu <R9700>` over the helper config, start the
engine — it must start with no `MAYA_DS4_HELPER*` key left in `"env"`. Record an abort naming
`DS4_HELPER`, then restore `--gpus <R9700>,<8060S>`.

Also run `examples/kestrel-ds4-r9700-8060s.json` (hand-maintained) with `exe`/paths adjusted, and the
GPU-free Python suites:

```sh
~/venvs/kestrel-test/bin/python -m unittest tools.test_maya_hip tools.test_setup_ds4 \
    tools.test_r9700_strix_regressions                                    # 187 + 16 tests, all green on rig-01
```

## Stage 7 — baseline A vs patched B numerical parity

Golden sets are per machine and never shipped, so A captures and B checks on the same box, same model
files, same config, same learned files.

```sh
cd ~/kestrel-A && MAYA_GLM_P2P=0 python3 tools/maya_golden.py --config maya-ds4.json --capture
cd ~/kestrel-B && MAYA_GLM_P2P=0 python3 tools/maya_golden.py --config maya-ds4.json --check
```

Pass: `--check` exit 0 — decode answers bit-identical A vs B. A diff names the request and the first
differing token; a diff on B alone is a regression (stop, keep both logs).

Opt-in experiments (each is a documented quality delta, never a default — record, do not adopt):

```sh
cd ~/kestrel-B
MAYA_DS4_PREFILL_FUSED=1 python3 tools/maya_golden.py --config maya-ds4.json --check  # int8 prompt experts
EXL3_WMMA_GFX12=1        python3 tools/maya_golden.py --config maya-ds4.json --check  # RDNA4 WMMA grouping
DS4_INDEX_TC_GFX12=1     python3 tools/maya_golden.py --config maya-ds4.json --check  # indexer on matrix cores
```

Also read the `dspark` accept rate from the engine log: identical final tokens with a collapsed accept
rate is still a quality-visible defect.

## Stage 8 — controlled performance benchmarking

Exactness (stage 7) before any speed number. `--compare` takes a folder whose engine is already built
(stage 2 built both), so no `.git` is needed on the host:

```sh
cd ~/kestrel-B
python3 maya.py --bench --compare ~/kestrel-A --bench-rounds 3 2>&1 | tee ab.log
cat maya-bench.txt            # decode tok/s (3 questions), prompt tok/s @2k and @8k
```

Sample alongside it (separate terminals):

```sh
watch -n5 rocm-smi --showmeminfo vram --csv >> mem.csv
DS4_PROF=1 python3 maya.py --config maya-ds4.json           # helper per-window ms, helper_held/_fb/_dead
```

Cold-load figure: time `--mmap-experts` load A vs B from the engine log's expert-pool line.
If a GPU lock blocks the bench and you hold it deliberately: add `--bench-lock-ok`.

Pass criteria (procedure §5): decode tok/s B ≥ A, prompt tok/s B ≥ A on gfx1201 with the FP16 default,
cold load B ≤ A, R9700 free ≥ 3072 MiB after pool fill, zero `helper_dead=1` and no growing `helper_fb`.
Opt-in flags get their own rows marked non-default; `DS4_PROMPT_LIGHT*` and `KESTREL_DS4_RESIDENT_TOPK`
are quality-affecting and are measured only if explicitly requested.

## 9. Record

Fill the go/no-go table in procedure §7 from stages 1-8, attach `ctest-B.txt`, `ab.log`,
`maya-bench.txt`, `p2p-parity.log`, `vram-*.csv`, `/tmp/dmesg-p2p.log`, and state which rows were
`not executed` and why. No performance or numerical-equivalence claim is valid before this table exists.
