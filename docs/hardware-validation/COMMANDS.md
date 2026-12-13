# Commands executed — hardware validation on rig-01

Every command run against the target, in order. `H` = host (`ssh rig-01 '<cmd>'`), `M` = macOS source host.
Artifacts land in `~/khval/{A,B,hip-A,hip-B,cfg,logs}` and `/tmp/khv/` on the target; nothing outside those
paths was written, and `sudo` was never used.

## Phase 1 — environment discovery (read-only)

```
M  awk '/^[Hh]ost /' ~/.ssh/config                                   # find the host aliases
M  awk … ~/.ssh/config                                               # host blocks only; no key material read
H  hostname; uname -sr; os-release; rocminfo | grep archs; ls /opt/rocm*; command -v hipcc clang++ cmake ninja g++
H  uptime; nproc; free -g; df -h / /home /tmp; swapon --show; ps -eo … ; ss -ltnp
H  rocminfo | grep -E "Name|Marketing Name|…"
H  cat /sys/class/drm/card[0-9]/device/{vendor,device,mem_info_vram_total}
H  for d in /sys/bus/pci/devices/*; do [ $vendor = 0x1002 ] && echo speed/width; done
H  cat /proc/cmdline; lsmod | grep amdgpu
H  rpm -qa | grep rocm; rpm -q rocm-hip-devel …; hipconfig --version; hipconfig --hipclangpath
H  ls -la /opt | grep rocm; ls /opt/rocm-10.1/bin; ls /usr/lib64/rocm/*
H  for d in /sys/bus/pci/devices/*; do realpath $d; done             # GPU → bridge chain
H  lspci -nn -s 67:; lspci -nn -s c0:; lspci -nn | grep -E "^65:|^66:"
H  cat /proc/sys/kernel/dmesg_restrict; dmesg | tail                 # → blocked
H  journalctl -k -n 2 --no-pager -o cat                              # → works, used for fault watch
H  command -v rocm-smi rocminfo rocm-bandwidth-test hipcc hipconfig  # → rocm-smi, bandwidth-test absent
H  /usr/bin/hipcc -x hip --offload-arch=gfx1151 --offload-arch=gfx1201 -O2 /tmp/khv/p2p_probe.cpp \
      -L/usr/lib64/rocm/lib -lamdhip64 -o /tmp/khv/p2p_probe && /tmp/khv/p2p_probe
H  ls -l /usr/lib64/libamdhip64*; /usr/lib64/rocm/llvm/bin/clang++ --version; /opt/rocm-10.1/llvm/bin/clang++ --version
H  cat ~/kestrel-build-125x.sh                                       # the host's own current build recipe
H  grep CMAKE_HIP_COMPILER|CMAKE_HIP_ARCHITECTURES|MAYA_* ~/kestrel/build-hip/CMakeCache.txt
H  ldd ~/kestrel/build-hip/maya | grep -E "hip|rocblas"
H  ls ~/models; ls -d ~/Maya-data/*/*; du -sh ~/*
H  python3 - <<PY … read ~/kestrel/*.json for gpu / MAYA_GLM_* / MAYA_DS4_HELPER keys
H  timeout 30 ~/kestrel/build-hip/maya --help > engine-help-baseline.txt
H  cat /sys/class/drm/card*/device/hwmon/hwmon*/…                     # power/temperature sensors
```

## Phase 2 — transfer

```
M  git archive --format=tar HEAD | gzip -n > /tmp/kestrel-A.tgz                     # A = ae5eb3c5
M  COPYFILE_DISABLE=1 git ls-files -co --exclude-standard -z | tar --null -T - -czf /tmp/kestrel-B.tgz
M  shasum -a 256 /tmp/kestrel-A.tgz /tmp/kestrel-B.tgz
M  scp /tmp/kestrel-A.tgz /tmp/kestrel-B.tgz rig-01:/tmp/khv/
H  sha256sum /tmp/khv/*.tgz                                        # matched the source host exactly
H  mkdir -p ~/khval/A ~/khval/B; tar -xzf … -C ~/khval/A; tar -xzf … -C ~/khval/B
H  git -C ~/kestrel status --porcelain | grep -v '^??' | wc -l     # 0 → prod checkout is pristine
H  cd ~/khval/A; for f in $(find . -type f); do cmp -s $f ~/kestrel/$f || echo DIFF $f; done   # zero diffs
```

## Phase 3 — build and CTest

```
H  sh /tmp/khv/khv-build-both.sh          # pass 1: /opt/rocm-10.1 clang + distro hip headers → FAILED
                                          # /usr/include/hip/amd_detail/amd_hip_bf16.h:1671 __ocml_exp10_f32
H  pkill -u operator -f "khval/build-A"      # stop the doomed pass (own processes only)
H  rm -rf ~/khval/build-A ~/khval/build-B
H  sh /tmp/khv/khv-build-both2.sh         # pass 2: distro pair, -j16 each, cfg exit 0 for both
      cmake -S ~/khval/{B,A} -B ~/khval/hip-{B,A} -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_HIP_COMPILER=/usr/lib64/rocm/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/usr \
        -DMAYA_ENABLE_HIP=ON -DMAYA_ENABLE_CUDA=OFF -DMAYA_PREFILL_MMQ=ON -DMAYA_NATIVE_EXPERTS=ON \
        -DMAYA_BUILD_TESTS=ON -DMAYA_WERROR=OFF -DMAYA_GGML_DIR=$HOME/kestrel/third_party/llama.cpp \
        '-DCMAKE_HIP_ARCHITECTURES=gfx1151;gfx1201'
H  pkill -u operator -x gmake                # after finding the pre-existing test_backend.cpp defect
H  sh /tmp/khv/khv-build-3.sh             # pass 3: same cache, cmake --build -j16 -- -k
H  grep -E '\*\*\* \[|error:' ~/khval/build3-{B,A}.log | sort -u   # identical single failure in both
H  ls -l ~/khval/hip-B/maya ~/khval/hip-B/maya-ds4 ~/khval/hip-A/maya ~/khval/hip-A/maya-ds4
H  cd ~/khval/hip-B && ./glm_p2p_slots_test                         # 10/10 on Linux
H  sh /tmp/khv/khv-ctest.sh                                        # subsets, per-GPU and both visible
      ctest --test-dir ~/khval/hip-{B,A} -R '^glm_p2p_slots_test$'
      ctest --test-dir ~/khval/hip-{B,A} -R '^(glm_(hc|kda|ffn|dsa|layer)_parity|glm_model_test|hip_intrinsics|iq1_s_parity)$'
      HIP_VISIBLE_DEVICES={0,1,0,1} ctest --test-dir ~/khval/hip-{B,A} \
          -R '^hip_(glm_handoff|handoff|device_selftest|expert_cache_staging)$'
H  ctest --test-dir ~/khval/hip-{B,A} --output-on-failure --timeout 600      # full suite, 419 tests
H  python3 -m unittest tools.test_r9700_strix_regressions -v        # 10/10 on Linux
H  python3 /tmp/khv-helper-check.py ~/khval/B                       # helper layout from real hardware
```

## Phase 4 — runtime (drivers `/tmp/khv/khv.py`, `/tmp/khv/khv-ab.py`)

```
M  /usr/bin/hipcc -shared -fPIC khv-p2p-shim.c -o p2p-shim.so       # counts hipMemcpyPeer[Async]/hipMemcpy[Async]
H  LD_PRELOAD=/tmp/khv/p2p-shim.so /tmp/khv/p2p_probe | grep TOTAL  # interposition verified
H  python3 /tmp/khv.py cfg --tag {p2p0-off,p2p1-on,parityA,parityB,benchA,benchB,benchBp2p} \
      --exe ~/khval/hip-{B,A}/maya --p2p {0,1} --split 24 --preload /tmp/khv/p2p-shim.so
H  python3 /tmp/khv.py run --tag p2p0 --cfg ~/khval/cfg/cfg-p2p0-off.json      # MAYA_GLM_P2P=0 arm
H  python3 /tmp/khv.py run --tag p2p1 --cfg ~/khval/cfg/cfg-p2p1-on.json       # MAYA_GLM_P2P=1 arm
H  python3 /tmp/khv-ab.py cmp --a run-p2p0.json --b run-p2p1.json              # transport equivalence
H  python3 /tmp/khv.py cycles --tag cyc --cfg cfg-p2p1-on.json --cycles 3      # teardown / quarantine
H  python3 /tmp/khv.py sigint --tag si --cfg cfg-p2p1-on.json                  # interrupt mid-generation
H  journalctl -k --since … | grep -iE 'amdgpu.*(reset|fault|hang|error)'        # fault watch per stage
```

## Phase 5/6 — parity and benchmark

```
H  python3 /tmp/khv.py run --tag parityA --cfg cfg-parityA.json     # baseline engine, host staging
H  python3 /tmp/khv.py run --tag parityB --cfg cfg-parityB.json     # patched engine, same prompts
H  python3 /tmp/khv-ab.py cmp --a run-parityA.json --b run-parityB.json
H  python3 /tmp/khv-ab.py bench --a cfg-benchA.json --b cfg-benchB.json --rounds 3
```

## Phase 7 — retrieval

```
M  scp -q 'rig-01:khval/logs/*' docs/hardware-validation/raw/
M  scp -q rig-01:khval/build3-{A,B}.log rig-01:khval/cfg2-{A,B}.log docs/hardware-validation/raw/
```

## Phase 3b — the production ROCm 10.1 toolchain

```
E  for T in B A; do cmake -S ~/khval/$T -B ~/khval/r101-$T -G Ninja -DCMAKE_BUILD_TYPE=Release \
       -DCMAKE_PREFIX_PATH=/opt/rocm-10.1 -DCMAKE_HIP_COMPILER=/opt/rocm-10.1/lib/llvm/bin/clang++ \
       -DMAYA_ENABLE_HIP=ON -DMAYA_BUILD_TESTS=ON -DCMAKE_HIP_ARCHITECTURES='gfx1151;gfx1201' \
     && ninja -C ~/khval/r101-$T -j14 > ~/khval/build-r101-$T.log 2>&1; done
E  ninja -C ~/khval/r101-B -j14 maya        # the default goal dies on the pre-existing getpid test
E  ninja -C ~/khval/r101-A -j14 maya
```

## Phase 4b — clean equivalence batch (no interposer)

```
E  bash /tmp/khv/khv-probe.sh                       # six arms: P2P 0/1 x2 clean, P2P=1 with shim, baseline P2P=1
E  python3 /tmp/khv/khv-parity.py ~/khval/probe compare \
       run-p-B0 run-p-B0r run-p-B1 run-p-B1r run-p-B1s
```

## Phase 4c — the peer path, which needs a DFlash drafter

```
E  curl -L --fail -o ~/khval/DFlash/<file>.part \
       https://huggingface.co/Anbeeld/GLM-5.3-Flash-DFlash2-GGUF/resolve/f3569acb7f9cee95e66d24442d75536eb00ab842/GLM-5.3-Flash-DFlash2-Q4_K_M.gguf
E  sha256sum ~/khval/DFlash/GLM-5.3-Flash-DFlash2-Q4_K_M.gguf   # f4158ffb…017c, 697017248 bytes, match
E  bash /tmp/khv/khv-dflash.sh                      # df0 staged, df1/df1r peer, dfs slot reuse, dfc teardown
E  bash /tmp/khv/khv-dfctl.sh                       # WIN_PIPE=0 control, and the same arms on pristine A
E  python3 /tmp/khv/khv-parity.py ~/khval/dflogs compare run-df0 run-df1
```

## Phase 6 — interconnect and quiet-box benchmark

```
E  /opt/rocm-10.1/bin/hipcc -O2 -o /tmp/khv/khv-peerprobe /tmp/khv/khv-peerprobe.cu
E  /tmp/khv/khv-peerprobe | tee ~/khval/peerprobe.txt          # run with no engine on either GPU
E  pgrep -a -f "maya --serve"                                   # must be empty before benchmarking
E  /tmp/khv/khv-bench-quiet.sh quiet 1024,8192,32768 3 256      # arms A, B, Bd, Bd_p2p
```

## Phase 6b — prompt throughput, power and thermal

```
E  PC=0 /tmp/khv/khv-bench-quiet.sh pf 1024,8192 1 64 A B     # arms A, B; one prefill probe per size
E  /usr/bin/python3 /tmp/khv/khv.py --tree ~/khval/B --out ~/khval/perf power \
     --tag power-Bd --cfg ~/khval/perf/cfg/cfg-Bd.json          # hwmon every 2 s across one 512-token answer
```

`PC=0` puts `--prompt-cache 0` in the generated config; it matters only for honesty about repeats,
because the engine caches a prompt's KV. TTFT is *not* a prefill measurement on this server (see
`PERFORMANCE_RESULTS.md`, "Prompt throughput"), which is why `bench` now takes one non-streaming
`max_tokens=1` request per size and reports `prefill_tok_s` from `usage.prompt_tokens / wall`.

## Phase 7b — the repository's own saved-answer test

```
E  bash /tmp/khv/khv-golden.sh                # maya_golden --capture in A, --check in B-with-A's-docs
```

Needs what an extracted source tree lacks: `build-hip/maya` (the path `exe_for_target` resolves for
HIP) as a symlink to the binary built for that tree, and `.venv` linked to the installed launcher's
venv, because `./maya.sh` re-execs into `$ROOT/.venv` and `serve.frontend` imports jinja2. The script
does both and says so; the golden sets go to `~/khval/golden/`, not into either tree.

Harness sources are kept in `tools/hardware-validation/` (`khv.py`, `khv-probe.sh`, `khv-df2.sh`,
`khv-df3.sh`, `khv-bench-quiet.sh`, `khv-peerprobe.cu`, `khv-parity.py`, `khv-golden.sh`,
`ds4-helper-check.py`); copy them to `/tmp/khv/` on the host. `E` = executed on rig-01,
`M` = executed from the mac.
