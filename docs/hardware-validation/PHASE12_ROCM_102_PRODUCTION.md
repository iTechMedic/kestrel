# Phase 12 — Kestrel 0.3.1 on native ROCm 10.2 (production, 2026-12-21)

Dated compatibility record. This says what was **validated**, on what, and what it does *not* claim.
It adds to the earlier records in this directory; it rewrites none of them.

## Result

Kestrel 0.3.1 (`kestrel-v0.3.1`) was installed on the reference rig, replacing 0.3.0, and then moved
from native ROCm 10.1 to **native ROCm 10.2**. Both steps were verified end to end on the same
production model: DeepSeek-V4.1-Flash-1214 Maya-XS (GGUF pack), context 262 144, DSpark drafting on,
Radeon AI PRO R9700 (`gfx1201`, 32 GB) as the layer card with a Radeon 8060S (`gfx1151`) as the helper.

| | ROCm 10.1 | ROCm 10.2 |
| --- | --- | --- |
| build | `/opt/rocm-10.1` (10.1.0, HIP 7.16) | an isolated user-space ROCm 10.2.0 tree (TheRock, HIP 7.17) |
| engines | all 8 targets built, 0 errors | all 8 targets built, 0 errors, separate out-of-tree build dir |
| inference, streaming, tool calls, reasoning closure, pictures | pass | pass |
| dashboard and API (`/`, `/health`, `/metrics`, `/props`, `/v1/models`) | healthy | healthy |
| GPU faults in the engine log | none | none |
| R9700 VRAM / 8060S GTT | 30 183 MiB / 89 336 MiB | 30 181 MiB / 89 334 MiB |
| rollback available | yes (10.1 build kept whole) | yes (config-only step back to 10.1) |

### Matched short runs (identical model, config and prompts; learned state isolated in every arm)

| Configuration | Prefill-1k (tok/s, 610-token prompt) | Decode-256 (tok/s) |
| --- | ---: | ---: |
| Kestrel 0.3.0 / ROCm 10.1 | 89.3 | 49.6 |
| Kestrel 0.3.1 / ROCm 10.1 | 88.4 | 50.6 |
| Kestrel 0.3.1 / ROCm 10.2 | 89.9 | 53.7 |

**These are individual short smoke measurements, not a benchmark**: one 610-token prefill and one
256-token decode per arm. The spread between two 10.2 runs of the same build (53.7 and 50.5 tok/s
decode, with draft acceptance 114/147 against 61/76) is larger than the difference between the arms,
so the honest reading is **no regression on any measured axis, possibly faster on 10.2** — not a
measured performance improvement, and nothing here generalises to other models, contexts or cards.
Two functional differences were visible in the before/after arms and are the 0.3.1 fixes they are:
0.3.0 ended a capped reasoning request with no answer, and answered HTTP 400 to a literal image
placeholder.

## What "native ROCm 10.2" means here

- The 10.2 used is a **user-space ROCm 10.2.0 tree from TheRock** (HIP 7.17.26434, its own LLVM/clang,
  hipBLASLt and rocBLAS with per-architecture kernel folders), owned by the user account and used as
  found. **It is not an AMD packaged install**: no `amdgpu-install`, no distribution package, nothing
  from AMD's repository was installed, replaced or removed.
- Nothing machine-wide was touched: no driver, kernel or firmware change, no reboot, no change under
  the system ROCm prefix, no symlink, no `ld.so.conf.d` entry, no global `LD_LIBRARY_PATH`.
- Runtime selection is **per model config** (`lib_dirs`, which the server turns into that engine's
  `LD_LIBRARY_PATH`). Several ROCm providers coexist on the host and each model keeps its own: the
  DeepSeek config selects the 10.2 tree, the GLM / Hy4 / Ling / MiniMax / Qwen4 configs still select
  ROCm 10.1, and one config still selects the distribution's own ROCm. Moving one model to 10.2 does
  not move the others, and no engine is assumed to share another's ROCm.
- Library purity was read from the running process, not assumed: `/proc/<pid>/maps` of the 10.2 engine
  maps its ROCm, HIP, HSA, BLAS and LLVM objects only from the 10.2 tree, and `ldd` under that
  `LD_LIBRARY_PATH` resolves nothing from the other providers.
- hipBLASLt and rocBLAS found their Tensile kernels for both architectures inside that tree with no
  `*_TENSILE_LIBPATH` override, so 0.3.1's discovery
  (`docs/RELEASE-NOTES-0.3.1.md`, the nested / multiarch library lookup) was exercised on a native
  install and not only in a container.
- The build used the same feature flags and the same `gfx1151;gfx1201` architecture set as the 10.1
  production build, with the compiler, `CMAKE_PREFIX_PATH` and `-isystem` includes taken from inside
  the 10.2 tree, in a separate build directory. The 10.1 build directory was not modified.

## Compatibility statement after this phase

| Configuration | Status |
| --- | --- |
| ROCm 10.1, native, R9700 + 8060S | **supported and validated** (0.3.0 and 0.3.1); kept as the tested fallback |
| ROCm 10.2, native, R9700 + 8060S, this user-space tree | **validated** for the shipped configuration above; now the primary DeepSeek development and testing target |
| ROCm 10.2 in the validated dev container | **validated** (unchanged; container resources untouched) |
| ROCm 10.2, native, other distributions or package layouts | **unverified** |
| ROCm 10.2, native, other GPU combinations | **unverified** |
| 256K context (262 144) | **experimental**, as before — see the caveat below |

## Limitations, stated plainly

1. **One host, one tree.** This validates *this* TheRock 10.2.0 user-space tree on *this* kernel and
   firmware. A distribution-packaged ROCm 10.2, AMD's repository packages, and any other GPU pairing
   are unverified. Nothing here says AMD's standard packages were used, and nothing here says every
   Kestrel engine on the rig moved to 10.2 — most did not.
2. **Speed figures are single short measurements** (see the caveat under the table). No long-context
   run was performed in this phase: the 262 144-token context was loaded and answered, which is what
   the 0.3.1 notes already claim; the full-length ingest results remain the earlier phases'.
3. **The engine's learned tuning files are rewritten by normal production runs** (lane timings,
   hipBLASLt picks, expert profile, keep-aside). They are calibration state, not configuration; a
   rollback simply relearns them. The comparison arms all ran with that state isolated and redirected,
   so the table is not affected by them.
4. **Byte-reproducibility of the previous binaries was not established.** Several engines differ
   byte-wise from the previous build although their sources, CMake caches and compile commands are
   identical; sizes, section layout and symbol tables match. Consistent with clang offload packaging
   not being byte-reproducible. Not investigated; it affects neither the upgrade nor the rollback.
5. **The service was down while the two engine builds ran** (about an hour and a half, nothing
   interrupted). Builds can be done in advance so that only the swap and the checks fall inside an
   outage window.
