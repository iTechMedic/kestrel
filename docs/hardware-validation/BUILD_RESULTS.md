# Build results — A (baseline `ae5eb3c5`) vs B (patched tree)

Both trees were configured and built **on the target** (`rig-01`) with the same recipe, one after
the other, so compiler, headers and libraries were identical for A and B. Raw logs:
`raw/cfg2-A.log`, `raw/cfg2-B.log`, `raw/build3-A.log.gz`, `raw/build3-B.log.gz`.

## Configure (identical for both)

```
cmake -S <tree> -B ~/khval/hip-{A,B} -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DMAYA_ENABLE_HIP=ON -DMAYA_BUILD_TESTS=ON \
      -DCMAKE_HIP_ARCHITECTURES='gfx1151;gfx1201' \
      -DCMAKE_HIP_COMPILER=/usr/lib64/rocm/llvm/bin/clang++ \
      -DCMAKE_PREFIX_PATH=/usr
```

Verified from the two `CMakeCache.txt` files afterwards:

| Cache entry | A | B |
| --- | --- | --- |
| `CMAKE_BUILD_TYPE` | Release | Release |
| `MAYA_ENABLE_HIP` | ON | ON |
| `MAYA_BUILD_TESTS` | ON | ON |
| `CMAKE_HIP_ARCHITECTURES` | `gfx1151;gfx1201` | `gfx1151;gfx1201` |
| `CMAKE_HIP_COMPILER` | `/usr/lib64/rocm/llvm/bin/clang++` | same |
| `CMAKE_CXX_COMPILER` | `/usr/bin/c++` | same |

Distro ROCm 7.2 (HIP 7.2.53211, clang 22.0.0.rocm) was chosen deliberately: the runtime library the
engine then loads (`lib_dirs = ["/usr/lib64", "/usr/lib64/rocm/lib"]`) matches the toolchain that
compiled it. The pre-existing `/opt/rocm-10.1` stack is what the *production* install uses and was
left untouched; see the toolchain note in `HARDWARE_ENVIRONMENT.md`.

## Result — PASS for both trees

| | A | B |
| --- | --- | --- |
| `maya` (GLM engine) | built, 86.9 MB | built, 86.9 MB |
| `maya-ds4` (DS4 engine) | built, 112 MB | built, 112 MB |
| distinct compiler errors | 3 lines, all one cause | 3 lines, all one cause |
| `warning:` lines | 13 524 | 13 460 |

Both architectures (`gfx1151`, `gfx1201`) are present in all 176 device-code objects; no object was
missing either ISA. The engine prints its own arch list at start-up and accepted both devices
(`glm mv: CUDA0 dense GEMVs on the RDNA3 kernel` / `CUDA1 …`, i.e. one code path per ISA).

## The one compiler error — pre-existing, not patch-related

```
tests/qwen4moe/gpu/test_backend.cpp:401: error: ‘::getpid’ has not been declared; did you mean ‘getpt’?
```

Byte-identical in A and B, three instantiations (`w16`, `w32`, `w64`). Missing `#include <unistd.h>`;
no other TU failed, and no engine or library target was affected. It is left unfixed here because it
exists in the pristine baseline and is outside this validation's scope; it makes the
`q4_gpu_test_backend_w*` CTest entries unbuildable in both trees (14 of the 82 "Not Run" failures).

## Warnings

Same shape in both trees, dominated by backend occupancy remarks
(`failed to meet occupancy target given by 'amdgpu-waves-per-eu'`) in
`src/mm3/mm3_exl3.cu`, `src/kernels/cuda/exl3.cu` (including the WMMA kernels, so the rocWMMA
templates did compile) and `src/core/glm_layer_graphs.hpp` / `src/core/glm_fast_state*`.
B produces 64 fewer warning lines than A and no new warning category.

## Second toolchain: the production ROCm 10.1 stack

The runtime that the production install uses (`/opt/rocm-10.1`) was then configured and built for
both trees, same recipe apart from the toolchain paths:

```
cmake -S ~/khval/<T> -B ~/khval/r101-<T> -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH=/opt/rocm-10.1 \
      -DCMAKE_HIP_COMPILER=/opt/rocm-10.1/lib/llvm/bin/clang++ \
      -DMAYA_ENABLE_HIP=ON -DMAYA_BUILD_TESTS=ON \
      -DCMAKE_HIP_ARCHITECTURES='gfx1151;gfx1201'
```

| | A (`r101-A`) | B (`r101-B`) |
| --- | --- | --- |
| configure | exit 0 | exit 0 |
| full `ninja` | exit 1, 3 errors — the same `test_backend.cpp:401` | exit 1, 3 errors — identical |
| `ninja maya` (engine target) | exit 0, **81 895 088 B** | exit 0, **81 907 016 B** |
| `warning:` lines | 16 172 | 16 075 (97 fewer, no new category) |
| device-code objects carrying both ISAs | 177 `gfx1151` / 176 `gfx1201` | 177 / 176 |

Two things follow. First, the engine builds clean on the newer toolchain in both trees; the only
failure is the pre-existing `::getpid` test error, which under Ninja aborts the default goal, so a
10.1 build must ask for the `maya` target explicitly to get a binary at all. Second, the same
`hipBLASLt`-related runtime behaviour described in `REGRESSION_RESULTS.md` §7 is a property of the
*runtime libraries*, not of the compiler: a 10.1-built engine runs correctly against
`/opt/rocm-10.1/lib` and misbehaves against the distro 7.2 runtime in the split configuration.
These binaries are what `khv-bench-quiet.sh` benchmarks.

## Cross-check on the produced engines

`~/khval/hip-A/maya --help` and `~/khval/hip-B/maya --help` both run and print the same option
surface (`raw/engine-help-baseline.txt`), so the two binaries are comparable at the CLI level — the
A/B runtime comparison is not confounded by different option sets.
