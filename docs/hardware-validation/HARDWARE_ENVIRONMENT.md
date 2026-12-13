# Hardware environment — Strix Halo 8060S + Radeon AI PRO R9700 (OCuLink)

Target host for the physical validation of the corrected Kestrel tree. All facts below were
measured over SSH on 2026-12-12 (raw capture: `raw/env-snapshot.txt`); nothing was installed,
configured or rebooted on the host.

## System

| Item | Value |
| --- | --- |
| Host name / address | `rig-01`, `enp98s0` = 192.0.2.12/24 |
| OS | Fedora Linux 45 (Server Edition), stable |
| Kernel | `7.3.8-300.fc45.x86_64`, x86_64, 32 logical cores |
| Memory | 134 210 248 704 B (125.0 GiB) total; 24.99 GB available during the runs (see *contention*) |
| Root FS | `/dev/mapper/fedora-root` 2.05 TB, 932 GB free |
| Swap / zram | not exercised; no OOM kill observed in any run |

Kernel command line (relevant tuning already present, not added by this validation):
`amd_iommu=off iommu=off amdgpu.gttsize=126976 ttm.pages_limit=32505856 ttm.page_pool_size=28835840
pcie_port_pm=off amdgpu.runpm=0 amdgpu.aspm=0 amdgpu.lockup_timeout=300000
amdgpu.ppfeaturemask=0xfff7fffb pci=realloc,resource_alignment=35@pci:8086:5786 thunderbolt.clx=0`

`iommu=off` + `runpm=0` + pinned TTM limits are what makes large-buffer peer access usable on this
dock; they were already set before this validation.

## GPUs and interconnect

| | `card0` — eGPU | `card1` — APU |
| --- | --- | --- |
| Device | Navi 48 / Radeon AI PRO R9700 `1002:7551` | Strix Halo / Radeon 8060S `1002:1586` |
| PCI BDF | `0000:67:00.0` | `0000:c0:00.0` |
| Path | `00:03.1 → 65:00.0 → 66:00.0 → 67:00.0` (dock/OCuLink chain) | SoC internal (`00:08.1 → c0:00.0`) |
| `gfx` | `gfx1201` (RDNA4) | `gfx1151` (RDNA3.5) |
| Dedicated VRAM | 34 208 743 424 B (31.86 GiB) | 536 870 912 B carve-out |
| GTT window | 133 143 986 176 B (124 GiB) | 133 143 986 176 B (124 GiB) |
| HIP ordinal used by the engine | device 0 (lead) | device 1 (second part) |

Measured PCIe link state of the eGPU chain:

| Device | Current | Capable |
| --- | --- | --- |
| `65:00.0` (host-side dock bridge) | **16.0 GT/s ×4** (≈7.9 GB/s payload) | 32.0 GT/s ×16 |
| `66:00.0` (dock downstream port) | 32.0 GT/s ×16 | 32.0 GT/s ×16 |
| `67:00.0` (R9700) | 32.0 GT/s ×16 | 32.0 GT/s ×16 |

The bottleneck between the two GPUs is the host-side link: **PCIe 4.0 ×4**, not Gen5. Every
inter-GPU transfer number in this validation must be read against ≈7.9 GB/s, and the transfer
volume per decoded token matters far more than on a desktop x16 slot.

Driver-level peer access between the two devices was measured working earlier in this validation
(`canAccessPeer` = 1 in both directions, `hipDeviceEnablePeerAccess` + a peer D2D copy returning
`hipSuccess`). Application-level peer traffic is measured separately with an interposer
(`raw/`, see `REGRESSION_RESULTS.md`).

## ROCm / toolchain

Two ROCm installs coexist:

| | `/usr/lib64/rocm` (distro) | `/opt/rocm-10.1` |
| --- | --- | --- |
| HIP | 7.2.53211-9999 (`/usr/bin/hipcc`) | ships `hipcc`, `rocminfo` |
| Compiler | clang 22.0.0.rocm | own LLVM (no `/opt/rocm-10.1/bin/clang` symlink) |
| rocWMMA headers | **not present** | **present** (`include/rocwmma`) |
| hipBLASLt | not in `/usr/lib64/rocm/lib` | — |

`cmake 4.3.0`, `ninja 1.13.2`. `rocm-smi`/`hsmi-smi` are **not installed**, so GPU telemetry for
this validation comes from sysfs (`mem_info_vram_used`, `mem_info_gtt_used`,
`hwmon*/freq*_input`, `hwmon*/power*_input`) plus `/proc/<pid>/smaps_rollup`.

**Both trees (A baseline and B patched) were configured against the distro `/usr/bin/hipcc`
(HIP 7.2 / clang 22) with `CMAKE_HIP_ARCHITECTURES=gfx1151;gfx1201` and
`lib_dirs = ["/usr/lib64", "/usr/lib64/rocm/lib"]` so that the runtime matches the compile
toolchain.** The installed production engine on this host is a different build (its own
`LD_LIBRARY_PATH` points at `/opt/rocm-10.1`). Two consequences are tracked explicitly:

1. the rocWMMA/hipBLASLt situation differs between the two stacks (see the split-run failure in
   `REGRESSION_RESULTS.md`), and
2. absolute performance numbers from these trees are not directly comparable with the production
   install.

## Models and existing installs (reused, never modified)

| Path | Size |
| --- | --- |
| `~/models/maya-glm-s24-f16ee4ba50d8` | 93 GB — GLM-5.3-Flash S24 pack, used for all GLM stages |
| `~/models/DeepSeek-V4.1-Flash-1017-EXL3-2.25bpw` | 338 GB — DS4 pack, used for the helper-layout stage |
| `~/models/EXL3-sc_2.60bpw`, `EXL3-sc_2.10bpw`, `Ling-3.2-air`, `Inkling-2-Mini` | other packs, untouched |
| `~/kestrel` + `~/kestrel/.venv` | production install (its venv supplies `jinja2` to the test servers; not modified) |

Nothing was written outside `~/khval/` and `/tmp/khv/` on the target; the production install, its
configs and its models were used read-only.

## Contention: what is actually known about the box's other tenants

This section has been wrong once, so it now separates what was measured from what was inferred.

**Measured.** Midway through the validation (16:0x) this box was running a llama.cpp server: pid 17590,
`~/qwen-bench/llama.cpp/build/bin/llama-server`, ~6.7 GB RSS, 10:57 of CPU accumulated,
listening on `127.0.0.1:11434`. At the end of it (17:2x) **no such process exists and nothing listens on
11434**, and no unit or command of mine targeted it - the process management used here matched
`maya --serve`, `serve.server --engine` and `khv*` only, none of which occurs in that command line.
Nothing in these reports depends on it running or on why it stopped.

**Not established - and previously asserted wrongly.** That this session's reasoning backend *is* that
server. The session's endpoint is `http://192.0.2.11:8080`, which answers `/v1/models` with a 302
"Authentication is required" from a proxy, and the session kept working after `11434` disappeared:
evidence against, not for. What I checked in between - a local `llama-server` listener, a model name
that matched - was coincidence dressed as a chain. This is the second correction of this paragraph, and
the lesson is general: `pgrep -f` on a name that also appears in one's own command line proves nothing
in either direction.

**Consequences for the numbers, stated small.** In every stage the two GPUs showed 0 % utilisation
between arms, and the only other resident footprint observed was that 6.7 GB of weights in shared LPDDR.
The A-versus-B comparisons are order-controlled (repeat arms, alternating `--compare` rounds) and do not
turn on it. Absolute rates could carry a background contribution from a resident model of that size while
it computes; no measurement here bounds that, so absolute tok/s belong to this box, not to the engine
under ideal conditions.

**Memory pressure, unchanged.** ~102 GiB of the 125 GiB was already resident in anonymous memory before
any engine start (`raw/env-snapshot.txt`), and the engine reaches ~28-41 GB RSS with the S24 pack on top
of a ~46 GB expert page pool in shared RAM. Timing-sensitive stages ran with no *engine* of ours but one
(`khv-bench-quiet.sh` enforces it by counting GPU holders); `PERFORMANCE_RESULTS.md` section 4 is the
recipe for re-measuring on an idle box.
