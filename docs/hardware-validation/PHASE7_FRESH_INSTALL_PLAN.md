# Phase 7: installing the published commit as a new user

**7A (this file, part 1) is an audit:** read-only, nothing built, downloaded, started or committed.
**7B (part 2) is a plan** and runs only after approval.

Commit under test: `47e8002f` — the public `development` tip, read from a clean clone of it (every line
reference below was read there, not from a working branch).
Target: `rig-01`, Fedora, ROCm 10.1, Radeon AI PRO R9700 (`gfx1201`, 32 GiB) +
Ryzen AI MAX+ 395 GPU (`gfx1151`, 124 GiB shared). Primary route: `deepseek-1214-maya-xs`.
EXL3 2.9 bpw stays optional and is out of 7B's scope except where a fresh user would trip over it.

Method: four read-only passes over the published tree (build/deps, model acquisition, first launch,
hidden local state) plus the audit's own line checks; every claim below carries a `path:line` or a
measurement, and two scout-reported findings were thrown out because they did not hold (`bench-corpus/parts`
and `bench-subset-40` **are** in the public tree and all three corpus manifests load 40/40 items).

## 1. What a new user actually runs

```sh
git clone https://github.com/iTechMedic/kestrel.git && cd kestrel
./kestrel.sh --backend hip --check                       # KFD card numbers
./kestrel.sh --setup --backend hip --model deepseek-1214-maya-xs --gpus <R9700>,<8060S>
```

`deepseek-1214-maya-xs` resolves (`tools/maya_quants.py:405`, normalised at `maya.py:16014-16020`), no
Hugging Face token is needed (no `gated` entry in `tools/ds4/download_1214.json`), and the route is
self-contained: pip venv → llama.cpp zip at the pinned commit → `build-hip/maya-ds4` → 278.12 GB of pinned
shards → pack → config → serve. Nothing in that chain needs a file this repository does not publish.
ROCm 10.1 passes the gate, which asks for 7 or newer (`maya.py:1841-1853`), and `/opt/rocm-10.1` is
handled by name (`maya.py:4530`).

## 2. Storage and time, measured

| item | amount | source |
|---|---|---|
| 5 Maya-XS shards | 278,123,497,220 B (259 GiB) | `tools/ds4/download_1214.json:12-29` |
| drafter `dspark-xs2` + vision tower | 4,251,725,568 + 970,536,960 B | same, `:31-59` |
| **route total** | **283,345,759,748 B = 264 GiB** | matches the rig's own folder: `du -sh` of `~/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF` = 264 G |
| build tree + `.venv` + llama.cpp + evidence | 3–15 GiB | `maya.py:5463-5474`, `setup.py:33` |
| **fresh install needs** | **≈ 280 GiB free** | |
| **`rig-01` has today** | **186 GiB free on `/`** (1.9 TiB, 91 % used; `/` is the only data mount) | measured read-only, 2026-12-17 |

A full fresh download therefore **does not fit on the rig as it stands** — it is ~94 GiB short. The local
assets are 1214 Maya-XS 264 G, 1214 EXL3 386 G, 1017 EXL3 338 G, `Maya-data`/Hy4 151 G.

Timings that are measured on this rig (they set 7B's budget); the rest is inference:

| step | measured |
|---|---|
| engine `READY` per start | 48.3–63.2 s (`DEEPSEEK_1214_65K_VALIDATION.md` §4) |
| one scored start (40 items, 32768, thinking off) | 168.6–174.5 s of answers; six starts in 22 min 47 s (`DEEPSEEK_1214_EXL3_VALIDATION.md:470`) |
| pack build from 264 GiB of GGUF | ~1 min (setup step 6) |
| HIP build of `maya-ds4` for two archs | not measured at this commit — budget 30–60 min (inference) |
| first-start DSpark speed calibration (second load) | 5–30 min (inference: `maya.py:11237-11238`, `8730-8736`) |
| 264 GiB download | hours; throughput unknown, 7B-2 measures it |

## 3. 7A findings, ranked

**Blocker class — the published installer's default contradicts our own validation rule.**
For any DeepSeek route the setup's recommended context is `ds4_recommended_context`
(`maya.py:11436-11437`): floor `DS4_DEFAULT_CONTEXT = 65536`, ceiling `DS4_RECOMMENDED_CONTEXT = 262144`
(`maya.py:829-830`), and its only memory filter is the context's own caches — 1126 B per position per GPU
(`maya.py:831`), i.e. 0.55 GiB at 262144 across both cards. On this rig the model needs 121 GB of 156 GB,
leaving 35 GB of spare, so the filter never binds: **pressing Enter, or `--yes`, writes
`--max-context 262144` into the config** — eight times the 32768 the settled decision keeps, on a pack
whose published rule is "`65536` stays barred" (`DEEPSEEK_1214_EXL3_VALIDATION.md:607`) and "the
production-supported context; §12's reserve blocker rules 65536 out" (`DS4_1214_ACCURACY_PLAN.md:93`).
The recommendation is blind to the thing that actually bars 65536 here: the VRAM reserve, which is not a
function of KV bytes.

**Blocker class — the published docs disagree with each other about the safe context.**
`DEEPSEEK_1214_65K_VALIDATION.md:118` is titled "Memory, and why context stays at 65536" and `:129` says
context "was **not** raised beyond 65536"; `DS4_1214_ACCURACY_PLAN.md:11,93` and
`DEEPSEEK_1214_EXL3_VALIDATION.md:602-607` say 32768 and bar 65536. Both documents are published at the tip
with no supersession note, and the 65K one is what a reader hits first for this model.

**Blocker class — nowhere in the public AMD documentation is there a 1214 install command.**
Occurrences of "1214" in the pages a new user reads, counted at the tip:

| document | mentions of 1214 |
|---|---|
| `README.md` (front page) | 6 — the id, "283 GB", licences: no command |
| `docs/SETUP.md` (the setup's own reference) | 0 |
| `docs/KESTREL_LINUX_AMD.md` (the AMD page) | 0 |
| `examples/README.md` (instructions for our own rig example) | 0 |
| `docs/README.md`, `docs/SETTINGS.md`, `docs/RELEASE-CHECKS.md` | 0 |
| `docs/MODELS.md` | 24 — the only real coverage |

The only copy-pasteable 1214 commands published anywhere are `docs/MODELS.md:110,142` (backend-agnostic
`./setup.sh --model deepseek-1214…`) and **`docs/INTEL_ARC.md:14-15`, which gives the command for a platform we
have not validated on**. Meanwhile the rig's own page, `docs/KESTREL_LINUX_AMD.md:109-112`, offers one setup line
— `--model DeepSeek-V4.1-Flash-1017 --ds4-quant exl3-2.25 --gpus 0,1 --context 262144` — and its example engine
line `:134-135` carries `--max-context 262144 --reserve-mib 1024`; `examples/README.md:21` tells a reader with our
exact cards the same 1017 command. A user who has an R9700 and an 8060S, following the published AMD route
end to end, ends up with the other model at the context we bar.

**Limitation — the reserve a stock install writes is outside every measured point.**
For discrete-plus-APU AMD cards the setup writes `--reserve-mib 3072` (`hip_reserve_mib` `maya.py:1398-1404`,
written at `maya.py:11250-11253`); every validated 1214 run used 1024. Measured free VRAM at load on this rig:
590–629 MiB at 32768 (`DEEPSEEK_1214_EXL3_VALIDATION.md:602-603`) and 966–986 MiB at 65536 with three
`short of the … reserve` warnings per start (`DEEPSEEK_1214_65K_VALIDATION.md` §4). Ask for 3072 and the
engine must keep ~2.4 GiB more aside, so it lands in a placement no run of ours describes — and on this pack
placement decides greedy output, exactly and reproducibly (§5, `--vram-experts 1.0` → `0.7` moves four of
seven answers). A fresh install's answers therefore will **not** match the published digests even on the same
route; nothing in the docs says so.

**Limitation — the first thing that stops a clean box is a header package, and the check does not look for it.**
`MAYA_HAS_WMMA=1` is turned on by any target arch in `gfx1100…gfx1201` — ours included
(`cmake/hip_backend.cmake:80-90`), whose own comment adds that "ROCm 7 no longer ships rocWMMA" — and the
sources `#include <rocwmma/rocwmma.hpp>` (`src/ds4/ds4_iq.cu:41`, `src/kernels/cuda/glm_batch.cu:31`) with no
`find_package` behind it; Ubuntu's and Debian's `librocwmma-dev` ships `rocwmma.hpp` without its `internal/`
headers, so the compile stops after minutes of build, mid-way, with a C++ error. The remedy (AMD's header tree in
`~/.local/include/rocwmma` plus `CPLUS_INCLUDE_PATH`, or ROCm from repo.radeon.com) is real but lives at
`docs/AMD_MAYA.md:24-31`, three pages away from the install command. The same gate only *warns* about rocBLAS
Tensile entries for the arch (`maya.py:1875-1881`), so a missing kernel library surfaces at engine launch
instead. Our own rig is clean because `/opt/rocm-10.1/include/rocwmma` exists (verified).

**Limitation — an untuned kernel caps the helper pool, and nothing checks it.** The helper layout needs the
8060S's ~124 GiB GTT; `ttm.pages_limit` / `amdgpu.gttsize` and swap-off are documented advice
(`docs/KESTREL_LINUX_AMD.md` §3) with `MAYA_DS4_WARM_CAP_GB`/`MAYA_DS4_HELPER_GB` derived from whatever the
kernel allows (`maya.py:11292-11300`), not validated by `--check`. On an untuned box the same command runs,
just with more experts read from the SSD.

**Limitation — the first start loads the model twice.** The setup writes `--dspark none` and turns the drafter
on only after a speed measurement (`maya.py:11237-11238`, calibration at `8730-8736`), so "first token" is
behind two ~50 s loads plus the calibration run.

**Follow-up — help text and tables that contradict the code.** `--context` help prints GLM's default
(`default 32768`, `maya.py:16144`) in a DeepSeek setup whose floor is 65536; `--vram-reserve-mib` help says
"default 700; DeepSeek 600" (`maya.py:16158-16161`) while HIP setups write 3072; `docs/AMD_RDNA4.md:4` still
says the HIP path "uses one GPU, text input, and system ROCm 7"; `README.md:300` says "Intel Arc: not supported
by Kestrel's engine" while `docs/INTEL_ARC.md:14-15` offers `--backend intel --model deepseek-1214-maya-xs`
(a real path: `INTEL_DS4_QUANTS` `maya.py:1944`); `docs/MEMORY.md` has no 1214 · Maya-XS row (only 1017
Maya-XS `:31` and 1214 UD-IQ1_S `:41`), and `README.md:64,266` counts the 0.97 GB vision tower on top of a
total that already contains it.

**Follow-up — one published pin block is still a placeholder, harmlessly.**
`tools/ds4/download_1214.json` keeps `revision: TBD_FILL_WITH_fill_ds1214_pins` for the 1214 refusal direction;
`ablate_pin` treats a placeholder as "no entry" (`maya.py:6212-6219`), so nobody gets a broken download — but the
GGUF manifest also carries no provenance note for its digests, while the EXL3 one states openly that 49 of its
56 pins are HF LFS oids "believed, not verified" at pin time.

**Limitation — the measured numbers come from a hand-assembled tree, and the docs say so in their own
provenance table.** The Phase 5 binary was built from `~/kestrel-src-f8cbd3e0` at `3a69cebd` "with `maya.py`
replaced by the integration HEAD's copy … `-dirty` in the version string is that replaced file", and served by
`serve/server.py` from that tree with production's own `.venv` (`DEEPSEEK_1214_EXL3_VALIDATION.md:12-22`).
No single published commit's stock build is therefore the build those numbers came from. That is not a defect —
it is disclosed — but it is the first thing 7B-1 has to establish: that a stock build of `47e8002f` behaves like
the patched one did.

**Follow-up — three published instructions only work on this operator's machine.**
`bench/aider-polyglot/README.md:157-158` runs `git apply ~/kestrel/bench/aider-polyglot/aider-kestrel.patch`, so
the aider flow assumes the clone lives at `~/kestrel`. `docs/UPSTREAM_INTEGRATION_PLAN.md:65-66,245,255` tells the
reader to keep and re-apply `/tmp/kestrel-corrective.patch` and untar `/tmp/kestrel-corrective-untracked.tgz` in
`~/code/kestrel-devmerge` — a private work plan published as live instructions, whose payload
(`include/maya/core/glm_p2p_slots.hpp`, `tests/glm_p2p_slots_test.cpp`, `tools/test_r9700_strix_regressions.py`)
is already merged in that same tree. `README.md`'s requirement line says "AMD: ROCm 7" while the rig it validates
on runs 10.1 and `cmake/hip_backend.cmake:78-79` notes ROCm 7 stopped shipping rocWMMA. (`RAW_INDEX.sha256:1` does
say its artefacts are kept out of git on `rig-01`, so those references are honest.)

**By design, worth a sentence in the docs.** Every measured number in the published validation docs lives in
operator-local state (`rig-01:~/models/…`, `~/ds4-1214`, `~/khval`, the `khv-*.sh` drivers' layout), and the
engine binary is not digest-pinned — its identity is a source stamp, `build-hip/MAYA-BUILD.json`, checked by
`refresh_engine` (`maya.py:4894-4935`). A new user reproduces the *behaviour*, never the *bytes*; that is the
same non-reproducible-build limitation already recorded, seen from the install side.

**Re-checked and holding.** The 1017↔1214 n-gram table confusion is fixed in the published tree:
`ds4_link_engram` hard-links only after a sha256 match against the manifest pin (`maya.py:10965-11007`) and
`ds4_verify_pinned` re-hashes files already on disk (`maya.py:11010-11047`). The D1 peer-mailbox fix is in
(`include/maya/kernels/glm_hip_mailbox.hpp:13`). ROCm 10.1 passes the version gate. No HF token for this route.
`--tp 1` and the helper layout are forced correctly for GGUF on discrete+APU (`maya.py:11186-11200`,
`1383-1389`). All advertised flags exist in the parser; unknown engine flags abort with exit 2.

## 4. 7B: the rehearsal, in three arms

Isolation, all arms: everything on the rig under `~/phase7b/` — a clone at `47e8002f`, its own
`--models-dir`, its own port (8391), its own evidence directory. Nothing on the workstation's Desktop, no new
worktree anywhere, `~/models`, `~/Maya-data`, `~/kestrel`, `~/ds4-1214*`, `~/khval` and every frozen pack are
read-only inputs, checked by digest before and after. Production config untouched; the rig must be idle
(no `maya-ds4`, `MemAvailable` > 60 GiB) before any start.

**7B-1 — isolated install from existing weights (fits today; ~15 GiB of disk).**
`cp -al` the five shards, the drafter and the vision tower from `~/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF`
into `phase7b/models/` — hard links, so the fresh tree holds its own paths and inodes without copying 264 GiB
and without touching the validated pack beside the originals (record `stat` inode+nlink before/after so the
reuse is auditable, not implied). Then run the published setup against that directory with `--repack`, so the
pack, config and build are all freshly produced by the published code. This arm answers: does the published
commit, from its own files, build, verify, pack, configure and serve on these cards?

**7B-2 — genuine fresh download, partial (fits today; ~27 GiB).**
In the same fresh tree, delete the vision tower, the drafter and shard 3 (21.36 GB), then let the setup's own
downloader re-fetch them from `huggingface.co` and check them; kill it once mid-shard and resume, to prove the
range-resume path on a >20 GB file, and record throughput. This is the only way to exercise the pin/verify/resume
code without 280 GiB of free space.

**7B-3 — genuine fresh download, whole (needs a storage decision, ~280 GiB).**
Steps identical, minus the hard-link step: one `./kestrel.sh --setup` run that fetches all 264 GiB. It cannot run
on `/` today (186 GiB free). Options, in the order I would take them: a second NVMe/USB volume passed as
`--models-dir`; freeing ~120 GiB of published-model copies *only with explicit approval per directory*; or
running 7B-3 on another Linux box with `gfx1201`/`gfx1151`. 7B-1 and 7B-2 together cover everything 7B-3 would
tell us except the end-to-end single-command path and 264 GiB of continuous download endurance.

## 5. Steps, with what to record

| # | command (on the rig) | expected | record |
|---|---|---|---|
| 0 | `df -h /; free -g; pgrep -fa maya-ds4; rpm -q librocwmma-devel; ls /opt/rocm*/include/rocwmma` | idle, ROCm 10.1 + rocWMMA headers, ≥ 20 GiB free | `00-preflight.txt` |
| 1 | `git clone …; git -C kestrel rev-parse HEAD` | `47e8002f…` | `01-clone.txt` |
| 2 | `./kestrel.sh --backend hip --check` | both cards, KFD numbers, R9700 first | `02-check.txt` |
| 3 | `./kestrel.sh --setup --backend hip --model deepseek-1214-maya-xs --gpus <R9700>,<8060S> --models-dir ~/phase7b/models --context 32768 --repack --port 8391 --no-start --yes` | pip step, llama.cpp zip, `build-hip/maya-ds4`, digest checks, pack, `maya-deepseek-1214-maya-xs-hip.json` | full tee to `03-setup.log`; `time` on the build |
| 3b | *(once, in arm 7B-1 only, in a second clone)* same line with `--yes` and **no** `--context` | the config's `--max-context` — predicted **262144**, and `--reserve-mib 3072` | `03b-default-context.json` — this is finding 1's observed, not derived, proof |
| 4 | `python3 -c` on the written config: assert `exe`, `--pack` path under `~/phase7b`, `--max-context 32768`, `--tp 1`, `--reserve-mib`, helper env | all present, no path outside `~/phase7b` | `04-config.json` |
| 5 | `./kestrel.sh --config ~/phase7b/kestrel/maya-deepseek-1214-maya-xs-hip.json` (or `--start`) | `READY` ≤ 90 s; DSpark calibration on first start; dashboard on 8391 | `05-engine.log`; free MiB at load lines verbatim |
| 6 | functional: the seven prompt kinds of `tools/hardware-validation/ds4-scored-smoke7.json` through `/v1/chat/completions` | reasoning block; tool call with `{"location":"Berlin"}`; tool-result turn; vision turn describing the picture; multi-turn restatement | `06-func/` digests + full texts |
| 7 | scored: `tools/hardware-validation/ds4-scored-run.py` + `ds4-scored-report.py`, `bench-subset-40-v2`, 32768, thinking off, two starts | pass rate; per-item digests | `07-scored/` (`report.md`, `driver.log`) |
| 8 | `./kestrel.sh --report` and `./kestrel.sh --bench` | a written report; decode/prefill numbers | `08-report.txt` |
| 9 | reuse audit: digest the validated packs and shards under `~/models`, compare with step 0 | identical, `pack_modified` nowhere | `09-untouched.sha256` |

## 6. Acceptance criteria

- **A, it installs:** steps 0–5 pass on the published commit with a config whose every path is inside
  `~/phase7b`; every fetched byte matches its pin; the pack reports the 1214 geometry (48,795 tensors, 3 drafter
  blocks, BF16 tower) with a freshly built binary.
- **B, it answers:** all seven functional kinds behave as §5 of the 65K doc describes (right function named, the
  tool-result turn, the picture actually described). No allocation failure, no CPU-lane fallback, no OOM.
- **C, it is as good as published:** scored pass rate ≥ 37/40 on `bench-subset-40-v2` at 32768, thinking off, on
  both starts. **Byte parity is not expected and is not an acceptance item**: the binary differs from `5ac524d2…`
  (builds are not reproducible) and the config's reserve is 3072 where every published run used 1024 — both move
  placement, and placement decides greedy output here. Record the new digests as this build's reference.
- **D, its memory story is written down:** free VRAM at load recorded against 3072 *and* against 1024 (one extra
  start with `--reserve-mib 1024` if the rig time allows), `MemAvailable` floor, and whether the `short of the
  … reserve` warnings appear at 32768 with the installer's own reserve. Whatever the numbers, they go into the
  docs, since they are the missing data behind finding 4.

## 7. Rollback

Nothing to roll back on the workstation. On the rig: stop the server and engine (`Ctrl-C`, or the dashboard),
`rm -rf ~/phase7b` (it holds only links, the fresh pack, the fresh build and evidence — deleting it cannot
touch `~/models`, verify with the step-9 digest list before removal), production config and packs never
referenced. If a start is mid-flight when a stop condition hits, stop the engine first, then keep the partial
evidence directory rather than deleting it.

## 8. Evidence

`~/phase7b/evidence/<UTC stamp>/`, one file per step as named above, plus `driver.log`. Publish
nothing raw: as with Phase 4–6, a sanitised summary goes in the docs and a relative-path sha256 index
(`RAW_INDEX`-style, no absolute paths, no host keys) records what exists privately.

## 9. Stop conditions

Stop and report, without pushing on: a pin mismatch on any fetched file; the setup writing any path outside
`~/phase7b`; `READY` not reached in 5 min; an OOM or a CPU-lane fallback; scored pass rate below 34/40 (§14's
interval's lower edge) rather than 37/40; any change detected under `~/models`, `~/Maya-data`, `~/ds4-1214*`,
`~/khval`; disk below 10 GiB at any point.

## 10. Decisions, as taken (2026-12-17)

1. **The installer's context floor - fixed, and scoped.** The ceiling is the 1214 Maya-XS pack **on a HIP backend
   only** (`DS4_HIP_SAFE_CONTEXT`, `maya.py:838`): no universal cap, no other model, no other backend. A `--context`
   that is asked for is kept untouched and earns a warning that names the measurement behind the cap. §3's finding 1
   therefore still describes the published `47e8002f`, which is what 7B-1 and 7B-2 install; the corrected default is
   what a later release will do, and step 3b records the difference. See §11.
2. **The docs got the 1214 route** - see §11 for the list of files.
3. **7B-3 (a whole 264 GiB fresh download) is deferred**: 7 closes with arms 7B-1 and 7B-2, and the whole-download
   endurance run stays an open item, with its storage arithmetic recorded in §2 so whoever picks it up knows the
   number (280 GiB free needed against 186 GiB).

## 11. What changed after the audit, before 7B ran

| File | Change |
|---|---|
| `maya.py:832-838` | `DS4_HIP_SAFE_CONTEXT = {"1214-maya-xs": 32768}` with the measurements that justify it |
| `maya.py:10929-10942` | `ds4_context_ceiling(backend, quant)` and `ds4_setup_context(...)`: the recommendation is capped, `ds4_recommended_context` itself untouched (the memory's own answer stays what it is) |
| `maya.py:11459-11471` | the DeepSeek setup step offers/takes the capped recommendation on AMD, warns when the context in hand is above it, and says why the number it prints is what it is |
| `maya.py:16176-16196` | `--context` and `--vram-reserve-mib` help no longer quote one model's default as if it were everyone's |
| `tools/test_maya_quants.py:395-453` | `DeepSeekAMDContext`: the ceiling's reach (one pack, one backend), that it caps only the recommendation, and the setup path - new default, unchanged neighbours, an asked-for 262144 kept with the warning |
| `docs/KESTREL_LINUX_AMD.md:118-145` | the 1214 · Maya-XS section the AMD page lacked: the command, the 32768 rule with its numbers, which §5 settings a GGUF pack ignores, and placement as part of a result |
| `docs/hardware-validation/DEEPSEEK_1214_65K_VALIDATION.md:118-125` | §6 read against what came after it: 32768 is the shipped figure, 65536 barred |
| `docs/MEMORY.md:41,141-145` | the missing 1214 · Maya-XS row (283 GB / 121 GB / **128**), and the one measured exception to "DeepSeek defaults to 64K" |
| `docs/SETUP.md:19-24` | the 1214 route in the setup's own model list, with the AMD caveat named |
| `docs/AMD_RDNA4.md:3-5`, `README.md:266,267,300-301` | "one GPU, text input, ROCm 7" → two GPUs, pictures, ROCm 7 or newer; the disk row stops counting the vision tower twice; Intel Arc stated as the experiment it is |
| `bench/aider-polyglot/README.md:157-159`, `docs/UPSTREAM_INTEGRATION_PLAN.md:71-74` | no `~/kestrel` path in the aider flow; the `/tmp` corrective patch marked history, not an instruction |

CPU regressions after this: `tools.test_maya_quants` 29 OK (1 skipped), `tools.test_maya_parallel` 12 OK,
`tools.test_r9700_strix_regressions` 16 OK, `tools/hardware-validation/test-ds4-scored.py` OK,
`test-khv-scored.py` 0 checks failed, `test-khv-scored-regress.py` OK. Unchanged from the baseline at `208a0859`,
where they fail the same way on macOS for want of a ROCm install: `tools.test_setup_ds4` 3 failures,
`tools.test_maya_hip` 7 failures.
