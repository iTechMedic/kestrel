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
| one scored start (40 items, 32768, thinking off) | 168.6–174.5 s of answers; six starts in 22 min 47 s (`DEEPSEEK_1214_EXL3_VALIDATION.md:480`) |
| pack build from 264 GiB of GGUF | ~1 min (setup step 6) |
| HIP build of `maya-ds4` for two archs | still not measured at this commit: 7B's setup step reported `HIP engine already compiled` (`03-setup.log:21`), the build having been made earlier in the same arm |
| first-start DSpark speed calibration (second load) | 5–30 min (inference: `maya.py:11237-11238`, `8730-8736`) |
| 264 GiB download | 72–96 min of transfer at the 77–105 MB/s 7B-2 measured off this rig (§12); the setup's own progress line agrees |

## 3. 7A findings, ranked

**Blocker class — the published installer's default contradicts our own validation rule.**
For any DeepSeek route the setup's recommended context is `ds4_recommended_context`
(`maya.py:11436-11437`): floor `DS4_DEFAULT_CONTEXT = 65536`, ceiling `DS4_RECOMMENDED_CONTEXT = 262144`
(`maya.py:829-830`), and its only memory filter is the context's own caches — 1126 B per position per GPU
(`maya.py:831`), i.e. 0.55 GiB at 262144 across both cards. On this rig the model needs 121 GB of 156 GB,
leaving 35 GB of spare, so the filter never binds: **pressing Enter, or `--yes`, writes
`--max-context 262144` into the config** — eight times the 32768 the settled decision keeps, on a pack
whose published rule is "`65536` stays barred" (`DEEPSEEK_1214_EXL3_VALIDATION.md:617`, and §15.2 for what that bar
turned out to be a property of) and "the
production-supported context; §12's reserve blocker rules 65536 out" (`DS4_1214_ACCURACY_PLAN.md:93`).
The recommendation is blind to the thing that actually bars 65536 here: the VRAM reserve, which is not a
function of KV bytes.

**Blocker class — the published docs disagree with each other about the safe context.**
`DEEPSEEK_1214_65K_VALIDATION.md:122` is titled "Memory, and why context stays at 65536" and `:133` says
context "was **not** raised beyond 65536"; `DS4_1214_ACCURACY_PLAN.md:11,93` and
`DEEPSEEK_1214_EXL3_VALIDATION.md:612-617` say 32768 and bar 65536. Both documents are published at the tip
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
590–629 MiB at 32768 (`DEEPSEEK_1214_EXL3_VALIDATION.md:612-613`) and 966–986 MiB at 65536 with three
`short of the … reserve` warnings per start (`DEEPSEEK_1214_65K_VALIDATION.md` §4). Ask for 3072 and the
engine must keep ~2.4 GiB more aside, so it lands in a placement no run of ours describes — and on this pack
placement decides greedy output, exactly and reproducibly (§5, `--vram-experts 1.0` → `0.7` moves four of
seven answers). A fresh install's answers therefore will **not** match the published digests even on the same
route; nothing in the docs says so. **Measured since (§12): with the installer's own 3072 MiB the layer card is
left 36–62 MiB short of the reserve on every start, the fresh route scores 39/40 where the published run scored
37/40, and its answers agree with the published ones on 13 of the 40 items.**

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

**Re-checked and holding, with one exception that turned out to be a defect.** The 1017↔1214 n-gram table
confusion is fixed in the published tree: `ds4_link_engram` hard-links only after a sha256 match against the
manifest pin (`maya.py:10965-11007`). It did *not* hold that pinned files already on disk are re-hashed on the
route this audit recommends: `ds4_model_step` returns for `format == "ds4-gguf"` (`maya.py:11069-11078`) *above*
`ds4_verify_pinned`, so the check runs for the EXL3 formats only — the fresh install's own log carries no
`checking … sha256` line for 278.1 GB of GGUF (§12). Bytes arriving over the network are checked
(`maya.py:5682`); bytes already on disk were not, so a set of shards copied in with their sizes kept, or
bit-rotted in place, built a pack and served. Fixed in `4ec2fc6c`. The D1 peer-mailbox fix is in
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
code without 280 GiB of free space. As run it took two attempts: the first watcher waited on a fetcher pattern this
rig's `pgrep -f` never matches and let the shard finish uninterrupted; §12 records the rerun and what it measured.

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
`rm -rf ~/phase7b` (it holds hard links into `~/models`, the files the downloader actually fetched, the fresh pack
and the fresh build — deleting a link frees nothing while `~/models` keeps its own, and cannot touch it; audit the
inodes and nlinks first, as §12's cleanup did, and keep the evidence directory). If a start is mid-flight when a
stop condition hits, stop the engine first, then keep the partial evidence directory rather than deleting it.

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
| `maya.py:10944-10968` | `ds4_context_ceiling(backend, quant)`, `ds4_context_measured(...)` and `ds4_setup_context(...)`: the recommendation is capped, `ds4_recommended_context` itself untouched (the memory's own answer stays what it is) |
| `maya.py:11459-11471` | the DeepSeek setup step offers/takes the capped recommendation on AMD, warns when the context in hand is above it, and says why the number it prints is what it is |
| `maya.py:16176-16196` | `--context` and `--vram-reserve-mib` help no longer quote one model's default as if it were everyone's |
| `tools/test_maya_quants.py:395-453` | `DeepSeekAMDContext`: the ceiling's reach (one pack, one backend), that it caps only the recommendation, and the setup path - new default, unchanged neighbours, an asked-for 262144 kept with the warning |
| `docs/KESTREL_LINUX_AMD.md:118-145` | the 1214 · Maya-XS section the AMD page lacked: the command, the 32768 rule with its numbers, which §5 settings a GGUF pack ignores, and placement as part of a result |
| `docs/hardware-validation/DEEPSEEK_1214_65K_VALIDATION.md:124-136` | §6 read against what came after it: 32768 is the shipped figure, 65536 an opt-in with its scope named |
| `docs/MEMORY.md:41,141-145` | the missing 1214 · Maya-XS row (283 GB / 121 GB / **128**), and the one measured exception to "DeepSeek defaults to 64K" |
| `docs/SETUP.md:19-24` | the 1214 route in the setup's own model list, with the AMD caveat named |
| `docs/AMD_RDNA4.md:3-5`, `README.md:266,267,300-301` | "one GPU, text input, ROCm 7" → two GPUs, pictures, ROCm 7 or newer; the disk row stops counting the vision tower twice; Intel Arc stated as the experiment it is |
| `bench/aider-polyglot/README.md:157-159`, `docs/UPSTREAM_INTEGRATION_PLAN.md:71-74` | no `~/kestrel` path in the aider flow; the `/tmp` corrective patch marked history, not an instruction |

**Where those ranges stand now (Phase 8B, 2026-12-18).** Phase 8B corrected the context guidance this table describes,
and the code moved: `DS4_HIP_SAFE_CONTEXT` with `DS4_HIP_MEASURED_CONTEXT` and their comments sit at
`maya.py:833-853`, `ds4_context_ceiling` at `maya.py:10944-10952` with `ds4_context_measured` at `10955-10960`, the
setup's step at `maya.py:11497-11531`, and `docs/KESTREL_LINUX_AMD.md`'s 1214 section runs
118-159. One string quoted below, and in §10, is no longer what the setup prints: Phase 8A measured that this pack
holds that reserve at *neither* context, so the line the user reads says "what this pack has been measured at on these
AMD cards", and the warning for a longer `--context` now names the 65536 measurement and the scope it carries
(`PHASE8A_1214_LONG_CONTEXT.md` §9, §10). Nothing about the ceiling changed: 32768, this pack, this backend only.

CPU regressions after this: `tools.test_maya_quants` 29 OK (1 skipped), `tools.test_maya_parallel` 12 OK,
`tools.test_r9700_strix_regressions` 16 OK, `tools/hardware-validation/test-ds4-scored.py` OK,
`test-khv-scored.py` 0 checks failed, `test-khv-scored-regress.py` OK. Two suites failed on macOS at this point and
were left as "unchanged from the baseline": `tools.test_maya_hip`'s 7 failures are that, genuinely - they want a ROCm
install. `tools.test_setup_ds4`'s 3 were not, and calling them a baseline hid one real defect; §13.

## 12. 7B as run (2026-12-18): what it established, and what it did not

Evidence: `rig-01:~/phase7b/evidence/20261218T022716Z/` (install, two starts, functional and scored runs,
protected-state audit) and `…/20261218T035038Z-resume2/` (interrupted download and its resume), plus the first
attempt `…/20261218T034314Z-resume/`, kept as the record of a defect in this audit's own tooling. The rig's clone
ran at `47e8002f` with a clean working tree; every `NN-*` file name below is from those two directories.

**A, it installs: passed.** The published setup built, packed, configured and served on both cards from a directory
whose every path is inside `~/phase7b` (`04-config.txt`: its own `build-hip/maya-ds4`, `--max-context 32768`,
`--reserve-mib 3072`, `--tp 1`), reaching `ready:` in 51.0 s and 48.0 s (`07-scored-report.log`'s start records;
the functional step's own start line says 51 s), with pictures on and no CPU-lane fallback (`05-engine.log`,
`05b-engine.log`).

**One expectation in §5 row 3 was wrong, and it was the load-bearing one.** The published installer does no digest
check at all on a GGUF set it finds already present: `03-setup.log` carries zero `checking … sha256` lines for
278.1 GB, while the same step prints one per pinned file for an EXL3 quant. §3's "re-hashes files already on disk"
line has been corrected, and `4ec2fc6c` moved the pass above the format branch. `pack_gguf.py` reads only headers
(`source_size`, `source_header_sha256`) and the pack's own `sources.json` keeps name, size and mtime, so a pack built
from damaged-but-right-sized shards would have indexed cleanly and served wrong weights.

**B, it answers: open for a stock install, and the gap is narrower than it looks.** What 7B's functional step ran was
the frozen 40-item text corpus over two starts - no function call, no tool-result turn, no picture through
`/v1/chat/completions`, although the vision tower loaded and the endpoint answered `images on`
(`05-engine.log:19`). But the seven kinds of `ds4-scored-smoke7.json` are not unmeasured on this route: every Phase 5
start asked them after its own items, and `docs/hardware-validation/raw/ds4-1214-phase5/runs/*/smoke.jsonl` records
7/7 on both arms, `tools` with `tool_calls: 1`, `vision` with its picture read from the pack's own `image_lookup`
path, `toolret` and `multi` the tool-result and restatement turns. What is missing is those seven against *this*
install - the build and config a first-time `--setup` writes - which is one start with `--smoke`, not a campaign:
§14's 7D-1.

**C, it is as good as published: passed.** Fresh GGUF route at 32768, thinking off, two starts:

| arm | overall | coding | TTFT median | prefill tok/s | decode tok/s | draft accept | answers repeated across its own starts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fresh-47e8002f, GGUF Maya-XS (2 starts) | **39/40 = 97.5 %** [87.1, 99.6] | 14/14 | 0.750 s | 147.8 | 88.4 | 0.883 | 40/40 |
| exl3-29, EXL3 2.9 bpw on the validated pack (1 start) | 37/40 = 92.5 % [80.1, 97.4] | 14/14 | 3.909 s | 30.5 | 34.2 | 0.794 | one start: no comparison |

McNemar's exact p = 0.500 (0 items passed only by EXL3, 2 only by the fresh route): the corpus does not separate the
two arms, and this one leans the other way from the published figure — recorded, not used to move §14's verdict,
whose interval covers both. Decode is 2.6× faster on the GGUF route, which is what the recommendation rests on. The
fresh answers match the published Phase 5 run on 13 of 40 items, while the fresh arm's two starts matched each other
on 40 of 40: a fresh install reproduces itself, not the published measurement. The EXL3 arm ran a single primary
start, so its row in the report's repeat table (40/40) compares one answer set with itself and proves nothing.

**D, the memory story: recorded for the installer's reserve only.** Free VRAM at the layer card, one line per start
(`05b-engine-internal.log`, six starts): 3010, 3036, 3028, 3036, 3036, 3036 MiB against `--reserve-mib 3072` — the
reserve is 36–62 MiB short at 32768 with no `short of the … reserve` warning printed, on every start. The R9700
reached 29.1 GiB of its 32 GiB mid-run (`05b-samples.txt`; its column is labelled `card1_vram_kb` and is sysfs
bytes), the 8060S kept 170–181 MiB. Not recorded: `MemAvailable` (the sampler wrote `mem_kb=` with no value in both
`05-mem-samples.txt` and `05b-samples.txt`) and any start with `--reserve-mib 1024` for comparison.

**7B-2, the interrupted download: passed on the rerun.** The interrupt was accepted only on proof of an in-flight
transfer — two consecutive growing samples past 2 GB — and the fetcher found by scanning `/proc/*/cmdline` for the
exact `-o <path>`, since `pgrep -f "cu[-]rl…"` returns nothing on this rig for a process it should match (checked
against a mimic: `pgrep -f` empty, the `/proc` scan finds it).

| | |
| --- | --- |
| left partial | 2,280,931,328 B of 21,359,426,432 B (10.7 %) at 105 MB/s; fetcher killed mid-stream, no writer left behind |
| the fetcher | `curl -sS -L --fail -C - … -o <shard> https://huggingface.co/peasantsmith/…/resolve/af3e71e812…/<shard>` |
| resume, first sample and lowest size ever seen | 2,280,931,328 B: **never truncated, it continued from the bytes on disk** |
| transferred by the resume | 19,078,495,104 B in 199 s (96 MB/s, build and pack included) |
| first 64 MiB, before vs after | same digest: what was already down was not rewritten |
| final size and digest | 21,359,426,432 B; sha256 equals the manifest pin *and* production's own copy of that shard |
| the installer's own check | `checking DeepSeek-…-00003-of-00005.gguf's sha256 …` — fetched bytes are checked, and the accepted digest remembered |

**Production untouched, before and after.** `21-production.diff`: "no difference: every production file kept its
inode, size and mtime"; the validated pack's index digests are identical either side of the cleanup
(`22-cleanup/production-pack-{before,after}.sha256`).

**Cleanup, as recorded in `22-cleanup/`.** `hardlink-audit.txt` lists all 26 files the staging tree held and whether
each shares an inode with `~/models`: four of the five shards were links (264 GiB apparent, 26.6 GiB of its own
bytes across 22 files — the refetched shard 3, the drafter, the vision tower, the pack index and tokenizer). Before:
160 GiB free on `/`, `~/phase7b` = 265 GiB. The clone with its build and venv (918 MB) and the staging tree, fresh
pack included, were deleted; kept first: `MAYA-BUILD.json`, `CMakeCache.txt`, `build-engine.log`, the config the
setup wrote, and the fresh pack's index. After: 186 GiB free, `~/phase7b` = 7.8 MB of evidence and drivers. Freed
26.6 GiB + 918 MB — the own bytes and nothing else, exactly as the audit predicted; the production shards' inodes and
mtimes are unchanged and their nlink went 2 → 1.

**Still open after 7B, and where each stands now.** The gate gap is closed (§13). What is left is measurement on the
rig, and it is gathered in §14: the seven functional expectations against a stock install, the reserve at the value a
stock install asks for and at 1024 with telemetry that reports `MemAvailable`, the HIP build time at this commit, and
7B-3 (one command fetching all 264 GiB, unrun, storage arithmetic in §2).

## 13. Phase 7C: release hardening, no hardware (2026-12-18)

CPU only, on the workstation: no rig, no download, no engine start, nothing pushed.

**One folder, one spelling.** `ds4_dir` (maya.py:10968) resolves `--model-dir` and builds everything else under a
resolved `--models-dir`, but the folder it reads back from a previous install's `--pack` was returned as written. Two
spellings of one folder are two folders to `==`, and a model sitting directly in `--models-dir` - the layout a
retained pack leaves - then read as a folder *inside* the models folder, so `ds4_vision_dir` (maya.py:10411) took
`d.parent` and sent the vision tower to the models folder's own **parent**: outside the folder the pack shares it
from, where the next quant looking for a tower finds nothing and downloads a second copy. `mm3_dir` (maya.py:11806)
had the same asymmetry and is fixed with it. macOS hands out temp folders under `/var`, a link to `/private/var`, so
this was reproducible on any macOS box without a rig - and any user whose models folder is a link
(`~/models -> /Volumes/NVMe/models`) hits it on Linux too.
`tools.test_setup_ds4.Vision.test_setup_keeps_flat_model_vision_inside_models_dir` is now the regression for it on
*every* system: its `--models-dir` is reached through a symlink made by the test, and it asserts the tower landed
inside the models folder rather than comparing two spellings. Confirmed to have teeth: with the `.resolve()` removed
it fails on Linux-shaped paths as well as here.

**What the three macOS `test_setup_ds4` failures were.** None was a missing-ROCm artefact, and none is skipped:

| failure | cause | fix |
| --- | --- | --- |
| `Vision.test_setup_keeps_flat_model_vision_inside_models_dir` | the defect above - the code disagreed with itself about the folder | maya.py:10982, plus the test made OS-independent |
| `MayaQuants.test_v1116_install_kept_by_the_setup` | the fixture spelled its temp folder as `mkdtemp` wrote it (`/var/…`) against a path the setup canonicalised (`/private/var/…`) | fixture canonicalised, assertions untouched |
| `Gguf.test_free_space_per_disk` | `linked_downloads` follows a shard's link with `os.path.realpath` - that is its whole job - while the test's mock disk table was keyed by the raw temp path, so every lookup raised `KeyError` and was swallowed by the `except (OSError, KeyError)` in maya.py:5467, reporting "no other disks" | mock table and lookups keyed canonically, both assertions untouched |

115 tests OK after this (`tools.test_setup_ds4`), `tools.test_maya_quants` 29 OK.

**What the remembered digests may be believed for.** Phase 7 put 278 GB of shards behind `ds4_verify_pinned`, so §12
went on to describe the memory as reading the files "once". That is what it costs, not what it guarantees, and the
guarantee is the interesting half. A record in `.maya-verified.json` attests to bytes, not to a name:
`record_believes` (maya.py:5117) re-reads the file unless the record still answers to its **size, mtime_ns, ctime_ns,
inode and device** *and* names a digest that is being asked for today (the fields: `tools/maya_import.py:25`). So -
with a record written by a passing check, and a file of the pinned name and the pinned length:

| the file as it now stands | believed? | why |
| --- | --- | --- |
| same bytes, nothing moved | yes | all five fields match; the fast path, no read |
| other bytes, same length, its mtime put back (`cp` with stamps, `rsync -a`, `touch -r`) | no | new inode, and ctime is when the inode changed |
| other bytes written into the same file, same length, mtime put back | no | ctime moved, and nothing in user space can set it back |
| another file's record landed on it (DeepSeek's other table, hard-linked: one name, one size to the byte) | no | inode and device name *which* file the record speaks of |
| the manifest pin changed, file untouched | no | the remembered digest answers a question nobody is asking |
| a record written before the identity fields existed | no | a record naming fewer fields than the file has is no proof at all |

Six cases in `tools.test_setup_ds4.AVerificationIsOfBytesNotOfAName`, five of them one per identity field to prove no
field is decorative, each asserting the read happened and the record was written back true. The one hole left is a
record file an attacker rewrote whole, which is outside what any checksum-on-disk can defend: whoever can write
`.maya-verified.json` can write the model too.

**The AMD context ceiling, now tested** (`TheAmdContextCeiling`, 5 cases). On the 32 GiB card and 124 GB of RAM this
route was measured on, the memory's own arithmetic asks for 262144; `ds4_setup_context` takes 32768 on HIP for
`1214-maya-xs` and nothing else is capped - not CUDA, not this pack's EXL3 route, not Maya-S. Through
`set_up_ds4`: with `--yes` and no `--context` the config is written at 32768 and the line the user reads says it is
"the longest this pack holds its VRAM reserve for on these AMD cards" [what it printed then; see §11's note - the
pack holds that reserve at neither 32768 nor 65536, and the line reads differently now]; with `--context 65536` the
config keeps 65536 and the warning names both numbers, the measured shortfall, and "Your context, your call". Item 5
of the plan is therefore verified, not assumed.

**Two suites joined the publication gate**: `tools.test_setup_ds4` and `tools.test_maya_quants`
(`publish.sh`, gate block). Nothing in that gate called `ds4_model_step` before, which is the whole reason a GGUF
model set could be accepted on presence and size alone through two publication rounds. `tools.test_maya_hip` stays
out on purpose: it needs a ROCm install, and on a machine without one its 7 failures say only that.

**One claim retracted.** §12's last line said `tools.test_r9700_strix_regressions` fails when it runs concurrently
with `tools.test_khv_prod_stability`. Three attempts to reproduce it - each with a full `prod-stability` run
overlapping the 16-test r9700 suite, and a look-alike `maya-ds4 --model …` process planted in the process table on the
second - came back clean, and the gate itself runs every suite to completion before starting the next, so no suite
there reads another's processes. What was seen once during Phase 7 was seen with a dozen other jobs in flight on this
box and is recorded as unreproduced, not as a property of the pair.

## 14. 7D: what is left to measure on the rig

Nothing here needs a download: all five shards are in `~/models`, and a staging tree of links plus a ~1 GB pack is
what 7B's cleanup proved costs 26.6 GiB of own bytes at most. Rig time in total: about 1 h 45 m, of which 7D-3 is the
long pole. Each step runs under its own unit, as §5's lesson says, and writes its own evidence directory.

| step | asks | rig time | disk |
| --- | --- | --- | --- |
| 7D-1 | the seven functional expectations against a stock install | ~20 min | ~3 GiB |
| 7D-2 | the reserve at 3072 and at 1024, with telemetry that reports `MemAvailable` | ~35 min | ~3 GiB |
| 7D-3 | the HIP build time at this commit | 30-60 min | ~10 GiB |
| 7D-4 | 7B-3: one command fetching all 264 GiB | 72-96 min of transfer | needs ~280 GiB: a storage decision, not a command |

**Telemetry, corrected first.** 7B's `mem_kb=` came out of the sampler empty because of how it was read:
`grep "^MemAvailable" /proc/meminfo | cut -d" " -f2` on a line like `MemAvailable:    9145312 kB` selects field 2 of a
colon-and-*several-spaces* split, which is a blank field. `awk '/^MemAvailable:/{print $2}' /proc/meminfo` is the
same reading with the whitespace runs collapsed. Better still, do not hand-roll it: `ds4-scored-run.py` already
samples engine RSS, `MemAvailable`, per-card VRAM and GTT into `start-summary.json`'s `peaks` - which is where the
Phase 5 report's memory table came from - and it is the numbers 7D-2 needs. Hand-written samplers are how a hole in
one's own instrumentation goes unnoticed for a whole phase.

**7D-1 - does a first-time install answer the seven?** (closes acceptance B)

```bash
# rig-01, from a clean clone at the published commit; weights are links into ~/models, no download
R=~/phase7d; mkdir -p $R/models && cd $R
git clone -q --branch development https://github.com/iTechMedic/kestrel.git kestrel
for f in ~/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS/*.gguf; do ln "$f" $R/models/; done
$R/kestrel/kestrel.sh --setup --backend hip --model deepseek-1214-maya-xs --gpus 0,1 \
  --models-dir $R/models --context 32768 --port 8392 --no-start --yes          # own build, own pack, own config
systemd-run --user --collect --unit=phase7d-smoke -p WorkingDirectory=$R \
  python3 kestrel/tools/hardware-validation/ds4-scored-run.py --tree $R/kestrel \
    --bench-config $R/models/maya-ds4.json --pack $R/models/maya-ds4 \
    --arm fresh --start-index 1 --out $R/evidence/smoke-1 \
    --corpus kestrel/tools/hardware-validation/bench-subset-40-v2 \
    --smoke kestrel/tools/hardware-validation/ds4-scored-smoke7.json \
    --ctx 32768 --port 8392 --expect-starts 1
```
Accept: `smoke.jsonl` 7/7 `ok` with `tools` carrying `tool_calls >= 1`, `vision` carrying a `picture_from` inside
`$R` (not the pack it was linked from) and `toolret`/`multi` `ok`; `start-summary.json` with no `GPUReclaim`
fallback line and `pack_modified` false. Runtime as measured here: 48-57 s to ready, 155-175 s for the forty items,
the seven prompts after them.

**7D-2 - the reserve a stock install asks for, and one it can meet.** Four starts of the *same* pack at 32768, two at
`--reserve-mib 3072` (what the installer writes for AMD) and two at 1024, the value the published measurement was
taken with, each a copy of `$R/models/maya-ds4.json` with that switch changed and passed as `--bench-config`. Accept:
the free-VRAM-at-the-layer-card numbers reproduce 7B's 3010-3036 MiB against 3072 asked, so the 36-62 MiB gap is a
constant of the build rather than a fluctuation; whether 1024 lands at its ask or is short the same amount, which is
what tells the two explanations apart (a floor the engine cannot honour, versus overhead charged to the reserve);
`peaks.memavailable_gib` present and non-zero for all four; and either an explicit engine warning about the reserve or
a recorded absence of one, on every start. Nothing here changes production's own config, and `--reserve-mib 1024`
starts are made against `$R`, never against the production config.

**7D-3 - the build.** §2's one row that 7B could not fill, because the setup reused a build made earlier in the same
arm (`03-setup.log:21`). Time the build step alone from a clean clone on the rig -
`time ./kestrel.sh --build --backend hip` (or `--rebuild` through the setup, which takes the same path) - and record
the elapsed seconds, the two `--offload-arch` names it compiled for, the compiler and ROCm versions, and the
`MAYA-BUILD.json` it writes, next to the `MAYA-BUILD.json` 7B kept from the `47e8002f` build.

**7D-4 - the whole download.** Only with a storage decision: 186 GiB free against ~280 GiB of pinned GGUF, and
`~/models` may not be touched (production reads it). What it would add over 7B-2 is the end-to-end single-command
path and 264 GiB of continuous transfer endurance; everything else - pin verification, resume, digest of the resumed
file - is already measured in §12.

**Stop conditions** are §9's, unchanged: a production file's inode, size or mtime moves; a hard link resolves outside
`$R`; the layer card reports under 256 MiB free at a layer card; an engine start exceeds its §6 budget. **Rollback**
is §7's, with §12's numbers in mind: the staging tree's own bytes are 26.6 GiB at most, deleting links frees nothing,
and the evidence directory is kept.

## 15. The CPU release checks on this Mac (2026-12-18): what fails here, and under what heading

`docs/RELEASE-CHECKS.md:28` gives the two commands a release manager always runs:

```
python -m unittest discover -s serve -p "test_*.py" -t .
python -m unittest discover -s tools -p "test_*.py"
```

Both were run from a clean clone of `3b2957d5`, on macOS (Darwin arm64), with the system `python3` - no test venv, no
ROCm, no CUDA, and this checkout has never run `setup.py`. They do not come out green here, and it matters what each
failure is before anyone calls it a blocker:

| count | what the failure is | heading |
| --- | --- | --- |
| 21 | a test compares a path against what `mkdtemp` returned, and `$TMPDIR` on macOS lives under `/var`, which is a link to `/private/var`: the code's answer is canonical, the test's is not | test defect, macOS only |
| 7 | `structured output requires jsonschema (python -m pip install jsonschema)`: the server answers 400 with the pip line, which is what it is meant to do; this interpreter has never installed `setup.py:33`'s list | the checkout is not set up |
| 5 | `llama.cpp's gguf-py was not found: run setup.py` - a clone does not carry `third_party/llama.cpp`, `setup.py:862` fetches it; they are reported as errors and the run exits non-zero although what they mean is "not applicable yet" | the checkout is not set up |
| 4 | serve's delete and switch tests: a file that should be gone is still there, and `Service.deleted` was never set at all | hypothesis, needs a Linux arm |
| 3 | `test_maya_hip` reads ROCm paths and `test_qwen4moe_hw_scripts` got `not on PATH: ninja` | needs a GPU toolchain |
| 3 | `test_setup_intel` expects `integrated GPU: not supported` and gets the earlier macOS guard's answer; `test_setup_ik2_small` asks the models page for a row (`inkling-2-small`) this machine's page does not carry | platform-blind tests, needs a Linux arm |

Totals: serve 1634 tests, 18 failures and 1 error, 133 skipped; tools 2119 tests, 24 failures and 9 errors, 90
skipped. Every one of the 52 was reproduced in the development worktree at the same commit, so none of them is
something a clean checkout hides, and none of them is in the seventeen checks `publish.sh` gates on: all seventeen
passed on this machine inside the rehearsal, including the two added this phase.

The 21 are one family - the same family as the two folders closed at `maya.py:11807` and `maya.py:11808 - and the fix
each time is one line at the fixture (`Path(tempfile.mkdtemp()).resolve()`), which is what `test_setup_ds4.py` already
does and what `test_maya_own_quants.py` now does. They are worth doing in one pass: a contributor on a Mac cannot get
a green suite until they are, and a suite that cannot go green on a contributor's machine is how its failures stop
being read.

The 4 are the only ones with a product question in them. `finish_delete` (`serve/server.py:4335`) takes the path out
of the note and uses it as it stands, with nothing resolving it, so on a root that is a link the file it means may not
be recognised - the same shape as the pack-folder defect, one layer up. It is a hypothesis, not a finding: on Linux
`$TMPDIR` is not a link, so the four tests pass there and nothing has been shown about a real install. What would
settle it is one arm of the four delete tests run against a model directory reached through a link, on the rig, where
`~/models` is a real path - and if a user's home is a link, that is not a hypothetical path.

Two lines for whoever next edits `docs/RELEASE-CHECKS.md`: those two commands cannot see the six suites under
`tools/hardware-validation/` (`test-khv-scored.py` and friends are not importable names, and the folder is not
searched), which is why `publish.sh` runs them by path instead; and the line names no interpreter, while `jsonschema`
and `gguf-py` both have to be present before 12 of these tests mean anything. The runbook's
`~/venvs/kestrel-test/bin/python` is that interpreter, and `setup.py` provides both packages.

The four delete tests are the ones with a product question in them, and §16 is the arm that answers it: they came
back a finding, on Linux as well as here, and are fixed.

## 16. 7D as run (2026-12-18): the seven on a stock install, the reserve at both settings, the build, and what 7D found

Publication stayed on hold for this. What the rig ran is the **sanitized replay** of this line as it stood before the
fixes below - `57a17af2` in the rig's clone, from a bundle, which is `757f5916` here with the raw evidence folded out
and the host's paths left out of it: the same commits in the same order, the tree a user would get. It is *not* the
published `development` branch, and nothing here should be read as a fresh install from GitHub (that stays §12's open
item). Everything ran in `$R=~/phase7d`: its own clone, its own ROCm 10.1 build, its own pack, its own config, its own
port. The weights are hard links into `~/models`, and all five still share the inode of their production originals;
`00-production-before.txt` and `05-production-after.txt` carry name, inode, size and mtime of every production file
before and after - nothing moved. The tree shows 265 GiB, of which **921 MB are its own bytes**; the rest are
production's, reached by link. The rig's root: 185 GiB free, 91 % used.

Evidence is committed on the private side at `raw/phase7d-20261218/` - its `README.txt` says what every file is, and
`publish.sh`'s raw rule keeps the folder off the public line - and stands on the rig as written under `$R/evidence/`:
`20261218T060341Z-7d1/` (06:03-06:21Z: production's inventory either side, the arm's inodes, `03-MAYA-BUILD.json`,
`03-binary.sha256`, `03-setup.log` with the stock command and its `real` 17 min 59 s),
`20261218T062258Z-7d1-smoke/04-func/` (06:22-06:26Z: `smoke.jsonl` - the seven rows the table above is read from - and
`answers.jsonl`, the forty from the same start, with its engine log and start summary), and `20261218T062854Z-7d2/`
(06:28-06:38Z: both configs and the one-line diff between them in `00-header.txt`, one directory per start with its
engine log and its six items, `02-engine-lines.txt` with the four starts' reserve and expert lines side by side, and
`03-comparison.txt`, the table below as it was folded). The logs themselves stay out of git, as every log in this tree
has: their sha256 and sizes are rows in `RAW_INDEX.sha256` (176 of them now), and the lines the report quotes are
committed beside them - `03-setup-lines.txt`, `04-func/engine-lines.txt`, `02-engine-lines.txt` - so every number
below can be read without the rig in reach.

### 7D-1: acceptance B closed - a stock install answers the seven

The stock path - `kestrel.sh --setup --backend hip --model deepseek-1214-maya-xs --gpus 0,1 --models-dir $R/models
--context 32768 --port 8392 --no-start --yes` - then the seven functional prompts through `ds4-scored-run.py --smoke`:

| prompt | what it asks | as answered | ok |
| --- | --- | --- | --- |
| reason | reasoning over a scientific question | 1954 reasoning chars, 502 produced, `stop` | ✓ |
| coding | a `weekdays(…)` function | `def weekdays` present, `length` at its 256 budget | ✓ |
| tools | the weather, with a tool and no result | **1 tool call**, finish reason `tool_calls` | ✓ |
| vision | describe a picture | 128 tokens, `picture_from` inside `$R/kestrel/tools/hardware-validation` - the arm's own copy, not the folder it was linked from | ✓ |
| facts | the three longest rivers | answered, `stop` | ✓ |
| multi | a second turn that leans on the first | answered (`pixel`) | ✓ |
| toolret | the tool's answer fed back | restated: 340 prompt tokens carried it, 14 produced, `stop` | ✓ |

The same start answered all forty frozen items - `asked 40, answered 40`, 205 s wall, 72 s to ready - and grades
**38/40** under the frozen scorer in the rig's sandbox (`05-score.txt`, with the command that produced it beside it):
`rsn-01` failed on `got 0.286286, wanted 16643.4`, `rsn-03` on `got 51585, wanted 51575`. One start of one route is
not a comparison, so that 38 says nothing about Phase 5's 37/40, which was two routes of three starts each measured
against each other. Before any of it scored, the subset loader proved the corpus's lineage (`40/40 items and answers
byte-identical to bench-corpus`, with the 17 budget lines the subset manifest declares) and the digest the start
recorded - `8d1d0315…` - is the one the frozen corpus carries at this commit, which is what 7B's interrupted download
and 7C's manifest checks were about. `pack_modified: false`; no `GPUReclaim` fallback line in its engine log; and the
engine that answered is the one this arm built, `e2e834d00ab5…`, which is what `--expect-sha` holds a start to.

### 7D-2: the reserve asked at 3072, and at 1024

One pack, one engine binary, two configs that differ in one argument (`00-header.txt` carries the `diff`: the single
line `"3072"` → `"1024"`), four independent starts in ABBA order, six timed items plus the seven prompts in each.

| asked | the engine's own reading at the memory plan | floor of free VRAM over the run | experts on the layer card | experts on the APU helper | helper GTT | `MemAvailable` floor | decode tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3072 (a, d) | **3036 MiB free**, both starts | **2729 MiB**, both | 2687 of 15744 · 20.15 GB | 13057 · 93.2 of 98.0 GB | 87.0 GiB | 14.42 / 12.69 GiB | 90.7 / 90.8 |
| 1024 (b, c) | **1178 MiB free**, both starts | **871 MiB**, both | 2960 · 22.09 GB | 12784 · 91.3 GB | 85.2 GiB | 13.01 / 12.87 GiB | 92.7 / 92.8 |

In the order §14 asked:

* **The plan at 3072 reproduces.** `ds4: CUDA0: 3036 MiB of VRAM free with everything loaded (the reserve 3072 MiB)`
  in all three starts made at 3072 - 7D-1's among them, and §18's two - inside 7B's 3010-3036. The plan comes in 36
  MiB *short* of the ask, and short by the same 36 every time: that is the test §14 set, and it holds. The 1024 side
  does not repeat at all - 1178 here, 986 and 966 in §18, a spread of 212 MiB on one binary and one pack - and §18
  names the file the difference comes from.
* **The reserve is a sizing target, not a floor a run stays above.** At the memory plan the two asks land within
  36 MiB of what was asked - 3036 against 3072, 1178 against 1024 - and across the requests both fall by the *same*
  307 MiB (3036 → 2729, 1178 → 871). The engine has a story for part of that: *"CUDA0 keeps 192 MiB free beside the
  1024 MiB reserve (measured on this PC: the start and the requests allocate that much after the memory plan)"*, from
  `src/core/vram_late.hpp`. §18 says why the 192 must not be read as a constant: it is one row of the pack's own
  record (`maya-ds4/vram-late.txt`, keyed by card, context, seqs, tp, chunk, drafter, vision and share, the MiB after
  a tab), the engine re-measures that row as it runs, and this card's row for the drafting configuration has now been
  seen at 192, 224 and 448. Comparing a stored sample with a run total explains nothing; what holds across both
  settings and both phases is that neither ask is met during a run. Asking 3072 does not keep 3072 free; it sizes
  where the layers and experts go.
* **What the bigger ask buys, and what it costs.** 273 experts move off the layer card to the APU helper - 1.94 GB by
  the engine's own `experts 20.15 GB` → `22.09 GB`, +1.8 GiB of helper GTT - and decode costs 2.0 tok/s, 2.1 %.
  `MemAvailable` stayed at 12.69 GiB or above in all four, nothing was OOM-killed, no allocation failed, no
  `GPUReclaim` fallback line appeared, and `pack_modified` was false in every start.
* **The limits of this reading.** Six items per start, not forty - `--limit 6`, which the runner's own help calls "a
  smoke, not evidence", and this section treats it that way. These floors are therefore *not* the same measurement as
  §12's 590-629 MiB - that is where a run through all forty items at 1024 asked lands - and the two must not be quoted
  against one another. §18 is that forty-item measurement, run afterwards on the next candidate. Ready times
  (48-93 s) spread by more than the reserve explains - each reserve appears among both the quick and the slow
  starts - and page-cache warmth is the suggested cause of that spread, not a measured one.
  `peaks.gpureclaim_gib` is a counter, not this start's
  allocation, and is not compared across phases.
* **The decision left here, with the number known.** 3072 stays the AMD default: it is what the safety story of §6 and
  §12 assumes, and its cost is now measured at 2 %. AMD's default could go to 1024 and recover that 2 % - it was
  stable here too - but on a shorter run than the one that found the shortfall, so that is the owner's call rather
  than this phase's. §18 has since run the forty-item comparison, on the next candidate and on this pack: the two
  settings fall the same distance short of the ask (343 and 556 MiB at 3072, 345 and 558 at 1024), so by §17's own
  criterion the 2.2 % is the whole story for headroom, and 3072 now stays the default by decision rather than for want
  of a measurement. What is no longer supportable is any claim that the reserve is held *during* a run, at either
  setting; `maya.py`'s note and the setup's ceiling warning carry both phases' measured ranges (§16 and §18) instead of
  the EXL3 arm's figures, which is what §15's correction asked for.

### 7D-3: the build, timed - §2's row 7B could not fill

One clean HIP build from a clean clone, then reused by every start above: configure to linked engine **7 min 10 s**
(`build-hip/CMakeCache.txt` 01:03:55.14 → `build-hip/maya-ds4` 01:11:05.20, 151 objects); the whole setup 17 min 59 s
(`real`: build, pack, vision tower, config). `MAYA-BUILD.json`: `backend hip`, `src 2cf39a70fed5ffe5`, **archs
`gfx1151` and `gfx1201`**, `rocm /opt/rocm-10.1`, `gpu_ids [0, 1]`, `targets [maya-ds4]`; the offload list compiled
for also carries the bundled `gfx1100`. Compiler AMD clang 24.0.0git (ROCm llvm `d6f6cb69`). Against the
`MAYA-BUILD.json` 7B kept from the `47e8002f` build: the same two archs and the same ROCm line, at a commit four
phases later.

### 7D-4: skipped, on storage

185 GiB free against ~280 GiB of pinned GGUF, and `~/models` is production's. What this would have added over 7B-2 is
the single-command end-to-end path and 264 GiB of continuous transfer; the parts that could fail - pin verification,
a shard interrupted and resumed from the bytes it had, the digest of the resumed file - are measured in §12.

### What 7D found, and what changed because of it

1. **The Models page never offered DeepSeek-V4.1-Flash-1214's optional EXL3 route.** `maya.DS4_QUANTS` carries
   `1214-exl3`; `serve/model_pull.py`'s `DS4_OTHER` did not, so the page showed no row for it and the repo's own
   cross-check of the two lists - `serve/test_model_api.py`, `OtherQuantsTest.test_the_setup_lists_match` - failed on
   Linux and macOS alike. The row is in, with its maker; the test passes, and `setup_command` sends it as
   `--model deepseek-1214-exl3`, the id the setup already resolves (`Q.DS4_1214_EXL3_QUANT`).
2. **One folder, one spelling - §15's hypothesis, now a finding.** On a models folder reached through a link - a
   migrated home, `~/models -> /Volumes/models`, macOS's `/var` - a config spells its paths as it was given them
   while the delete note and the plan work every path out to the folder it really is. Read as two folders, three
   things go wrong: the model the page deleted is never deleted (`finish_delete` answers "not one of these configs"
   and drops the note), a delete of a quant's files replies `files: true` and leaves its GGUF parts on the disk,
   and - the direction that matters - a model's own folder reads as a leftover nothing uses, which the page then
   offers up for deletion. `delete_plan` and `leftovers` now resolve what a config runs from, and
   `Service.models_root()` returns the folder rather than the spelling of it. Two tests:
   `serve/test_models.py`'s `test_a_models_folder_reached_through_a_link` and `serve/test_qwen4moe_models.py`'s
   `test_the_same_folder_reached_through_a_link`. Both fail on the pre-fix source with exactly these symptoms and
   pass after. A sentinel arm - the fixture holding external files, a sibling quant's files and a second config as
   watchers, run on macOS and on the rig, with the root spelled as itself and through a link - showed that nothing
   outside the model's own set was ever touched: once the folder was recognised at all the defect was always
   *under*-delete with a success reply, never over-delete.
3. **The harness mistook its own wrapper for a production engine.** Four starts refused with `refusing to start: an
   engine is already running - pid … systemd-run … --pack …/maya-ds4`. `systemd-run --wait`, `sudo`, `timeout` and a
   shell's `-c` carry the child's argv - the pack path among it - and outlive the exec, so the loose reading of
   "whatever argv names the pack is an engine" refused a start on account of the command line it was itself running
   under. The gate now exempts only this run's own ancestry from that loose clause: another process with the same
   argv, unrelated to us, still stops the start, and a process that calls itself a Maya engine is refused wherever it
   sits. `test-ds4-scored.py` covers all three cases.
4. **`test_sse_sets_tcp_nodelay` (`4 != 1`) was a test, not a defect.** `getsockopt` hands back a whole int and macOS
   reports a set `TCP_NODELAY` as 4 where Linux reports 1; the assertion now asks for what it means - the option set -
   and passes on both.

### 7D's test accounting: the 52, by ID

§15 left "52 reported, 43 categorized". `raw/macos-cpu-suite-20261218/discover-serve-and-tools.log` holds 52 FAIL and
ERROR **lines** for **44 distinct tests**: `StructuredResponses.test_invalid_output_never_leaks_as_a_delta_and_usage_is_retained`
is reported 8 times and `test_maya_hip…test_report_rocm_path_inside_and_outside_home` twice - a failure and its
teardown error. `failures-by-kind.txt` counts those lines in its headings (25 + 21 + 5 + 1 = 52) while naming 45
entries, one id under two headings; every one of the 44 is named there. The 43 were §15's prose rows, collapsed. With
each assertion line read, the 44 sort like this:

| count | heading |
| --- | --- |
| 22 | a raw `mkdtemp` path compared with the canonical one - macOS keeps `$TMPDIR` under `/var`. One more than §15's 21: `test_setup_qwen4moe.Backends.test_a_pc_with_no_usable_gpu_is_a_cpu_pc` asserts `/private/var/… != /var/…` and was filed under OTHER. §7C's portable-fixture rule (`Path(tempfile.mkdtemp()).resolve()`) is still the cure, still open |
| 4 | **product defects**: the three delete/switch tests above plus `test_the_setup_lists_match`. Fixed here; they pass |
| 7 | `jsonschema` not installed on this interpreter: the server's 400 carrying the `pip install` line is the designed answer |
| 6 | `gguf-py` not fetched in this checkout - the five `unittest.test_*` import errors plus `test_ds4_drafter_from_gguf`'s; `setup.py` brings both |
| 5 | tests that read one platform: `test_setup_intel…test_integrated_refused`, `test_setup_ik2_small` ×2 (`KeyError: 'inkling-2-small-iq1_s-mix'` - the page gates Inkling to AMD/Linux, correctly), `test_maya_hip` ×2 (its report line says `linux` while `## System` says macOS). All five pass on the Linux rig, which is what makes them test defects and not gaps |
| 1 | `ninja` not on PATH here |

44 distinct, 4 of them product defects closed by this phase, none of them in the seventeen suites `publish.sh` gates
on. Both discovery packages were then re-run here, same interpreter and same two commands, at this candidate and at
the published `47e8002f`: **`serve` 1634 tests 18F/1E → 1636 tests 14F/0E**, the 14 all the `jsonschema` family, the 5
lines gone being the four defects above plus the `TCP_NODELAY` assertion, and the 2 tests gained being the new link
tests; **`tools` 2119 tests 24F/9E → 2120 tests 24F/9E**. The first run of `tools` after the fix did carry one line
more, 25F, and that line was the only thing that moved in either direction: `test_setup_ds1214_unsloth`'s
`ModelsPage.test_rows_and_setup_command` pinned the 1214 page's rows *without* the EXL3 route, so it failed the
moment the row was added. It now pins the row, its maker, its name and the id its setup command asks for - and says
the same in one place in a test of its own, `test_the_exl3_route_is_a_row_of_its_own` - which is a contract that had
to move with the change, not a behaviour regression; the package came back at the same 24F/9E with those two in it,
one test more collected. Every other line in both packages is the same test failing for the same reason as at the
published commit, the largest of them the `$TMPDIR` spelling family §7C left open
(`test_their_table_file_on_disk_is_never_used` among them: it fails run alone and in the package alike, on
`/private/var` against `/var`).

## 17. What 7D left open, and the exact commands that would close it

Publication stays on hold for the moment; what stays open after this run is three things, and only one of them needs
a volume bought.

**7D-4, the download a new user actually runs.** Proven so far: the pinned manifest's digests verified, one shard
interrupted mid-flight and continued from the 2,280,931,328 bytes already on disk rather than truncated (§12), and the
resumed file's digest matching. Never proven: one `--setup` command pulling all 264 GiB, on a filesystem with room for
it. The rig's root has 185 GiB free, so this waits on storage rather than on a plan. Budget it in hours: §12's
interrupted shard recorded bytes and its first resume sample but never a throughput, so nothing measured here says how
long 264 GiB takes on this link, and §2's disk figure (~280 GiB of pinned GGUF against the pack's own bytes) is the
only scale reference there is.

    df -BG /volume                     # wants >= 300 free; the models root must not be ~/models, which is production's
    R=~/phase7e; mkdir -p $R; cd $R
    git clone <the published repository> kestrel && cd kestrel
    git checkout development           # a plain clone lands on main, which is not the release branch (§11)
    time ./kestrel.sh --setup --backend hip --model deepseek-1214-maya-xs \
        --gpus 0,1 --models-dir /volume/kestrel-models --context 32768 --no-start --yes   # the pull, then 18 min
    # the seven prompts against that install before anything answers for real (§7D-1's command), then stop

Accept it on: the setup finishing unaided, `MAYA-BUILD.json` naming both `gfx1201` and `gfx1151`, the five shard
digests matching the pinned manifest, and the seven answered by the engine the setup built (`--expect-sha` from its
own `MAYA-BUILD.json` era) - no reconfiguration between the download and the answers.

**The reserve at forty items, not six.** §16's floors are `--limit 6` deep; §12's 590-629 MiB is forty items deep at
1024 asked. The same comparison, both reserves, ABBA, the six dropped, is four starts of (72-93 s to ready + ~205 s of
items + the seven) - about **25 minutes** of rig time:

    for arm in 3072 1024; do for i in 1 2; do
      ~/phase7d/kestrel/.venv/bin/python tools/hardware-validation/ds4-scored-run.py \
        --tree ~/phase7e/kestrel --bench-config $R/$arm.json --pack $M/Maya-XS/maya-ds4 \
        --arm r$arm --start-index $i --out $R/$arm-$i --corpus tools/hardware-validation/bench-subset-40-v2 \
        --smoke tools/hardware-validation/ds4-scored-smoke7.json --ctx 32768 \
        --venv ~/phase7e/kestrel/.venv/bin/python --expect-sha $(sha256sum ~/phase7e/kestrel/build-hip/maya-ds4 | cut -d' ' -f1) \
        --max-engine-seconds 2400 || break 2; done; done      # no --limit: this one is evidence
    grep -hE 'MiB of VRAM free|keeps .* beside the|holds [0-9]+ experts' $R/*/engine.log

Accept it on: the memory-plan reading within the same few MiB in both starts of a setting, the floor over forty items
measured - if 1024 asked falls under ~500 MiB at forty the way §12 saw, and 3072 does not, that is the argument for
keeping the AMD default at 3072 written in numbers instead of intent; if both fall the same distance, the 2 % is the
whole story and 3072 should probably come down. Either way the ask buys placement, not headroom.

**65536 context, if it is ever to be a recommendation rather than an instruction.** It has never run on this pack at
all. [what 7 left open, and what Phase 8A ran later the same day on this same machine: six starts read this pack's
GGUF form to the top of a 65536 window at the shipped 3072 reserve, with one 32768 control, retrieval at
1 %/50 %/98 %, generation headroom, refusal past the window, and the memory of both settings -
`PHASE8A_1214_LONG_CONTEXT.md` §3-§5, §9. Scoped to that pack, ROCm 10.1, an R9700 with an 8060S, 3072 asked,
P2P off, one conversation at a time. The ceiling still stays 32768, which is what this item argues for: the reading
is an opt-in, not a lift.]
32768 is a recommendation because that is where the reserve was measured (§6, §16); `--context 65536` is honoured
with a warning naming that measurement, and nothing here argues for lifting the ceiling. To lift it honestly is the
same four-start comparison at 65536, watching `MemAvailable` (the APU helper already holds 93.2 of its 98.0 GB at
32768) and the engine's floor lines, with a rollback as simple as deleting the config: 32768 goes back by writing the
number again.

**Telemetry, as 7D-3 asked it corrected.** Every number in §16 is one of three things, kept apart: a line the engine
printed itself (`02-engine-lines.txt`), a scalar in its start summary (`peaks.*`), or a sample taken outside the run
(`01-outside-samples.txt` - the sampler that §12 caught writing `mem_kb=` with no value, now recording
`MemAvailable` floors). `peaks.gpureclaim_gib` is a counter of reclaimed bytes, not a VRAM reading, and no comparison
in this document crosses a phase with it. Whatever gets collected next should stay inside those three columns.

## 18. 7E as run (2026-12-18): the forty items at both reserves, and the candidate's installer and server

§17's one open measurement, authorized and run on rig-01 (R9700 gfx1201 + 8060S gfx1151, ROCm 10.1): the frozen forty
items, both reserves, four independent starts in ABBA order at `--ctx 32768`, one pack and one engine binary, no
`--limit`. Publication stayed on hold throughout, and no production config or process was touched.

**What was staged, and what was reused on evidence rather than on assumption.** The rig's tree is the sanitized
candidate `1ba4b1a849cb2ad5f673a83d9d68845b701ef8b4`, tree `8a74422c05b73bdafdc30e522c7739699e1bdafb`, `dirty: 0`. Its
delta from the 7D-accepted `57a17af2…` is 10 commits over 12 files, with no native input among them - no `src/`, no
`include/`, no `cmake/`, no `CMakeLists.txt`, no `third_party/ggml` - so 7D's HIP build was reused, proven by three
digests (`06-pack-and-build-identity.txt`): the engine binary `e2e834d00ab5…5ab140aec` byte-identical in the two trees,
`MAYA-BUILD.json`'s stamp `src 2cf39a70fed5ffe5` identical, and the venv's `pip freeze` digest identical (`9270f2ca65e3…`).
The pack was not copied: the candidate's own setup rebuilt it from the same five shards, and every tensor-bearing
artefact came out byte-identical to the accepted pack - `tensors.txt`, `engram.bin`, `expert-profile.bin`,
`sources.json` and the tokenizer files - with `ds4.txt` differing in the one line that records its own `model_dir`.
The three per-run caches (`lane-times.txt`, `lt-picks.txt`, `vram-late.txt`) differ by run, as they should.

| start | asked | the plan (engine line) | floor over the run (`peaks`) | short of the ask by | experts on the layer card | helper GTT | `MemAvailable` floor | decode tok/s | prefill tok/s | drafts kept | `length` finishes | score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| a · r3072 | 3072 | **3036 MiB free** | **2729 MiB** | 343 MiB | 2687 of 15744 · 20.15 GB | 86.99 GiB | 14.56 GiB | 85.14 | 141.0 | 4158/4751 (87.5 %) | 1 | **38/40** |
| b · r1024 | 1024 | 986 MiB free | 679 MiB | 345 MiB | 2989 · 22.30 GB | 84.99 GiB | 14.58 GiB | 87.41 | 151.4 | 4229/4804 (88.0 %) | 1 | **39/40** |
| c · r1024 | 1024 | 966 MiB free | 466 MiB | 558 MiB | 2989 · 22.30 GB | 84.99 GiB | 14.99 GiB | 87.79 | 30.6 | 4187/4767 (87.8 %) | 1 | **39/40** |
| d · r3072 | 3072 | **3036 MiB free** | **2516 MiB** | 556 MiB | 2687 of 15744 · 20.15 GB | 86.99 GiB | 15.13 GiB | 86.31 | 29.9 | 4174/4749 (87.9 %) | 1 | **38/40** |

* **The plan at 3072 reproduces; at 1024 it does not, and the reason is a file.** 3036 MiB in both 3072 starts, the
  same reading 7D's three gave, 36 MiB short of the ask every time. At 1024 the three starts made on this pack planned
  1178 (7D), 986 and 966 MiB: a 212 MiB spread on one binary and one pack. `maya-ds4/vram-late.txt` is where that
  lives - the engine's record of what the start and the requests allocate after the memory plan, one row per card,
  context, seqs, tp, chunk, drafter, vision and share, the MiB after a tab. This pack entered 7E carrying rows of 384
  (no drafter) and 192 (with one), written by the setup's own calibration at 3072; starts a and b appended 224 for the
  drafting configuration and c and d appended 448. 7D's 1024 start printed *"CUDA0 keeps 192 MiB free beside the
  1024 MiB reserve (measured on this PC…)"* and planned 154 MiB above its ask; 7E's two printed no such line and
  planned 38 and 58 MiB below theirs. So the 192 is one re-measured sample of a per-configuration quantity, not a
  constant of the build, and §16's arithmetic - 192 measured against 307 spent - compared a stored row with a run total
  and explained nothing. What the row does decide is the plan, which is why the same ask plans 192 MiB apart in two
  phases.
* **The arithmetic §17 asked for.** What the requests took out of what the plan left is 307 MiB in the first start of
  each pair (3036 → 2729, 986 → 679) and 500-520 MiB in the second (3036 → 2516, 966 → 466). Measured against the ask,
  the reserve came up 343 and 556 MiB short at 3072, and 345 and 558 MiB short at 1024 - the same distances on both
  settings, forty items deep as at six. §17 said which answer would decide the default: "if both fall the same
  distance, the 2 % is the whole story and 3072 should probably come down". That is the answer. §16's floor column
  stands (it is `peaks.card1:discrete:vram_free_mib`, per start); its "36 MiB over the ask" was a sign error, and its
  reserve bullet now reads as this section's mechanism.
* **What the bigger ask buys, at forty items.** 302 experts and 2.15 GB move off the layer card to the APU helper
  (2687 → 2989 of 15744, 20.15 → 22.30 GB), helper GTT 86.99 → 84.99 GiB, and decode costs 1.9 tok/s: 85.72 tok/s mean
  weighted at 3072 against 87.60 at 1024, **+2.2 %**, with the ordering holding in both pairs. Drafting acceptance is
  indistinguishable - 8332 of 9500 drafts kept (87.7 %) at 3072, 8416 of 9571 (87.9 %) at 1024, per-position rates the
  same shape - so the speed belongs to the experts on the card, as §16 said, and not to the drafter. Prompt tokens
  asked were the same to within one (11654 against 11653), so the two settings answered the same work.
* **The accuracy finding, which went the other way.** Both 3072 starts score 38/40, losing `rsn-01` and `rsn-03`; both
  1024 starts score 39/40, losing only `rsn-01` (`04-scores.json`, the frozen scorer in the rig's sandbox, rules v2,
  the digest each start recorded being `8d1d0315124198f6a6ae…`). `rsn-01` - `got 0.286286, wanted 16643.4` - is the
  length-capped item every 1214 start has lost, 7D's, Phase 5's and these four among them. `rsn-03` - `got 51585,
  wanted 51575` - tracks placement: it failed in all three starts made at 3072 across the two phases and passed in
  both made at 1024. Two starts against two, one item, a numeric-reproduction item whose margin is ten parts in fifty
  thousand: that is enough to stop claiming the bigger reserve is the safer route on accuracy, and not enough to
  prefer 1024 on it. What is measured is that *which* item is lost went with where the experts sat. That placement
  changes the numerics rather than riding along with them is a hypothesis, not a finding: these four starts never
  moved the experts on purpose and re-ran the corpus against them, which is what testing it would take.
* **The prefill numbers are not comparable, and that is worth reading before the table is.** 141.0 and 151.4 tok/s in
  the first two starts, 30.6 and 29.9 in the last two, with wall time doubling (176-185 s against 371-376 s). What was
  measured is the split: it falls between the halves of the ABBA, not across the reserve, since each reserve appears
  once on either side of it; decode held 85-88 tok/s in all four; and the setup's own calibration had read the pack's
  shards immediately before a and b. What was *not* measured is the mechanism - no start sampled its page cache - and
  the reading offered here is an inference: a and b took their experts from cache and c and d from the SSD, so prefill
  waited on those reads while decode, which waits on them either way, did not move. The ready times (48-51 s against
  63 s) carry the same inference, and §16's note is the same note. What the four starts do settle is that the reserve
  is not what splits them. A rerun that wanted prefill comparable would warm the cache before each start, and sample it.
* **Nothing else moved.** 40 asked and 40 answered in every start; one `length` finish per start (`rsn-01`'s own
  budget) and 39 `stop`; the seven functional prompts 7/7 ok in all four starts (`smoke.jsonl`, the same sidecar
  digest `c589f86127a2…`) - `tools` answering with `tool_calls: 1` and finish reason `tool_calls`, `toolret` answering
  from the tool result handed back to it (`The weather in Berlin is currently 21°C and clear`), `vision` describing a
  picture read from the arm's own `image_lookup` path -; `pack_modified` false and "pack untouched (13 files)" in all
  four; no `GPUReclaim` fallback line
  in any engine log; no allocation failure and no OOM kill; `MemAvailable` never below 14.56 GiB, its lowest sample of
  the whole campaign 14.58 GiB over 277 samples.
* **The candidate's installer and server, exercised the same day** (`08-cpu-suites.txt`, `09-models-page.txt`,
  `09b-models-page-keyed.txt`, `10-catalog-rows.txt`). On Linux, in this tree with its own venv (Python 3.15.3): the
  deletion and switching suites pass - `serve/test_models.py` OK with one skip, `serve/test_qwen4moe_models.py` OK,
  `serve/test_model_api.py` OK, and the three as one package OK with four skips - and so do `tools/test_maya_quants.py`
  and all 25 of `tools/test_setup_ds1214_unsloth`, `ModelsPage.test_the_exl3_route_is_a_row_of_its_own` among them. The
  external-sentinel arm ran on Linux in both spellings of the models root - as itself and through a link - with a
  sentinel file and directory outside the target: both `ok`, the sentinel's digest and directory contents identical
  before and after (`08-sentinel-real.txt`, `08-sentinel-link.txt`). Live, the routes the Models page uses answer 401
  without the api key and 200 with it (`/models`, `/v1/models`, `/api/models`, `/api/catalog`), `/v1/models` reports the
  loaded `deepseek-v4.1-flash-1214` with `n_ctx` 32768, and the catalogue the page draws its rows from -
  `/api/catalog`, 80 rows - carries the route this phase added: `deepseek-1214-exl3 · DeepSeek V4.1 1214 · EXL3 2.9 bpw
  · by LibertAIDAI`, beside the 1214 GGUF routes. The page's own HTML is a script shell, so the row was read where the
  page reads it rather than out of markup. **Read with Phase 8D (18 Dec 2026):** that row and the test named above are
  gone - the EXL3 quant of this checkpoint is deferred and the catalogue lists it on no PC that does not already have
  those files (`maya.DS4_DEFERRED`, `docs/MODELS.md`), so the row this item read is one less than it counted, and the
  page's own contract test is `ModelsPage.test_the_deferred_route_is_offered_nowhere`. What this section measured stays
  as it was measured. One harness note: serving a config straight out of an evidence folder makes
  `/api/models` answer `models: []`, because `Service.models_root()` is the folder the served config sits in
  (`serve/server.py:4170-4176`); the check was redone with the config in a models root, which is what the first
  version of it should have been.
* **The regressions, by test id, against the published `47e8002f`,** same machine, same interpreter, same two
  discovery commands: `serve` 1634 tests and 19 FAIL/ERROR lines, 12 ids → 1636 tests, 14 lines, 7 ids; `tools` 2104
  tests, 36 lines, 35 ids → 2120 tests, 33 lines, 32 ids. **Nothing newly failing in either package.** The five ids
  that stopped failing in `serve` are the four deletion/switching and list-match defects §16 closed plus the
  `TCP_NODELAY` assertion §16's item 4 re-wrote; the three in `tools` are `test_setup_ds4`'s portable-temp-dir and
  disk-space tests §13 fixed. Every survivor is the same test failing for the same reason as at the published commit,
  the `jsonschema`-absent family in `serve` and the `$TMPDIR`-spelling and platform-reading families in `tools` (§15).
* **The defaults, unchanged, and why.** 3072 MiB and 32768 stand; EXL3 stays optional and experimental; no engine
  argument, placement rule or quant default was touched this phase. §17's criterion now points at 1024 - the ask buys
  placement and 2.2 % of decode, and one accuracy item went the other way - but a default that leaves 466 MiB free on
  a 31.9 GB card was measured in two starts of one campaign on a headless rig, and the reserve exists so that a
  desktop has somewhere to go. Lowering it is the owner's call, and it wants its own floor measured on a machine with
  a compositor on it first. What this section does settle is that neither setting holds its reserve during a run, at
  six items or at forty, and that no claim of holding it is publishable.
* **Limits, so this is quoted correctly.** One pack, one PC, one ROCm, two starts per setting; `n=2` is enough to say
  the shortfall does not depend on the ask and not enough to rank the settings on accuracy. The floors are the
  runner's own `peaks` scalar and the engine's readings are rounded to 0.1 GB, so nothing here is claimed to a
  resolution finer than ~100 MiB. 65536 remains unmeasured on this pack, as §17 says [what stood at 7E's writing; later
  the same day Phase 8A read it to its top - `PHASE8A_1214_LONG_CONTEXT.md` §4, and §17's note above]. Two defects of
  this phase's own
  harness came out of the campaign and were not fixed, to keep the phase's scope: `ds4-scored-run.py:819` takes
  `--port` without a range check (a 6-digit value costs a start directory and a non-zero exit), and its Models-page
  curl needs the per-start api key and a port the server actually bound - which is why the page check became its own
  exercise after the four timed starts.

Evidence: `~/phase7e/evidence/20261218T162140ZZ-7e2/` - `00-header.txt` (the two configs, one line apart) with
`20-config-3072.json` and `21-config-1024.json` beside it, `01-outside-samples.txt` (277 samples),
`02-engine-lines.txt` (the four starts' reserve, expert, helper and late lines as printed), `03-comparison.json`,
`04-scores.json` (per-item verdicts), `05-speeds.json`, `06-drafting.json`, `07-floors.json`,
`06-pack-and-build-identity.txt`, `08-cpu-suites.txt` with `08-sentinel-{real,link}.txt`,
`09-models-page.txt`, `09b-models-page-keyed.txt` with `09b-api-models.json`, `10-catalog-rows.txt` with
`10-catalog.json` and the three `*-server.log` files of those page checks, `log-{a,b,c,d}.txt` and the four start
directories with their `answers.jsonl`, `smoke.jsonl`, `engine.log` and `vram-late.txt`. `04-models-page.html` and
`05-v1-models.json` are the first page probe's two artefacts, kept because they are what showed the routes sit behind
the api key; their numbers collide with `04-scores.json` and `05-speeds.json` by sequence only. Raw evidence stays
private; the digests and the readings it supports are in this section.
