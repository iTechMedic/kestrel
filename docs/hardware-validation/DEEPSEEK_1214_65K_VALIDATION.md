# DeepSeek-V4.1-Flash-1214 (Maya-XS GGUF) at 65536 context — rig-01, ROCm 10.1

Runs: 2026-12-16 21:35-21:49 local, eight independent engine starts, ~12 min of engine time.
Evidence: `rig-01:~/ds4-1214/run1..run8/` (`config.json`, `engine.log`, `result.json`, the run's
own frozen slot directory), driver `~/ds4-1214/validate.py`, download log `~/ds4-1214/dl.log`,
fetch script `~/ds4-1214/fetch2.sh`, pins `~/ds4-1214/download-summary.json`.
Nothing here is inference unless marked.

## 1. Provenance

| | |
|---|---|
| integration tree | `integrate/upstream-f8cbd3e0` @ `345af28f` (upstream v1.2.19 `f8cbd3e0`; D1 fix `e91088e9` plus six test/docs commits) |
| engine binary | `rig-01:~/kestrel-build-f8cbd3e0-hip/maya-ds4`, sha256 `be9506ddfacbd7efdcd8c81ce28aca24a7baebeb189874f7a29a68448d6595d6`, linked 12-16 19:45 |
| does it carry the D1 fix | yes: the build's source tree `~/kestrel-src-f8cbd3e0` holds the masked seq read (`kSeqNoAddBit` in `src/core/glm_window.cu`, `include/maya/core/glm_win_wait.hpp`), `CMakeFiles/maya_engine.dir/src/core/glm_window.cu.o` rebuilt 19:06, before the 19:45 link. The rsync copies mtimes, so "newer than" alone is not proof — the object/link order and the grep are |
| D1 HIP tests, re-run as committed | `hip_glm_win_lane_wait`, `hip_glm_win_lane_wait_unmasked`, `hip_glm_win_lane_wait_skip_policy`, `hip_glm_peer_mailbox`: 4/4 passed (22.5 s); `ninja: no work to do` first, so the binaries matched the committed sources |
| front end | production venv `~/kestrel/.venv` + `serve/server.py` from the integration tree; `MAYA_NO_OPEN=1`, API on 127.0.0.1 only |
| hardware | R9700 gfx1201 (`renderD128`/`card1`) + Radeon 8060S gfx1151 (`renderD129`/`card2`), 124 GiB RAM, 32 cores, ROCm 10.1 |
| preserved settings | `MAYA_GLM_P2P=0`, upstream UMA protection left at its default (no `MAYA_DS4_UMA_CAP*` override), helper pool `DS4_HELPER_GB` untouched, `--tp 1 --threads on --mmap-experts on --reserve-mib 1024 --prefill-chunk 32768 --vision on --dspark on --ssd-cache auto --dspark-conf 0.4` (production's own launch arguments, only `--pack` and `--max-context` changed) |

## 2. Assets

`peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF`, revision `af3e71e8120a88709a64417421ca52f06da39882`,
quant `Maya-XS`: 5 shards, 278.13 GB of model + n-gram table shards, 283.35 GB with the pack state.
All nine files verified against the manifest sha256 pins at 20:43 (`ALL 9 FILES VERIFIED`) — shard sizes
47.6 / 47.9 / 21.4 / 80.6 / 80.6 GB. `huggingface_hub` 2.7.0 refuses single files above ~50 GB without
`hf_xet`, so shards 4 and 5 came over plain HTTPS with range resume (`fetch2.sh`), no cache copy.
Pack built 21:34 into `~/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS/maya-ds4`:
48795 tensors (BF16 1.1 GB, F32 0.5, IQ1_S 95.6, IQ2_XXS 17.5, Q6_K 167.7, Q8_0 1.0), Engram 2 layers x
24 hash columns, the DSpark drafter (3 blocks), the BF16 vision tower. `--pack-info`: 40 layers x 384
routed experts, 6 a token, dim 5120, ffn 2304, vocab 129280.
Disk after acquisition: 573 GB free. The 1017 EXL3 install is untouched — its `expert-profile.bin` and
`vram-late.txt` shas unchanged, its config mtimes unchanged, its conversation slots intact.

## 3. Learned state frozen with the supported controls

Every start began from the same pack state, using only controls the engine already documents:

| control | effect | anchor |
|---|---|---|
| `--profile-readonly`, `--profile-out <run>/profile-this-run.bin` | the expert profile is read, never written; each start's own profile goes to the run directory | `src/ds4/ds4_main.cpp` |
| `MAYA_DS4_LATE_FILE=none` | the learned late-reserve (`vram-late.txt`) is neither read nor written | DS4 late-file store |
| `MAYA_DS4_LT_STORE=<run>/lt-picks.txt` | the learned lt-picks go to the run directory | DS4 lt store |
| `DS4_LANE_CAL=none` | the PCIe lane timings (`<pack>/lane-times.txt`) are neither read nor written | `src/ds4/ds4_model.cu:10852` |
| `MAYA_DS4_SLOT_DIR=<run>/slots` | fresh conversation state per start | slot store |

Verified, not assumed: `result.json` records the pack's file digests before and after every start —
nothing in the pack changed except `lane-times.txt` in the first three starts, before `DS4_LANE_CAL=none`
was added (that is why runs 1-3 are compared only against each other and against the later clean starts);
no `expert-profile.bin`, `vram-late.txt` or `lt-picks.txt` was ever created in the pack
(`state_copies` all `null`), and the shipped profile path reported "does not exist yet", so all eight
starts planned from the same empty learned state.

## 4. Measured per start

`A` = production default (`--vram-experts` 1.0), `B` = `--vram-experts 0.7`, one flag different.

| run | plan | R9700 VRAM peak | 8060S GTT peak | engine RSS | lowest `MemAvailable` | ready | VRAM free at load (reserve 1024 MiB) |
|---|---|---|---|---|---|---|---|
| 1 A | CUDA0 layers [0,42]+head, weights 7.47 GB, experts 22.25 GB (2982/15744), helper CUDA1 12762 experts (91.1 of 100.0 GB) | 31.25 GiB | 85.04 GiB | 7.19 GiB | 114.83 GiB | 63.2 s | 966 MiB — short, 3 warnings |
| 2 A | identical | 31.25 | 85.04 | 7.17 | 30.81 | 51.3 s | 986 MiB — short, 3 warnings |
| 3 A | identical | 31.25 | 85.04 | 7.13 | 14.43 | 51.2 s | 986 MiB — short, 3 warnings |
| 5 A | identical | 31.25 | 85.04 | 7.19 | 13.02 | 48.3 s | 966 MiB — short, 3 warnings |
| 7 A | identical | 31.25 | 85.04 | 7.15 | 15.92 | 48.3 s | 966 MiB — short, 3 warnings |
| 4 B | experts 15.67 GB (2059/15744), helper 13685 experts (97.7 GB) | 24.99 | 91.16 | 7.01 | 13.36 | 51.3 s | 7372 MiB, no warnings |
| 6 B | identical | 24.99 | 91.16 | 7.03 | 15.88 | 48.3 s | 7372 MiB |
| 8 B | identical | 24.99 | 91.16 | 7.04 | 37.30 | 51.1 s | 7372 MiB |

Plan lines were byte-identical inside each group: same layers on the same device, same expert counts,
same helper selection (CUDA1 = the 8060S, "no target layers", its 100 GB pool holding 100 % of the
routing the layer devices' VRAM leaves over). Nothing fell back to the CPU lane, no allocation failed,
no unexpected fallback appeared in any log.

Throughput (the engine's own lines, `expert cache 100.0% hit` on every request): 62.0 / 62.4 / 61.5 /
62.2 tok/s for the 503-token reasoning answer, 91 tok/s coding, 110 tok/s tool turn, 95 tok/s multi-turn,
61-74 tok/s for the rest. DSpark acceptance, run 5: `drafts 270 of 449 kept (DSpark 199 of 365)`,
`drafts 182 of 248 kept (DSpark 177 of 238)`.

## 5. Greedy parity, and the placement probe

Seven prompt kinds, `temperature 0`, fresh state each start, sent through the OpenAI-compatible front end
so the model saw its own templated conversation (`thinking_budget` 400 in the run config instead of
production's 16384, so a start stays bounded; identical in all eight starts):
`reason` (thinking on), `coding`, `tools` (function call emitted), `vision` (real 512x512 png),
`facts`, `multi` (six-message history whose assistant turns are the model's own), `toolret`
(continuation from a `role=tool` result).

Digests of answer text plus tool-call name/arguments, sha256/12:

| prompt | A (runs 1,2,3,5,7) | B (runs 4,6,8) | A vs B |
|---|---|---|---|
| reason | `c7f0d13264c7` | `32f6cacdba5d` | different |
| coding | `f0097dea72c0` | `f0097dea72c0` | same |
| tools | `7191377be8c4` | `7191377be8c4` | same |
| vision | `af1b8d6ca335` | `567a2f8c44c4` | different |
| facts | `4902c93fa08f` | `fbd55b4830a9` | different |
| multi | `7b0ca8304460` | `7b0ca8304460` | same |
| toolret | `139867218760` | `d2f207c68a37` | different |

Reasoning-block digests: one distinct value per group for all seven kinds (5/5 A starts identical, 3/3 B
starts identical), and A differs from B in **all seven**, even where the final answer converged (`coding`,
`tools`): the split happens inside the thinking block. First divergence for `reason` is character 16 of 537.

Functional quality, both groups: reasoning blocks present and coherent, the tool call named the right
function with `{"location":"Berlin"}`, the tool-result turn answered "21 °C and clear", the vision turn
described the actual picture (dark indigo field, pale pink-to-lavender emblem), the multi-turn turn
restated the frozen fact as `Pixel - 7 years.`

What this establishes: on this pack, greedy output is a **deterministic function of expert placement** —
a single supported flag (`--vram-experts 1.0` -> `0.7`, 923 fewer experts in VRAM, 923 more in the
helper's pool) moves four of seven answers, and each setting reproduces itself exactly start after start.
Start-to-start parity therefore requires the placement itself to be identical. This contradicts the
placement-invariance note in `src/ds4/ds4_gguf.cu:459-467` (measured on Maya-S, Strix Halo) for this
model/quant/box combination. What it does say about the other start-to-start splits is only that placement
moves output on this box - which is the mechanism Phase 1 measured on the 1017 EXL3 pack, where every
divergent pair sat on a named placement difference: layers, resident experts and RAM budget all moved between
its starts (2.25 bpw, context 262144, three prompts sent as raw token ids). It is not GLM H4. What stays open
in each is the residue: Phase 1's starts 2 and 3, which share their layer split and budget and differ in
resident experts, and this checkpoint's EXL3 form, whose divergence has no placement difference under it at
all. The four observations, and which evidence belongs to which, are lined up in
`DEEPSEEK_1214_EXL3_VALIDATION.md` §15.1.

## 6. Memory, and why context stays at 65536

> **Read this section against what came after it.** This phase ran at 65536 and did not raise the context beyond
> it; the scored comparison that followed (`DS4_1214_ACCURACY_PLAN.md`, and §12 of
> `DEEPSEEK_1214_EXL3_VALIDATION.md`) found the 1024 MiB reserve violated at 65536 in both quants **and** at
> 32768 (590-629 MiB free at the layer card). What this PC supports for this pack is therefore **32768**, with
> 65536 barred until the reserve holds - "stays at 65536" below means "not beyond 65536", which is no longer the
> shipped figure.
>
> **And against what came after that, in turn (2026-12-18).** "Until the reserve holds" describes a condition this
> pack meets at neither context - at the 3072 MiB reserve this box ships with it left 2515.6 MiB free at 32768 and
> 2511.6 MiB at 65536 - and 65536 has since been read to its top at that reserve: six starts, a 65 090-token prompt
> answered with retrieval exact at 1 %, 50 % and 98 % of the document, a past-the-window prompt refused rather than
> cut. It is offered as a scoped opt-in now, not a bar: one PC, this pack's GGUF form, ROCm 10.1, R9700 + 8060S,
> 3072 MiB, P2P off, one conversation at a time - `PHASE8A_1214_LONG_CONTEXT.md` §5 and §9.


With the default `--vram-experts 1.0` the 1214 pack at 65536 leaves the R9700 **below** its own reserve:
966-986 MiB free where `--reserve-mib 1024` asks for 1024, three `short of the ... reserve` warnings per
start, free VRAM down to 765 MiB as requests ran. The engine's supported cure is the learned
`vram-late.txt` keep-aside, which this validation deliberately disabled to keep the starts comparable —
so the violation is partly an artefact of the freeze, and production (which keeps the late file) is
expected to converge after a second start. `--vram-experts 0.7` removes it outright (7372 MiB free).
Host side: RSS peaked at 7.2 GiB, GTT at 85-91 GiB, `MemAvailable` fell to 13 GiB as the page cache
filled against 283 GB of model files on a 124 GiB box (no swap on this machine, nothing OOM-killed, no
allocation failure). Per the standing rule — reserves violated plus sustained memory pressure — the
context was **not** raised beyond 65536.

## 7. `LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw` (read-only audit, no download)

196.54 GiB of EXL3 (45 shards, 211.03 GB, 192474 tensors) plus DeepSeek's own FP8 Engram shards 47/48
(~203 GB). Its `text_config`/`vision_config` are field-for-field identical to the 1017 config Kestrel
already runs; only `quantization_config.version` (1.6.7) and six FP16-instead-of-EXL3 modules
(`indexer.wk` layers 2/8/14/20, `engram.wkv` layers 1/14) differ, and those ride the existing F16 dense
path. Every K it ships (routed 2/3, shared 4/5, mtp 4, head 6, mul1 codebook `0x83DCD12D`) is inside
`k2_supported`, and `config.json` passes the only hard geometry gate (`head_dim` 512, `index_head_dim`
128, 6 experts/token, `hc_mult` 4). Needed changes, three of them and none in the engine:
1. a 1214 EXL3 download manifest (`tools/ds4/download_1214_exl3.json`) with its own shards and Engram pins;
2. `maya.py` offer plumbing: an `exl3` key under `DS4_1214_QUANTS` (`maya.py:768,789-793,836-841`) — today
   every `DS4_EXL3` key is a 1017 pack — with the `about` text naming `DS4_1214`;
3. **the one correctness-critical fix**: `ds4_link_engram` (`maya.py:10865-10877`, called at
   `maya.py:11322-11324`) hard-links a missing Engram shard from any other DeepSeek folder matching file
   name and size alone, and copies that source's sha256 record. The 1017 `Engram-BF16` shards and the
   1214 DeepSeek shards have the same names *and* byte-identical sizes but different content, so on this
   box a naive 1214 install would silently index the 1017 n-gram tables. Skip the step for 1214 quants or
   verify the sha.
No `pack.py`, kernel or engine changes. Cost on this box: ~414 GB of disk, and 2.9 bpw holds ~29 % fewer
expert bytes per GB than the 2.25 pack in the 100 GB helper pool, so expect lower decode than the GGUF
numbers above, not higher.

## 8. Open items

1. R9700 VRAM reserve for the 1214 pack at 65536 with default `--vram-experts`: either let the learned
   late-file do its work in a production-shaped run (it was frozen here on purpose) or ship a pinned
   `--vram-experts`; do not raise context before one of them is in place. [Phase 8C: "do not raise context"
   was read against the 1024 ask these starts used, and the reserve is a sizing target rather than a floor -
   Phase 8A read this pack's GGUF form to the top of a 65536 window at the 3072 this box ships, with no
   warning line (`PHASE8A_1214_LONG_CONTEXT.md` §3, §5, and `DEEPSEEK_1214_EXL3_VALIDATION.md` §15.2). The
   keep-aside work this item asks for is still worth doing; it is no longer the gate on 65536.]
2. Greedy placement dependence on the 1214 GGUF path (§5) vs `ds4_gguf.cu:459-467`; re-measure before any
   parity claim for a two-GPU 1214 deployment.
3. EXL3 start-to-start divergence: still open, still uncoupled from H4 - and it is two observations, not one:
   Phase 1's on turboderp's 1017 pack at 2.25 bpw, and this checkpoint's LibertAIDAI 2.9 bpw pack in
   `DEEPSEEK_1214_EXL3_VALIDATION.md` §9 and §14, which is the one a 1214 release note has to respect.
4. Page-cache pressure: 283 GB of IQ1_S + Q6_K tables against 124 GiB of RAM leaves ~13 GiB of
   `MemAvailable` at steady state; the 1214 pack should not share this box with other RAM-heavy work.
5. D1's in-vivo GLM check still needs a GLM engine build: the rig's integration build has
   `maya-ds4 maya-glm-helper maya-hy4 maya-ik2 maya-ling maya-mm3 maya-qwen4moe`, no `maya-glm`.
