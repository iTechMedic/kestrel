# DeepSeek-V4.1-Flash-1214 (LibertAIDAI's EXL3 at 2.9 bpw) at 65536 context - rig-01, ROCm 10.1
Runs: 2026-12-17 09:38-11:28 local (download resume and verification 09:38-10:48, pack 11:04-11:11, three
engine starts 11:13-11:20, two controls 11:21-11:26), ~7 min of engine time on the 2.9 bpw route.
Evidence: `rig-01:~/ds4-1214-exl3/` (`fetch.py`, `fetch.log`, `verify.json`, `components.py`,
`components.json`, `run.sh`, `validate.py`, `phase4.log`, `phase4-controls.log`, `resources.log`, and one
directory per start with its `config.json`, `engine.log`, `result.json`), the pack at
`~/models/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw/` (its own `maya-ds4/`).  The comparison baseline is Phase 2's
eight GGUF starts under `~/ds4-1214/` (see `DEEPSEEK_1214_65K_VALIDATION.md`), whose numbers are quoted here
from its `result.json`/`engine.log` files, not from its prose.
Nothing here is a claim about model quality unless it is marked as observed text.

## 1. Provenance

| | |
|---|---|
| integration tree | `integrate/upstream-f8cbd3e0` @ `42887032` while the runs ran; `7d04a3a959` and its narrowing `209dd152` (both §5) and this document sit on top of it, unpushed |
| engine binary | `rig-01:~/kestrel-build-f8cbd3e0-hip/maya-ds4`, sha256 `5ac524d2c4ca3a892dfdf803dd1ebeae22335195c671e78761b8943d15de202b`, `maya-ds4 1.2.19 (build 3a69cebd6fe5-dirty)`, linked 12-17 10:57:39 |
| what that build is from | `~/kestrel-src-f8cbd3e0` checked out at `3a69cebd` (an ancestor of HEAD, upstream v1.2.19 `f8cbd3e0` plus the D1 masked-seq read) with `maya.py` replaced by the integration HEAD's copy: its sha256 starts `03e4d6617a1ba9b6`, equal to this worktree's `maya.py` at `42887032`.  "-dirty" in the version string is that replaced file. |
| is it Phase 2's binary | no.  Phase 2 ran `be9506ddfacbd7efdcd8c81ce28aca24a7baebeb189874f7a29a68448d6595d6`.  This row was written before the comparison existed: the two have since been compared byte for byte (same size, 9,585,161 bytes apart - §12 blocker 7), and Phase 2's binary *is* kept, at `~/ds4-1214-exl3/maya-ds4.phase2-baseline` (§13).  The difference is what a non-reproducible build predicts (§12 blocker 7), so §7's control remains the only equivalence statement this session can make about the rebuild. |
| front end | `~/kestrel/.venv` (production's own venv, tokenizers 0.23.3) running `serve/server.py` from `~/kestrel-src-f8cbd3e0`, `--profile-readonly`: the production expert profile is read and never written |
| rig | rig-01, Fedora 45 kernel 7.3.9-300, ROCm 10.1; CUDA0 = R9700 32 GiB (`card1`/`renderD128`), CUDA1 = Ryzen AI 9 8060S iGPU (`card2`/`renderD129`, 124 GB of shared aperture) |
| production | idle and untouched.  No `maya-ds4` process existed before, during or after any start; nothing listens on a serve port; no maya/kestrel systemd unit (system or user) is loaded; `~/kestrel` holds no file naming this model outside upstream's own checkout (its `docs/MODELS.md`, `README.md`, `tools/ds4/download.json` etc. dated 12-11); no `.env` under `~/kestrel` was modified today; every other folder under `~/models` keeps its old mtime (the 1214 GGUF at 12-16 20:18, the 1017 pair at 11-12, GLM at 11-24).  Writes went to the new model folder, `~/ds4-1214-exl3`, `~/ds4-1214-gguf-newexe` and nothing else. |
| the machine rebooted at 09:30 | the download's death at 00:23 and the reboot are separate events, neither is memory pressure: the log ends mid-progress-line at 00:23:16 with `systemd[1]: session-348.scope: Killing process 158540 (curl) with signal SIGTERM` (the ssh login ended), and `journalctl --since 00:00` plus `dmesg -T` hold no oom-kill and no "out of memory" line. |

## 2. The bytes: two pinned revisions, and who hashed what

| what | repo | revision | files | bytes |
|---|---|---|---|---|
| the EXL3 quant (45 safetensors + 9 support files) | `LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw` | `40b48425604a06314c4da7c33961719539d16ff0` | 54 | 211,129,699,397 |
| the Engram (n-gram) tables, `model-00047/00048-of-00048.safetensors` | `deepseek-ai/DeepSeek-V4.1-Flash-1214` | `1589ebaad349c28fa53ee02584ff0b48c1728522` | 2 | 203,073,077,576 |
| | | | **56** | **414,202,776,973** |

Both revisions are pinned in `tools/ds4/download_1214_exl3.json`, one manifest, 56 digests; the model folder on
disk is 414,220,302,782 bytes with its pack, and `/` holds 187 GB free after the install (522 GB before).

* What Kestrel hashed itself when the pins were made: 7 files, 6,388,586 bytes - `.gitattributes`, `LICENSE`,
  `README.md`, `config.json`, `exl3_k_map.json`, `tokenizer.json`, `tokenizer_config.json`.
* What the other 49 pins (414,196,388,387 bytes, including both Engram shards) are: the file's `lfs.oid` from
  `https://huggingface.co/api/models/<repo>/tree/<revision>` - the publisher's claim, not a digest Kestrel
  computed at pin time.  `verify.json` names both groups under `pinned_digests_hashed_by_kestrel` and
  `pinned_digests_from_huggingface_metadata`.
* What changed in this phase: all 56 files were read end to end and re-hashed on this box before anything ran
  (`verify.json`: 56 entries, `bad: []`, `read_gb_seconds: 325` = 414.2 GB read in 5.4 min).  The bytes the
  engine then mapped are therefore ours-hashed against the pins; the *authority* for 49 of those pins is still
  Hugging Face metadata.
* The overnight download did not finish.  It ran 00:05-00:23 and reached 13 % (55.3 GB, 18 of 56 files present,
  4 of them partial) before the session kill above.  `verify.json` did not exist, so nothing was verified by
  that run and nothing was installed from it.  The resume ran as a transient user service
  (`ds4-fetch1214.service`, 09:38:46 - 10:42:08, 1 h 03 min wall, 119.4 GB cgroup memory peak) with `curl -C -`
  against the partial files; it finished the bytes and printed `ok` for all 56, then exited 1 while *writing*
  `verify.json` (`fetch.py` line 57 read `M["name"]`, a key the manifest does not have).  Fixing that line and
  re-verifying wrote `verify.json` at 10:48:11.  Its `name` field is `""`: the replacement key `folder` is
  absent from the manifest too, and no code reads that field - recorded here so the empty value is not read as
  a finding.

## 3. What it took to install

Four code changes, each committed on its own, all in the installer or the packer, none in the engine:

| commit | what |
|---|---|
| `4e5973b3` | `ds4_abl_engram_step`: a check file taken over by a same-size different-content destination shard no longer inherits the source's verified digest - identity is now the inode, and a destination that is not the source's inode is hashed on its own.  Reproduced before the fix (one wrong-but-same-size shard plus one missing shard linked the missing one and mislabelled the existing one), with a negative regression. |
| `b1b07030` | `tools/ds4/pack.py check_k_map`: the drafter as one block at `mtp_bits` - see §5 for why this rule was wrong as a general one. |
| `7d04a3a959` | `check_k_map` corrected: a drafter matrix is held to any width the map declares for that region, `{mtp_bits, head_bits}`, and a matrix at a width the map never mentions still stops the pack. |
| `42887032` | the DS4 step-3 install spec holds `tokenizers<1` - see §10. |

The harness needed three fixes of its own, and two of them change what was recorded:

* `run.sh`'s first attempt exited 2 in 1.4 s: `--model deepseek` is no setup id.  It became
  `--model deepseek-1214-exl3 --ds4-quant 1214-exl3` (the setup id picks the family and the quant, and
  `--ds4-quant` must agree with it).
* `validate.py` sampled the engine's RSS with the pattern `Maya-XS/maya[-]ds4`, which is Phase 2's GGUF folder
  name.  It never matches this pack's path, so **no start of this phase recorded `engine_rss_gib`**; the `0.00`
  in the earlier progress report was a missing key read as a zero, not a measurement.  Fixed to key on
  `--pack <this run's pack>`; not re-run, so RSS stays unmeasured here (§6).
* the GGUF-on-the-new-binary control was launched in a directory without `maya-logo.png`, so its vision request
  died with `HTTP 400: an image must be a data: URL, an http(s) URL or a local file path`: **6 of 7 prompts,
  no vision row**.  The symlink is in place now; the control was not re-run.

`run.sh` itself was reviewed before running it: `set -euo pipefail`; it refuses to go on unless `verify.json`
says `bad: []`; it writes only the model's own folder and `~/ds4-1214-exl3`; `MAYA_GLM_P2P=0` (the peer mailbox
stays out, as enforced on this rig); `--vram-reserve-mib 1024`; `--no-start`, so no service is registered or
restarted; and `EXE=$TREE/build-hip/maya-ds4` - the validated build through the existing symlink, no compile
step in the script.

## 4. The pack and its components

`components.py` read every shard header of every one of the 56 files (`components.json`, 10:48:18, 5.4 min of
reading plus header passes) and found no problem:

| | |
|---|---|
| files | 56 pinned, 56 here, 414,202,776,973 bytes on both sides, `short_or_missing: {}`, `verify_json_bad: []` |
| tensor index | `model.safetensors.index.json` names 192,474 tensors in 45 shards; the 45 headers hold 192,474 tensors; nothing in the index is missing from a shard, nothing in a shard is missing from the index; index `total_size` 211,032,835,744 vs the quant's 211,129,699,397 bytes on disk (headers and metadata) |
| pack tensor list | `maya-ds4/tensors.txt`: 192,527 lines = 47 shard rows + 192,480 tensor rows; by first name component: `layers` 187,372, `mtp` 4,836, `vision` 259, `head` 4, `aligner` 4, `embed` 1, `norm` 1, `image_start`/`image_newline`/`image_end` 3 |
| language model | 187,373 tensors, 188.44 GiB of unquantised bytes; `DeepseekV41ForCausalLM`, 40 layers, 384 routed experts, 6 experts per token, `max_position_embeddings` 1048576 |
| quant | `exl3` 1.6.7, `avg_bits` 2.9, `mtp_bits` 4, `head_bits` 6 |
| vision tower | 259 tensors (0.77 GiB) in `model-00045-of-00045.safetensors`; `deepseek_v41_vision`, 32 layers, hidden 1024, 16 heads, intermediate 4096, `candidate_source_layer_id` 20, `candidate_topk_blocks` 2048, `dspark_target_layer_ids` [37, 38, 39] |
| MTP / DSpark drafter | 4,836 tensors (6.75 GiB) in shards 44-45, `mtp.0.attn.*` and `mtp.0.ffn.experts.*` - the drafter is present, and `--dspark on` (production's arg) drove it in every start (§6) |
| Engram tables | 12 tensors, 183.7 GiB, in `model-00003-of-00045`, `model-00017-of-00045` and both `model-0004x-of-00048` shards - the two checkpoint shards are what the Engram step links, and only a file that hashes to the pinned digest is offered (§3, `4e5973b3`) |
| `problems` | `[]` |
| k_map check | `check_k_map` over the real pack: 47,891 trellis matrices checked against `exl3_k_map.json` in 0.4 s, no mismatch (headers only, no weights read) |

## 5. `check_k_map` across the formats installed on this box

`check_k_map` is the packer's cross-check that `exl3_k_map.json` (codebook, `mul1_multiplier`, and the widths
`mtp_bits`/`head_bits`) agrees with the tensors.  It reads the k_map only when the folder carries one, so its
reach is limited to what ships that file.  Measured on the four EXL3 quants and the GGUF on this rig, all
shards, headers only:

| installed quant | `exl3_k_map.json` | `mtp_bits` | measured K of every `mtp.*` trellis matrix | does the rule run |
|---|---|---|---|---|
| `DeepSeek-V4.1-Flash-1017-EXL3-2.25bpw` | absent | (config: 2) | `{2: 1152, 6: 45, 4: 1}` - 1152 expert matrices at 2 (the width a map of that layout would name `mtp_bits`), 36 attention and 9 shared-expert matrices at 6, one `main_proj` at 4 | no: `check_k_map` returns `None` over the real folder |
| `DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw` | present, `mtp_bits` 4, `head_bits` 6 | 4 | `{4: 1198}` - every drafter matrix, attention and shared experts included | yes: 47,891 matrices, no mismatch |
| `EXL3-sc_2.10bpw` | absent | - | no `mtp.*` trellis matrix in its 12 shards | no |
| `EXL3-sc_2.60bpw` | absent | - | no `mtp.*` trellis matrix in its 15 shards | no |

Three conclusions, and they are why `b1b07030` had to be narrowed, and why `7d04a3a9` was narrowed in turn:

* **backward compatibility holds, by construction and by measurement**: the 1017 pack ships no k_map, so the
  check is not reached there - `check_k_map` returned `None` reading the real headers, not just in a fixture.
* **the blanket "the drafter is one block at `mtp_bits`" was wrong as a general rule, but not dangerous as a
  missed check**: the 1017's own headers show a drafter whose width is *not* one number (2 on the routed experts,
  6 on its 36 attention and 9 shared-expert matrices).  Had that pack ever shipped a k_map with `mtp_bits`
  2/`head_bits` 6, `b1b07030` would have failed 45 legitimate matrices.
* **"either declared width" (what `7d04a3a9` shipped) was too loose, and the headers say by how much**: it let any
  of the drafter's 1198 matrices sit at `mtp_bits` *or* `head_bits`, so an expert matrix at 6 - a width that
  belongs to the drafter's attention in the other layout - passed.  `mtp_bits` names one kind, measured in both
  packs: `mtp.<l>.ffn.experts.*` is at that width 1152 times of 1152 in the 1214 (K 4) and 1152 of 1152 in the
  1017's layout (K 2).  `209dd152` therefore holds those 1152 - 96 % of the drafter, its whole expert lane - to
  `mtp_bits` exactly, and keeps a relaxation only where the measurement asks for one, per kind: attention takes
  `mtp_bits`, `attn_default` or `head_bits`; shared experts take `mtp_bits` or any width the map's `shared` field
  declares.  `mtp.<l>.main_proj` (K 4 in both packs, in drafters holding 2 and 6 around it) is left unchecked: no
  field of either map describes it, so it is exempted by name and pinned by a test instead of being held to a
  neighbour's width.  Re-measured against real bytes: 1197 of the 1214 drafter's 1198 matrices are checked and
  none mismatches; the pack-wide count of 47,891 is unchanged.  37 tests in `tools/test_ds4_pack.py` pass - the
  two layouts pinned as positives, a 1017-shaped map that must still pack (expert lane strict there too), an expert
  at 6, 5 or 3, an attention and a shared matrix at a width only the base routed experts may take, and the
  `main_proj` exemption.
* the real gap is in the manifest, not in this code, and the narrowing bounds it exactly: `exl3_k_map.json` has no
  field describing the drafter's non-expert matrices, so a packer cannot state that region's width and a checker
  cannot enforce one.  45 of the drafter's 1198 matrices (36 attention, 9 shared) are held only to "a width of
  their own kind", and `main_proj` cannot be checked at all.  The 1214 map says `mtp_bits` 4 / `head_bits` 6 and
  its drafter is uniformly 4; the 1017's drafter mixes 2, 6 and 4 with no field at all.  Raised as a format
  question for the publisher, not fixed here.

## 6. Three starts, and two controls, measured

Every start: fresh conversation slots, `--max-context 65536`, greedy, `--profile-readonly`, `MAYA_DS4_LATE_FILE=none`
so the learned late reserve is not read or kept (the same reserve every start), `DS4_LANE_CAL=none`, production's
own serve args otherwise.  `expert cache`, `free` and `drafts` are the engine's own lines; `vram`/`gtt`/`memavail`
are the harness's own 0.5 s sampler over `mem_info_*` and `/proc/meminfo`.

| start | ready | CUDA0 vram pk | CUDA0 gtt pk | CUDA1 gtt pk | lowest MemAvail | GPUReclaim pk | RSS | free at load | reserve warnings | experts in CUDA0 vram | expert cache | CUDA1 CPU lane |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| EXL3 run1 | 60.1 s | 31.28 GiB | 0.02 GiB | 93.31 GiB | 113.71 GiB | 190.76 GiB | not sampled | 994 MiB | 3 (952, 825, 729 MiB) | 16.19 GB, 1116 of 15744 | 89.2-95.7 % | 4.6 % |
| EXL3 run2 | 66.1 s | 31.23 GiB | 0.02 GiB | 93.31 GiB | 25.62 GiB | 190.84 GiB | not sampled | 994 MiB | 3 (952, 860, 764 MiB) | identical plan | 91.5-95.8 % | 4.6 % |
| EXL3 run3 | 81.1 s | 31.28 GiB | 0.02 GiB | 93.31 GiB | 25.63 GiB | 194.96 GiB | not sampled | 994 MiB | 3 (952, 860, 764 MiB) | identical plan | 89.7-95.7 % | 4.7 % |
| control, `--vram-experts 0.7` | 78.1 s | 26.62 GiB | 0.02 GiB | 93.31 GiB | 25.00 GiB | 201.15 GiB | not sampled | 5710 MiB | none | 11.56 GB, 737 of 15744 | 89.4-94.8 % | 6.9 % |
| control, GGUF on the new binary | 54.1 s | 31.16 GiB | 0.02 GiB | 85.04 GiB | 29.80 GiB | 202.99 GiB | 6.91 GiB | 966 MiB | 2 (924, 861 MiB) | 22.25 GB, 2982 of 15744 | 100.0 % (6 requests) | 0.0 % |
| Phase 2 GGUF, 8 starts | 48.3-63.2 s | 31.25 GiB (24.99 on the 0.7 group) | 0.02 GiB | 85.04-91.16 GiB | 13.02 GiB (run5) | 189.87-233.82 GiB | 7.01-7.19 GiB | 966 MiB | 3 in run7 (924, 861, 765 MiB) | 22.25 GB, 2982 of 15744 | 100.0 % (every request) | 0.0 % |

* The three 2.9 bpw starts agree on the plan line for line: same layers on the same device, the same 1116 experts
  in CUDA0's VRAM, the same helper selection - CUDA1 holds 7786 experts, **100.0 of its 100.0 GB pool**, which is
  **85.4 % of the routing the layer devices' VRAM leaves over**.  Nothing fell back to the CPU lane's weights, no
  allocation failed, no unexpected fallback appeared.
* `expert cache ... hit` is one line per request (seven per run), so that column is the run's range; the means are
  93.9, 94.4 and 94.2 % for runs 1-3 and 92.8 % on the 0.7 control, against 100.0 % on every GGUF request.
* The GGUF's helper holds 12762 experts, **91.1 of 100.0 GB**, i.e. **100.0 % of its overflow routing** - the
  GGUF's pool is not full and still covers everything, because the GGUF leaves ~0 GB over: `the experts VRAM
  leaves over (~0.0 GB)`.  The 2.9 bpw line is `the experts VRAM leaves over (~86.6 GB) are read in place from
  the model's files (--mmap-experts on) (28.3 GB of RAM free to keep them: the most-routed 14.0 GB read ahead)`.
* The 1024 MiB reserve is **not met in either quant**, and the EXL3 is not the worse of the two: on the engine's
  own account its lowest free VRAM is 729 MiB (run1), the GGUF's is 765 MiB (Phase 2 run7), both from
  `WARNING - CUDA0: N MiB free, short of the 1024 MiB reserve`.  With `--vram-experts 0.7` the EXL3 keeps 5710 MiB
  free at load and raises no warning at all, so the violation tracks how full CUDA0's VRAM is packed at 65536
  context, not the quant.  `MAYA_DS4_LATE_FILE=none` pins the reserve for the run, which is why these starts
  cannot show the self-correcting behaviour production converges to over starts.
* The two figures this phase quoted for the tightest moment - 729 MiB and 593 MiB - are two instruments on the
  **same start**, and they agree: the engine's warnings are taken at its own checkpoints (run1: 952, 825, 729;
  runs 2 and 3: 952, 860, 764), while the external sampler (`~/ds4-1214-exl3/resources.log`, 58 samples over
  11:09:15-11:28:13, `mem_info_vram_used` against `mem_info_vram_total` = 32624 MiB) saw 32031 MiB in use at
  11:14:31 and 11:14:51 - **593 MiB free, inside run1** - and 31980 MiB (644 free) at 11:17:11 (run2) and 11:19:52
  (run3).  `validate.py`'s own in-run sampler agrees to 1 MiB (peak 31.28 GiB = 32030 MiB → 594 free).  So 729 is
  the worst the engine admitted and 593 the worst a sample caught between its checkpoints; the ordering across
  starts is the same in both.  The sampler writes one file for the whole window, not one per start, so the
  attribution above is by timestamp.  The reserve conclusion is unchanged and slightly worse than the 729 figure
  suggests.
* DSpark drafted in all of them (`--dspark on`): acceptance 699/1110 (63.0 %), 693/1097 (63.2 %), 684/1025
  (66.7 %) tokens kept for the 2.9 bpw starts, 655/1020 (64.2 %) for Phase 2's run7, 715/1133 (63.1 %) for the
  0.7 control.  Same drafter, same acceptance rate, different speed (§7).

## 7. Matched per-prompt throughput against the 1214 Maya-XS GGUF

Same seven prompts, same chat template, same tools, same image, greedy, `--max-tokens 256` where the prompt sets
it, thinking budget 400.  Of Phase 2's eight GGUF starts only run7 (default placement) and run8 (`--vram-experts
0.7`) ran all seven; run7 is the same placement as the three EXL3 starts, so it is the comparator.  Prefill is
the engine's own `prompt read: N tokens in X s` line (0.1 s resolution, so the short prompts carry ±20 % of
their own rounding); decode is the engine's own last progress line of that request, tokens over elapsed.  `p` is
prefill tokens/s, `d` decode tokens/s, `N>M` is prompt tokens over completion tokens.

| prompt | GGUF run7 | EXL3 run1 | EXL3 run2 | EXL3 run3 |
|---|---|---|---|---|
| reason (sky colour, long) | 72>503 p144 d62 | 72>526 p17 d29 | 72>526 p22 d29 | 72>499 p23 d30 |
| coding (256-token cap) | 63>256 p210 d90 | 63>256 p19 d27 | 63>256 p22 d32 | 63>256 p25 d30 |
| tools (tool call) | 315>57 p210 d - | 315>53 p44 d24 | 315>55 p43 d26 | 315>53 p41 d32 |
| vision (image + question) | 229>111 p153 d64 | 229>107 p32 d24 | 229>108 p34 d23 | 229>106 p34 d22 |
| facts (short answer) | 53>64 p177 d61 | 53>64 p29 d14 | 53>64 p31 d19 | 53>64 p28 d15 |
| multi (two turns) | 114>55 p190 d90 | 114>54 p41 d29 | 114>55 p39 d34 | 114>55 p41 d33 |
| toolret (tool result) | 365>33 p215 d - | 365>39 p51 d~21 | 365>39 p51 d~21 | 365>35 p51 d~23 |
| seven requests, wall | 22.0 s | 73.8 s | 70.9 s | 69.6 s |
| engine ready | 48.3 s | 60.1 s | 66.1 s | 81.1 s |

* Prefill is 4-11x slower on the 2.9 bpw pack (the ratio is worst on the shortest prompts), decode 2-4x, total
  wall for the seven requests 3.2-3.4x, load 1.2-1.7x.
* The one length-controlled pair is `coding`: both quants answered exactly 256 tokens (the cap), so the same
  256 tokens took 2.8-2.9 s of generation on the GGUF and 7.1-9.5 s on the EXL3, and its 63-token read cost
  0.3 s versus 2.5-3.3 s.
* The two tool requests produce no `thinking/answering` progress lines in either quant (`d -` above); their cost
  is inside the wall totals.  `toolret`'s `~` values are read off the request's own progress line and are the
  least precise cells in the table.
* Prefill shape, EXL3: 1.7-1.9 s for 53 tokens, 2.8-3.4 s for 114, 6.8-7.6 s for 229-365 - the cost grows with
  prompt length but flattens from ~315 tokens on, which is why the per-token figures above cannot be read as a
  bandwidth number (§11).
* Observed text, both quants: all seven prompts answered, the vision prompt described the image (a green/teal
  mark on white, per the prompt's own question), the tools prompt returned a well-formed tool call, the toolret
  prompt used the returned value.  No truncation, no template leakage, no refusal, at 65536 context.  That is
  the extent of the correctness evidence: no quality suite was run (§12).
* control, GGUF on the rebuilt binary (`~/ds4-1214-gguf-newexe`, 6 of 7 prompts - §3): prompts 2-6 land on
  Phase 2's numbers, prefill 210/210/177/190/215 and decode 88/114/71/92/82.  Its **first** prompt is slower
  than run7's (p65 d53 versus p144 d62) and it ran 90 s after the EXL3 control that had just filled the page
  cache with a 100 GB expert pool.  Same-binary equivalence is therefore shown for the warm prompts and left
  open for the first request.

## 8. Memory: what the extra GTT is, and what the box reports after

* The two figures to reconcile, 93.31 GiB (EXL3) and 85.04 GiB (GGUF run7), are the **APU's** GTT peak
  (`card2`/`renderD129`).  The discrete card's own GTT peaked at **0.02 GiB in all 13 starts of both phases**, so
  the 8.27 GiB difference is entirely on the 8060S side, where the expert helper lives.
* It is the same envelope filled further, not a bigger envelope.  `DS4_HELPER_GB` is 100 in the production config
  for both quants: the EXL3's helper holds 7786 experts at **100.0 of 100.0 GB** (pool full, covering 85.4 % of
  the overflow routing), the GGUF's holds 12762 experts at **91.1 of 100.0 GB** (pool not full, covering 100 % of
  its overflow routing, because the GGUF leaves ~0 GB over).  100.0 - 91.1 GB = 8.9 GB = 8.29 GiB, which is the
  measured 8.27 GiB.  The `--vram-experts 0.7` control confirms the direction: CUDA0's VRAM peak fell from
  31.28 to 26.62 GiB while CUDA1's GTT peak stayed exactly 93.31 GiB - the pool was still full.
* Like for like, then: same placement +8.27 GiB (85.04 - 93.31), both at 0.7 +2.15 GiB (91.16 - 93.31, against
  Phase 2's runs 4/6/8).  A "+46 GB more GTT" figure quoted during the run has no measurement behind it and is
  withdrawn.
* Host RAM across the phases is not comparable as reported minima: the three EXL3 starts came straight after the
  09:30 reboot (113.71, then 25.62, then 25.63 GiB lowest-available) while Phase 2's GGUF series had already run
  five starts that day (down to 13.02 GiB at run5).  Swap is 0 on this rig in both phases; the journal holds no
  oom-kill and no "out of memory" line in the run window; nothing was killed.
* After everything stopped, with no process above 0.03 GiB RSS, no tmpfs in use, slab at 0.69 GiB, hugetlb 0,
  `mem_info_vram_used` back to 0.05 GiB, `mem_info_gtt_used` to 0.01-0.03 GiB on both cards and nothing holding
  `/dev/kfd`, `free` still reports ~87 GiB used and `MemAvailable` 29.87 GiB of 125.00.  The charge is visible as
  `/proc/meminfo`'s **`GPUReclaim` at 202.99 GiB**, and the sampler saw its peak rise across starts in *both*
  quants: 189.87 - 233.82 GiB over Phase 2's eight GGUF starts, 190.76 - 194.96 GiB here (201.15 on the 0.7
  control).  What that number is worth is settled by `src/ds4/ds4_model.cu:410-433`, which already says the
  counter "can read above the RAM itself - 346 GB on a 125 GB PC": the engine credits GPUReclaim as free **only up
  to** `MemTotal - MemAvailable - held - mem_info_gtt_used`, where `held` is AnonPages + Shmem + SUnreclaim +
  KernelStack + PageTables + Unevictable + Percpu + VmallocUsed + Zswap + reserved huge pages (the ZFS ARC credit
  is 0 here, the rig has no ZFS), and the GTT the cards hold right now is subtracted because it is live, not pool.
* The allowance, measured on the idle box: MemTotal 125.00 GiB, MemAvailable 29.87, held 0.49, gtt_used 0.028 →
  room 94.63 GiB, credit `min(202.99, 94.63 - 0.028)` = **94.59 GiB**, so the engine reads 124.46 GiB = 133.6 GB
  available.  Every start says so on the line where it decides the helper's placement:

  | start | engine's `RAM available` at the helper decision | sampler's lowest `MemAvailable` | `GPUReclaim` peak |
  |---|---|---|---|
  | Phase 2 GGUF run1 (first after boot) | 133.3 GB | 114.83 GiB | 189.87 GiB |
  | Phase 2 GGUF runs 2-7 | 133.0 GB | 13.02 - 30.81 GiB | 205.70 - 212.10 GiB |
  | Phase 2 GGUF run8 | 133.0 GB | 37.30 GiB | 233.82 GiB |
  | EXL3 run1 (first after the 09:30 reboot) | 129.9 GB | 113.71 GiB | 190.76 GiB |
  | EXL3 runs 2 and 3 | 133.3 GB | 25.62, 25.63 GiB | 190.84, 194.96 GiB |
  | EXL3 with `--vram-experts 0.7` | 133.3 GB | 25.00 GiB | 201.15 GiB |
  | GGUF on the rebuilt binary | 133.4 GB | 29.80 GiB | 202.99 GiB |

  The credit lands on the same figure in all twelve starts, whatever `MemAvailable` fell to and whatever the
  counter rose to: run2 (counter 205.70) and run8 (233.82) both report 133.0 GB.  The charge the start then makes
  against it is printed too - pool 100.0 GB + 21 MB pinned + the warm cap (14.0 EXL3, 0.0 GGUF) + 9 GB margin,
  leaving `RAM available 128.0-128.3 GB`, and with the pool filled 36.3 GB left on the GGUF (91.1 GB in) or 28.3 GB
  on the EXL3 (its pool reserved at the full 100.0).  So this document's first draft had it backwards: the memory
  the next start budgets against is **not** already spoken for - the engine's credit is what makes a second start
  see the machine whole, and turning it off (`DS4_GPU_RECLAIM=0`) is what used to leave ~20 GB and no read-ahead.
* Three different things were running together there, and they classify differently:
  - **reclaimable caching, by design**: the GPU driver's page pool of freed system-domain pages.  The kernel's
    shrinker takes it under pressure and the next GPU allocation reuses it; `MemAvailable` simply declines to
    count it.  Not a leak, and the engine already compensates.
  - **an accounting anomaly**: 202.99 GiB is 1.62x `MemTotal`, so it cannot be bytes of RAM.  With MemFree 18.28
    GiB the box has 106.72 GiB occupied and only 20.33 GiB accounted (Cached 19.51 + Slab 0.69 + AnonPages 0.11 +
    Shmem 0.016), leaving **~86.4 GiB** of real unaccounted footprint - one helper pool's worth (the last start's
    GTT peak was 85.04-93.31 GiB), not the sum of every start's.  [inference] both cards' TTM pools count the same
    system pages, once each: 2 x 93.31 = 186.6 GiB, within 8 % of the counter.  Nothing in this document reads
    that counter as a byte count any more, and §12's blocker list no longer does either.
  - **demonstrated retention, with a real victim**: `MemAvailable`'s floor went from 114.83 GiB (Phase 2 run1) to
    13.02-29.80 GiB in every later start and is 29.87 GiB now with nothing running, on a rig with `SwapTotal` 0
    and page cache down to 19.51 GiB.  That is eviction-under-pressure, not exhaustion - but anyone else on this
    box sees ~90 GiB less headroom than the machine can give, and the page cache the pool squeezes is where the
    EXL3 route's `--mmap-experts` expert reads are served from (§11).
* Not tested, both being machine changes out of this phase's scope: trimming the pool at exit (or `drop_caches`),
  and whether that cache squeeze is one reason §7's EXL3 prefill is slower.

## 9. Greedy reproducibility, and what this does not say about H4

| | restart to restart, same placement | across placements (default vs `--vram-experts 0.7`) |
|---|---|---|
| 1214 Maya-XS GGUF | identical: Phase 2's runs 1, 2, 3, 5, 7 gave byte-identical answers and lengths, and 4, 6, 8 likewise | differs: 4 of 7 answers, 7 of 7 reasoning lengths (Phase 2 §5) |
| 1214 EXL3 2.9 bpw | **differs on all seven prompts**: six kinds give three distinct answers over the three starts (reason, coding, vision, facts, multi, toolret), the seventh gives two (tools: run1 and run3 agree).  Lengths move too - reason 526/526/499, vision 107/108/106, tools 53/55/53, multi 54/55/55, toolret 39/39/35 - while coding (256, at the cap) and facts (64) hold their length with different text.  Digests are sha256 of each request's `content` plus its reasoning text, from the run's own `result.json`. | not tested as a pair: the only non-default EXL3 start (the 0.7 control) differs from all three again, on all seven prompts |

* Greedy, `temperature 0`, same prompts, same pack, same frozen state (`MAYA_DS4_LATE_FILE=none`,
  `DS4_LANE_CAL=none`), fresh slots, one pack that hashes to its pin: the 2.9 bpw route still changes what it
  says, on every prompt asked.  Nothing in §6's plan or peak numbers separates the three starts - identical
  expert placement, the same per-request expert-cache hit ranges (89.2-95.7, 91.5-95.8, 89.7-95.7 %), CPU lane
  4.6/4.6/4.7 %, same 994 MiB free at load - so no measured correlate explains it, and the cause is **not
  established**.  Candidate mechanisms were not tested: reduction order in the exl3 dequant/matmul kernels, the
  FP8 Engram lookup path, or expert arrival order on the helper lane.  A determinism probe (the same prompt twice
  in one start; repeated starts with the CPU lane and with the helper disabled) is the shortest way to split
  those, and it needs inference runs, which this phase was not authorised to add.
* This is not the GLM H4 finding and must not be filed with it: H4 is start-to-start greedy divergence in the GLM
  window/peer-hop path, a different model and different code, in
  `docs/upstream-drafts/H4-start-to-start-greedy-divergence.md`.  It is not Phase 1's 1017 note either: that was
  turboderp's 2.25 bpw of the 1017, read at 262144 as three prompts sent as raw token ids, and every divergent pair
  of it sits on a placement difference the phase could name.  §15.1 sets the four observations side by side; this is
  the one of them with no measured correlate at all, and it bars any release claim that this route is deterministic
  under greedy sampling.

## 10. `tokenizers<1`: what it works around, and how far it reaches

* The break, measured: `tools/ds4/engram_hash.py:101` calls `Tokenizer.get_vocab_size(with_added_tokens=True)`
  and `tokenizers` 1.0.0 has no `Tokenizer` attribute whose name contains "vocab" (the probe was
  `[n for n in dir(Tokenizer) if "vocab" in n]`, which printed `[]`).  That call sits in the DS4 installer's step
  3, writing the Engram compressed token map, so a fresh 1214 install fails there.
* The workaround, `42887032`: step 3's install spec is `PY_PACKAGES + ["tokenizers<1"]` (`maya.py:11468`).  Both
  venvs on this rig now resolve 0.23.3 (`~/kestrel/.venv` and `~/kestrel-src-f8cbd3e0/.venv`).
* Its reach is wider than the one call.  Five modules import the package: `tools/ds4/engram_hash.py:92`,
  `tools/ds4/ref.py:384`, `tools/ds4/tok.py:21`, `tools/mm3/ref.py:485`, `tools/mm3/tok_check.py:50`.  The pin
  rides on the DS4 step only, but the venv is shared, so it holds the package back for the MM3 tools as well -
  and no MM3 step installs `tokenizers` at all, so those two call sites work only where a DS4 install has put
  the package there.  Existing installs are skipped by the spec stamp, so the pin takes effect on a fresh DS4
  install; production's venv already sat at 0.23.3 and was not changed by this phase.
* What is **not** known: whether the other four call sites work under 1.0.0.  They use `from_file`, `encode`,
  `decode` and (in `engram_hash.py`) `id_to_token` - reading the source suggests only `get_vocab_size` is gone,
  but confirming that needs 1.0.0 installed, i.e. a machine change that was out of scope.  Until someone ports
  all five sites (`get_vocab_size(...)` to the length of `get_vocab(...)`) and pins per tool, this is a
  venv-wide hold-back of a widely used package, not a targeted fix.

## 11. Measured, and inferred

Measured in this phase: everything in §4-§9 - the file and header inventory, the k_map matrix count, ready
times, VRAM/GTT/MemAvailable/`GPUReclaim` peaks per start, experts resident, helper fill and coverage, expert
cache hit %, CPU-lane %, free VRAM at load and at each warning, draft acceptance, per-request prompt and
completion token counts, the engine's own read and progress lines, answer texts and their digests.

Inferred, and labelled as such wherever it appears:

* **That the 2.9 bpw route's slower prefill is disk traffic.**  `the experts VRAM leaves over (~86.6 GB) are read
  in place from the model's files (--mmap-experts on)` states what is *mapped*, and mapping is not reading: no
  counter in any log counts bytes fetched from disk during a prompt.  The only traffic figure in evidence is at
  load - `the most-routed 14.0 GB read ahead`, which is a CPU-lane read-ahead the engine announces, and the
  engine's own ssd-cache line says the RAM store `holds a GGUF's experts only`, a capability statement about the
  two formats, not a measurement of this run's I/O.
* Measured alongside the slowdown, none of them shown to cause it: per-request expert-cache hit 89.2-95.8 %
  (means 93.9-94.4 %) against 100.0 % on every GGUF request; 85.4 % vs 100.0 % of the overflow routing resident;
  CPU lane 4.6-4.7 % vs 0.0 %; 1116 vs 2982 experts in CUDA0's VRAM;
  the drafter quantised at 4 bits where the 1017 pack's drafter experts sit at 2; and the driver's page pool, which
  by the end of the phase leaves `MemAvailable` at 29.87 GiB and page cache at 19.51 GiB of 125.00 on a swapless
  box (§8) - the route that reads experts from files is the one that would feel a starved cache, and it is the
  slower one.  None of that is shown to cause anything: no per-request fault or read counter was taken.
* What would settle it, in order of cost: per-request I/O accounting for the engine pid (minor faults and read
  bytes) beside the same prompt; one run at a prompt length where a fixed cost cannot dominate (≥ 32 K tokens,
  so far untested at 65536 context with these short prompts); and the same prompt twice inside one start, which
  also feeds §9.

## 12. Route decision, limits, blockers

* **1214 Maya-XS GGUF stays the preferred performance route.**  Measured against it, the EXL3 route loads in
  1.2-1.7x the time, prefills 4-11x slower, decodes 2-4x slower, takes 3.2-3.4x the wall time for the seven
  prompts, and keeps only 85.4 % of the overflow routing in the helper pool where the GGUF keeps 100 %.
* **EXL3 2.9 bpw is an optional supported route.**  It installs from a pinned two-revision manifest, packs,
  validates every component, loads at 65536 context, and answers all seven prompts including the image and the two
  tool requests, with draft acceptance equal to the GGUF's (63-67 % vs 64 %).  Both routes left the rig as they
  found it and did not disturb production.  §14 has since scored it against the GGUF on 40 deterministic items over
  three starts each: **37/40 both**, the forty items unable to separate them (McNemar p = 1.000), all seven
  functional checks passing, at 2.25x the wall time and 19 GiB more host RSS.
* What "optional" still rests on, after §14: this is a scored corpus of short text prompts at 32768 context, not a
  quality suite - no `glm_quality` or `hard_quality`, no long-context recall, repetition or refusal, no
  65536-token stress - and its budgets were raised on 17 items to suit thinking-off decoding, so it says nothing
  about thinking-on behaviour.  Single rig, single ROCm build, thinking budget 400 as production sets it.  The plan
  it was run from, `DS4_1214_ACCURACY_PLAN.md`, is now annotated as executed.
* Release blockers, in the order they cost someone time:
  1. §9, and now at corpus scale in §14: greedy output of **this** route - the 1214 EXL3 2.9 bpw - is not repeatable
     start to start: 21 of 40 items changed text across three starts where the GGUF changed none, and the cause is
     unknown.  It rests on this document's own starts, not on Phase 1's note about the 1017: different pack, quant,
     drafter, context and instrument, and Phase 1's every divergent pair had a placement difference to point at
     (§15.1).  Decided on 2026-12-17 to be a **documented limitation of that route rather than a release gate**, since
     the shipped route is GGUF and its output was byte-identical in every start: it does not block a release.  Phase 8D
     went further on 2026-12-18 and **deferred the offering**: DeepSeek-V4.1-Flash-1214 is offered in its GGUF quants
     alone, this pack is listed by neither the setup nor the Models page and recommended nowhere
     (`maya.DS4_DEFERRED`, `maya_quants.DS4_DEFERRED_QUANTS`), while the reader, its diagnostics, its tests and every
     install made before it stay as they were.  A quant of this checkpoint - turboderp's a candidate - returns through
     renewed validation, not by editing that list; what this item bars is unchanged meanwhile.  What it
     does bar, unchanged: any release note describing EXL3 greedy output as reproducible - two EXL3 packs of two
     different makers diverged start to start - and any parity test on this route that is not placement-and-start
     aware.  §9's determinism probe remains the cheap way to split the causes, and it needs inference runs nobody has
     authorised.
  2. The 1024 MiB reserve is violated at 65536 in **both** quants: 729 MiB free on the engine's own account (EXL3
     run1) against 765 MiB for the GGUF, and as low as 593 MiB in the external sampler (§6).  The context stays
     32768 in production until the learned late reserve is verified with `MAYA_DS4_LATE_FILE` un-frozen - the same
     caveat Phase 2 ends on, now seen on a second quant.  [Phase 8C, §15.2: what this item bars is a property of the
     1024 ask, and a HIP setup on this box writes 3072 (`hip_reserve_mib`).  Phase 8A read the pack's **GGUF** form to
     the top of a 65536 window at 3072 with no reserve warning at all; the reserve held at neither context, so it was
     never the thing separating the two settings.  None of that reaches this route: the EXL3 pack has run at 65536 only
     at 1024 asked, warnings and all (§6), never at the reserve this box ships - so 65536 on the EXL3 pack is
     unmeasured, not barred, and 32768 stays what the setup recommends either way.]
  3. `GPUReclaim` is **not** an engine blocker - this document's first draft mis-classified it, and §8 now does
     the arithmetic.  The counter reads 1.62x `MemTotal`, the engine credits it only up to what `MemAvailable`
     leaves out less what processes and the cards hold, and all twelve starts of both phases reported the same
     133.0-133.4 GB available whatever the counter did.  What remains is operational, not correctness: the driver's
     pool (~86 GiB of real footprint) is not trimmed at engine exit, so a co-tenant on this swapless rig sees
     `MemAvailable` ~25-30 GiB with nothing running, and page cache is squeezed; and nobody should read that
     counter as bytes.  An owner is worth asking for the teardown nicety only.
  4. `exl3_k_map.json` cannot state the drafter's non-expert widths (§5).  After `209dd152` the drafter's 1152
     routed-expert matrices are strict, but 45 of its 1198 (attention, shared) can be held only to a width of their
     own kind and `main_proj` to nothing at all.  Format question for the publisher; not fixable in this code.
  5. tokenizers 1.0.0 breaks the DS4 installer; the current answer is a venv-wide hold-back with five call sites
     unported (§10).
  6. Disk: this one pack costs 414.2 GB and leaves the rig with 187 GB free.  A second pack, or a clean re-download
     beside the installed copy, does not fit, so no future phase can verify this route from scratch on this box.
  7. Build reproducibility: Phase 2's engine binary and this phase's, both from `~/kestrel-src-f8cbd3e0` at
     `3a69cebd`, are the same size and differ in **9,585,161 of 110,353,976 bytes** (8.7 %, first difference at
     offset 11202, last at 110353945).  Phase 6 read the build system, and that difference is expected rather than
     unexplained: no `SOURCE_DATE_EPOCH` and no `-ffile-prefix-map` anywhere in `CMakeLists.txt` or `cmake/*.cmake`,
     the version string embeds `__DATE__` and `__TIME__` (`src/ds4/ds4_model.cu:1901`), and the build version is
     `git describe --dirty` (`cmake/qwen4moe.cmake:88`) - two links of one tree are not meant to agree byte for
     byte.  Showing two builds equivalent still means running them (what §7's control does for 6 prompts, warm) or
     pinning the binary, which is what the harness does: it refuses an engine whose sha256 is not the one it names.
     Honouring `SOURCE_DATE_EPOCH` and dropping the compile-time stamps would close this, and needs a rebuild, which
     no phase here was authorised to do.
  8. Twenty-one commits sat unpushed on `integrate/upstream-f8cbd3e0` above `78cd9b6d` when this list was written,
     and the count has only grown since - list them with `git log --oneline 78cd9b6d..HEAD`:
     the Phase 4 fixes and harness (`4e5973b3` … `4fb1b44d`), the Phase 5
     correctness pass (`7d04a3a9`, `209dd152`), the Phase 5 corpus, harness, report and 37 CPU tests
     (`519299c7` … `f85cecd9`, `5d0e5d31`), the run's raw evidence (`8177c533`), and this document's commits.
     Counting from a mid-phase commit understates what is unpublished.  Measured from the publication frontier
     `cb9bbef6` the line is **38 commits** as this document stands - 35 at the Phase 6 audit, plus the three
     corrections that followed it - and the fourteen earlier ones are the installer integrity fixes and the packer
     checks before `78cd9b6d`.  Pushing was out of scope every phase.  The oldest is a correctness fix in the
     installer, a taken-over check file inheriting another file's verified digest, so it should not live only in
     this worktree.
  9. Carried over, unchanged by this phase: the GLM H1 (peer-hop silent corruption) and H4 (start-to-start greedy
     divergence) drafts are still with upstream.

## 13. Reproducing these numbers

```bash
ssh rig-01
cd ~/ds4-1214-exl3
python3 fetch.py --verify                    # 56 files, 414.2 GB, read and hashed here: writes verify.json (~5 min)
cat verify.json | head -20                   # bad: [] is the gate
./run.sh                                     # packs (if needed) and runs the three 65536 starts: ~8 min each
python3 compare.py                           # this phase against ~/ds4-1214 (Phase 2), per prompt
# the two controls, one command each (they are also in ~/ds4-1214-exl3/phase4-extra.sh):
VAL_D=~/ds4-1214-exl3/ve07 VAL_CTX=65536 VAL_PORT=8221 VAL_EXTRA="--vram-experts 0.7" python3 validate.py 1
VAL_MODELS=~/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF \
VAL_PACK=~/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS/maya-ds4 \
VAL_D=~/ds4-1214-gguf-newexe VAL_CTX=65536 VAL_PORT=8231 python3 validate.py 1
```

* The download itself is the one part not cheaply reproducible: 414.2 GB from two repositories at two pinned
  revisions, and §12's disk blocker applies.  Everything after `verify.json` needs no network.
* `validate.py` as it stands now differs from the version that produced §6 in the RSS sampling pattern only (§3);
  re-running it over the existing run directories writes new directories, it does not edit the evidence.
* Per-start directories: `~/ds4-1214-exl3/run1..run3` (the three starts this document reports),
  `~/ds4-1214-exl3/ve07/run1` (`--vram-experts 0.7`), `~/ds4-1214-gguf-newexe/run1` (GGUF on the rebuilt binary,
  six prompts).  Each holds `config.json` (the exact argv and env), `engine.log`, `server.log`, `result.json`,
  `answers/`, `slots/`, `profile-this-run.bin` and `token-savings.json` - and **no** `resources.log`: the external
  VRAM sampler of §6's 593 MiB wrote one window-wide file, `~/ds4-1214-exl3/resources.log`
  (11:09:15-11:28:13, 58 samples), so its readings are attributed to a start by timestamp, not by directory.
  `~/ds4-1214-exl3/production-before.txt` is the production state captured before the first start, and
  `~/ds4-1214-exl3/maya-ds4.phase2-baseline` is Phase 2's engine binary, kept so §12's comparison stays checkable.
* `MAYA_GLM_P2P=0` is exported in both `run.sh` and `phase4-extra.sh`: on this rig the peer mailbox path stays
  out, as it does in production (`docs/hardware-validation/PEER_PATH_DEFECT.md`).

## 14. Phase 5: the forty scored items, both routes, three starts each

Run 2026-12-17 14:59:49-15:27:36 on rig-01 - 22 min 47 s, six starts, one difference per arm (`--pack`), the same
binary `5ac524d2c4ca3a89…` as §6, 32768 context, greedy, thinking off except where the check asks for it, ports
8331-8333.  Evidence: `raw/ds4-1214-phase5/` (`report.md` as the tooling generated it, `driver.log` with each
start's memory summary, and the six per-start directories).  Nothing was built or downloaded; both packs came out as
they went in (`pack_modified false` in all six summaries, `lane-times.txt` still absent from both directories), and
production was idle before the first start and after the last.

### The corpus had to be re-budgeted, and that is a declared deviation

The frozen subset's budgets were written for a model that thinks.  With thinking off - which is what §12's route
comparison needs, or the item's token budget is spent on a thinking block instead of on the answer - a reasoning
item gets 384 tokens, and the preflight showed a 1214 chain of thought running past it.  So the run used
`bench-subset-40-v2` (`scored-2-subset`, manifest `3262792173feb340…` as it stood during the runs, re-frozen to
`8d1d03151241…` afterwards for the reason in the paragraph below, cut from `bench-corpus`, scored-2,
`015d2904dd339bc7…`): the same forty items with 17 `max_tokens` values raised - six 128 to 256, eleven 384 to 768 -
and no prompt, id, category, answer or checker moved.  `ds4-scored-corpus.py --rebudget` writes that one field, and
the lineage check accepts a moved line only if the manifest declares `budget_overrides` **and** the set of differing
fields is exactly `{max_tokens}`; without the declaration the original byte rule still fails the subset.  The five
scoring tools it grades with hash as frozen, and the corpus validated 40/40 on the rig, sandbox grading, 14/14
coding checkers executed, no scorer problem, before any model was asked anything.

The corpus's own record was re-frozen after the runs, on 2026-12-17, because one sentence of that budget note named
the machine the preflight ran on and this directory ships.  Nothing a score reads moved: `items.jsonl`
(`e848c795b3569ee8…`) and `answers.jsonl` (`9d7fa518470fdccb…`) are byte-identical to the bytes all six starts ran
on, and the budgets, counts, version, the 17 moved lines and the five scoring tools are the ones named above - the
re-freeze ran the same `--rebudget` with the same pairs and the note reworded.  What moved is the manifest's own
digest, since `manifest_sha256` covers its whole body and cannot be annotated: `3262792173feb340…` became
`8d1d03151241…`, and `subset.json` was re-pointed in the same commit.  The six `start-summary.json` files in the
run's evidence store therefore carry `corpus_manifest: 3262792173feb340…`, which is what the manifest was when they
ran - a dated record, not a mismatch, because both digests describe the same forty prompts, budgets and answers.
A reader checking the published corpus against a summary's `corpus_manifest` is checking the pre-re-freeze record;
check `items.jsonl` and `answers.jsonl`, whose digests neither masking nor re-freezing moved.

Consequence, stated plainly: the numbers below are comparable **between the two arms**, and not with Phase 1's GLM
scores or with §7's six-prompt observations.

### Accuracy: forty items cannot separate the routes

| scope | gguf-xs | exl3-29 |
|---|---|---|
| coding (14) | 14/14 = 100 % | 14/14 = 100 % |
| extraction (6) | 5/6 = 83.3 % | 5/6 = 83.3 % |
| instruction (9) | 8/9 = 88.9 % | 9/9 = 100 % |
| reasoning (11) | 10/11 = 90.9 % | 9/11 = 81.8 % |
| overall | 37/40 = 92.5 % [80.1, 97.4] | 37/40 = 92.5 % [80.1, 97.4] |

An item counts as passed only if all three of that arm's starts passed it (the rule `khv-scored-report.py` uses, and
the same rule §9's repeatability table feeds).  Paired at the item, which is the unit that matters here: n = 40,
b = 1, c = 1, McNemar exact two-sided p = 1.0000, odds ratio 1.00 [0.01, 78.50], risk difference 0.0000
[-0.0750, +0.0750] (10 000 bootstrap resamples, seed 20261215).  Per verdict over all 120 records: gguf 111 pass /
9 fail, exl3 113 / 7, no malformed, no timeout, no infra loss in either arm.  Both arms fail `ext-17` and `rsn-01`;
each fails one the other passes:

* `ins-17`, **gguf-xs, all three starts**: asked to rewrite a blurb without the words *amazing*, *revolutionary*,
  *game-changing*, it wrote "It is not marketed as amazing, revolutionary, or game-changing."  A negative
  constraint honoured in the act of denying it, deterministically, three times.  The pass-mark reason is
  `contains 'amazing'`, not a scorer quibble: the item forbids the word anywhere in the reply.
* `rsn-03`, **exl3-29, [pass, pass, fail]**: the failure *is* the arm's only truncation in 120 records
  (768/768, `finish=length`), and the visible arithmetic in that answer is right up to where the cap stopped it.
  One start's chain ran longer than the other two and lost the item for it.

### Performance: matched by measurement, not by assumption

Prompt tokens are identical for the same item in both arms (checked per item across all 120 pairs), 5,907 per start
in each arm; completion tokens per start 6,189 (GGUF) against 6,084 (EXL3), 1.7 % apart.  So the rate columns are
dividing like by like.  Rates are per-item medians over the 120 records, from the engine's own timings; TTFT is
streamed.

| | gguf-xs | exl3-29 | ratio |
|---|---|---|---|
| engine ready s | 48 | 54 | 1.13 |
| prefill tok/s | 193.87 | 45.69 | 4.24 |
| decode tok/s | 106.69 | 45.27 | 2.36 |
| TTFT median / max s | 0.567 / 1.934 | 2.620 / 8.725 | 4.6 / 4.5 |
| median item s | 1.69 | 5.64 | 3.34 |
| sum of item s, per start | 272 | 763 | 2.81 |
| whole start, three starts s | 174.5 / 168.6 / 168.6 | 365.8 / 385.8 / 398.5 | 2.25 |
| generated / budgeted tokens | 18 567 / 65 472 | 18 252 / 65 472 | - |
| draft acceptance | 0.814 | 0.799 | 0.98 |

§7 measured 4-11x slower prefill and 2-4x slower decode at 65536 on six prompts; this measures 4.24x and 2.36x at
32768 on 120 items whose median prompt is 104 tokens.  The decode ratio is the stable one.  None of this weakens
§11's caveat: the median prompt here is even shorter, so a fixed per-prompt cost dominates the prefill ratio more,
and still no counter in any log counts bytes read from disk during a prompt.

### Truncations, counted rather than scored

gguf-xs 6, exl3-29 1, out of 120 records each.  The GGUF's are the same two items in all three starts - `ext-17`
256/256 and `rsn-01` 768/768 - which is deterministic rambling, and both items are among its four failures; the
EXL3 route truncated once, `rsn-03` on its third start, which is its entire reasoning deficit in this corpus.
Neither route was silently scored on an answer that never finished: `truncated` is recorded per item and the report
counts it in its own column.

### Restart consistency, now at corpus scale

| | byte-identical answers across three independent starts | items whose grade moved |
|---|---|---|
| 1214 Maya-XS GGUF | **40 / 40** | none |
| 1214 EXL3 2.9 bpw | **19 / 40** | `rsn-03` [pass, pass, fail] |

That is §9's seven-prompt observation - all seven differed - restated at 21 of 40 items, 52.5 %, with the same
binary, the same prompts, greedy, and the same frozen engine state: whatever the engine learned went to its own
start directory (`lane-times.txt` is 672 bytes in `runs/gguf-xs-1/`, absent from the pack), the pack's
`vram-late.txt` was read through a copy and `expert-profile.bin` opened read-only, and all six summaries say
`pack_modified false`.  The *grades* held on 20 of those 21 items, which is why accuracy came out equal: the
divergence shows in wording, code layout, and the length of a chain of thought, not usually in whether the answer
is right.  No measured correlate explains it and no cause is established here; §9's determinism probe (the same
prompt twice inside one start, repeated starts with the CPU lane and the helper disabled) is still the shortest way
to split the candidates, and it needs inference runs nobody has authorised.  This stays separate from the GLM H4
draft, as §9 insists: different model, different code, and here greedy at 32768.

### Memory

| | gguf-xs (starts 1/2/3) | exl3-29 (starts 1/2/3) |
|---|---|---|
| engine RSS max GiB | 7.30 / 7.29 / 7.30 | 26.75 / 26.27 / 26.92 |
| MemAvailable floor GiB | 17.22 / 19.08 / 15.01 | 14.49 / 14.11 / 14.38 |
| GTT peak GiB | 84.99 / 84.99 / 84.99 | 93.31 / 93.31 / 93.31 |
| GPUReclaim peak GiB | 227.11 / 244.28 / 252.52 | 229.83 / 252.52 / 259.81 |
| least free VRAM, layer card MiB | 628.5 / 629.4 / 627.2 | 590.23 / 590.24 / 590.25 |
| least free VRAM, IGP card MiB | 340.8 / 341.7 / 339.6 | 340.0 / 338.8 / 340.0 |

* **The 8.27 GiB GTT gap is a route property, not drift.**  Each arm's peak repeats to the hundredth of a GiB in
  every start of its own arm, on matched prompts and matched output volume, so §8's unresolved difference between
  the 93.31 GiB and 84.99 GiB peaks is now measured rather than reconciled by argument.  EXL3 also holds ~19 GiB
  more in its own address space: mapped expert capacity is resident in the process, which is the difference between
  7.3 and 26.7 GiB of RSS.
* **The reserve floor is where §6 said it was, and the sampler was the accurate instrument.**  EXL3's least-free-VRAM
  reading is 590 MiB in all three starts, against 627-629 for the GGUF.  Phase 4's external sampler said 593 MiB and
  the engine's own checkpoints said 729 MiB for the same start; a matched, sampler-based measurement now lands on the
  sampler's number.  Both stay above the 256 MiB stop floor this run was required to keep, and swap was 0 in every
  start.  What that does *not* buy, and where this section was wrong to say blocker 2 "is untouched by a 32768 run":
  `--reserve-mib 1024` was asked for at 32768 too, and the engine came back 395-434 MiB short of it in all six starts
  (590-629 MiB free at the layer card), while the learned keep-aside - the pack's `vram-late.txt`, copied into each
  start's pack, with its ctx 32768 entries timed during Phase 4's runs - holds only 288-320 MiB.  The pack does not
  leave 1024 MiB at this window either; the engine logs a warning and loads.  So the run was safe because the stop
  floor held and nothing swapped, not because the reserve was met: it is unmet at both contexts.  That is why 32768
  stays the shipped context and 65536 stays barred - the shortfall has to be closed at the engine or the layout, not
  merely warned about.  [Phase 8C, §15.2: that shortfall closes at neither context and at neither ask, because the
  reserve is a sizing target - Phase 8A read 2515.6 MiB free at 32768 and 2511.6 MiB at 65536 with 3072 asked, the two
  distances 556 and 560 MiB apart by 4 MiB, with the window's top answered and no warning line in the log.  "Barred"
  belonged to the 1024 ask this box does not ship with.  What survives is narrower and still true here: nobody has
  started this pack's EXL3 form at 65536 at the reserve this box ships, so on this route the longer window is
  unmeasured, and 32768 stays what the setup recommends.]
* **The counter's mechanism has a name now.**  Before the first start the driver printed `GPUReclaim` at 223 GiB with
  *nothing* running, and the meminfo fields accounted for 35.8 of 125.0 GiB, with total process RSS at 0.24 GiB.
  The missing ~89 GiB is the driver's TTM page pool, pinned by this box's kernel command line
  (`ttm.page_pool_size=28835840` - 110 GiB of pages - with `ttm.pages_limit=32505856` and `amdgpu.gttsize=126976`);
  pool pages sit outside the LRU lists meminfo sums, and they are what the counter reports as reclaimable.  That is
  §8's "not a reservation, and not bytes" conclusion with its mechanism identified, from the box's own configuration
  rather than from arithmetic.

### The seven functional checks, inside the same starts

Coding, facts, multi-turn recall, tool call, tool-result continuation, thinking-on reasoning and vision: **3/3 on
both arms**, asked after each arm's forty items through the same request path as those items, and kept out of every
accuracy figure above (they land in `smoke.jsonl`, never in `answers.jsonl`).  Two things had to be fixed to make
that honest, both found before the run by exercising the whole pipeline on synthetic evidence:

* Thinking is switched by the field this path reads.  `serve/server.py` takes `reasoning_effort`, not the Anthropic
  `thinking` field, and the bench config carries `reasoning_effort: high` with a budget of 400 - so a prompt that
  merely sets `thinking: "off"` gets a thinking block and spends the item's budget on it.  The sidecar sets the
  field the code reads: on for `reason`, explicitly off for the other six.
* **The packs carry no picture.**  Phase 2 and Phase 4 both kept `maya-logo.png` beside their own validator, so
  "describe the picture beside your pack" would have been reported as *vision unavailable* on both arms - and
  `validate.py`'s fallback asked with `missing.png` when the file was absent, which lets a description of nothing
  count as a vision result.  The 512x512 PNG is committed with the sidecar (`ds4-scored-smoke7.json`, `b9f083d0…`,
  the picture §6 showed both routes), the sidecar names its sha256, and `smoke_picture` resolves it by digest: the
  sidecar's directory first, the pack second, and a file that is present but is not those bytes is a *problem*
  rather than a picture, because showing the model something else is a different check the report would still have
  called `vision`.  Which copy was shown is recorded in the row.  Both arms' vision answers hit the check's own
  128-token cap, which is recorded too.

### What this settles

GGUF stays the preferred route: 2.25x end to end, 19 GiB less of the host's RAM, byte-reproducible greedy output,
and equal scored accuracy.  EXL3 2.9 bpw is an optional supported route - it matches the GGUF on this corpus
(37/40, p = 1.000), passes every functional check including vision and tool calling, and its costs are the ones §6
and §7 measured, now with the GTT gap confirmed as its own.  The start-to-start divergence is, as decided on
2026-12-17, a **documented limitation of that route** rather than a release gate, and it keeps barring exactly what
§9 said it bars: no release note may call EXL3 greedy output reproducible, and no parity test on this route may
ignore placement and start.

### Limits of this section

* Forty items, 14 of them coding, all short text: enough to exclude a difference larger than about 7.5 points of
  pass rate, not one smaller.  It is not a quality suite, so §12's "optional" is narrowed, not withdrawn - no
  `glm_quality`/`hard_quality`, no long-context recall, repetition or refusal.
* 32768 context, thinking off, budgets raised on 17 items to suit it.  Nothing here speaks to 65536 or to
  thinking-on behaviour.
* Three starts per arm.  The 21/40 divergence rate is measured; the claim that EXL3 *grades* stably is itself a
  three-start observation, and one of those starts did move a grade.
* One rig, one ROCm build, one binary - the 8.7 % byte difference from Phase 2's build is the build not being
  reproducible by construction (§12 blocker 7, read in Phase 6) rather than an unexplained drift, and these rates
  belong to `5ac524d2…` specifically, which every summary records.
* Alternating order (A1 B1 A2 B2 A3 B3) spreads box drift over both arms; it does not prove drift absent, and the
  GGUF arm ran marginally faster on its later two starts (168.6 s against 174.5 s).
* The harness's 37 CPU tests cover grading, corpus lineage including the re-budget rule, isolation of per-start state,
  the picture's digest resolution and the report's named arms; they were run on synthetic evidence, on workstation
  and rig, before any engine start.

### Reproducing this section

```bash
ssh rig-01
~/kestrel-src-f8cbd3e0/tools/hardware-validation/ds4-scored-bench.sh ~/ds4-1214-phase5-bench   # six starts, ~23 min
cd ~/kestrel-src-f8cbd3e0/tools/hardware-validation
python3 ds4-scored-report.py --corpus bench-subset-40-v2 --expect-starts 3 \
  --runs gguf-xs=~/ds4-1214-phase5-bench/runs/gguf-xs-1,gguf-xs=…-2,gguf-xs=…-3,exl3-29=…-1,exl3-29=…-2,exl3-29=…-3
python3 test-ds4-scored.py                                                     # 37 tests, no engine, no rig
```

The report reads only the evidence on disk, so it regenerates without asking the engine anything.  The corpus the
run used is the committed `tools/hardware-validation/bench-subset-40-v2`; the rig's copy rsynced back
byte-identical after the run, which is the check that what ran is what is in the repository.  Its `answers.jsonl`
holds the freeze run's validation answers, not model output.  The driver refuses to start on an engine whose sha256
is not the one it names, refuses to reuse a start directory that holds evidence, stops at a free-VRAM floor of
256 MiB, and stops if a start reports the pack changed under it.

## 15. Phase 8C: what the divergence claim, and the 65536 bar, were actually about (2026-12-18, no engine run)

Two sentences in this line's documents said more than the evidence under them says.  Both were found by reading the
published sentence back against the run it cites, not by measuring anything: no engine was started to write this
section, and no figure in it is new.

### 15.1  "The 1017 EXL3 divergence" is not this route's divergence

`DEEPSEEK_1214_65K_VALIDATION.md` §5 and §8, and this document's §9, all hold a start-to-start divergence open as one
item, and `PHASE8A_1214_LONG_CONTEXT.md` §9's blocker list named the 1017 one where the claim that a release note has
to respect is settled on the 1214 one.  They are four observations, of three packs, in two quant families, at three
contexts, asked with three different instruments:

| observation | pack, quant, drafter | context | instrument | did the placement move between the starts? | what is unsettled |
|---|---|---|---|---|---|
| GLM golden / `--bench --compare` (`NUMERICAL_PARITY.md`, filed as H4) | GLM Maya-S24 GGUF | 32768 | the repository's ten golden requests | **yes**: `vram_slots` 10 753-10 795, CUDA0 free at load 3 110-3 394 MiB | nothing.  Every mismatch sits on a budget difference and the one pairing with equal `vram_slots` was token-identical; the code is GLM's, not DS4's |
| Phase 1 | **turboderp's 1017 EXL3 at 2.25 bpw** (the quant `KESTREL_LINUX_AMD.md` §1 names; the rig's copy is `~/models/DeepSeek-V4.1-Flash-1017-EXL3-2.25bpw`), DSpark drafter with its experts at 2 bits | **262144** | three prompts (`facts` 8 ids, `write` 7, `reason` 10) sent through `GEN` as raw token ids with answers capped at 64 tokens - **no chat template anywhere in `smoke.py`** - and the three starts' answers compared as digests | **yes**, and named: CUDA1 owned layers 9-39 in start 1 and 7-39 in starts 2 and 3, its experts 8 015 / 9 085 / 9 201, RAM budget 108.7 GB in start 1 against 120.1 in the other two | which placement variable separates starts 2 and 3: the same CUDA1 layers, the same 120.1 GB budget, 9 085 experts against 9 201 - and of the three answers only `write` splits, at character 82, while `facts` (start 1 from the other two, at character 74) and `reason` agree.  Nor were the learned files ruled out there: `MAYA_DS4_LATE_FILE` appears nowhere in that record, and `evidence-after-run2/` is a snapshot of the pack's own `vram-late.txt`/`expert-profile.bin` taken after start 2, not one start's bytes handed to another |
| Phase 2, `DEEPSEEK_1214_65K_VALIDATION.md` §5 | 1214 Maya-XS GGUF (IQ1_S experts) | 65536 | seven templated prompts, two placements | moved on purpose: `--vram-experts` 1.0 vs 0.7, 923 experts | nothing.  Each placement reproduces itself byte for byte and the flag moves 4 of 7 answers |
| this document, §9 and §14 | **LibertAIDAI's 1214 EXL3 at 2.9 bpw**, DSpark drafter with its experts at 4 bits | 65536 (§9), 32768 (§14) | seven templated prompts, then the frozen forty items, three starts per arm | **no**: plan lines identical, 1116 experts in CUDA0 in all three, `pack_modified false` in all six corpus summaries | the cause.  Nothing measured separates the starts |

Read that way the four are not one finding with four sightings: two are placement dependence with a correlate named,
one is placement dependence with an unexplained remainder, and one - this route - is divergence with no correlate at
all.  Consequences for how the line describes them:

* the release blocker belongs to the **1214 EXL3 2.9 bpw** route, and Phase 1's 1017 figures neither establish nor
  excuse anything about it: another maker's quant at another bitrate, a drafter quantised 2 bits against 4, four times
  the context, and three prompts read as token ids without the chat template this route answers through;
* Phase 1's note is not "still a hypothesis", which is how `DEEPSEEK_1214_65K_VALIDATION.md` §5 called it: the
  dependence it measured is real, every divergent pair of it has a placement difference beside it, and its mechanism
  is the one Phase 2 produced on command with one flag.  What is unsettled there is which placement variable
  separates its starts 2 and 3, and whether the learned keep-aside - which that record never pinned - has a part in
  it.  That is a narrower open question than this route's, where nothing measured separates anything;
* the bar on release wording is unchanged and stays wide - two EXL3 packs, from two makers, diverged start to start -
  but a reader checking it needs the right evidence for the right route: §9 and §14 for the 1214, Phase 1's record for
  the 1017.

Phase 1's figures were re-read on the rig from its own record - `~/ds4-smoke-f8cbd3e0/`: `run1` to `run3` with their
`engine.log` and `result.json`, `ids.json`, `smoke.py`, `pack/sources.json` and `evidence-after-run2/` - and the pack
it ran is named in that record as `~/models/DeepSeek-V4.1-Flash-1017-EXL3-2.25bpw`.  Phase 8C read those files; it
started no engine, measured nothing new, and re-derives the divergence offsets from the `result.json` answers the
record already holds, which are not committed evidence and stay on the rig.

### 15.2  Which reserve barred 65536, and what has been read at which ask

This document's blocker 2 and §14's memory bullet both concluded "32768 shipped, 65536 barred", and
`DS4_1214_ACCURACY_PLAN.md` §4 called 32768 "the production-supported context" on the strength of them.  Each was true
of the reserve those starts asked for, which is not the one an AMD setup writes here: `hip_reserve_mib` gives a mixed
discrete + APU box **3072** and reserves 1024 for the Linux APU-only case, and every run that produced the bar asked
`--reserve-mib 1024`.

| source | context | reserve asked | least free VRAM, layer card | `short of the … reserve` lines | what it read |
|---|---|---|---|---|---|
| §6 (three EXL3 starts, plus the GGUF on the same binary) | 65536 | 1024 | EXL3 729 MiB on the engine's account, 593 in the sampler; GGUF 765 MiB | 3 per start, both quants | seven prompts answered on both quants, warnings and all |
| §14 (the forty items, both arms) | 32768 | 1024 | EXL3 590 MiB, GGUF 627-629 MiB | yes: "the engine logs a warning and loads" | forty items per arm, three starts each |
| `PHASE7_FRESH_INSTALL_PLAN.md` §16, §18 | 32768 | 3072 and 1024 | 2516-2729 MiB at 3072; 466-871 MiB at 1024 | none at 3072 | forty items at both asks, in four starts |
| `PHASE8A_1214_LONG_CONTEXT.md` §3, §5 | 32768 and 65536 | 3072 | 2515.61 MiB at 32768; 2511.60-2511.62 MiB at 65536 | **0 in all seven engine logs** | this pack's GGUF form to 99.4 % of a 65536 window, retrieval exact at 1 %/50 %/98 %, past the window refused with 400 rather than cut |

Three things come out of lining those up, and they are the wording the line now carries:

* **The reserve holds at no context on this pack, at either ask.** With 3072 asked the run's floor is 556 MiB under
  the ask at 32768 and 560 MiB under at 65536 (`PHASE8A` §9); with 1024 asked it is 395-434 MiB under at 32768 (§14)
  and 259-431 MiB under at 65536 - the GGUF's 765 MiB, the engine's own 729 for the EXL3 and the sampler's 593 inside
  the same start (§6).  It is a sizing target: asking more moves experts to the APU helper.  So "65536 stays barred
  until the reserve holds" described a condition 32768 fails by the same amount, and it separated nothing.
* **Doubling the window is not what spends memory.** The measured bill for 32768 → 65536 on this pack is 4 MiB of the
  plan, 7 experts of 15 744 *off* the layer card and 96 MiB in the engine's own keep-aside row (whose location is
  inferred, `PHASE8A` §7).  What takes the time is the prompt: 46.3 s to the first token of a 65 090-token request
  against 25.5 s of a 32 331-token one is 2.0x the tokens in 1.8x the time, i.e. a *faster* prefill per token at the
  top of the bigger window.  A document that puts those two numbers in one sentence about "longer contexts" invites
  the reader to charge the 20 s to the window; the setup's warning now separates them.
* **65536 is measured for one form of this pack and not for the other.** Phase 8A's reading is the GGUF pack's, at
  3072, one conversation at a time, and the setup honours `--context 65536` with that scope named.  This document's
  subject - the EXL3 pack - has run at 65536 only at the 1024 ask (§6) and never at the reserve this box ships, so
  `ds4_context_ceiling` caps the recommendation for the 1214 GGUF pack alone and `DS4_HIP_MEASURED_CONTEXT` puts the
  farthest start anything has had at 65536: past that the setup says nothing is measured, which is the honest sentence
  about 131072 on either form of this pack.

What Phase 8C ran is CPU-only: `tools.test_setup_ds4`, 120 tests, five of them new on these two boundaries and on the
two warnings not being interchangeable, plus the publication gate's suites and the three frozen corpora through their
real loader.  Nothing here quotes a number that section did not already have.
