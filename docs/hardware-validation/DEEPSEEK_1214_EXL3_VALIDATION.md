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
| integration tree | `integrate/upstream-f8cbd3e0` @ `42887032` while the runs ran; `7d04a3a959` (the §5 rule) and this document sit on top of it, unpushed |
| engine binary | `rig-01:~/kestrel-build-f8cbd3e0-hip/maya-ds4`, sha256 `5ac524d2c4ca3a892dfdf803dd1ebeae22335195c671e78761b8943d15de202b`, `maya-ds4 1.2.19 (build 3a69cebd6fe5-dirty)`, linked 12-17 10:57:39 |
| what that build is from | `~/kestrel-src-f8cbd3e0` checked out at `3a69cebd` (an ancestor of HEAD, upstream v1.2.19 `f8cbd3e0` plus the D1 masked-seq read) with `maya.py` replaced by the integration HEAD's copy: its sha256 starts `03e4d6617a1ba9b6`, equal to this worktree's `maya.py` at `42887032`.  "-dirty" in the version string is that replaced file. |
| is it Phase 2's binary | no.  Phase 2 ran `be9506ddfacbd7efdcd8c81ce28aca24a7baebeb189874f7a29a68448d6595d6`.  The two were never compared byte for byte (different link, no `build-hip/maya-ds4` snapshot kept), so §7's control is the only statement this session can make about the rebuild. |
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
| `DeepSeek-V4.1-Flash-1017-EXL3-2.25bpw` | absent | (config: 2) | `{2: 1152, 6: 45, 4: 1}` - experts at `mtp_bits`, its 45 attention and shared-expert matrices at `head_bits`, one `main_proj` at 4 | no: `check_k_map` returns `None` over the real folder |
| `DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw` | present, `mtp_bits` 4, `head_bits` 6 | 4 | `{4: 1198}` - every drafter matrix, attention and shared experts included | yes: 47,891 matrices, no mismatch |
| `EXL3-sc_2.10bpw` | absent | - | no `mtp.*` trellis matrix in its 12 shards | no |
| `EXL3-sc_2.60bpw` | absent | - | no `mtp.*` trellis matrix in its 15 shards | no |

Two conclusions, and they are why `b1b07030` had to be narrowed:

* **backward compatibility holds, by construction and by measurement**: the 1017 pack ships no k_map, so the
  check is not reached there - `check_k_map` returned `None` reading the real headers, not just in a fixture.
* **the blanket "the drafter is one block at `mtp_bits`" was wrong as a general rule, but not dangerous as a
  missed check**: the 1017's own headers show a drafter whose width is *not* one number (2 on the routed
  experts, 6 on its attention/shared-expert matrices).  Had that pack ever shipped a k_map with
  `mtp_bits` 2/`head_bits` 6, `b1b07030` would have failed 45 legitimate matrices.  Conversely, holding a
  drafter matrix to "either declared width" (what `7d04a3a959` does) accepts the 1017 shape and the 1214 shape
  and still stops a matrix at an undeclared width.  Tests: the 1214 pack end to end, the measured 1017 shape
  as a fixture, a mixed-precision drafter, and an out-of-set width; 33 tests pass locally and in the rig's venv.
* the real gap is in the manifest, not in this code: `exl3_k_map.json` has no field describing the drafter's
  non-expert matrices, so a packer cannot state that region's width and a checker cannot enforce one.  The 1214
  map says `mtp_bits` 4 / `head_bits` 6 and its drafter is uniformly 4; the 1017's drafter mixes 2 and 6 with no
  field at all.  Raised as a format question for the publisher, not fixed here.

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
* The 1024 MiB reserve is **not met in either quant**, and the EXL3 is not the worse of the two: its lowest
  observed free VRAM is 729 MiB (run1), the GGUF's is 765 MiB (Phase 2 run7), both from `WARNING - CUDA0: N MiB
  free, short of the 1024 MiB reserve`.  With `--vram-experts 0.7` the EXL3 keeps 5710 MiB free at load and
  raises no warning at all, so the violation tracks how full CUDA0's VRAM is packed at 65536 context, not the
  quant.  `MAYA_DS4_LATE_FILE=none` pins the reserve for the run, which is why these starts cannot show the
  self-correcting behaviour production converges to over starts.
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
  `mem_info_vram_used` back to 0.05 GiB, `mem_info_gtt_used` to 0.01 GiB on both cards and nothing holding
  `/dev/kfd`, `free` still reports ~87 GiB used and `MemAvailable` 30.0 GiB of 125.0.  The charge is visible as
  `/proc/meminfo`'s **`GPUReclaim` at 203.0 GiB** - larger than `MemTotal`, because the APU's aperture maps the
  same model pages the discrete card's runs touched.  That is the very quantity the engine's UMA protection
  reads (`GPUReclaim` + `mem_info_gtt_used`), and the sampler saw its peak rise across starts in *both* quants:
  189.87 - 233.82 GiB over Phase 2's eight GGUF starts, 190.76 - 194.96 GiB here (201.15 on the 0.7 control).
  So the memory the next start budgets against is already spoken for, in either route.  Clearing it
  (`drop_caches`, or a reboot) was not tested: both are machine changes and out of this phase's scope.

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
  `docs/upstream-drafts/H4-start-to-start-greedy-divergence.md`.  It is also not Phase 1's 1017 EXL3 note:
  different pack, different quant, different drafter.  It is a third, separate observation, on this pack only, and
  it blocks any release claim that the EXL3 route is deterministic under greedy sampling.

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
  the drafter quantised at 4 bits where the 1017 pack's drafter experts sit at 2.
* What would settle it, in order of cost: per-request I/O accounting for the engine pid (minor faults and read
  bytes) beside the same prompt; one run at a prompt length where a fixed cost cannot dominate (≥ 32 K tokens,
  so far untested at 65536 context with these short prompts); and the same prompt twice inside one start, which
  also feeds §9.

## 12. Route decision, limits, blockers

* **1214 Maya-XS GGUF stays the preferred performance route.**  Measured against it, the EXL3 route loads in
  1.2-1.7x the time, prefills 4-11x slower, decodes 2-4x slower, takes 3.2-3.4x the wall time for the seven
  prompts, and keeps only 85.4 % of the overflow routing in the helper pool where the GGUF keeps 100 %.
* **EXL3 2.9 bpw is an optional supported route, pending quality testing.**  It installs from a pinned two-revision
  manifest, packs, validates every component, loads at 65536 context, and answers all seven prompts including
  the image and the two tool requests, with draft acceptance equal to the GGUF's (63-67 % vs 64 %).  Both routes
  left the rig as they found it and did not disturb production.
* Not tested, and the reason the route is only "optional": no quality suite of any kind (`glm_quality`,
  `hard_quality`, long-context recall, repetition, refusal) was run on this pack - this phase was not authorised
  to add inference beyond the seven Phase 2 prompts, so the only correctness evidence is the observed text in
  §7; single rig, single ROCm build, thinking budget 400 as production sets it, no 65536-token stress.
* Release blockers, in the order they cost someone time:
  1. §9: greedy output of the EXL3 route is not repeatable start to start, cause unknown.  Until it is
     explained, no release note may describe EXL3 greedy output as reproducible, and any parity test on this
     route has to be placement-and-start aware.
  2. The 1024 MiB reserve is violated at 65536 in **both** quants (729 MiB EXL3, 765 MiB GGUF): the context stays
     32768 in production until the learned late reserve is verified with `MAYA_DS4_LATE_FILE` un-frozen - the
     same caveat Phase 2 ends on, now seen on a second quant.
  3. `GPUReclaim` (203 GiB here) is not released when the engine exits and rises across starts in both quants,
     and it is the quantity the engine's own UMA cap budgets against.  Repeated starts, or a second engine,
     start from an already-spent budget.  Needs an owner: driver behaviour or our teardown.
  4. `exl3_k_map.json` cannot state the drafter's non-expert widths (§5), so that region of a pack is unchecked
     in both directions.  Format question for the publisher, raised here as a gap, not fixed in code.
  5. tokenizers 1.0.0 breaks the DS4 installer; the current answer is a venv-wide hold-back with five call sites
     unported (§10).
  6. Disk: this one pack costs 414.2 GB and leaves the rig with 187 GB free.  A second pack, or a clean re-download
     beside the installed copy, does not fit, so no future phase can verify this route from scratch on this box.
  7. Build reproducibility: Phase 2's engine binary and this phase's, both from `~/kestrel-src-f8cbd3e0` at
     `3a69cebd`, are the same size and differ in **9,585,161 of 110,353,976 bytes** (8.7 %, first difference at
     offset 11202, last at 110353945).  Nothing here explains the difference - the only synced file, `maya.py`, is
     not compiled into the binary - and no two builds can currently be shown equivalent except by running them
     (which is what §7's control does for 6 prompts, warm).
  8. Five commits sit unpushed on `integrate/upstream-f8cbd3e0` (`4e5973b3`, `b1b07030`, `42887032`,
     `7d04a3a959`, this document); pushing was out of scope.  The first of them is a correctness fix in the
     installer (a taken-over check file inheriting another file's verified digest), so it should not live only in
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
  six prompts).  Each holds `config.json` (the exact argv and env), `engine.log`, `result.json`, `resources.log`
  and the run's own frozen slot directory.  `~/ds4-1214-exl3/production-before.txt` is the production state
  captured before the first start, and `~/ds4-1214-exl3/maya-ds4.phase2-baseline` is Phase 2's engine binary,
  kept so §12's comparison stays checkable.
* `MAYA_GLM_P2P=0` is exported in both `run.sh` and `phase4-extra.sh`: on this rig the peer mailbox path stays
  out, as it does in production (`docs/hardware-validation/PEER_PATH_DEFECT.md`).
