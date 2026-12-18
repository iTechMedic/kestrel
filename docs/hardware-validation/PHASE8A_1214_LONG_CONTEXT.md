# Phase 8A: DeepSeek-V4.1-Flash-1214 (Maya-XS GGUF) read to the top of its window — rig-01, ROCm 10.1

Runs: 2026-12-18, 14:50:53-15:30:03 local, seven independent engine starts - six at 65536 (the sixth stopped by its own
free-VRAM guard) and one 32768 control between them - some 35 min of engine time, read off the campaign's own log
timestamps.

§17 of `PHASE7_FRESH_INSTALL_PLAN.md` set the one measurement 7 left unmade, and said what would settle it: *"To
lift it honestly is the same four-start comparison at 65536, watching `MemAvailable` (the APU helper already holds
93.2 of its 98.0 GB at 32768) and the engine's floor lines."* This is that measurement, plus the thing a forty-item
corpus cannot ask — §18's items are short: prompts that actually fill the window, with retrieval asked near its
beginning, its middle and its end.

Nothing here is inference unless it says so. Where a mechanism is offered it is marked **inferred**, and no number
in §5-§7 crosses a phase to be compared with a figure that was read differently.

## 1. Provenance

| | |
|---|---|
| published baseline | `7b2cad76692b16bcae60c34225df70a710adc307`, the public `development` tip, read from the clean published clone (`git status` empty) |
| private counterpart | `63ec1604` (same subject; `integrate/upstream-f8cbd3e0`) |
| what ran on the rig | `~/phase8a/kestrel`: every one of the **2771 files `git ls-files` lists** re-hashed on the rig against the published clone — 0 mismatched, 0 missing (`evidence/01-mac-tree-digest.txt`, the check in `evidence/00-identity.txt`) |
| delta from the 7E-accepted tree | `1ba4b1a8` → `7b2cad76`: 2 files, `docs/hardware-validation/PHASE7_FRESH_INSTALL_PLAN.md` and `maya.py`; **no `src/`, `include/`, `cmake/`, `CMakeLists.txt` or `third_party/ggml`**, which is what makes reusing 7D's HIP build evidence rather than assumption |
| engine binary | `~/phase8a/kestrel/build-hip/maya-ds4`, sha256 `e2e834d00ab5c0c4371d646de6b53941200fc1e1e5795b0b107871d5ab140aec` — byte-identical to the binary 7D built and 7E accepted; `MAYA-BUILD.json` `src 2cf39a70fed5ffe5`, archs `gfx1151` + `gfx1201`, `/opt/rocm-10.1`, targets `[maya-ds4]` |
| front end | the same venv 7E ran: `pip freeze` digest `9270f2ca65e34982`, Python 3.15.3, copied into the arm so nothing was written to 7E's tree |
| pack | `~/phase8a/models/…/Maya-XS/maya-ds4`, copied from 7E's accepted pack: `tensors.txt 42b9dbfe93d643cf`, `engram.bin 08d55d6433f389b1`, `expert-profile.bin 44fb8ea94ba449b1`, `sources.json 47d1565a901f88d8` — all four identical to 7E's; `ds4.txt` differs in its `model_dir` line alone, which is the line that names its own folder |
| learned state | the three files the engine learns into (`vram-late.txt`, `lane-times.txt`, `lt-picks.txt`) were **removed from the arm's pack**, so every start begins from no learned figure at all and keeps what it learns inside its own directory (`MAYA_DS4_LATE_FILE`, `DS4_LANE_CAL`, `MAYA_DS4_LT_STORE`, `MAYA_DS4_SLOT_DIR`, `--profile-readonly` + `--profile-out`). Start 4 of the 65536 arm is the exception by design: it is handed start 3's learned `vram-late.txt` |
| weights | the five shards are hard links into `~/models` — same inodes (`2038432496 / 2038432499 / 2038432493 / 2030061545 / 2030061546`), the drafter and the vision tower likewise. The arm's own bytes are its tree, venv, build and pack index: **~0.85 GB**, no copy of 264 GiB |
| configs | `cfg-8a-65536.json` and `cfg-8a-32768.json`, derived from 7E-2's accepted 3072 config; their engine args differ in **one value**, `65536` vs `32768` (`--reserve-mib 3072` in both) |
| P2P | pinned off in the engine's own environment, read back from `/proc/<pid>/environ` by `verify_engine`: `MAYA_GLM_P2P=0` (the split-window peer hop, `docs/hardware-validation/PEER_PATH_DEFECT.md`) and `DS4_AR_P2P=0` (peer all-reduce, off by default and here made explicit) |
| machine | rig-01: R9700 `gfx1201` (`card1`, 31.9 GiB) + Radeon 8060S `gfx1151` (`card2`, its own VRAM window 512 MiB, its GTT the expert pool), 124 GiB RAM, no swap, ROCm 10.1, `/` 184 GiB free (91 % used) |
| isolation | nothing else ran on the box (load 0.00 at the start, one engine at a time, ports 8411-8417). No production file changed: `find ~/models ~/kestrel ~/phase7b ~/phase7d ~/phase7e -type f -newermt "-45 minutes"` over the campaign window returns nothing, and the 7E artefacts it did turn up are stamped 11:54, two hours before this arm forked anything |
| evidence on the rig | `rig-01:~/phase8a/evidence/`: one directory per start — `ctx65536-1`, `-2`, `-3`, `ctx65536-conv-4`, `ctx65536-5`, `guardvram-6`, `ctx32768-1`, each with `config.json`, `engine.log`, `server.log`, `samples.jsonl` (every 0.5 s reading), `probes.jsonl` (the answers), `smoke.jsonl`, `start-summary.json` and the `vram-late.txt` the start learned; plus `00-identity.txt` and `01-mac-tree-digest.txt` |
| which line this qualifies | The published baseline and its private counterpart are the *1214/Phase-7 line*: `integrate/upstream-f8cbd3e0` @ `63ec1604`, whose tip carries `PHASE7_FRESH_INSTALL_PLAN.md` (its §17 and §18, quoted throughout), `DEEPSEEK_1214_EXL3_VALIDATION.md` and `DS4_1214_ACCURACY_PLAN.md`. This report was measured against that line and first written into an older worktree; Phase 8B transferred it, with the five runner and test files, into a worktree of the line it qualified (`../kestrel-phase8b`, branch `integrate/phase8b-context-guidance` at `63ec1604`), which is why the sibling reports it cites are readable here by plain relative path |
| drivers | `tools/hardware-validation/phase8a-campaign.sh` and `tools/hardware-validation/phase8a-followups.sh` in this tree, with their transcripts `~/phase8a/work/campaign2.out` and `~/phase8a/work/followups.out` on the rig (the follow-up driver ran there as `~/phase8a/work/p8a-followups.sh`, the same commands with a shorter header, and both drivers named the arm root as an absolute path where the tree now reads `$HOME` - §10); the superseded harness starts are `~/phase8a/work/pilot-65536/` and `~/phase8a/work/oldwatch-65536-1/` |

## 2. What was asked of a start, and what would stop it

`tools/hardware-validation/phase8a-longctx.py` (this tree). It is the Phase 7 runner's start, imported by path —
`fresh_start_dir`, `isolate_state`, `start_command`, `write_server_config`, `guard_no_live_engine`, `Sample`,
`wait_ready`, `verify_engine`, `chat`, `is_truncated` — with a different set of prompts. So the gates are the ones
Phase 7 stood behind: an output directory may hold one engine's evidence; a live engine that is not this run's
stops the start; `/proc/<pid>/exe` must equal `--expect-sha`; the engine's environment must equal what the arm
declared; the whole pack is digested before the fork and again in the `finally`, and any change exits 2. It refuses
a `--reserve-mib` other than the 3072 the arm is named for, and a `--port` outside 1024-65535.

One start walks this ladder, greedy, thinking off, one fresh conversation per rung:

| rung | prompt | what it is for |
|---|---|---|
| `short` | ~40 tokens | the decode rate a corpus start reads anyway |
| `r0.25 … r0.965` | that fraction of the context | a cold prefill at each size, and retrieval inside it |
| `fit` | sized to `ctx - 8 - 384` tokens, to within the sizer's 0.2 % tolerance | the largest prompt that still leaves the whole answer budget: generation headroom, not a near-miss of it |
| `overflow` | ≥ `ctx - 8 + 1` tokens | what happens past the window: refused with 400, or silently cut |
| `reuse` | the `fit` prompt again | the prefix cache's `cached_tokens`, so a cold and a warm prefill are never quoted as one number |
| `smoke7` | the seven functional prompts | correctness, read from the same start as the memory figures |

Every rung is a **different document** (its own seed), so no rung reads another's prefill back out of the cache;
the cold/warm pair is the `reuse` rung and nothing else. Each long prompt carries three needles — a four-decimal
reading for `BUOY-1137` at 1 % of the document, `BUOY-2459` at 50 %, `BUOY-3781` at 98 % — asked for in one request,
so a miss says *which* of beginning, middle and end went missing. The filler is seeded prose-shaped records
(2-decimal values, so it cannot collide with a 4-decimal needle), not one sentence repeated 3 000 times: a
degenerate repeat would be a finding about the prefix cache, not about a long prompt.

Rungs are sized through `POST /tokenize` with the same `messages` *and the same `chat_template_kwargs`* the request
will carry, so the size is the template's count — the number `serve/server.py:5059` compares against the context —
and not an estimate from characters, and not the count of a prompt with a thinking block the request never sends.
The margin it keeps is the server's own: `CTX_SLACK = 8` (`serve/server.py:313`).

The start watches its own memory at the runner's rate (0.5 s, `Sample.measure()`, every sample kept in
`samples.jsonl`) and stops itself if `MemAvailable` goes under 8 GiB or free VRAM on the layer card under 256 MiB.
The layer card is the card with the most VRAM (the R9700): the runner labels a card "discrete" above 20 MiB, so the
8060S's own 512 MiB window is labelled discrete too, and watching the minimum over both would read the APU's
~340 MiB of headroom as the layer card's. `campaign.sh` runs the starts serially and stops the campaign at the
first start that does not end clean.

Four defects of this arm's own harness came out of reading its own output; §6 is about each one and about what it
hid. The evidence the defective versions produced is kept rather than deleted — `work/pilot-65536/` (a start lost to
a `%`-formatting crash in the progress line) and `work/oldwatch-65536-1/` (a start whose free-VRAM guard could not
fire, whose `overflow` rung was sized 46 tokens *inside* the boundary so it was answered instead of refused, whose
`reuse` rung scored the needles of a different document, and whose sizing counted 26 tokens that its requests did
not carry). Every number in §3 to §5 comes from starts made after the first three of those fixes; §8 gives the two
starts made after all four.

## 3. What a start spent, and what it cost to double the window

Four starts at 65536 (three primary, one given start 3's learned keep-aside), one engine each, nothing else on the
box. Floors are the runner's own 0.5 s readings — the same quantity and the same rate as §18's `peaks` column, so
they read across; the timing columns do not read across to §18 at all, because §18's start ran forty short corpus
items and this one runs a single prompt that fills the window.

| start | ready | the plan (engine line) | free VRAM floor, layer card | helper GTT peak | `MemAvailable` floor | engine RSS peak | samples | pack changed | stop reason |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 45 s | **3012 MiB free** (asked 3072) | **2511.60 MiB** | 87.04 GiB | 16.22 GiB | 7.58 GiB | 584 | no | none |
| 2 | 51 s | 3012 MiB free | 2511.61 MiB | 87.04 GiB | 15.85 GiB | 7.61 GiB | 520 | no | none |
| 3 | 63 s | 3012 MiB free | 2511.62 MiB | 87.04 GiB | 15.68 GiB | 7.62 GiB | 513 | no | none |
| conv · 4 | 63 s | 3012 MiB free | 2511.62 MiB | 87.04 GiB | 16.25 GiB | 7.60 GiB | 511 | no | none |

- **The plan reproduced to the MiB and the floor to a tenth of a MiB.** 3012 MiB free in all four starts; the floor
  over the whole ladder — nine requests, six of them over 32 768 tokens — 2511.60, .61, .62, .62 MiB. The placement
  was identical in all four: 2680 of 15744 experts on the layer card (20.10 GB, weights 7.47 GB, caches 0.06 GB),
  13064 on the APU helper (93.3 of its 98.0 GB), and the helper's GTT peaked at 87.04 GiB in every start.
- **The 60 MiB between the ask and the plan is not the learned keep-aside.** The arm started every primary from no
  `vram-late.txt` at all; each one wrote a row when it finished — `late ctx 65536 … share 1000 → 448` MiB, against
  `late ctx 32768 … → 352` MiB in the control. Start 4 was handed start 3's row before it forked: same 3012 MiB
  plan, same 2511.62 MiB floor, and no *"keeps … MiB free beside the reserve (measured on this PC)"* line, which is
  the line §18 found appears when the engine re-measures that figure. Carrying the row over decided nothing here.
- **Nothing fell back and nothing was cut.** In all four engine logs: no out-of-memory line, no allocation-failure
  line, no line naming truncation, eviction or a full window, no stall/timeout/retry line, and the CPU lane
  answered for **0.0 %** of the experts on every request (its share as the engine reports it per request). The 19
  lines a scan collects per start for a degradation-shaped word are the CPU lane's own *plan* lines (`ds4: PCIe lane:
  … an expert 0.088 ms on the CPU lane …`) and that per-request telemetry, not a fallback: a case-insensitive
  `fallback` in each start's `engine.log` and `server.log` matches **0 lines**, in all seven starts. What the two
  matches per engine log of a careless `out of memory|OOM|truncat` sweep are is worth naming, because it is how this
  claim got nearly written wrong: both are the word *room* — `CUDA0 staging ring … 21.5 GB of VRAM room -> 1200 MB`
  and `vision: a picture's room, 319 MiB of CUDA0` (`engine.log:10` and `:219` in every start). Read case-sensitively,
  or for `truncat`, the count is 0.
- **What the second GPU's own numbers mean.** `card2` (the 8060S) has a 512 MiB VRAM window; its free figure floored
  at 339.4 MiB and its GTT — the window through which the 93.3 GB expert pool is read — peaked at 87.04 GiB. The
  window's free MiB is not a memory-pressure signal on an APU and the runner does not stop on it: the layer card is
  the card with the most VRAM, and §2 says why that has to be said out loud on this box.

## 4. Reading to the top of the window

Six cold rungs per start, each a different document, plus the two boundary rungs. Prefill and decode are the front
end's own per-request rates; `room` is `65536 − 8 − prompt_tokens`, the front end's own arithmetic. The ranges cover
**all six starts at 65536** — the four of §3 and the two of §8. Where the two sets of figures differ it is only in
prompt size: §6's sizing fix moved the 0.5, 0.965, `fit` and `reuse` rungs 26 to 32 tokens forward, which is why
those rows carry two numbers.

| rung | prompt tokens | % of window | prefill tok/s | first token | decode tok/s | needles hit (1 %/50 %/98 %) |
|---|---|---|---|---|---|---|
| 0.25 | 16 370 | 25.0 % | 773 – 866 | 18.9 – 21.2 s | 73.0 – 76.2 | 3 / 3 in every start |
| 0.5 | 32 757 / 32 787 | 50.0 % | 1074 – 1214 | 27.0 – 30.5 s | 61.5 – 75.2 | 3 / 3 |
| 0.75 | 49 161 | 75.0 % | 1161 – 1278 | 38.5 – 42.3 s | 34.7 – 74.9 | 3 / 3 |
| 0.9 | 58 981 | 90.0 % | 1229 – 1340 | 44.0 – 48.0 s | 73.6 – 74.9 | 3 / 3 |
| 0.965 | 63 220 / 63 252 | 96.5 % | 1376 – 1389 | 45.5 – 46.0 s | 70.6 – 73.9 | 3 / 3 |
| **fit** | **65 090 / 65 122** | **99.3 / 99.4 %** | **1399 – 1409** | **46.2 – 46.5 s** | **73.5 – 74.3** | **3 / 3** |
| overflow | 65 580 / 65 612 *(the front end's counts)* | over | — | — | — | refused, see below |
| reuse | 65 123 / 65 155, of which **64 578 / 64 610 cached** | 99.4 % | 78 – 114 *(warm)* | **4.8 – 7.0 s** | 70.2 – 71.6 | the one needle it asks, 6 / 6 |

- **Retrieval at the top of the window is exact, at all three depths.** The `fit` document hides `BUOY-1137 =
  75.4915` at 1 % of it, `BUOY-2459 = 38.6936` at 50 % and `BUOY-3781 = 14.0929` at 98 %. Asked in one request,
  greedy, thinking off, the answer from the 65 090-token prompt was, verbatim, `75.4915 / 38.6936 / 14.0929`, and the
  same three readings came back in every start and in all six needle-bearing rungs of every start.
- **What those 108 readings are, and what they are not.** The count is *cold* rungs at 65536 only: six rungs × three
  depths × six starts = **108 asked, 108 exact**. The arm's total is 133 — the same 19 (18 cold plus the warm rung's
  one) in each of the six 65536 starts is 114, plus 19 in the 32768 control — and no reading anywhere was a miss.
  They are **not 108 different prompts**: the document of a rung comes from `Document(args.seed + 7·(i+1))` with
  `--seed 8001`, recorded in every start's `start-summary.json`, so each start re-read the *same* seeded document at
  each rung. What is independent here is the **start** (six of them, each a fresh engine, a fresh learned state and a
  fresh page-cache climb), which makes this a repeatability result — the same seven documents at the same depths, read
  identically six times over — and the rungs' sizes are what varies. The arm sent **eight distinct seeded documents**
  per context setting (the short one, five fractions, `fit`, `overflow`). `doc_sha256` is the hash of the *prompt as
  sent* (the document plus its question), so it moves when the sized length moves rather than when the document does:
  `fit` is `47b3957e` in the four campaign starts (65 090 tokens), `b98dd8a0` in starts 5 and 6 (65 122) and
  `ee5ed4d5` in the control (32 331); across the arm the eight documents carry 22 hashes. No needle reading moved with
  any of it, which is the point of fixing the seed.
- **Generation headroom is there, and it is the room the front end says it is.** The `fit` prompt left
  `65536 − 8 − 65090 = 438` tokens of room in the four campaign starts, and 406 in starts 5 and 6 (its prompt is 32
  tokens longer), against the 384 the request asked for; 15 tokens were produced each time and the answer finished
  `stop`. The ladder's largest prompt answered, and answered with room to spare, in every start.
  (The campaign's sizing pass counted 26 tokens more than the request's own prompt, §6, so its `fit` prompt sat 54
  tokens inside the exact boundary; starts 5 and 6, sized with the fix, sit 22 tokens inside it. Both are well
  inside, which is the point the tolerance in `size_to` fixes — §8.)
- **Past the window the front end refuses; it does not truncate.** The campaign's `overflow` document counted
  65 606 tokens through `/tokenize` and the request carried `prompt (65580 tokens)` by the front end's own count —
  52 tokens past `65536 − 8`; starts 5 and 6 sized it at 65 612 and the front end named those same 65 612 back, 84
  tokens past the boundary. All six starts were refused in these words:
  `maximum context length is 65536 tokens; prompt (65580 tokens) leaves no room to answer in the context; requests
  are never truncated` (HTTP 400) — word for word the same in all six, the only difference the count inside it,
  `65612` in starts 5 and 6. Nothing was answered from a silently shortened prompt. On each of the six cold
  needle-bearing rungs of every start the engine's own `prompt read:` line names exactly the token count the API
  reports for that request — in the four campaign starts `16 370, 32 757, 49 161, 58 981, 63 220, 65 090` and in
  starts 5 and 6 `16 370, 32 787, 49 161, 58 981, 63 252, 65 122`, each list identical across the starts that share a
  runner version (§6's version table; the fix moved three of the six counts up by 26 to 32 tokens). Within a runner
  version the counts are identical start to start, so the number checked against the window is the number read. The
  one place the two differ is the warm `reuse` rung, where the engine names 545 — the suffix it had to read — while
  the API names 65 123 with `cached_tokens` 64 578: that is the prefix cache, 545 + 64 578 = 65 123, and not a window
  cutting a prompt down.
- **A warm 65 K prompt costs 4.8 s, not 46 s.** Asking the `fit` prompt again with one question reported
  `cached_tokens` of 64 578 out of 65 123, and 64 610 out of 65 155 in the later starts (99.2 % both ways), first
  token in 4.8 – 7.0 s against 46.2 – 46.5 s cold, and the end needle came back exact. The cold figures above are
  cold on purpose: every other rung is a fresh document.
- **The seven functional prompts pass from the same starts as the memory figures**: 7 / 7 in each of the seven starts
  of this arm (`reason`, `coding`, `tools`, `vision`, `facts`, `multi`, `toolret`), the `tools` one ending
  `finish=tool_calls` with one call, `coding` and `vision` ending at their token caps as they do in §16 and §18 —
  a cap, not a window limit: `coding` is capped at 256 and `vision` at 128 and both produce that many.
- **Decode does not fall off at the top of the window.** 73.5 – 76.2 tok/s on the rungs at and above 49 161 tokens,
  and 73.6 – 74.9 at 58 981; the two slowest single readings in the campaign (34.7 tok/s at 49 161 in start 1, 61.5
  at 32 757 in start 2) sit inside the spread the same document produces one rung shorter, so they read as
  start-up variation rather than as a function of depth. The `short` rung reads 32 tok/s in start 1 and 99 – 105 in
  the other five: the first request after load pays something the later ones do not, which is why no rate in this
  table comes from it.

## 5. The same ladder at 32768, on the same pack and the same start

The control is one start of this same runner with the same binary, the same pack, the same empty learned state, the
same 3072 MiB reserve and the same ladder scaled to its own context — so every figure below is read the same way on
both sides. (§18's 32768 figures are *not* in this table: that start ran forty short corpus items, its pack carried
learned `vram-late.txt` rows, and its plan therefore planned 3036 MiB rather than this arm's 3016. Quoted only as
context, never as a comparison.)

| | 32768 (control) | 65536 (the four starts of §3) | the difference |
|---|---|---|---|
| engine to ready | 51 s | 45 – 63 s | nothing measurable |
| the plan | **3016 MiB free** | **3012 MiB free** | **4 MiB** |
| experts on the layer card | 2687 of 15744 · 20.15 GB | 2680 of 15744 · 20.10 GB | 7 experts, 0.05 GB |
| experts on the APU helper | 13057 · 93.2 GB | 13064 · 93.3 GB | 7 experts |
| helper GTT peak | 86.99 GiB | 87.04 GiB | 0.05 GiB |
| free VRAM floor, whole ladder | **2515.61 MiB** | **2511.60 – 2511.62 MiB** | **4.0 MiB** |
| `MemAvailable` floor | 16.00 GiB | 15.68 – 16.25 GiB | inside the start-to-start spread |
| engine RSS peak | 7.57 GiB | 7.58 – 7.62 GiB | ditto |
| the engine's learned keep-aside | `late ctx 32768 … 352` MiB | `late ctx 65536 … 448` MiB | 96 MiB |
| largest prompt answered | 32 331 tokens (98.7 %) | 65 090 tokens (99.3 %), 65 122 in §8's two starts | — |
| first token on that prompt | 25.49 s | 46.28 – 46.54 s | 1.8 × for 2.0 × the prompt |
| prefill on that prompt | 1268.7 tok/s | 1399 – 1407 tok/s | **faster** at the top of the bigger window |
| decode there | 75.2 tok/s | 73.5 – 74.3 tok/s | −0.9 to −1.7 tok/s, inside the rung-to-rung spread |
| needles on that prompt | 3 / 3 exact | 3 / 3 exact, all six starts of §3 and §8 | none |
| warm re-ask of the same prompt | 4.70 s, 31 819 of 32 364 cached | 4.80 – 7.02 s, 64 578 of 65 123 cached | — |
| past the window | 400, `prompt (32833 tokens)` | 400, `prompt (65580 tokens)` | same wording |
| the seven functional prompts | 7 / 7 | 7 / 7 in every start, including the guard start cut short in §8 | none |
| OOM / allocation-failure / truncation / stall lines | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 in each start | none |
| `WARNING` lines in the engine log | **0** | **0** in each | none |

The control is the one start of this arm that ran the *pre-fix* sizing — its `overflow` document sized 32 859
through `/tokenize` while the front end named 32 833 of them (§6's fourth item, the same 26 tokens), 73 tokens past
`32768 − 8`. That gap is 0.08 % of a prompt and cannot move the 4 MiB or the 7 experts above; §8's two starts, which
ran the fixed sizing, reproduce §4's ladder on numbers within these ranges.

- **Doubling the window cost 4 MiB of the reserve and 7 experts of placement.** That is the whole measured bill on
  this box: the plan gives up 4 MiB (3016 → 3012), the floor gives up 4.0 MiB (2515.61 → 2511.60), the layer card
  hands 7 experts to the helper, and the helper's GTT peak rises 0.05 GiB. `MemAvailable`, engine RSS and the CPU
  lane's share did not move outside their start-to-start spread.
- **What the engine records for itself does grow with the window**: its own `vram-late.txt` row for this pack reads
  352 MiB at 32768 and 448 MiB at 65536 — 96 MiB more of after-plan allocation, which is the only quantity measured
  here that scales with the context in the way a sequence cache would. **Where that 96 MiB is spent is inferred,
  not measured**: nothing in the engine's output itemises the sequence cache, and the plan line's only cache entry
  is `caches 0.06 GB`, which does not change between the two contexts.
- **The top of the 65536 window is not slower than the top of the 32768 one.** Prefill at 65 090 tokens runs
  1399 – 1407 tok/s against 1268.7 tok/s at 32 331; decode differs by 0.9 to 1.7 tok/s (75.2 at 32768 against
  73.5 – 74.3), less than the spread between two rungs of the same start. Time to first token grows because the
  prompt is twice as long, not because the engine reads a long prompt worse: 2.0 × the tokens in 1.8 × the time.

## 6. Four defects in this arm's own harness, and what each one hid

All four were found by reading the arm's own output, not by an engine failure; all four are fixed in
`tools/hardware-validation/phase8a-longctx.py`, and the evidence the defective versions produced is kept in
`~/phase8a/work/` rather than deleted, because it is the only record of what they measured wrongly. The four fixes
landed in two uploads, so the seven starts of this arm did not all run the same runner: the table at the end of this
section says which start came from which version, and every range in §3 to §5 is read against it.

1. **A stop condition that could not fire.** The watch compared `got["card1:vram_free_mib"]` against its floor,
   while the sampler keys its readings `card1:discrete:vram_free_mib` — a key that is never in the reading, so the
   free-VRAM guard was dead code and the `MemAvailable` guard was the only live one. The self-test did not catch it
   because the test's own fake sampler invented the same wrong key: it tested the fixture. Both now take the figure
   from the reading (`free_on_watch_card`), the test's fixtures are keyed the way `Sample.measure()` keys, and two
   checks were added — a figure under an unpredicted label must still stop the start, and a reading with no figure
   must stop neither the start nor the run. What it hid is bounded: the starts recorded their own layer-card floor
   at 2511.6 MiB, 9.8 × above the 256 MiB that would have stopped them, so no measurement in §3 or §4 was at risk of
   being cut short by the guard that was not watching. A follow-up start asked that guard a threshold above what the
   campaign measured — 2600 MiB — and it fired and cut that start short with its reason recorded; §8 says exactly
   where in the start it fired, which is later than "the moment the card gets tight".
2. **The "past the window" rung was inside the window.** Sizing tolerates 0.2 % error, and 0.2 % of 65 530 is 131
   tokens, so the pilot's overflow prompt landed at 65 484 tokens: room 44, *answerable*, and it was answered
   (`finish=stop`, all three needles) instead of being refused. Sizing a boundary rung by target-and-tolerance is how
   a boundary test measures the wrong side of a boundary; the rung now sizes past `ctx − 8` and keeps growing until
   the front end's own count is over it, and every start since has got the 400 in §4.
3. **The warm rung was scored against the wrong document.** `reuse` re-asked the needle readings of the *overflow*
   document while sending the `fit` one, so the pilot recorded `MISS(BUOY-3781)` — a retrieval failure that was a
   comparison of two different prompts. The `reuse` record now asks only the needle the `fit` document can answer, and
   the evidence it is the `fit` rung it re-asks is that reading (`14.0929`, `fit`'s 98 % needle) together with
   `cached_tokens` of 64 578 against the same 65 123 — not by its own `doc_sha256`, which is *not* `fit`'s and was
   wrong to cite as if it were: the hash covers the prompt as sent, and `reuse` sends `fit`'s text with a shorter
   question, so the pair differs within one start — `47b3957e`/`f900f8e2` in the campaign four, `b98dd8a0`/`a27f6a9d`
   in starts 5 and 6, `ee5ed4d5`/`976b23c1` in the control. Since the fix it has hit in every start.
4. **The sizing pass rendered a template the request never sends.** `POST /tokenize` was called with `messages`
   alone, so it answered with the run config's default thinking level, which measured **26 tokens more** than the
   same request's own prompt on every rung of every pilot start (sized 65 116 against the front end's 65 090). It
   biased the ladder *away* from the boundary, so no claim in §4 was unsafe — the `fit` prompt really was 65 090
   tokens and the refusal really was at 65 580 — but it made "the largest prompt that still leaves the whole answer
   budget" 54 tokens smaller than it claimed. Sizing now sends the request's `chat_template_kwargs`, and in start 5
   the `/tokenize` count for the `fit` prompt is **65 122** and the front end's own count for that very request is
   **65 122**: one measurement instead of two that happen to be close, and the rung 22 tokens inside the boundary
   instead of 54 (§8).

| runner | what it carried | the starts it made | where its numbers are quoted |
|---|---|---|---|
| v1 | none of the four fixes | `work/pilot-65536/` — lost to a `%`-formatting crash in the runner's own progress line, no ladder | nowhere |
| v2 | fixes 1-3 not yet in: dead free-VRAM guard, `overflow` sized *inside* the window, `reuse` scored against another document, sizing 26 tokens high | `work/oldwatch-65536-1/` — one start that ran the ladder and was superseded | §6 only, as what each defect hid |
| v3 | fixes 1-3 (the watch reads the reading, `overflow` sized past `ctx − 8`, `reuse` scored against its own rung); defect 4 still in | `ctx65536-1`, `-2`, `-3`, `-conv-4` and the control `ctx32768-1` — five starts, **all rc 0** | all of §3, §5's control column, and the first number of the four moved rungs in §4 |
| v4 | fix 4 too (sizing sends the request's own `chat_template_kwargs`) | `ctx65536-5` — rc 0 — and `guardvram-6` — **rc 1, its own raised guard cutting it short after the ladder and the seven functional prompts, which is what that start was for** | §8, §4's second number on the four moved rungs, and §3's floor of 2511.62 MiB is v3's and v4's alike |

The four exits that were *not* the guard's business, and the control, all ended clean: the campaign transcript prints
`rc=0` for starts 1, 2, 3, conv-4 and the 32768 control and for start 5, and `rc=1` for `guardvram-6` alone, with
`stop_reason` naming the threshold it crossed. So "seven starts" in this report is **six starts that ran to the end
of the ladder by design** plus one that stopped itself on purpose; and "six starts" wherever a §3 or §4 range is
quoted never includes a start that ended early. No start in the arm ended for a memory reason it did not ask for.

## 7. Measured here, and what is only inferred

| | |
|---|---|
| measured | the plan (3012 / 3016 MiB), the floors (2511.6 / 2515.6 MiB, `MemAvailable`, RSS, GTT), every prompt's token count as both the API and the engine's `prompt read:` line name it, prefill/ttft/decode per request, `cached_tokens`, the 400's wording and the count named in it, needle hits at 1 %/50 %/98 %, the seven functional prompts, the absence of OOM/allocation/truncation/stall lines, the CPU lane's 0.0 % per request, the learned `late` rows (352 / 448 MiB), and the pack's digest unchanged across all seven starts (`pack_modified`: no in each) |
| inferred, and why it stays inferred | **where the doubled window's memory goes.** The 96 MiB growth in the engine's own keep-aside row is measured; that it is the sequence cache is a reading of what a context doubling normally costs, not a figure the engine printed — its plan line's cache entry (`caches 0.06 GB`) does not move. Nothing here separates KV bytes from the prompt buffers the plan mentions, and nothing here was measured with a second sequence in flight (`seqs 1` in every row). |
| inferred | **why the plan comes out 60 MiB under the ask** at 65536 and 56 MiB under at 32768. §18 measured the same shortfall at both reserves and at two context settings, and its own conclusion stands: the ask buys placement, not headroom. This arm adds only that carrying a learned keep-aside row across a start changes neither number at 65536. |
| inferred | **why `card2`'s `vram_free_mib` reads ~340 MiB.** The 8060S reports a 512 MiB `mem_info_vram_total` while its GTT carries 87 GiB; the label "discrete" that `Sample` puts on it follows from a 20 MiB threshold, not from the card's role. The numbers that matter on that card here are its GTT peak and the 0.0 % CPU-lane share, both of which are read directly. |

## 8. Start 5 and the guard start: what the fixes changed

Two more starts, same pack, same binary, same reserve, both on all four fixes: one to show the sizing agrees with the
front end, and one to show the free-VRAM guard fires.

| | start 5 (the four fixes, default guards) | guard start 6 (`--stop-vram-free-mib 2600`) |
|---|---|---|
| `/tokenize` size of the `fit` prompt, and the front end's own count for that request | **65 122 and 65 122** — the same number, to the token | 65 122, same equality |
| what the campaign's starts measured there | 65 116 sized against 65 090 answered | — |
| room the `fit` prompt left, and its answer | 406 tokens, 15 produced, `finish=stop`, 3 / 3 needles | the same |
| past the window | refused 400, `prompt (65612 tokens)` | refused 400, same wording |
| plan / free-VRAM floor | 3012 MiB / 2511.61 MiB | 3012 MiB / 2511.62 MiB |
| the ladder, and the seven | rc 0, all nine rungs and 7 / 7 in 333 s | all nine rungs and 7 / 7, then **rc 1** |
| stop reason | none | `free VRAM on card1 fell to 2540 MiB, under the 2600 MiB this arm stops at`, at sample 483 of 517 |

The sizing fix moved the `fit` rung from 54 tokens to **22 tokens** inside `65536 − 8 − 384`, and made the sizing
count and the request count agree exactly — which is what §4's claim about the checked count resting on a single
measurement, not two that happen to be close, needed. The tolerance in `size_to` is 0.2 % (131 tokens here), so a
rung sits *within* that of its target and never on it to the last token; the rung's real test is that the whole 384
token budget stayed unspent, which it did.

The guard start asked the watch to stop at 2600 MiB of free VRAM on the layer card — above the 2511.6 MiB every
campaign start measured — to show the revived condition fires rather than merely exists. It fires. It fires *late*:
the free VRAM on the layer card dips lowest at the end of a ladder that has just read two
65 K-token prompts, and a rung that is already under way is not aborted by a breach — the flag is checked before each
rung, and the campaign driver stops at any start that does not end clean. So what this proves is the chain that
matters for a campaign (reading → threshold → start cut short with its reason recorded → the campaign halted before
another start is spent on a box in trouble), and what it does not prove is that a request already in flight is
cancelled. The campaign starts themselves never came near either threshold: their live guard was `MemAvailable` under
8 GiB, and the lowest it read in any of the seven starts was 15.68 GiB — and the free VRAM it was not watching in
those starts never went below 2511.60 MiB, against a 256 MiB floor.

## 9. GO / NO-GO, the default, and what is still open for stable

**GO for 65536 on this box — R9700 + 8060S, ROCm 10.1, this 1214 Maya-XS GGUF pack, `--reserve-mib 3072`, P2P off,
one sequence at a time.** Six starts (three primary, one with a carried-over keep-aside row, one on the fixed
sizing, one cut short by its own raised guard: five clean exits plus the guard start's `rc 1`, which it was asked
to produce) read prompts to **65 090 and 65 122 tokens — 99.3 % and 99.4 % of the window** — and answered them, exact
at all three retrieval depths, 7 / 7 on the functional prompts each time, with 2.45 GiB of free VRAM still on the
layer card at the lowest sample of any start, 15.68 GiB of `MemAvailable` at its lowest, and not
one line in any of the seven engine logs naming an allocation failure or a truncation. **NO-GO** for the claims this
arm cannot make: several conversations at once at 65536 (every row measured is `seqs 1`), any other AMD box, the
1024 MiB reserve on this one, or the 1214 *EXL3* pack at this context.

**What the published bar actually said, and where this leaves it.** `docs/KESTREL_LINUX_AMD.md:130-137` keeps the
1214 route at "32768, and nothing longer", because "free VRAM at load measured 590-629 MiB where `--reserve-mib
1024` asks for 1024 … 65536 stays barred on this PC until the reserve holds". Three things about that sentence are
now measured rather than argued:

- The 590-629 MiB figures are starts run with `--vram-reserve-mib 1024`
  (`DEEPSEEK_1214_EXL3_VALIDATION.md:82`, both quants, `MAYA_DS4_LATE_FILE=none` pinning the keep-aside), and those
  starts printed `short of the 1024 MiB reserve` warnings — three per start in `DEEPSEEK_1214_65K_VALIDATION.md` §4.
  **This box ships 3072** (`maya.py:1420-1426`: mixed discrete + APU keeps 3072; 1024 is for Linux APU-only), and at
  3072 **no start at either context printed a single
  `WARNING` line** — zero in all seven engine logs, counted.
- "A longer context moves more experts onto that card" (`maya.py:843`, and the same reading in
  `ds4_context_ceiling`'s docstring at `maya.py:10945-10951`) is **backwards at this reserve**: 32768 → 65536 moved
  7 experts *off* the layer card (2687 → 2680 of 15744, 20.15 → 20.10 GB) onto the helper, and cost the plan 4 MiB.
- "Until the reserve holds" describes a condition that **neither context meets, by the same amount**: with 3072
  asked, the run's floor is 556 MiB below the ask at 32768 and 560 MiB below it at 65536 — the reserve is a sizing
  target, as §18 established and as the setup's own warning says (`maya.py:11513-11516`). Doubling the window moved
  that shortfall by 4 MiB. Nothing failed at either distance.

**Recommended default: 32768 stays the recommended context, and 65536 stops being described as unmeasured.** Not a
compromise — the measurement says the ceiling's stated reason does not separate the two settings, and says nothing
that argues *for* asking 65536 by default either: a full prompt waits 46.3 s for its first token instead of 25.5 s,
the answers come out the same at every depth tested, and the box's lowest `MemAvailable` reading anywhere in this arm
is 15.68 GiB — on 124 GiB of RAM that spends most of its free space page-caching 264 GiB of expert tables, and which
§17 already warns should not be shared with other RAM-heavy work. So:

1. `DS4_HIP_SAFE_CONTEXT` (`maya.py:847`) may stay at 32768 — it caps the *recommendation*, and 32768 remains the
   better recommendation — but its comment's "A longer context puts more experts on that card" must go or be
   corrected to the measured direction, and `ds4_context_ceiling`'s "it is the VRAM reserve … that a longer context
   spends" needs the 4 MiB attached.
2. The setup warning (`maya.py:11508-11519`) should stop saying 32768 "is what has been measured here" without more:
   65536 is measured now, on this pack and reserve, single sequence, with the numbers in §3 and §5. A user who asks
   for 65536 should be told what it costs — 4 MiB of plan, 20 s of extra prefill on a full prompt, nothing else
   measured — not that nobody has run it.
3. `KESTREL_LINUX_AMD.md:130-137` should say which reserve its 590-629 MiB belongs to, and point at this file for
   65536 rather than resting on a setting this hardware does not ship with.
4. `DEEPSEEK_1214_65K_VALIDATION.md` §6 carries the eight starts at 1024 asked that led to the bar — they planned
   966-986 MiB and printed three `short of the ... reserve` warnings each — and it deserves a pointer here, since
   this arm answers the question that section left open, at the reserve this box ships with.

All four of those are wording, not behaviour, and Phase 8B carried every one of them into the integration line: §10
records what landed where.

**Blockers this phase does not touch** — listed because they are release blockers, not because Phase 8A opened them:
§17's 7D-4 (one `--setup` pulling all 264 GiB, still waiting on ~300 GiB of free storage rather than on any plan,
and with no measured throughput for the pull); the EXL3 start-to-start divergences - Phase 1's on turboderp's 1017
pack at 2.25 bpw, and this checkpoint's LibertAIDAI 2.9 bpw pack, which is the one a 1214 release note has to respect
(`DEEPSEEK_1214_EXL3_VALIDATION.md` §9, §14, and §15.1 for how the two were conflated) - whose offering Phase 8D
deferred on 2026-12-18, so DeepSeek-V4.1-Flash-1214 ships with GGUF Maya-XS as the only quant it offers
(`maya.DS4_DEFERRED`), its context guidance untouched: 32768 recommended, 65536 measured for Maya-XS; the D1 in-vivo GLM check,
which still needs a `maya-glm` build the rig's integration tree does not produce; and the greedy placement
dependence of the 1214 GGUF path (`DEEPSEEK_1214_65K_VALIDATION.md` §5), which two-GPU 1214 deployments still have
to pin in a release note.

**Constraints kept, as asked.** Nothing was downloaded (the shards are hard links into `~/models`, inodes named in
§1); no production file was written (`find` over `~/models ~/kestrel ~/phase7b ~/phase7d ~/phase7e` for the last 45
minutes of the campaign returns nothing); no default was changed in either tree; the pack's digest is unchanged in
every start; no upstream pull, push, merge or tag; all new project files are in this iCloud tree
(`phase8a-longctx.py`, `phase8a-campaign.sh`, `test-phase8a-longctx.py`, this document), and the rig's scratch is
one directory, `~/phase8a/`.

## 10. What Phase 8B did with §9's findings (2026-12-18, no hardware run)

Phase 8B moved this report and the four runner and test files from the older worktree into a worktree of the line they
qualified (`63ec1604`, branch `integrate/phase8b-context-guidance`) — the five files byte-identical to the ones that
ran on the rig — and then corrected the wording §9 asked for. Nothing in this section changes a measured figure: it
records where the four findings and the one extra claim landed, and what was checked rather than assumed.

| §9's finding | where it landed |
|---|---|
| 1. the ceiling comment's "a longer context puts more experts on that card" | `maya.py:842-844` now says the measured direction: 32768 → 65536 costs 4 MiB of the plan and moves 7 of 15744 experts *off* the layer card, at a faster prefill per token |
| 1b. `ds4_context_ceiling`'s docstring | `maya.py:10946-10948` carries the same two figures and the pointer here |
| 2. the setup warning's "is what has been measured here" | `maya.py:11508-11519`: 65536 named as measured, its cost named (4 MiB, ~20 s to the first token of a full prompt), and its scope spelled out - this pack's GGUF form, ROCm 10.1, R9700 + 8060S, the 3072 MiB reserve, P2P off, one conversation at a time - with what it says nothing about beside it |
| 2b. the same setup message's claim that the recommended context holds its reserve | the line the user reads no longer says "the longest this pack holds its VRAM reserve for on these AMD cards" (it holds it at neither context); it reads "what this pack has been measured at on these AMD cards", and the warning says the reserve is a sizing target at both settings. `tools/test_setup_ds4.py`'s `TheAmdContextCeiling` follows the new strings and now pins the seven scope markers of the 65536 warning |
| 3. `KESTREL_LINUX_AMD.md`'s 590-629 MiB attributed to no reserve, and "65536 stays barred until the reserve holds" | its 1214 section (118-159) attributes those figures to `--vram-reserve-mib 1024`, says this box ships 3072, gives both contexts' free VRAM at 3072, corrects the placement direction, and offers 65536 as the scoped opt-in with the pointer here |
| 4. `DEEPSEEK_1214_65K_VALIDATION.md` §6's bar, with no pointer forward | §6's blockquote now carries a second paragraph: the condition belongs to neither context, 65536 has been read to its top at 3072, and it is an opt-in with its scope named |
| extra, found while auditing this report | `tools/test_setup_ds4.py`'s class docstring called the 590-629 MiB pair "the published 65536 run". It is not: those are 32768 starts at 1024 asked on both quants (`DEEPSEEK_1214_EXL3_VALIDATION.md` §12); the eight 65536 starts at 1024 planned 966-986 MiB (`DEEPSEEK_1214_65K_VALIDATION.md` §4). The docstring now says so, with both citations |

Two things about this report's own accounting came out of the same audit and are corrected above rather than left
standing: the `doc_sha256` claims in §4 and §6 (a hash of the prompt *as sent*, so it moves with the sized length and
with the question, which is why `fit` carries three hashes across the arm and `reuse` never carried `fit`'s), and the
arithmetic of the retrieval readings (108 cold readings at 65536 out of 133 in the arm, over eight seeded documents
per context setting, re-read by six independent starts - a repeatability result, not 108 separate prompts). §3's line
about "fallback-shaped" lines is now what the grep actually returns: `fallback` appears in no engine and no server log
of the seven starts; the 19 lines per start are the CPU lane's plan and telemetry lines. And the 590-629/966-986
figures, the engine binary's `e2e834d0…`, the pack's four component digests and the single `model_dir` line that
separates this arm's `ds4.txt` from 7E's were each re-read from the rig's records, not from this document.

One hygiene change came with the transfer: both drivers named the arm root with an absolute home path, and now say
`R=${PHASE8A:-$HOME/phase8a}`, so no Phase 8A file carries a username into the tree. Publication never depended on it:
the pipeline stages every revision through a rewriter that maps a home path to `~` and this rig's hostname to its
public name, and the leak gate only then reads the sanitized tree, so the old spelling was already handled on the way
out. The rewrite is the only difference between the committed drivers and the ones that ran - the same arm root either
way, and the rig's copies keep the absolute default, as their transcripts show.

Phase 8B ran no hardware: no engine was started, nothing was downloaded, no default moved, and the ceiling stays
32768 for this pack on this backend alone. What it did run is CPU-only: `tools.test_setup_ds4` 115 OK,
`tools.test_maya_quants` 29 OK (1 skipped), `tools.test_maya_parallel` and `tools.test_r9700_strix_regressions`
28 OK together, `test-ds4-scored.py` OK, `test-khv-scored.py` 0 checks failed, `test-khv-scored-regress.py` OK, and
`test-phase8a-longctx.py` **34 checks, all passed** - the count the rig produced, where the same self-test in the
older checkout could only run 23 of them because that branch does not carry `ds4-scored-run.py`, the Phase 7 runner
this harness imports by path.

## 11. What Phase 8C found reading this line back (2026-12-18, no hardware run)

§9's four items landed in Phase 8B. Three more things were still wrong on the line when Phase 8C read the published
sentences back against the runs they cite, and all three are wording: no figure in this file moved, and no engine was
started to find them.

| what was wrong | what it says now |
|---|---|
| §9's blocker list, `DEEPSEEK_1214_65K_VALIDATION.md` §5 and §8, and `DEEPSEEK_1214_EXL3_VALIDATION.md` §12 all carried "the 1017 EXL3 divergence" as *the* open item, where the claim a 1214 release note has to respect is settled on the 1214 pack's own EXL3 starts | four separate observations, lined up in `DEEPSEEK_1214_EXL3_VALIDATION.md` §15.1: GLM H4 (placement, correlate named); Phase 1's turboderp 1017 at 2.25 bpw, context 262144, three prompts sent as raw token ids (placement, correlate named, one residue - its starts 2 and 3 share the layer split and the RAM budget and differ only in resident experts, and that record never pinned the learned keep-aside); this checkpoint's GGUF at 65536 (placement moved by one flag, each placement exact); and this checkpoint's LibertAIDAI 2.9 bpw (no correlate measured at all). Each document now cites the observation it rests on, and Phase 1's note is no longer called a hypothesis wholesale |
| the setup warned about *any* `--context` above the ceiling with wording that said 65536 had been measured - true of 65536, of nothing above it | `maya.py:11501-11528` is two branches, split at `ds4_context_measured` (`maya.py:10955-10960`, `DS4_HIP_MEASURED_CONTEXT` at `maya.py:853`): at or inside 65536 the warning gives the measured cost and the scope it was measured in; past it the warning says nothing has ever run this pack there, and that nothing measured at 64K carries up. Both keep the context that was asked for, and neither pins it: the recommendation is still 32768, this pack, this backend |
| `KESTREL_LINUX_AMD.md` set 46.3 s against 25.5 s beside the wider window, which reads as though the window cost 20 s | those two are now named as the **prompt's** own read - 2.0x the tokens in 1.8x the time, a faster prefill per token - against the 4 MiB of plan and 7 experts that are the window's whole measured bill |

The `maya.py` line-number citations in §9 and §10 above were re-pointed at the tree as it stands after those edits.
What Phase 8C ran is CPU-only: `tools.test_setup_ds4` 120 OK, five of them new - the two context tables cannot drift
apart, the two warnings are not interchangeable, the wording flips exactly at the measured line, a context past it is
never called measured, and the context the setup takes on its own says nothing about a reserve.
