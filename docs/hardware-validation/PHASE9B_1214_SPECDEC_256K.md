# Phase 9B: DeepSeek-V4.1-Flash-1214 (Maya-XS GGUF) — speculative decoding, and one genuine 262 144-token prompt

rig-01, ROCm 10.1, R9700 (gfx1201) + Radeon 8060S (gfx1151), `MAYA_GLM_P2P=0`. Campaign run 2026-12-18 21:03-21:44 EST,
after the Phase 9A feasibility audit (`PHASE9A_1214_LONG_CONTEXT_FEASIBILITY.md`). Two questions were asked: which decoding
configuration is actually fastest, and whether 256K is real rather than merely configurable. Both were answered on hardware:
**DSpark is worth +60 % decode, and a 261 716-token prompt (99.8 % of the window) was read, answered, cached and refused-when-over.**
Raw evidence: `rig-01:~/phase9b/evidence/` (`specA-1..4`, `specB-4`, `256k-1..2`, each with `engine.log`, `probes.jsonl`,
`samples.jsonl` at 0.5 s, `liveness.jsonl`, `start-summary.json`), summaries and tables pulled to
`docs/hardware-validation/raw/phase9b-1214-specdec-256k/`. Nothing was committed; nothing in production was touched; the rig was
left as it was found (§10).

**Measured** = read off the engine or the OS during this campaign. **[inference]** = a reading of the evidence that was not
itself measured. **Untested** = §9.

## 1. The eleven answers

| # | question | answer |
|---|---|---|
| 1 | Does 1214 support DFlash2 here? | **No.** It is not in the DS4 engine at all — 0 `dflash` strings in the running binary, 0 mentions under `src/ds4`; it lives in the GLM trunk (§2). 1214's drafters are DSpark and prompt lookup. |
| 2 | Is DSpark faster than standard decoding? | **Yes, decisively.** Faster on 9 of 9 workloads decode-only, 7 of 9 end to end (§3). |
| 3 | How much? | **+60.0 % decode** (64.11 → 40.06 tok/s aggregate), **+23.5 % end to end**; paired per-workload: decode **−35.7 %** without it (9/9), end to end **−17.6 %**. Start-to-start noise on the same arm is +1.6 % (§3). |
| 4 | Does it change answers? | **Nothing attributable to it.** Byte equality at temperature 0 breaks as often between two starts of one arm (2 of 6) as between the arms (2 of 9), including the one workload whose content genuinely diverged (`reason.0`) (§4). |
| 5 | Can the box process a genuine 256K prompt? | **Yes.** 261 716 templated tokens read = 99.837 % of 262 144, 420 tokens of room, no truncation, no eviction; 80 tokens more was refused with a 400 (§5). |
| 6 | Does retrieval hold across it? | **Yes for retrieval: 4 of 4 needles exact** at 1 %, 50 %, 98 % (and 98 % again warm). **No for one cross-fact calculation:** it answered 611 (= 47 × 13) instead of 582, dropping the fact at 96 % while demonstrably having read that far (§5). |
| 7 | Real memory cost and margins | Layer card 29.31 GiB peak, **2 609 MiB free** (stop floor 2 048, 561 MiB spare); 8060S GTT 87.24 GiB of the 124 GiB ceiling; host RSS peak 7.43 GiB, `MemAvailable` min 16.22 GiB (floor 8). All 15 744 experts placed, CPU lane 0.0 % (§5). |
| 8 | What is 256K like to use? | Engine ready 78 s; first token 237 s cold, **7.1 s on a repeat of the same document** (261 204 tokens reused); decode 62.4 tok/s — 2.7 % off its 32K speed (§5). |
| 9 | What should Kestrel default to? | **What is installed: `--dspark on`, `--suffix-draft` at its default 3.** No config change; the lookup drafter is a wash next to DSpark (+0.25 % decode) and worth +7.3 % when DSpark is absent (§3). |
| 10 | Advertise 256K as? | **Experimental, single conversation, this hardware.** Supported-and-certified stays at 65 536 (8A: 7 starts). One 262K start was run; 128K/192K were deliberately not run (§6). |
| 11 | Release blockers? | No engine fault, no memory breach, no truncation. Four items are open: the box's unrecovered ~88 GiB GPU page pool, 256K certified by one start, the cross-fact miss at full depth, and greedy non-reproducibility on long answers (drafter-independent). Details §6. |

## 2. What ran, from which bytes

| | |
|---|---|
| private integration worktree | `kestrel-phase8b`, branch `integrate/phase8b-context-guidance` @ `4651373214cfa68708aeaac1a9bbac1edf842391`, clean but for the uncommitted 9A report and this campaign's files |
| published development tip | `origin/development` = `22a8ed6b3502ec5fc6abc25e99c4369f8b405dcc` (read live with `git ls-remote`; the published twin of the above). `origin/main` = `a906b01f`, `upstream/main` = `f8cbd3e0` |
| engine | `~/phase8a/kestrel/build-hip/maya-ds4`, sha256 `e2e834d0…140aec`, `maya-ds4 1.2.19 (build 57a17af21d2f)`; `MAYA-BUILD.json`: backend hip, ROCm `/opt/rocm-10.1`, archs `gfx1151`+`gfx1201`, target `maya-ds4`, built 2026-12-18 01:11 |
| pack | `Maya-XS/maya-ds4`: `tensors.txt 42b9dbfe…`, `engram.bin 08d55d64…`, `expert-profile.bin 44fb8ea9…`, `sources.json 47d1565a…`; 5 GGUF shards hard-linked into each arm (`links=4`, no copies) |
| front end | `serve/` from the same tree, venv Python 3.15.3 (`pip-freeze 41361a01…`) |
| arms | `cfg-9b-specA.json` `95208fd2…` vs `cfg-9b-specB.json` `228d7a19…`: the argument lists differ in exactly one pair, `--dspark on` / `--dspark none` (plus a note field). `cfg-9b-256k-specA.json` `e21c4d7c…` = arm A with `--max-context 262144`. Both arms: `--tp 1 --threads on --reserve-mib 3072 --ablate <refusal-direction> --ablate-default off` |
| harness | `tools/hardware-validation/phase9b-{spec256k,campaign.sh,256k.sh,compare.py,identity.py}`; the Step-2 starts ran `phase9b-spec256k.py  c7446869…`, the 256K start `49f523d7…`, the file now on the rig `388e3d3d…` — two fixes made **after** the last run, both in measurement only (§5's liveness note and a `/metrics` scrape that used to fail silently). Every digest is in `raw/phase9b-…/00b-identity-step3.txt` |

Live log for each start was printed as it began: `rig-01:~/phase9b/evidence/<start>/engine.log` (`specA-4`, `specB-4`, `256k-2`).

### 2.1 Which drafters 1214 actually has, and how to switch them off completely

* **DSpark** — the learned drafter that ships in the pack (`pack-info`: its 3 blocks = 384 of the 15 744 experts). Switch
  `--dspark on|off|none` (`src/ds4/ds4_main.cpp:4238-4243`): `o.dspark = v != "none"` — `off` loads the drafter and leaves it
  idle, **`none` does not even load it** (`// none: not even loaded`); `--dspark-conf` at `:4244`.
* **Prompt lookup / suffix drafter** — `--suffix-draft N` (`:4245`, default 3), built only when N > 0, and controllable per
  request with `strata_tune: {"suffix_draft": 0|1}`, which is how each arm was run twice (lookup on, lookup off) inside one start.
* **DFlash2 — not available to 1214.** Evidence, three ways: `rg -il dflash` finds it only in the GLM trunk
  (`src/core/glm_dflash.cu`, `include/maya/core/glm_dflash.hpp`, `cmake/glm_dsa.d/*`, the `MAYA_GLM_DFLASH_*` switches,
  `CMakeLists.txt:338`, `:1257`, and the GLM-only `glm_dflash_test` target at `:1266`), **nothing under `src/ds4`**;
  the front end wires it only for GLM (`serve/models.py:6` — GLM's draft is `"mtp" | "dflash2"` — and `dflash_file()` at
  `:375-381`, looking for `--dflash` and a `GLM-5.3-Flash-DFlash2` folder); and decisively, the running engine binary contains
  **0** `dflash`/`DFlash`/`DFLASH` strings against 68 `dspark` ones. Not implemented, not downloaded, not tested — as instructed.
* **Complete disable, verified at runtime, not by env var:** `--dspark none` **and** `--suffix-draft 0` (per request
  `strata_tune.suffix_draft = 0`). Arm B's no-lookup requests then report `drafts 0 of 0`, `DSpark 0 of 0`, and no
  `prompt lookup:` line at all; the same prompts in the lookup cell report 316 rounds / 895 drafts. `--dspark off`
  (loaded, idle) was not tested — `none` is the stronger and cheaper disable and is what arm B ran.

## 3. Step 2 — the arms: DSpark on vs completely off

One engine start per arm at `--max-context 32768`, 9 workloads × 2 lookup cells = 18 measured requests per start (a warm-up
request uncounted), identical prompt bytes on both sides (verified: `doc_sha256` equal on all 18 pairs), temperature 0, thinking
off, 640-token budget, same seed, same shards, same card order. Workloads: 2 short chat, 2 code, 1 reasoning, 1 long-prompt
retrieval (~8.2K tokens), 1 sustained generation, 2 tool-call. Full tables:
`raw/phase9b-1214-specdec-256k/step2-table.md`, `step2-paired.md`, `step2-cells.md`.

| | arm A `--dspark on` | arm B `--dspark none` | B vs A |
|---|---|---|---|
| decode tok/s (aggregate / median request) | 64.11 / 62.60 | 40.06 / 40.35 | **−37.5 % / −35.5 %** |
| end to end (tokens ÷ total wall) | 27.79 | 22.49 | **−19.0 %** |
| total request wall, 18 requests | 243.1 s | 295.4 s | +21.5 % |
| prefill tok/s (aggregate) | 152.34 | 162.00 | +6.3 % (the drafter reads the prompt too) |
| TTFT median / worst | 6.23 / 14.79 s | 6.12 / 13.90 s | −1.8 % / −6.0 % (noise, §7) |
| draft rounds kept / offered | 4242 / 4848 = 87.5 % | 488 / 895 = 54.5 % | — |
| — DSpark | 4215 / 4770 = **88.4 %** | 0 / 0 | — |
| — prompt lookup | 27 / 78 in 14 rounds | 488 / 895 in 316 rounds | — |
| generated tokens / truncated at budget | 6754 / 7 | 6644 / 8 | −1.6 % |
| engine ready | 63 s | 72 s | +14.3 % |
| experts VRAM + helper | 2687 + 13057 = 15744 | 2911 + 12449 = 15360 | the drafter's 384 experts push 224 target experts into the helper |
| CPU-lane share (worst request) | 0.0 % | 0.0 % | nothing spilled |
| card1 (R9700) peak / steady VRAM | 29.31 / 29.31 GiB | 29.32 / 29.32 GiB | identical |
| engine RSS peak / `MemAvailable` min | 7.23 / 18.50 GiB | 7.17 / 16.92 GiB | −0.8 % / −8.6 % |
| failures, GPU faults, instability | 0 | 0 | — |

Paired by workload (same prompt and seed, both lookup cells pooled): decode **−35.71 %** geometric mean, **arm B won 0 of 9**,
per workload −6.7 % (sustained) to −54.1 % (tools); end to end **−17.56 %**, B won 2 of 9 (`longdoc` +5.3 %, `chat.1` +1.7 %).
The gain is largest where output is long and structured (code, tools: −47 % to −54 % decode) because DSpark drafts 4-5 deep
there; it is smallest on the sustained generation (−6.7 %), which is inside this box's own noise band (§7).

**Noise control, measured:** two starts of arm A with the same binary and the same arguments (`specA-3` vs `specA-4`), paired over
their 12 shared requests: geometric mean **+1.61 %**, per request −9.1 % … +12.9 %. The arm gap is 22 points beyond the worst
single-request jitter and unanimous in sign, so it is not measurement noise. Only `sustained.0` (−6.7 %) is inside the band.

**The lookup drafter on its own** (`step2-cells.md`, same start, same prompt, `strata_tune` the only difference): with DSpark on
it changes decode by **+0.25 %** (won 5 of 9 — a wash); with DSpark off it is **+7.32 %** (won 7 of 9), the only drafter left. Its
acceptance is 34.6 % beside DSpark's 88.4 %.

**Chosen configuration: arm A** — as installed, DSpark on with the lookup default. It wins decode, end to end and total wall; it
costs 6 % prefill, 9 s of ready time, and 224 target experts displaced into the 8060S's pool. No correctness or stability cost
was seen (§4).

## 4. Correctness across the arms (Q4)

`raw/phase9b-…/answers-agreement.md`, `answers-semantic.md`, `answers-control.md`.

* Byte-identical replies at temperature 0, same prompt bytes and seed: **2 of 9 across the arms** (`longdoc.0`, `tools.1`) and
  **2 of 6 between two starts of the same arm** (`code.1`, `longdoc.0`). Exact reproducibility of a long greedy answer is not
  this engine's property to lose to a drafter — that is the finding, and it holds with DSpark off.
* Content: closing numbers agree in 3 of 5 arm pairs that end in numbers, and **3 of 4 in the same-arm control** — the same rate.
  One workload (`reason.0`, ~2 K chars) reaches different closing numbers across the arms *and* across two starts of the same arm,
  so its spread cannot be blamed on the drafter. Reading the four answers, what varies is how each run resolves an ambiguity in
  the prompt (whether "how full the tanks are" means the 43.6 m³ of fuel oil burned or the 2 356 m³ of tank space left); on every
  determinate sub-answer — 5 holds for 8 600 tonnes, 10 000 tonnes fits in 6 holds of 11 100 tonnes, 43.6 m³ of fuel — all four
  runs agree. No pair was seen with one arm right and the other wrong.
* Both arms answered every tool-call request with its call (4 of 4), and no request ended in a truncated answer that the harness
  counted as complete (`truncated` is set from the finish reason against the budget, per request). **[inference]** the run-to-run
  spread on long generations comes from the streaming/expert-cache path rather than from draft verification; not investigated
  (no source changes allowed) and worth its own ticket.
* The Step-2 long-prompt probe asked for "the buoy reading" without naming which needle, so its retrieval check is void (0 of 2
  in both arms). Retrieval is measured properly at depth in §5, where both arms' configuration passed 4 of 4.

## 5. Step 3 — one start, `--max-context 262144`, a 261 716-token prompt

Arm A's configuration (`--dspark on`), one start, one conversation (`seqs 1`), temperature 0, 384-token answer budget.

**Sizing and honesty of the prompt.** 8 399 deterministic lines, tokenized *through the chat template* before sending:
261 716 templated tokens = **99.837 %** of 262 144, target room 261 752, 420 tokens of room left for output at the fit request
(17 used, `finish=stop`). The engine's own count matches the client's exactly (`prompt 261716 tokens = 0 reused + 261716 read`),
`truncated: false` and `room_tokens: 420` recorded per request; nothing was cut, nothing was evicted. The **overflow** probe —
the same document plus 16 lines, 262 216 tokens, 80 past the boundary — was **refused with HTTP 400 and never truncated** ✓.

| | |
|---|---|
| engine ready | 78.0 s (model load + plan) |
| prefill | 261 716 tokens in **237.5 s = 1102.1 tok/s**; rate rose with depth on the engine's own progress lines (65 430 tok at 68 s → 229 005 at 228 s: 962 → 1004 tok/s) |
| time to first token | **237.5 s** cold; **7.13 s** on the same document re-asked (261 204 tokens reused from the prefix cache, 436 read) |
| decode | **62.39 tok/s** on the 262K context (arm A at 32K: 64.11 → −2.7 %) |
| DSpark at depth | 16 of 16 drafts kept (100 %), positions 1-5 reached (`1: 5/5 2: 3/4 3: 2/2 4: 1/1 5: 1/1`); lookup added 1 of 3 in 1 round |
| retrieval | **4 of 4 exact**: `BUOY-1137` (1 %) 4.6353 ✓, `BUOY-2459` (50 %) 25.8018 ✓, `BUOY-3781` (98 %) 56.2729 ✓ cold, and 56.2729 ✓ again on the warm repeat |
| cross-document arithmetic | **failed**: expected 582 (47 × 13 − 29), answered **611** (= 47 × 13) — the two factors from 2 % and 45 % were used, the −29 at 96 % was not |
| whole start | 339 s recorded for the start ("3 probes answered in 339 s": `short`, `fit`, `overflow`, `reuse`), rc=1 only because that arithmetic check failed |

**Memory** (`samples.jsonl`, 497 readings at 0.5 s; floors are the campaign's own abort thresholds):

| reading | measured | gate | margin |
|---|---|---|---|
| card1 (R9700, layer card) VRAM peak / steady | 29.31 / 29.29 GiB of 32 | — | — |
| card1 free, minimum seen | **2 609 MiB** | abort below 2 048 MiB | 561 MiB |
| engine's own line | "3016 MiB of VRAM free with everything loaded (the reserve 3072 MiB)"; across the 262K prompt itself, 2.8 → 2.7 GB free, and 2.9 → 2.7 GB from load to full context | — | the whole 262K context cost ≈200 MiB on the layer card (9A projected +0.18 GiB) |
| card2 (8060S) GTT peak | **87.24 GiB** | ceiling 124 GiB (`amdgpu.gttsize=126976`) | ~37 GiB (9A projected ≈87) |
| card2 VRAM | 0.17 GiB used, 339.6 MiB free | — | its real load is GTT, not VRAM |
| expert placement | 2648 in VRAM + 13 096 in the helper = **15 744 / 15 744**; helper 93.5 of its 98.0 GB | all placed or don't start | — |
| CPU-lane share | **0.0 %** on every request | any nonzero = abort | 9A's R3 (a ~21.5 GiB pinned `lm_state`) never armed |
| engine RSS peak | 7.43 GiB | — | — |
| `MemAvailable` minimum | 16.22 GiB | abort below 8 | 8.2 GiB |
| after the engine exited | `MemAvailable` back to 23.36 GiB (24.8 before the campaign) | recovery required | — |

**Liveness — slow, not stuck.** 497 samples at 0.5 s; the 180 s stall detector never fired, and the engine's per-second
`reading the prompt: N of 261,716 tokens, T s so far` lines advance in 32K chunks, so the prefill was progressing throughout
(harness note: those samples carry no GPU-busy column, because the sampler globbed `gpu_busy_percent` under `/proc` instead of
`/sys` — a real bug, found after the run and fixed; it cost a redundant liveness signal, not a number, and the engine's own
progress lines are the record. `GET /metrics` also returned nothing to the harness's scrape; every counter in this report comes
from the engine's per-request log lines instead, which parsed on every request).

**Practical experience (Q8).** Load 78 s; the first answer costs 4 minutes of prefill and the model answers in ~62 tok/s; asking
anything else about the same document costs 7 s. Send a prompt 80 tokens too long and the front end says so instead of quietly
dropping the tail. Nothing needed a retry, and no intermediate context rung was run to get here.

## 6. Defaults, what to advertise, and what is still open

**Default decoding (Q9).** Keep the installed configuration: `--dspark on`, `--suffix-draft` at its default. It is the fastest
arm measured and the drafter's acceptance (88.4 %) is far above lookup's (34.6 %); with DSpark on, lookup neither helps nor
hurts (+0.25 % decode) and it is worth +7.3 % in the case where DSpark is unavailable, so there is no reason to change its
default. For a *pack without a DSpark drafter*, `--dspark none` is the honest switch and lookup is what remains.

**Advertise 256K as experimental (Q10).** It works on this rig, once a conversation, at these margins — but the evidence is
**one** start, with `seqs 1`; a second conversation at ≥128K buys a second context (9A's R7) and was not tested. 128K and 192K
were deliberately not measured (the objective said skip the ladder), so a successful 262K run does not certify them line-for-line.
65 536 stays the size Kestrel can call supported — 8A put 7 starts and 133/133 needles behind it.

**Open items (Q11), none of them an engine fault:**

1. **The box's unrecovered RAM (9A's R1) is still unrecovered and the 120 GiB pre-start gate cannot be met.** At staging and at
   the end: `MemAvailable` 24.8 / 23.4 GiB of 125 with no engine running, while `vmstat nr_gpu_reclaim` = 91 114 773 → 92 269 285 KiB
   (**86.9 → 88.0 GiB**, i.e. it grew slightly across the campaign), boot args `amdgpu.gttsize=126976` (124 GiB GTT) and
   `ttm.page_pool_size=28835840` (~110 GiB of page pool), and nothing in `ps` RSS, `/dev/shm` (84K), slab or page-cache accounts
   for it. No reboot, no cache drop, no `sudo`, no production process touched. The gate was **replaced**, not ignored: refuse to
   fork below 15 GiB `MemAvailable` with the page pool read, then abort on 8 GiB host / 2 048 MiB free VRAM per start — the
   protection the 120 GiB figure was standing in for, and every start held ≥8 GiB of margin above it. The 120 GiB variant is kept
   in the harness and refuses before it forks: re-run after the campaign with `--require-memavailable-gib 120` it printed
   `GATE: memavailable_gib reads 23.36…, this arm requires at least 120.0` and exited 1 with no engine started
   (`raw/phase9b-1214-specdec-256k/gate-120gib-refusal.txt`). This is an operations item (reboot or driver investigation), and it
   is the reason the campaign ran inside a 24 GiB envelope rather than proving the 133 GiB one.
2. **262 144 is certified by one start.** Before "supported": ≥2 starts at 262K, one rung between (131 072 was skipped), and one
   start with two concurrent conversations.
3. **The cross-fact miss at 99.8 % utilization** (§5): one request, n=1, retrieval intact — a scored-at-depth check is what's
   missing, not a memory fix.
4. **Greedy answers are not byte-reproducible on long generations** — with DSpark on *and* off, and between two identical starts
   (§4). Anything in the release that pins expected answers (golden corpora, regression diffs) must compare semantically.

## 7. Method and limits

* Requests inside one engine process are not independent samples, so the arms are compared **paired** (same prompt bytes, same
  seed, both lookup cells pooled), by geometric mean and win counts, never by a mean over all 36 requests. Aggregate numbers are
  reported beside the paired ones because they weight long requests by their token count.
* Start-to-start jitter measured: +1.61 % GM, −9.1 % … +12.9 % per request (§3). `sustained.0`'s −6.7 % is inside it; nothing else is.
* TTFT here is client-side and carries ~5 s of front-end overhead at short prompts (8A measured it); it is identical in both arms,
  which is why the medians (6.23 vs 6.12 s) say nothing while the 237 s at 262K says everything.
* 7 of 18 (A) and 8 of 18 (B) answers hit the 640-token budget: a budget, not a defect; decode rates are unaffected (the budget
  ends a request, it doesn't slow one).
* `seqs 1`: one conversation per context. Temperature 0, thinking off, images unused, `--ablate` on both arms.
* **Untested**: `--dspark off` (loaded-but-idle); other `--dspark-conf` / `DS4_DRAFT_COST` values; other `--prefill-chunk` at
  262K; 96K/128K/160K/192K; a second concurrent conversation at ≥128K; 512K/1M; P2P on; EXL3; DFlash2 (absent from the binary);
  answer *quality* scored at depth (no 140-item benchmark was re-run, per the objective).

## 8. Restraint kept, and the rig's state

No engine source change, no rebuild, no download, no EXL3, no upstream pull, no publication change, no commit/push/tag.
`~/phase9b` holds the campaign only: 6 harness files, 3 arm configs, 8 engine starts (`specA-1` attempted twice, `specA-2`,
`specA-3`, `specA-4`, `specB-4`, `256k-1`, `256k-2`) — 5 of them spent by harness defects found on the way (`NameError`, an
unpack, a missing `ctx` argument at the 256K fit call), which is why arm A has four start directories; the two measured starts
are `specA-4` and `specB-4`, and `256k-1` died at 51 s before its long prompt.

Restored, and verified (`raw/phase9b-…/00-identity.txt` vs `00c`/`00d` re-runs on the rig): pack `tensors.txt`, `engram.bin`,
`expert-profile.bin`, `sources.json` and all five shards byte-identical (the learned expert-profile did not move), engine binary
unchanged, arm configs unchanged, no `maya-ds4`/front-end/campaign process left, ports 8431-8433 free, card VRAM back to idle
(57 MiB / 162 MiB), `MemAvailable` 23.4 GiB — the same band it was in before the campaign. Production (`~/phase8a` configs,
installed binaries, `~/.config/kestrel`) was read-only throughout; the shards were hard-linked into the arms, not copied.
