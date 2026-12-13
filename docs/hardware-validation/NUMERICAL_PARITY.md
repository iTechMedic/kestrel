# Numerical parity — baseline `ae5eb3c5` (A) against the corrected tree (B)

Host: Strix Halo 128 GB (Radeon 8060S, `gfx1151`) + Radeon AI PRO R9700 32 GB (`gfx1201`) over
OCuLink, Fedora, engine `~/khval/hip-{A,B}/maya` built 13:28 the same day, both trees built for
`gfx1151;gfx1201`. Every number here comes from a run on that machine; raw request records are in
`raw/run-*.json`, engine logs under `~/khval/cfg/engine-*.log` on the host.

## Method

* Instrument: `khv.py run` (validation harness, not shipped) drives the real server + engine through
  its OpenAI-compatible `/v1/chat/completions`, `temperature 0.0`, `top_p 1.0`, draft `mtp`.
* Prompts: eight deterministic slices of the repository's own docs, the same bytes for every arm
  (`khv.py:prompts`, offsets `i*4096+1000`); 1 024-token setting measured 1 322 real prompt tokens.
* Fingerprint: SHA-256 of the returned answer text per request, compared across arms.
* Arms differ only in the tree, the HIP runtime, the preloaded interposer, or `MAYA_GLM_P2P`.
  `cfg-mix0.json` and `cfg-mix1.json` were diffed to prove the peer arms differ in nothing else:

```
env keys only in mix0: []   only in mix1: []
  differs MAYA_GLM_P2P: '0' vs '1'
TOP log:  .../engine-mix0.log  vs .../engine-mix1.log
TOP port: '8161'               vs '8162'
```

## Results measured so far

| arm | tree | `MAYA_GLM_P2P` | interposer | 8 requests vs `mix0` | median decode |
| --- | --- | --- | --- | --- | --- |
| `mix0`  | B | 0 | v1 shim | reference | 2.23 tok/s |
| `mix0r` | B | 0 | v1 shim | **8/8 identical** | 2.23 tok/s |
| `mixA`  | A | 0 | none | **8/8 identical** | 2.21 tok/s |
| `mixA1` | A | 1 | none | **8/8 identical** | 2.21 tok/s |
| `mix1p` | B | 1 | v2 shim | **8/8 identical** | 2.65 tok/s |
| `mix1`  | B | 1 | v1 shim | 1/8 identical | 2.4 tok/s |

Request-level teardown determinism (`cycles`, three start → answer → stop cycles of the same
binary and config): the two request hashes are identical in all three cycles
(`ef580c2857…`, `8e3b214cdc…`) and residual GPU memory after every stop is byte-identical
(R9700 `used` 59 953 152, `gtt_used` 12 435 456; 8060S 154 972 160 / 17 268 736) — no growth, no
residual allocation, repeated restart reproduces the same tokens.

**Headline: the patch is numerically neutral.** A and B answer identically, bit for bit, on eight
requests. The later clean batch (`~/khval/probe`, six arms, no interposer, forced-answer prompts)
confirms it: `p-B0`/`p-B0r`/`p-B1`/`p-B1r`/`p-B1s`/`p-A1` all return the same eight answers.

Scope of that sentence, and it matters: none of those runs entered the peer branch at all (§ below),
so they say nothing about the peer transport. When the peer branch was finally reached with a DFlash2
drafter, it **corrupted output** — see `PEER_PATH_DEFECT.md` (finding H1). The `docs/SETTINGS.md`
promise that the flag moves the same bytes is not what this hardware showed.

## The `mix1` outlier, root-caused

`mix1` (B, `MAYA_GLM_P2P=1`) initially disagreed with every other arm in 7 of 8 answers — first
token already different (`# Kestrel: Local DeepSeek` where all other arms answered
`# Kestrel: Local Inference`), and it disagreed with its own later twin `mix1p`. Checked and
excluded:

* prompt bytes (identical generator, same offsets);
* config drift (diff above — only flag, log path, port);
* a stale binary (`hip-A`/`hip-B` both built 13:28, before every arm in the table);
* the HIP runtime, since `mix0` ran with the same runtime setting as `mix1` and agrees with the
  production-runtime arms;
* a peer transfer changing the data: in **every** arm the engine's own accounting still reports the
  hop through host memory (`pcie 7.4 GB (ram 7.40, disk 0.00)`), and the interposer counted
  `hipMemcpyPeerAsync=0 hipMemcpyPeer=0`, `canAccessPeer=0/0`, `enablePeer=0(ok=0,fail=0)`.

What `mix1` and `mix1p` still differ in is the **preloaded interposer**: `mix1` ran with the first
build of `p2p-shim.so`, `mix1p` with the rebuilt one. The batch that was outstanding at the time
(`~/khval/probe`: peer off ×2, peer on ×2 with no interposer at all, peer on ×1 with the v2 shim,
baseline peer on) came back with **every arm identical**, so on the staged path the flag changes
nothing. What `mix1` itself was is still not settled, and the section below ("The engine's own
saved-answer test") shows why that batch could not settle it: this engine's greedy answers move when
the learned expert placement moves, which happens between a build's first start and its later ones.
An interposer build perturbing a run and a start landing on a different placement predict the same
symptom - one arm disagreeing with its twins - and nothing in that batch separates the two.

## Why `MAYA_GLM_P2P` was inert in all of these runs

The flag has exactly one reader in the tree (`src/core/glm_window.cu:89-95`) and it feeds only
`enable_peer_cached()` (`:126-153`). Both of that function's call sites sit on the split's
**pipelined window**: `win_run` (`:1504`) and `win_pipe_part` (`:1772`). That pipeline needs

1. a DFlash drafter (`dflash > 0`, `src/core/glm_model.cu:1724`), and
2. `dflash_pipelined(n_parts, plain)` to be true (`include/maya/core/glm_dflash.hpp:30`): false for
   `n_parts < 2`, false for a model without hyper-connections, and with **two** parts off by
   default (`return n_parts >= 3`) unless `MAYA_GLM_WIN_PIPE=1`.

The rig's packs draft with the model's MTP block, so condition 1 fails and `enable_peer_cached` is
never called — consistent with zero peer API calls across eight engine runs. The Maya-S24 pack does
carry hyper-connections (`blk.N.hc_attn_base/fn/scale`, `hc_ffn_*` in its `index.txt`, 270 `hc`
entries), so `plain` is false and the peer hop *is* reachable on this machine — it needs a DFlash2
drafter plus `MAYA_GLM_WIN_PIPE=1`. That configuration, and the peer-path parity/stress/teardown it
makes testable, is the subject of the remaining hardware stage.

## Results of the peer-path stage

With `--dflash GLM-5.3-Flash-DFlash2-Q4_K_M.gguf` (697 017 248 bytes, `sha256 f4158ffb…017c`, pinned
revision `f3569acb`) and `MAYA_GLM_WIN_PIPE=1`, the peer branch engages
(`canAccessPeer=1/1`, `enablePeer=1(ok=1,fail=0)`) and:

| arm | transport | result |
| --- | --- | --- |
| `df0` | staged hop, pipelined window | 8/8 coherent and reproducible |
| `df1`, `df1r` | peer hop | garbage; the two runs agree with each other 1/8 |
| `dfs` (20 requests) | peer hop | garbage with cross-prompt leakage |
| `dfc` (3 teardown cycles) | peer hop | garbage, repeating values seen in `df1`/`df1r` |

So: DFlash2, the pipelined window, the two-GPU split and the staged hop are all numerically sound;
**the peer hop is not**, and it fails silently. Full evidence and root-cause hypotheses in
`PEER_PATH_DEFECT.md`.

## The engine's own saved-answer test, and a trap in it

`tools/maya_golden.py` is the repository's answer-freeze mechanism: `--bench`'s fixed greedy
requests (three 256-token answers, six 2K/8K prompt requests), captured as token ids and hashes,
`--check` comparing a later build against them. It was run here as stage 9: capture in the baseline
tree A, check in the patched tree (`Bp`: B with A's `README.md` and `docs/`, because the tool cuts
its 2K/8K prompts out of those files and the patched tree's docs differ - without that, the check
would have silently skipped most requests instead of comparing them).

It reported **5 of 10 requests differ** - and that report is not a difference between the builds:

| run | tree | binary | vs A's capture |
| --- | --- | --- | --- |
| capture | A | pristine `ae5eb3c5` | (the reference) |
| check | Bp | corrected | 5 differ: warm-up from token 30, decode 1 from 3, decode 2 from 52, decode 3 from 134, prompt 8K #2 from 0 |
| check | **A** | **pristine, the same binary that captured** | **the same 5 requests, the same token positions** |
| check | Bp (repeat) | corrected | the same 5 requests, the same token positions |

The baseline does not reproduce its own first run, and the patched tree then agrees with the baseline
on every one of those five requests to the token. The divergence is between a build's **first start**
and every start after it, on both trees; A-later and B-later are byte-identical.

Why: this engine's greedy answers depend on where experts run, and where they run is *learned*. Two
mechanisms do that in this tree, and the measurements say which one moved here:

* **CPU-lane timing** (`data/glm-cpu-cal.txt`) - `tools/ci/t1.py:169`: "what a start measures on this
  PC once and keeps (GLM's CPU-lane timing, `data/glm-cpu-cal.txt`) decides where experts run, **and
  with it the answers**"; `tools/maya_bench.share_timing()`: "a timing a few percent apart moves
  experts between the CPU lane and PCIe: **other bits, other greedy answers**". `maya_golden --check`
  points at this file (`note saved per-PC choices changed since the capture: data/glm-cpu-cal.txt`) -
  but it compares the learned files by hash as a set, and it was wrong about which one mattered: the
  two trees' files are **byte-identical** (`0.1699 1.0564 1.0511`, `raw/golden/cal-A.txt` vs
  `cal-Bp.txt`). Not the cause here.
* **Late VRAM reservation** (`<pack>/vram-late.txt`, `src/core/vram_late.hpp:9`) - "the amount the
  requests allocate after the pool is kept for the next start… kept free beside the reserve **from the
  next start on**". That is a budget change between a build's first start and its later ones, and the
  budgets did move: the capture reported `vram_slots=10753`, `VRAM free 3394 MiB`, the later checks
  `10774` and `3252 MiB`. The file carries a line for exactly this configuration (`part 0 of 2 | ctx
  32768 | reserve 3072`, value 0) and is rewritten at every start
  (`raw/golden/vram-late.txt`). Different slot count, different residency, different greedy tokens.

Raw capture, both cal files and the pack's late file: `raw/golden/`.

**What follows for anyone comparing builds on this engine**: a golden capture made on a first start
is not a reference for later starts, and a plain capture/check between two trees measures learned
state, not code. The supported comparison is `maya.py --bench --compare <other build>`, which primes
each build once, copies one build's lane timing into the other's, snapshots and restores every
learned file around each round, alternates which build opens a round, and prints an exactness verdict
over every pairing of rounds plus each build's round-1-versus-round-N self-check. That run is
reported in the next section.

This is pre-existing behaviour of the baseline, not something the patch introduced, and it is worth
upstream attention for a different reason than parity: the CPU lane's expert results are not
bit-identical with the GPU lane's, so *answer reproducibility on this engine is conditional on the
placement learned at first start*.

## The controlled A/B: `maya.py --bench --compare`

Because capture/check cannot separate code from learned state, the engine's own comparison driver was
run: `maya.py --config cfg-Bp.json --bench --compare ~/khval/A --bench-rounds 2`, from the patched
tree against the baseline. It primes each build once, copies one build's lane timing into the other's,
snapshots and restores the learned files around every round, and alternates which build opens a round.
Raw: `raw/golden/compare-bench.txt`, `raw/golden/bench-logs/*.log`.

Its exactness line:

> exactness (greedy tokens of every bench request, this vs other, every pairing of rounds): **yes in 1
> of 4 pairings** (the answers vary between starts)
>
> (a build that differs from itself between starts: **this engine is not repeatable start to start on
> this PC**, so a difference between the builds is not proof of an answer change)

and both builds do differ from themselves between their own two starts - the patched tree at warm-up
token 30, decode 1 at 3, decode 2 at 49, decode 3 at 169; the baseline at warm-up 30, decode 1 at 3,
decode 2 at 52, decode 3 at 134, prompt 8K #2 at 0.

The driver prints the layout of every start, and that is what makes the result readable. `vram_slots`
- the number of resident expert slots, which follows the VRAM free when the engine loads:

| start | build | `vram_slots` | RAM-tier slots | CUDA0 free MiB |
| --- | --- | --- | --- | --- |
| round 1 | patched (this) | 10 795 | 3 140 | 3 110 |
| round 2 | patched (this) | 10 774 | 3 161 | 3 252 |
| round 1 | baseline (other) | 10 774 | 3 161 | 3 252 |
| round 2 | baseline (other) | 10 753 | 3 182 | 3 394 |

Cross those four against the four `this × other` pairings the exactness line compares: **exactly one
pairing has equal `vram_slots` (10 774 against 10 774) and exactly one pairing is token-identical.**
`[inference from the recorded layouts — the tool reports the count of matching pairings, not which
one]` On that reading the two builds answer identically when they are given the same expert budget,
and every mismatch - including each build's mismatch with itself - sits on top of a budget difference.
The R9700 runs this split with 31.2 GB of its 31.86 GB occupied, so a few hundred MiB of noise at load
moves ~21 resident experts, and on this engine that is enough to change greedy tokens.

Verdict for this validation: **no answer difference is attributable to the patch**, and the statement
cannot be strengthened to "the patch cannot change answers" on this box, because the box cannot answer
the question repeatably at this VRAM occupancy. The measured speed from the same run, where order is
balanced by construction and both builds ran the same requests twice:

```
compare ? (v1.2.12) vs ? (v1.2.12) | exact: yes in 1 of 4 pairings (the answers vary between starts)
  | decode 32.5 vs 32.6  -0.2 %  |  2K prompt 292 vs 291  +0.2 %  |  8K prompt 336 vs 336  +0.0 %
```

That is the fourth independent A/B measurement of the session, and the only one with order controlled:
decode, 2K prefill and 8K prefill all agree to 0.2 %.

## Measured since, and what is still open

* **Done** — the shipped drafter combination (`--dflash` with `MAYA_GLM_MTP_DECODE=0`) on the ROCm
  10.1 binaries, batched and pipelined, staged and peer, plus the same arm on pristine A
  (`tools/hardware-validation/khv-df2.sh`, `khv-df3.sh`). H1 reproduces with MTP speculation turned
  off, and it reproduces on the baseline: it is a defect of the peer branch, not of the patch and not
  of MTP interaction. See `PEER_PATH_DEFECT.md`.
* **Done** — `tools/maya_golden.py` capture/check and then `maya.py --bench --compare`: two sections
  above. The harness result is not a build difference; the controlled driver says the engine is not
  start-to-start repeatable on this box at this VRAM occupancy, and pins every observed mismatch to an
  expert-budget difference.
* **Still open** — DS4 helper-device runtime behaviour (`MAYA_DS4_HELPER_GB`, topology migration under
  load). Config-level derivation and every `helper_parse` constraint are checked against the real
  topology (`REGRESSION_RESULTS.md` §15), but committing the pool against the 338 GB DeepSeek expert
  stream was not run: it would occupy the machine for a long time and displace nothing else that was
  being measured. Nothing in the reports claims otherwise.
