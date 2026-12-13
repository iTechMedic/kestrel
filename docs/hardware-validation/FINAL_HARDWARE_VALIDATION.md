# Final hardware validation — Kestrel corrected tree on Strix Halo 8060S + R9700

Host `rig-01` (Strix Halo 128 GB, Radeon 8060S `gfx1151` + Radeon AI PRO R9700 32 GB `gfx1201`,
OCuLink PCIe 4.0 x4). Baseline **A** = pristine `ae5eb3c5`; **B** = the corrected working tree with
its new regression tests. Date 2026-12-12. Every claim below is either a measurement on this host
(pointer to a raw artefact) or is labelled as not measured.

## Disposition: **PARTIALLY VALIDATED — REMAINING TESTS DOCUMENTED**

For the configuration users run — two-GPU split, staged hop, `MAYA_GLM_P2P` off — the corrected tree
is **stable, throughput-neutral and numerically indistinguishable from the baseline** on this
hardware, and its defaults carry no unvalidated optimisation. That part is validated.

Performance is settled in the same breath, in the unfavourable direction: **nothing here is faster**.
Decode, prompt reading and load agree with the baseline to 0.2 % with run order controlled (§8, §9b),
and the peer hop — the one new path that could have won something — measured 9.6-12.6 % *slower* in
the arm that used it, in a comparison H1 makes indicative rather than definitive. The geometry says why
no bigger number was ever available on this topology: a token's hop is 65 536 bytes ≈ 9 µs at 7 GB/s
against a 125 ms decode token.

Three things keep this from a clean pass, none of them caused by the corrected tree:

* **H1** — the opt-in peer hop (`MAYA_GLM_P2P=1`) silently corrupts generations here, identically on
  both trees. Quality-breaking, silent, and living in exactly the code this patch was meant to make
  safe, so the peer work cannot be called validated (`PEER_PATH_DEFECT.md`).
* **H4** — this rig does not reproduce greedy answers start to start at this VRAM occupancy: each start
  loads with a few hundred MiB more or less free, the resident expert budget moves ~21 slots, and the
  tokens change. Both builds differ *from themselves* before they differ from each other, which caps how
  strongly any answer claim can be made here — including the parity claim two paragraphs above, which is
  why it is also carried by three independent batches that did not need repeatability.
* **The DS4 helper at runtime** — pool commit against the live 338 GB expert stream and re-derivation
  after a topology change were not run; the derivation on this exact topology is verified and every
  `helper_parse` constraint holds (§15, `REGRESSION_RESULTS.md` §15).

None of the three blocks merging the corrected tree. H1 and H4 do block any claim about AMD peer
transport or about answer reproducibility on a nearly-full card, and both should go upstream with the
reproducers attached.

## Stage results

| Stage | Result | Evidence |
| --- | --- | --- |
| 1 Environment discovery | PASS | `HARDWARE_ENVIRONMENT.md`, `raw/env-snapshot.txt` |
| 2 Transfer + SHA-256 verification of A and B trees | PASS | `COMMANDS.md`, `raw/` |
| 3a Dual-arch compile `gfx1151;gfx1201`, distro ROCm 7.2 (HIP 7.2.53211, clang 22.0.0) | PASS both trees | `BUILD_RESULTS.md`, `raw/build3-{A,B}.log`; one identical pre-existing error in `test_backend.cpp:401` (`::getpid`) |
| 3b Dual-arch compile, production ROCm 10.1 (`/opt/rocm-10.1`) | PASS engine target, both trees | `BUILD_RESULTS.md` §“Second toolchain”; `ninja maya` → 81 895 088 B (A), 81 907 016 B (B); 176–177 device objects per ISA |
| 3c New C++ regression tests (`glm_p2p_slots`, transport/quarantine) | PASS | `REGRESSION_RESULTS.md` §2 |
| 3d Ten new Python config tests, on Linux | PASS 10/10 | §3 |
| 3e Device tests per GPU and both visible | PASS, identical A vs B | §4 (`hip_expert_cache_staging`, `hip_handoff`, `hip_glm_handoff`, `hip_device_selftest`) |
| 3f Numerical kernel-parity subset | PASS, byte-identical q8_1 / bit-identical FP32 | §5 |
| 3g Full CTest | PASS as comparison: A 418 registered / 82 failed, B 419 / 82 — no patch-introduced failure | §6 |
| 4 P2P-disabled smoke (staged hop) | PASS A and B on the production runtime | §8 |
| 4b Slot-reuse stress (26 requests, one process) | PASS | §9 |
| 4c Repeated in-process teardown (3 cycles) | PASS — byte-identical residual memory, repeating answer hashes | §10 |
| 4d Interrupted request (SIGINT mid-generation) | PASS — clean exit, next request fine | §11 |
| 4e Kernel fault / memory growth watch | PASS — zero `amdgpu` lines in the kernel journal, `launch_failures=0` | §12 |
| 4f Non-exact optimisations off by default | PASS — no `EXL3_WMMA_GFX12`, no `DS4_PROMPT_LIGHT*` in any arm's environment; the two config tests that pin this pass on Linux | §13 |
| 4g Two-GPU split runtime on the **distro 7.2** runtime | FAIL, **pre-existing** — second request in a process dies with a sticky Tensile/hipBLASLt error, identical in A | §7 |
| 5a Peer-branch lifecycle: 26-request slot reuse, 3 teardown cycles, SIGINT mid-generation, all with the split verified | **PASS** — residuals byte-identical per cycle, engine exit 0 on interrupt, 0 `amdgpu` kernel lines, VRAM back to the idle baseline. The transport's lifetime is sound; its defect is content (H1) | `REGRESSION_RESULTS.md` §16, `raw/dflogs/df3.log` |
| 5 **P2P-enabled parity + stress** | **FAIL** — peer branch corrupts generations, silently; **reproduced on pristine A** (`dfA2`), so pre-existing | `PEER_PATH_DEFECT.md`, §14, `raw/dflogs/` |
| 5b Peer transport byte integrity, standalone | PASS — 512 MiB each way, host-summed checksum matches | `PERFORMANCE_RESULTS.md` §1, `raw/peerprobe.txt` |
| 6a DS4 helper **derivation** on the real topology: APU at HIP index 1, budgets 98 / 14 GiB, every `helper_parse` constraint satisfied, 13.0 GB host headroom | PASS | `REGRESSION_RESULTS.md` §15, `tools/hardware-validation/ds4-helper-check.py` |
| 6b DS4 helper **runtime** (pool commit against the 338 GB expert stream, migration under load) | NOT TESTED — that load was out of scope on a shared machine | `REGRESSION_RESULTS.md` §15 |
| 7 A vs B numerical parity, staged split | **PASS — 8/8 answers bit-identical**, plus a six-arm clean batch all identical | `NUMERICAL_PARITY.md` |
| 8 Definitive A vs B performance, quiet box | **PASS — no measurable difference.** Arm A re-run at the end of the same sweep lands on B's decode rate to 0.03 % (32.47/31.62 against 32.48/31.62 tok/s), which is the control that makes the -1.9 % first-pass delta run order rather than code | `PERFORMANCE_RESULTS.md` §3, `raw/perf/bench-quiet-*.json` |
| 8b OCuLink link characterisation | PASS — peer 7.01 / 7.07 GB/s, staged round trip 86.3 ms, local 270 / 105.9 GB/s | §1 |
| 8c Prompt throughput, measured (not inferred from TTFT) | PASS — 222.3 vs 219.5 tok/s at 2K, 329.5 vs 328.4 at 8K, A vs B: -1.3 % / -0.3 % | `PERFORMANCE_RESULTS.md` "Prompt throughput" |
| 8d Power, clocks, temperature under decode | PASS — R9700 peaks 176 W of a 300 W cap at 41 °C; the 8060S is the saturated side (`gpu_busy_percent` pinned at 100, R9700 median 73) | `PERFORMANCE_RESULTS.md` "Power, clocks and temperature" |
| 9b **`maya.py --bench --compare`** — the engine's own controlled A/B (primed, learned files restored, order alternated, 2 rounds) | **No build difference attributable to the patch**: exact "yes in 1 of 4 pairings", with the tool's own note that *each build differs from itself between starts* — and the one matching pairing is the one where the two builds had the same expert budget (`vram_slots` 10 774 both). Speed from the same run: decode 32.5 vs 32.6 (-0.2 %), 2K prefill +0.2 %, 8K prefill 0.0 % | `NUMERICAL_PARITY.md` "The controlled A/B", `raw/golden/compare-*` |
| 9 `tools/maya_golden.py` golden capture/check | **ran, and its 5/10 "differ" verdict is not a build difference**: the baseline re-run disagrees with its own capture at the same five token positions, and the patched tree then agrees with the baseline token for token. Cause is learned late-VRAM state (`<pack>/vram-late.txt`), which changes the slot budget between a build's first start and later ones | `NUMERICAL_PARITY.md` ("The engine's own saved-answer test"), `raw/golden/` |

## What the hardware does prove about the patch

* **Numerically neutral where it matters.** A and B answer bit-for-bit identically over eight
  requests on the two-GPU split with the staged hop, and the six-arm clean batch
  (`p-B0/B0r/B1/B1r/B1s/A1`) agrees across trees, across repeats, and with the interposer loaded.
* **Structurally sound.** 26 back-to-back requests, three teardown cycles with byte-identical
  residual GPU memory, SIGINT recovery, no kernel faults, no growth.
* **Its defaults are honest.** No unvalidated optimisation reaches a generated config or a running
  engine on this host.
* **It costs nothing and buys nothing on throughput — measured, four times.** Decode medians
  (A 33.11/32.43, 32.47/31.62, 34.30/34.21 against B 32.48/31.62, 35.10/33.66 tok/s), prefill (222.3
  against 219.5 at 2K, 329.5 against 328.4 at 8K tok/s) and the engine's own order-balanced compare
  (-0.2 %, +0.2 %, 0.0 %). A repeated baseline arm matching the patched arm to 0.03 % is what makes the
  single-pass -1.9 % reading run order rather than code.
* **The peer transport's lifecycle is sound on this hardware**, even though its payload is not: 26
  back-to-back requests on live peer slots, three teardown cycles with byte-identical residual GPU
  memory, SIGINT mid-generation with exit 0, zero `amdgpu` kernel lines, VRAM returning exactly to the
  idle baseline (`REGRESSION_RESULTS.md` §16).
* **Its transport bookkeeping is correct.** The producer/consumer share one transport decision, and
  the host-side ordering behind it (`hop_tr` zero-initialised, published before the event,
  release/acquire on the crew's `done`) verified clean in review — which is why H1 is a device-side
  lifetime problem rather than a decision race.

## Confirmed defects

| # | Severity | Where | Summary | Blocks sign-off |
| --- | --- | --- | --- | --- |
| H1 | **Blocker for the peer feature**, pre-existing | `src/core/glm_window.cu:1740-1795`, `include/maya/core/glm_p2p_slots.hpp` | With `MAYA_GLM_P2P=1` reached (DFlash drafter + `MAYA_GLM_WIN_PIPE=1`), generations become repetition garbage or an empty completion; the staged arm on the same pipelined window is correct; run-to-run unstable; no HIP error, no kernel fault; identical failure on baseline `ae5eb3c5`. Opt-in flag only, default off | No for the patch; **yes** for any P2P claim |
| H2 | High, pre-existing | hipBLASLt / distro ROCm 7.2 runtime interaction | Split dies at the second request in a process with the distro 7.2 runtime; identical in baseline A; not reachable with `/opt/rocm-10.1/lib` | No (not patch-related; must be reported upstream) |
| H3 | Low, pre-existing | `tests/test_backend.cpp:401` (`::getpid`) | One compile error stops the default `ninja` goal in both trees; the engine target builds | No |
| H4 | Medium, pre-existing | `src/core/vram_late.hpp:9`, `<pack>/vram-late.txt`, with `tools/maya_golden.py` | **Greedy answers on this rig are not repeatable start to start, with or without the patch.** Each start loads with a slightly different amount of VRAM free (measured span 3 110-3 394 MiB on the R9700, which holds 31.2 of 31.86 GB in this split), so the resident expert budget moves (`vram_slots` 10 753-10 795, ~21 slots), and placement changes tokens. Evidence: baseline A re-run differs from A's own capture in 5 of 10 bench requests at identical token positions; and in the controlled `--compare` run *both* builds differ from themselves between their own rounds, which the tool itself reports as "this engine is not repeatable start to start on this PC, so a difference between the builds is not proof of an answer change". `maya_golden --check` notices "learned choices changed" but names the wrong file (`data/glm-cpu-cal.txt`, byte-identical between the trees) | No for the patch — it is a property of the baseline and of this occupancy point. Yes for anyone treating a golden capture as a release gate on this class of rig: capture after a priming start, report the file whose hash actually moved, and do not read a single capture/check pair as proof either way |

## Corrective work required before re-validation

1. **Fix H1** (root cause + the four discriminating measurements listed in `PEER_PATH_DEFECT.md`),
   and give the window hop the integrity self-test the dual-prefill path already has, so a wrong-byte
   peer transport can never answer silently again.
2. Re-run stage 5 as written in `docs/HARDWARE_TEST_RUNBOOK.md`, judged on **answer coherence against
   the staged arm** (the runbook now says so explicitly, and `docs/SETTINGS.md` no longer promises
   "the same answers" for the flag).
3. Re-measure the peer hop only after it is correct — and note first that its theoretical ceiling on
   this rig is 0.008 % of decode time (`PERFORMANCE_RESULTS.md` §2b), so the case for the feature on
   OCuLink has to be made on the prompt path, not on token hop.
4. For H4, either prime before capturing (`maya_golden` runs one throw-away start first, the way
   `maya.py --bench --compare` does with `MB.prime_session`) or make `maya_golden`'s "which learned
   file changed" note report the file whose hash actually moved, per file. Both are tool-side; neither
   touches the engine's numerics.

## Deferred to physical-hardware uncertainty, not treated as defects

* Whether the ~10 % per-hop saving measured standalone (`PERFORMANCE_RESULTS.md` §1) survives into
  end-to-end decode: measurable only once H1 is fixed.
* DS4 helper-layout runtime behaviour on this topology, and any Strix-side bandwidth claim.
* Sustained thermal behaviour under a long soak: one 512-token generation was sampled continuously
  (peak 176 W / 41 °C on the R9700, 147 W / 58 °C on the 8060S, no throttling); hours-long behaviour
  was not.
* Whether the expert-budget sensitivity found in stage 9b (H4) is *worse* on this box than on one with
  free VRAM: the mechanism is the same, but the slot budget here sits at the edge of capacity, which is
  what turns a few hundred MiB of load-time noise into 21 resident experts.

## Reproducing this run

Harness: `tools/hardware-validation/` (`khv.py` driver with `cfg`/`run`/`bench`/`cycles`/`sigint`/
`power`, `khv-probe.sh`, `khv-df2.sh`, `khv-df3.sh`, `khv-bench-quiet.sh`, `khv-golden.sh`,
`khv-peerprobe.cu`, `khv-parity.py`, `ds4-helper-check.py`), plus the repository's own
`tools/maya_golden.py` and `maya.py --bench --compare` for the answer work. Exact command sequence per
stage: `COMMANDS.md`. Raw logs and machine-readable results: `raw/`. Nothing was installed, configured,
rebooted or committed on the host; no production service was touched, and no file outside
`~/khval/` and `/tmp/khv/` was written.
