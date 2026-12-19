# Phase 10A.2 — Upstream integration audit for Kestrel 0.3.0

Date: 2026-12-19 (audit). Private worktree: `kestrel-phase8b`, branch
`integrate/phase8b-context-guidance`, HEAD `46513732` (4651373214cfa68708aeaac1a9bbac1edf842391),
upstream integration base `f8cbd3e0` (= upstream `v1.2.19` = `cac5afaac893daa3cb6313322934158a37cd1ab6`).
Uncommitted Phase 9 validation and Phase 10A release prep verified present and untouched; this audit
made no commits, no merges, and no source changes. Evidence: `git merge-tree` simulation only.

## 1. Verified upstream state

| item | value |
|---|---|
| Latest stable tag | **v1.2.32** (2026-12-19) |
| v1.2.32 commit | `83f43b71fd85cf6a8bfa7590293d7ebe3063ff13` |
| upstream/main HEAD | `83f43b71…` — **identical**; 0 unreleased commits (`v1.2.32..upstream/main` = 0) |
| Commits v1.2.19..v1.2.32 | **357** |
| Diffstat | 370 files, +125,155 / −3,278 |

The tag *is* main's tip, so "released vs unreleased" does not split here; v1.2.32 is the integration
candidate. The bulk of the delta (v1.2.23–v1.2.32) is the **Mistral 5 Nano (`maya-nemochonk`)** and
**Qwen4 (`maya-qwen4moe`)** engines — engines Kestrel does not ship — plus Apple Metal and Intel Arc
work. The `maya-ds4`-relevant mass is concentrated in **v1.2.20–v1.2.24**.

## 2–3. Priority findings, verified against source (with introducing commits)

### Priority A — release correctness/reliability

| # | Change | Commit (release) | Verified in source | Affects Kestrel? |
|---|---|---|---|---|
| A1 | Maya-XS download pin: `tools/ds4/download_1214.json` revision `af3e71e8…`→`44a69fda…`, file-1 sha256 updated, size unchanged | `789e7b60` (v1.2.20) | yes — 2-line json diff | **Yes (fresh installs only).** Changelog + commit confirm existing verified local copies keep working; pin is consumed at download time (`tools/ds4/fill_ds1214_pins.py`, `pin_1214_unsloth.py`). |
| A2 | `DS4_HELPER_PROMPT` scratch: v1.2.19 refused growth past first-size (`ds4_model.cu:17436` "chunk size grew past N"); v1.2.32 `hp_ensure` (19316–19330) pre-sizes to the configured prefill chunk and grows with full stream drain/sync; `hp` restructured into owned `hp_by_dev` | `a2aa7061` (v1.2.21) | yes — `git log -S "grew past"` shows a2aa7061 removed it; string absent in v1.2.32 | **Only the opt-in `DS4_HELPER_PROMPT` path** (see §7). |
| A3 | Two-GPU helper: reserve-restart no longer passes the previous run's helper names on (#1802) | `c8c42859` (v1.2.22) | yes | **Yes** — our discrete-primary + APU-helper layout restarts after reserve shortfalls. |
| A4 | ROCm startup self-check: default-on speed-up self-check mismatch on newer ROCm/clang falls back to the exact path instead of aborting startup (#1803) | `996c971e` (v1.2.22) | yes | **Yes** — ROCm 10.1 + current clang is exactly the reported failure class; startup abort is an install blocker. |
| A5 | Malformed/namespaced tool names → HTTP 400, not a dead request handler (#1749) | `fbff62e5` | yes | Yes — server correctness, all configs. |
| A6 | Loop guard detects repeated multi-tool batches (#1794) | `ccb009bd` (v1.2.22) | yes | Yes — agent-path robustness. |
| A7 | Concurrent-conversation interference on `--parallel` >1 with long prompts: per-conversation inputs (v1.2.20, #1743) | changelog-verified; **introducing commit not isolated** (time budget) | partial | Reported on NVIDIA; fix is backend-agnostic hygiene. Our 2-slot path is experimental — covered by keeping our existing 9C evidence valid (engine untouched under Option B minus A3/A4). |
| A8 | Misc server: `stop()`→`cut` silent-override fix (`0a482c85`); MCP tool loop ends in an answer at `max_rounds` (`af92ff8b`) | v1.2.24 / v1.2.31 | yes | Beneficial, non-blocking. |
| A9 | Tight-VRAM 262K recovery + graph-OOM eager fallback (#1894, v1.2.32) | — | changelog | **Not applicable** — `maya-nemochonk`, not `maya-ds4`. |

### Priority B — AMD / DeepSeek performance

| # | Change | Commit (release) | Assessment for our hardware |
|---|---|---|---|
| B1 | Default-on RDNA3/HIP prefill+decode speedups, **adaptive layout planner**, `DS4_HELPER_GB=auto`, `DS4_PROMPT_FAST=1`, `--ds4-calibrate-layout` — all one commit | `a2aa7061` (v1.2.21) | Measured on **Gorgon Halo (gfx1151) + RX 7900 XTX (gfx1100)** — our 8060S is gfx1151 (relevant), our R9700 is gfx1201 (not covered). Default-on changes alter engine behavior on our exact path → golden parity + perf revalidation. Upstream's Halo-primary layout ≠ our discrete-primary layout; planner/`auto` must stay pinned to our explicit `DS4_HELPER_GB` if merged. |
| B2 | `MAYA_DS4_DRAFT_MAX` concurrency draft cost gate (#1816/#1817) | `f52258c0` (v1.2.24) | Opt-in, default 0 = unchanged. Matches our Phase 9D draft-cost finding; useful for the 2-slot experiment. |
| B3 | ds4 `--repeatable` parity mode + `MAYA_DS4_LAST_WINDOW` fix (#1743) | `abb6d654` (v1.2.31) | Opt-in; would have helped 9L variance analysis. Defer — depends on v1.2.2x scheduling refactors. |
| B4 | `id_slot` conversation slot pinning (#1863) | `3305ce2e` + `410d9cf5` (v1.2.31) | Opt-in server feature; relevant to our 2-slot story but not release content. |
| B5 | RDNA4 (gfx1200/1201) prefill #1876, HIP TP=2 #1900 (v1.2.32) | — | **nemochonk-only.** No ds4 gfx1201 prefill work in this range. |
| B6 | YOCO / expert streaming / scheduling / sync / concurrent-prefill starvation | — | No ds4 change in the changelog range targets concurrent prefill starvation; our 9L-B/C conclusion (no tested config closes the gap) stands. `DS4_YOCO_CONE`/`MAYA_DS4_READ_ROUNDS` interplay with upstream refactors unverified. |

### Priority C — inventory (no release-requirement change)

Maya-S (`4ba82f84`, v1.2.20) and Maya-M (`430ad2e8`, v1.2.23) setup/Models entries; unsloth low-bit
GGUFs unlisted (`8492ee0b`, `bbfb766b`); third-party 1017 GGUFs unlisted (`bce7042c`); third-party
1214 EXL3 pack fixes (#1741/#1759); mixed FP16/BF16 EXL3 dispatch (#1740/#1766); hand-made GGUFs no
longer mislabeled EXL3 (#1813, `tools/maya_quants.py`); Mistral 5 Nano engine + Maya-S/M/L quants
(v1.2.27–v1.2.32); Qwen4 Metal backend; Inkling2/Hy4 changes. **All DEFER.** DeepSeek 1214 EXL3 stays
deferred regardless; no new model downloads proposed.

## 4. Kestrel implementation overlap

49 files were changed both by Kestrel (`f8cbd3e0..46513732`) and upstream (`v1.2.19..v1.2.32`),
including `maya.py`, `serve/server.py|models.py|model_pull.py`, `src/ds4/*`, `tools/maya_quants.py`,
`setup.py`, `CMakeLists.txt` and the dashboard JS.

Our download-recovery/SHA work vs upstream's pin change: our `serve/model_pull.py` delta is the
**EXL3 deferral rows** (`DS4_DEFERRED_OTHER`) and branding — it does **not** touch pin verification,
so `789e7b60` is semantically compatible with our recovery changes. Our verified installations are
unaffected by the new pin; fresh installs get the corrected file-1 sha.

## 5. Merge conflict inventory (simulated: `git merge-tree --write-tree HEAD v1.2.32`, tree `5330ed59`, no checkout touched)

**19 conflicting files** — 3 modify/delete (`README.ja/pt-BR/zh-CN.md`: Kestrel deleted, upstream
modified — resolve by keeping the deletion) + 16 content conflicts:

- Hard: `maya.py` (16 hunks — branding/version split, model lists, pins), `src/ds4/ds4_model.cu`
  (5 hunks — our HIP/device fixes vs a2aa7061 + scheduling refactors), `serve/model_pull.py` (2 —
  deferral rows vs Maya-S/M catalog), `serve/models.py`, `serve/server.py` (1).
- Medium: `src/ds4/ds4_main.cpp`, `src/ds4/ds4_prompt_mem.hpp` + `tests/ds4_prompt_mem_test.cpp`,
  `serve/web/monitor.js`, `serve/test_model_api.py`, `tools/maya_quants.py`, `tools/ds4/pack.py`,
  `tools/intel_src_pass.py`, `tools/test_ds4_pack.py`, `tools/test_setup_ds1214_unsloth.py`.
- Trivial: `docs/MEMORY.md`.

## 6. Potential semantic regressions (clean merges that silently override Kestrel behavior)

1. **a2aa7061 default-on RDNA3 speedups + adaptive layout planner** — silently changes engine
   defaults and memory placement on our AMD path; would invalidate Phase 1–9 performance/parity
   evidence without any textual conflict.
2. `DS4_HELPER_GB=auto` / planner could re-size our validated helper pool — keep explicit sizing.
3. `tools/maya_quants.py` #1813 metadata fix lands next to our `DS4_DEFERRED_QUANTS` logic — manual
   merge to keep the 1214 EXL3 deferral.
4. Upstream Models-page rows for Maya-S/M must not resurrect the deferred EXL3 offering or override
   Kestrel deferral rows (`models.py`/`model_pull.py`/`monitor.js`).
5. P2P: upstream adds P2P startup verification/fallback (nemochonk #1852) and P2P pipeline graphs
   (ported work) — our P2P-disabled policy and device selection (R9700 primary / 8060S helper) must
   be re-asserted post-merge.
6. Branding: any auto-merged upstream string reintroducing "Maya" product voice (mitigated by
   publish audit-gate, but fix at source).

**Publication pipeline:** `~/Desktop/Code/kestrel-publication/publish.sh` is a deterministic
*incremental* replay (transplants each new private commit as a 3-way merge; `audit-gate.sh`
full-history scan). A new upstream merge commit on the private branch replays forward without
rewriting published history. Caveat (untested): merge-commit replay semantics of `publish.sh` should
be dry-run once before the release push.

## 7. Helper-buffer fix vs our Phase 9L-C failure

9L-C C1 failed exactly as upstream describes: warm-up sized the scratch at chunk 10, v1.2.19
`hp_ensure` refused growth, every real request errored "chunk size grew past 10" (6/6). `a2aa7061`
removes the refusal (pre-size to configured chunk + grow-with-drain) and would fix it — **but** the
fix is entangled in a 1,978-insertion commit that also flips default-on speedups, and
`DS4_HELPER_PROMPT` is an **opt-in flag Kestrel does not ship enabled**. Not release-blocking;
arrives with a full merge in 0.3.1.

## 8. Maya-XS download pin change

`789e7b60` is a 2-line manifest change (revision + file-1 sha256, size unchanged). It only affects
fresh installs; verified installations are untouched; it does not conflict with our download-recovery
work. Stale pin = fresh installs fetch the superseded file-1 artifact. **MUST include — cheapest
correctness fix in the range.**

## 9. Strategy comparison

| | **A — full v1.2.32 merge** | **B — selective backports** | **C — ship current candidate** |
|---|---|---|---|
| Conflicting files | 19 (16 content) | ~4 context-level (model_pull/maya.py/tests) | 0 |
| Semantic conflicts | high: default-on AMD speedups, layout planner, deferral rows, P2P policy | low: A3/A4 touch ds4 startup paths only | none |
| Engineering | 1–2 days conflict resolution + re-assert Kestrel policies | 5 small cherry-picks + context fixes | 0 |
| Regression risk | medium-high (engine binary + server defaults change) | low (startup-path engine changes + json/serve fixes) | low for us; fresh installs keep stale file-1 pin |
| CPU validation | full suite + parity harness + golden re-score | affected tests (`test_setup_ds4`, model_pull, server tests) | release tests as already run |
| Hardware validation | parity on both GPUs + perf regression + 2-slot smoke: **≥60–90 min, exceeds budget** | one cold start (self-check fallback) + one reserve-restart + short greedy parity spot-check: **~20–30 min** | 0–10 min smoke |
| Elapsed to release | 1.5–3 days | **hours** | hours |
| Maintenance | best — base converges | medium — 357-commit gap persists, widen carefully | worst — gap compounds into 0.3.1 |

Unsafe cherry-picks: `a2aa7061` (scratch fix bundled with default speedups + planner + `hp_by_dev`
refactor — cannot split without hand-editing the engine); `abb6d654`/`f52258c0`/`3305ce2e` sit on
v1.2.2x scheduling/server refactors and should be re-checked individually if wanted.

## 10–11. Recommendation and minimum plan

**Option B.** Backport, in order: `789e7b60` (pin json), `fbff62e5` (tool-name 400), `ccb009bd`
(loop guard), `996c971e` (ROCm self-check fallback), `c8c42859` (helper reserve-restart). Resolve
context in `maya.py`/`serve/*`; keep deferral rows and branding. Full v1.2.32 integration becomes the
first work item of 0.3.1 (Option A's maintenance cost only grows).

Validation (reuse Phase 1–9 evidence; engine numerics unchanged — A3/A4 are startup-path only):
1. CPU: `test_setup_ds4.py`, `test_model_api.py`, model_pull/deferral tests, golden-test suite as
   already scripted for release. (~offline)
2. Hardware, one session, **~20–30 min**: cold engine start on rig-01 verifying binary hash,
   self-check fallback log line, helper layout unchanged (explicit `DS4_HELPER_GB`, P2P off);
   force one reserve-shortfall restart to exercise A3; one greedy 2K prompt + one 2-slot smoke
   compared against existing Phase 9 baselines.
3. Optional research (NOT release-gating): `MAYA_DS4_DRAFT_MAX=2` 2-slot measurement.

## 12. Timeline

- Backports + context resolution: 1–2 h
- CPU validation: 1–2 h (parallel)
- Hardware session: 30–45 min budget, expect ~30 min
- RC build + publish dry-run + release: 1–2 h
→ **Release same day.** Option A would put release at 1.5–3 days; Option C saves nothing real because
the pin fix and the two ds4 startup fixes are worth shipping.

## Unresolved (time budget)

- Introducing commit for the v1.2.20 per-conversation-inputs fix not isolated (changelog-verified only).
- `publish.sh` merge-commit replay not dry-run.
- Whether `MAYA_DS4_DRAFT_MAX`/`id_slot` cherry-picks apply cleanly onto our base not tested.
- Upstream gfx1201 (R9700) ds4 coverage: none found in range — our R9700 numbers stay ours.
