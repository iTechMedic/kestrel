# Validation report pass 2 — Strix Halo 8060S + R9700 corrective implementation

Scope: independent re-verification of Neon's corrective work (the working tree at
`ae5eb3c5` + uncommitted changes, 421 diff lines over 9 files, plus
`tools/test_r9700_strix_regressions.py`). Methods: full working-tree diff review,
two read-only local-Qwen review agents (P2P teardown, DeviceGuard; ≤3 concurrent,
no paid/cloud roles), inline source verification against the engine's own parsers,
independent test runs, and a pristine-`ae5eb3c5` differential of the full Python
suite with the same host, Python and methodology as pass 1. No implementation file
was modified by this pass; only this report and
`docs/VALIDATION_ROCM_STRIX_R9700.md` were written.

**Disposition: CORRECTIONS REQUIRED** — two major findings (S1, S3), one moderate
(S2) and five minor/nit items below. The pass-1 fatal bugs (missing
`MAYA_DS4_HELPER_GB`/`MAYA_DS4_WARM_CAP_GB`, hardcoded helper id) are genuinely
fixed; the new defects are in the edges of the same fix and in artifacts pass 1's
revert list missed.

---

## 1. Independent correctness review

### 1.1 Helper env vs the engine's parser constraints — PASS (with edge defects S1/S2)

Every constraint `helper_parse` (`src/ds4/ds4_model.cu:16666-16721`) enforces, checked
against what `maya.py:10330-10363` now emits:

| Engine constraint | Emitted value | Verdict |
| --- | --- | --- |
| `DS4_HELPER` + `DS4_HELPER_GB` both or neither (`ds4_model.cu:16668-16683`) | always both inside the same `if apu_gb >= 1.0` block | PASS in-tree; edge defect S1 via stale env |
| `id` parses fully, `0 <= id < ndev` (`:16680-16681`; `ndev = cudaGetDeviceCount`, `:4042-4046`) | `str(helper_idx)`, position in `pc["gpus"]`, `< len(gpus) = visible count` | PASS (see 1.2) |
| `gb` parses fully, `0 < gb <= 1024` (`:16682`) | `str(int(...))` clamped `min(1024, max(1, ...))` | PASS: low end 1 > 0, high end exactly 1024 allowed |
| EXL3 pack needs `DS4_HELPER_EXL3=1` (`:16688-16691`) | set when `quant in DS4_EXL3` | PASS |
| `DS4_HELPER_SHARED` unset → helper removed from layer devices, `ids` must stay non-empty (`:16697-16709`) | not set; layout has ≥ 1 discrete beside the APU | PASS |
| `DS4_WARM_CAP_GB` present, parses fully, `wc >= 0.0` (`:16714-16720`) | `str(warm_gb)`, `warm_gb = min(14, max(0, int(apu_gb // 8)))`; `"0"` parses and `0 >= 0` | PASS |
| `DS4_HELPER_RECENT*` need `DS4_HELPER`, and GGUF-only (`:16670-16675`, `:16751-16754`) | never set | PASS |

Memory edge cases:
- **Low capacity**: `apu_gb < 1.0` → the whole `helper_env` block is skipped: no
  partial trio can be emitted in-tree (but see S1 for stale env). With `apu_gb`
  exactly 1.0: `warm=0`, `helper=1` → parser-accepted.
- **Driver-imposed limits**: `hy4_apu_gib` (`maya.py:11436-11446`) clamps to
  `amd_gpu_limit_gib()` (GTT + VRAM from sysfs, `maya.py:11411-11429`); the diff's
  APU-preferring rewrite returns the integrated node's cap (vram < 8 GiB and
  gtt > vram) when one exists, else the previous largest-card figure. All three
  consumers (`maya.py:11444`, `11461`, test `tools/test_setup_hy4.py:603`) are
  APU-only paths, so pure-discrete setups keep the old figure — no regression for
  existing configs. Static review; sysfs shapes verified on real hardware only (§3).
- **Fractional GiB**: `int(apu_gb)` truncates, `helper+warm <= apu_gb` holds for
  every `apu_gb >= 1` (verified algebraically across 1.0/127.6/1536 sweeps, and by
  the regression tests' budget assertions). Engine pool math is decimal
  (`gb * 1e9`, `ds4_model.cu:16758`) — conservative vs the binary derivation.
- **Maximum capacity**: `apu_gb = 1536` → `warm=14`, `helper=1024`; `gb <= 1024`
  boundary holds.

### 1.2 Helper index vs HIP-visible enumeration — PASS

`serve/server.py:2938` sets `HIP_VISIBLE_DEVICES` to the config's `"gpu"` list in
order; the engine's `ndev` is the visible count and its default layer ids are
`0..ndev-1` (`ds4_model.cu:4042-4046`), from which `helper_parse` erases the helper
id. `helper_idx = next(i for i, g in enumerate(pc["gpus"]) ...)` is the APU's
position in exactly that list, and `write_config_ds4` writes `"gpu"` from the same
`pc["gpus"]` order — so reordered devices (`[1,0]`), 3-GPU topologies and any
visibility mask applied by the launcher are consistent by construction. The engine
refuses a helper id outside `[0, ndev)` with a clear message, catching manual edits.
Reordered/3-GPU handling is covered by `test_helper_index_matches_apu_position_on_3gpu_and_reordered_topologies`.
`tp_keepable` (`maya.py:6470-6481`) compares old-vs-new `"gpu"` lists for the
stale-key pop — correct identity test, though see S1/S2 for what it pops.

### 1.3 Stale helper env survival — **S1 (major), S2 (moderate)**

**S1 (major) — leftover `MAYA_DS4_HELPER_GB` after migrating away from a helper
layout aborts engine start.**
- `maya.py:10364-10367` pops only the three *id* keys
  (`MAYA_/KESTREL_/DS4_HELPER`) when the GPU list changed; it never pops
  `*_DS4_HELPER_GB` or `*_DS4_WARM_CAP_GB`.
- Scenario: setup on R9700+8060S (writes `MAYA_DS4_HELPER_GB`/`WARM_CAP_GB`), then
  `./kestrel.sh --setup --gpu <R9700>` (single GPU). `helper_layout` false →
  `helper_env = {}`; the id is popped, the **GB survives** in `old_env`.
- Engine: `ds4_env("DS4_HELPER_GB") != nullptr`, `DS4_HELPER` null →
  `ds4_model.cu:16668-16683` "both or neither" branch → `err = "DS4_HELPER=<visible
  GPU, 0..ndev-1> and DS4_HELPER_GB=<its experts' pool, GB> go together"` → start
  aborts. (`KESTREL_`-prefixed leftovers alias in via `tools/maya_names.py`.)
- Also reachable when `helper_layout` is true but `apu_gb < 1.0` with the same GPUs
  (`same_gpus` true, nothing popped, old HELPER trio still drives the engine).
- Recommended fix: when `helper_env` is empty, pop every `*DS4_HELPER*` /
  `*DS4_WARM_CAP_GB` key from `old_env` (not just the id); when the topology
  changed (`not same_gpus`), pop the GB/WARM keys too. Add a regression test for
  the helper→single migration (none exists; see §2.3).

**S2 (moderate) — stale GB overrides the derived value on helper→helper topology
change.** `env = {**helper_env, **old_env, **parse_env(a.env)}`
(`maya.py:10368`) lets `old_env` win: a machine re-set-up with a *different* APU
(or after a `ttm.pages_limit` change) keeps the previously written, possibly
oversized `MAYA_DS4_HELPER_GB` instead of the new derivation — defeating the
capacity derivation this patch exists for (engine-side runtime checks remain).
Same fix as S1 (pop GB/WARM when `not same_gpus`) keeps user tuning only for the
same GPUs, matching the file's own `keep_args` philosophy.

### 1.4 P2P teardown synchronization — PASS (sound; two minor hardening notes)

Verified against live source by review agent + inline diff (all `src/core/glm_window.cu`):
- Sole caller of `free_p2p_buf` is `win_free()` (`:550`) from `fast_destroy()`
  (`glm_fast_path.cu:5458`), and `win_free` runs `win_crew_stop()` (`:519-520`)
  first, joining every `win_pipe_part` enqueuer (`:1692-1704`). Teardown-only;
  not reachable mid-request.
- The `[src][dst]` orientation is consistent at every site: alloc on the owner
  device (`:1767-1769`), receive `get_p2p_buf(prev->dev_, m->dev_)` with the peer
  read issued on **dst's** stream (`cudaMemcpyPeerAsync` `:1763`), send write on
  **src's** stream (`:1781`); `free_p2p_buf(dev)` frees the owner row and syncs
  each dst that read from it (`:107-115`) plus dev itself (`:118-119`) — exactly
  the two streams that can touch the buffer. No kernel ever takes `pbuf` as an
  argument. The previous code freed with **zero** synchronization; this closes it.
- **No deadlock**: the only `p2p_mu` takers are `free_p2p_buf` (`:103`) and
  `get_p2p_buf` (`:1727`); no GPU-completion path needs the mutex; the grow-path
  sync-under-lock (`:1731-1734`) is safe because the crew's `done`-counter ordering
  (`:2074-2076` vs `:1787`) guarantees synced work was already enqueued.
- Use-after-free: the raw pointer escapes the mutex scope before the enqueue
  (`:1727` → `:1763`/`:1781`), so safety rests on join-before-free, not on
  `p2p_mu`; correct in the current control flow.
- Minor notes for the next touch: (a) `cudaSetDevice(dst)` return unchecked
  (`:113`, `:1731`) — a failed switch makes the drain hit the wrong device while
  the free still proceeds (pointer-based `cudaFree` prevents a wrong-device free);
  check the return and `cudaGetLastError()`; (b) document the join-before-free
  invariant and the `done`-ordering at `:1731` so future edits don't break them.

### 1.5 DeviceGuard in `glm_model.cu` — PASS (correct; restoring `dev_` is right)

- Both guards (`step` `:2375-2378`, `forward_pipeline` `:2415-2418`) precede the
  first device switch in each function; every early return — `GM_CHECK`s in the
  split-chain loop, event creation, `hop_side_` malloc, `step_layers` failures,
  final logits copy — is inside guard scope. The only pre-guard failure returns
  (`step_issue` at `:2371`; the `stream_hop_` block at `:2395-2406`) leave the
  device at `dev_` themselves, so behavior is unchanged there.
- **Restoring `dev_`, not the caller's entry device, is correct**: the pre-diff
  success path already ended with `cudaSetDevice(dev_)` in both functions (rev
  `ae5eb3c5` `:2389`, `:2466`), the file's convention is "leave current == `dev_`"
  (`sample_token` `:1109/1112`, `reset` `:860`), and the single callers
  (`forward()` `:1034/1037`, which re-switches per tail at `:1042-1046`;
  `program/generate.cpp`, which treats `forward()` as self-contained) never rely
  on their entry device surviving. The guards strictly improve the error paths,
  which previously leaked a foreign current device.
- Residuals: **D1 (minor)** — the rewritten hop error path (`:2461-2468`) loses
  `GM_CHECK`'s call text + `cudaGetErrorString` and never calls
  `cudaGetLastError()`, so the failed call stays latched and will be misattributed
  by the next check (the file itself warns about latching at `:2317-2319`);
  capture the `cudaError_t` and append `cudaGetErrorString(e)`. **D3 (minor)** —
  `forward()` `:1042-1046` has the identical unrestored-on-error pattern the pass
  fixed elsewhere and was missed; add the same guard. **D2/D5 (nits,
  pre-existing)** — record-after-memcpy-success can orphan an H2D with a stale
  `ev_h2d_[slot]` if execution continued post-error (callers abort); the
  `ev_h2d_[0]`-only creation gate can leave `ev_h2d_[1]` null after a partial
  failure. Redundant explicit restores (`:2465/2469/2479`) are harmless.

### 1.6 Non-exact / unvalidated defaults — PASS in generated configs, **FAIL in shipped artifacts (S3)**

- `fused_on()` (`src/ds4/ds4_iq.cu:3051-3071`): default ON for gfx1151 only;
  `MAYA_DS4_PREFILL_FUSED=1` remains the documented opt-in for gfx1200/1201.
  `maya.py` `helper_env` contains no non-exact keys (asserted by tests).
  `maya.py` emits `--tp 1`/`--threads on` for the helper layout; correct per the
  engine's single-GPU-group requirement.
- **S3 (major)** — the shipped example and doc config still default-on
  `DS4_PROMPT_LIGHT=64` + `DS4_PROMPT_LIGHT_FILES=64`
  (`examples/kestrel-ds4-r9700-8060s.json:29`, `docs/KESTREL_LINUX_AMD.md:147`,
  table row `:176`). The engine annotates both **"Not bit for bit"**
  (`src/ds4/ds4_model.cu:7744`: "the helper's sums and the order they join the
  lead's differ"; `:7766-7767` for the FILES variant). Pass-1 requirement 4 was to
  revert *all* defaults not proven numerically exact; these were removed from
  `maya.py` but not from the artifacts users copy verbatim — a
  no-quality-sacrifice violation of the same class as the `RESIDENT_TOPK` line
  that was removed. Recommended fix: delete both keys from the JSON block, mention
  them in the existing opt-in callout (`docs/KESTREL_LINUX_AMD.md:151-155`), and
  extend `test_example_config_is_valid_json_without_lossy_or_unvalidated_defaults`
  to cover `PROMPT_LIGHT`.
- Minor doc drift: the settings table (`docs/KESTREL_LINUX_AMD.md:172`) still
  describes `DS4_INDEX_TC_GFX12=1` as if part of the block above, which no longer
  contains it; reword as opt-in like the callout does.

---

## 2. Regression testing

### 2.1 New tests — reviewed, sound, with the coverage gaps listed in 2.3
`tools/test_r9700_strix_regressions.py` (6 tests) genuinely exercises the fixed
code path (`write_config_ds4` end-to-end with patched hardware probes), asserts
the engine's real constraints (GB bounds, trio presence, driver-cap sum, `--tp 1`,
`--threads on`), and would fail on the pass-1 implementation. `test_hip_reserve_mib…`
and the example-JSON test are correct. No test was weakened; no assertion is a tautology.

### 2.2 Independent runs (this host, macOS, no ROCm)
- `python3 -m unittest tools.test_r9700_strix_regressions -v` → **6/6 OK**.
- Full suite differential vs pristine `ae5eb3c5` (detached worktree, same command
  `python3 -m unittest discover -s tools -p 'test_*.py' -v`):
  patched **1695 tests, 26F/10E/86s**; pristine **1689, 26F/10E/90s**.
  The normalized failing-test-ID sets are **identical** (36 → 36; the two textual
  diffs are the same `test_report_rocm_path_inside_and_outside_home` sub-tests
  parameterized by random tmpdir names). All 36 are the environmental
  classes documented in pass 1 (`/private/var` vs `/var` symlink resolution,
  missing `llama.cpp`/`jinja2`/`numpy` fixtures, runner-cwd conventions, a
  pre-existing `SyntaxError`-fixture test). **+6 tests = exactly the new file;
  zero regressions.** The 90→86 skip delta is four optional-fixture skips in
  untouched `test_qwen4moe_*` modules (they run *before* the new file in discover
  order; the differing cwd of the pristine worktree explains it — environmental).
- `git diff --check` → clean (exit 0). Working-tree diff inspected line-by-line:
  contains only the intended pass-1 + corrective hunks (`hip_reserve_mib`
  APU-only rule, `--tp`/`--threads` helper gating, `helper_env` block, stale-id
  pop, `amd_gpu_limit_gib` APU preference, `free_p2p_buf`/2D slot table, device
  guards + hop error-path rewrite, `fused_on` revert, gfx11/gfx12 guard
  normalization in `ds4_kernels.cu`/`ds4_pcie.cuh`, docs/example edits).
  No unrelated changes.

### 2.3 Missing regression coverage (recommend with the S1-S3 fixes)
1. Helper→single topology migration leaves no `*DS4_HELPER_GB` (catches S1).
2. Helper→helper with different GPUs: derived GB/WARM wins over stale (catches S2).
3. Example JSON: assert absence of `DS4_PROMPT_LIGHT*` (catches S3).
4. `apu_gb < 1.0` skip path (no trio emitted, no stale trio surviving).
5. `amd_gpu_limit_gib` sysfs rewrite is untested — needs an injectable sysfs root
   (current signature reads a hardcoded `/sys/class/drm` path; a small
   directory-parameter seam would make the APU-preference logic testable).
6. C++ side (P2P teardown, DeviceGuard): no host-runnable unit test exists; the
   existing `hip_glm_handoff`/`hip_handoff` ctest set plus the §6 teardown cycles
   in `docs/VALIDATION_ROCM_STRIX_R9700.md` are the only coverage — keep them on
   the hardware go/no-go.

---

## 3. Hardware validation readiness

`docs/VALIDATION_ROCM_STRIX_R9700.md` was **updated** this pass (allowed: it is a
validation artifact, not implementation) where the corrective work changed
expectations:
- §3 now checks the helper env as derived (hardware-dependent GB/WARM pair with a
  worked formula, engine acceptance, `n+m <=` driver cap), the helper **index**
  against `"gpu"` order on both enumerations, a scripted ban of
  `RESIDENT_TOPK`/`INDEX_TC_GFX12`/`PROMPT_LIGHT` in config *and* example, and a
  new helper→single topology-change step that reproduces S1 (record its result on
  hardware).
- §4: fused prefill on gfx1201 is opt-in — the plain golden `--check` (FP16
  default) must be bit-identical A vs B; the `MAYA_DS4_PREFILL_FUSED=1` A/B moved
  to a clearly-marked non-default experiment.
- §5/§6/§7: prompt/cold-load expectations retargeted to the FP16 default,
  `DS4_PROMPT_LIGHT` demoted to an explicit opt-in row, P2P teardown-cycle checks
  extended (teardown hang / `dmesg` amdgpu reset / `MAYA_GLM_P2P=1` split-window
  stop-in-flight), and the go/no-go table extended to match.
- Coverage confirmed against the required areas: HIP compilation (§1), startup
  (§3), multi-GPU operation (§2 dual-GPU ctest, §6), numerical parity (§2 parity
  suite + §4 golden tokens + dspark accept-rate watch), P2P transfers (§2 handoff
  set, §6 teardown), memory consumption (§5 per-GPU VRAM + APU pool sampling),
  prompt processing and generation performance (§5 before/after benchmarks).

**Static-review conclusions (established by this pass):** parser-constraint
conformance of the emitted trio, enumeration consistency, P2P teardown ordering,
guard coverage of all early returns, zero Python regressions, clean whitespace.
**Require physical ROCm hardware (unverifiable here, claim NOTHING until run):**
HIP compilation of the guard changes, on-device parity/bit-identity, P2P runtime
behavior (drain correctness, no teardown hang/deadlock under ROCm), golden-token
identity A vs B, all tok/s / memory / OCuLink figures, and S1's reproduction on
the real setup path.

---

## 4. Findings register

| ID | Severity | File:line | Evidence | Recommended action |
| --- | --- | --- | --- | --- |
| S1 | **major** | `maya.py:10364-10367`; engine `src/ds4/ds4_model.cu:16668-16683` | Helper→single re-setup pops only the HELPER *id*; `MAYA_DS4_HELPER_GB` survives → engine start aborts ("go together" error) | Pop all `*DS4_HELPER*` + `*DS4_WARM_CAP_GB` keys from `old_env` when `helper_env` is empty; pop GB/WARM when `not same_gpus`; regression test 2.3-1 |
| S2 | moderate | `maya.py:10368` | Merge order `{**helper_env, **old_env}` → stale GB/WARM override the new derivation on helper→helper GPU changes | Same fix as S1; regression test 2.3-2 |
| S3 | **major** | `examples/kestrel-ds4-r9700-8060s.json:29`; `docs/KESTREL_LINUX_AMD.md:147,176`; engine annotation `src/ds4/ds4_model.cu:7744,7766-7767` | `DS4_PROMPT_LIGHT=64`/`_FILES=64` still default-on in shipped artifacts; engine states "Not bit for bit" | Remove from both JSON blocks; extend the opt-in callout; extend the example test (2.3-3) |
| D1 | minor | `src/core/glm_model.cu:2461-2468` | Rewritten hop error path loses `GM_CHECK`'s call text + error string and leaves the CUDA error latched | Capture `cudaError_t` from both calls; append `cudaGetErrorString(e)` |
| D3 | minor | `src/core/glm_model.cu:1042-1046` | `forward()` tail-logits path: same unrestored-device-on-error pattern the pass fixed elsewhere | Add the identical `DeviceGuard` |
| P1 | minor | `src/core/glm_window.cu:113,1731` | Unchecked `cudaSetDevice(dst)` before the drain sync → wrong-device sync on failure (free still safe) | Check rc + `cudaGetLastError()`, skip/flag the dst |
| P2 | minor (latent) | `src/core/glm_window.cu:1727→1763/1781` | Slot pointer escapes `p2p_mu` before enqueue; correctness rests on join-before-free | Document the invariant (comment) or gate frees on a crew-active flag |
| D2/D5/P3 | nit | `glm_model.cu:2419-2427/~2452`; `glm_window.cu:1731-1734` + serial `win_*` early returns | Pre-existing: partial `ev_h2d_` creation gate; orphan-H2D-after-error; sync-under-lock ordering invariant undocumented | Optional cleanups; not pass-2 blockers |
| Docs | minor | `docs/KESTREL_LINUX_AMD.md:172` | Table still presents `DS4_INDEX_TC_GFX12=1` as part of the block above | Reword as opt-in (the callout at `:151-155` already does) |

Fixed and confirmed this pass: BUG A (trio emitted, derived from capacity + driver
limit), BUG B (topology-aware helper index + stale-id pop), P2P teardown drain
(strictly better than HEAD's unsynchronized free), device-context guards (all
early returns covered, contract preserved), fused-prefill gfx1201 default reverted
to opt-in, `RESIDENT_TOPK`/`DS4_INDEX_TC_GFX12` removed from generated configs,
example and docs, 6 green regression tests, no Python regressions vs pristine.

## 5. Disposition

**CORRECTIONS REQUIRED.** Blockers for hardware hand-off: S1 and S3 (S2 folds into
S1's fix; D1/D3/P1/P2 are small, same-touch cleanups). After the fixes: rerun
`tools.test_r9700_strix_regressions` + the full-suite differential, then proceed
to `docs/VALIDATION_ROCM_STRIX_R9700.md` on the Strix Halo + R9700 PC. No
performance improvement or numerical equivalence is claimed by this report; every
such claim remains gated on the §4/§5 hardware measurements.
