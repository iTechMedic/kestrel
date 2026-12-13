# Final focused validation — P2P teardown, unified transport, EXL3_WMMA_GFX12 opt-in

Independent review by local Qwen (no paid/cloud models, no subagent fan-out beyond local inference).
Baseline: `ae5eb3c5`. Host: macOS arm64, no ROCm/CUDA toolchain — no GPU code was compiled or executed.
Scope: the three Codex corrections only (`docs/VALIDATION_REPORT_CODEX_FINAL.md` blockers 1–3).
No implementation file was modified; no commit or push. Working tree after this pass is identical to
the tree before it (`git status --short` unchanged).

## 1. Commands run (host, evidence)

| # | Command | Result |
| --- | --- | --- |
| 1 | `c++ -std=c++17 -Wall -Wextra -Werror -I include tests/glm_p2p_slots_test.cpp` | exit 0, zero warnings |
| 2 | run of that binary | `glm_p2p_slots_test: all 7 tests passed`, exit 0 |
| 3 | `python3 -m unittest tools.test_r9700_strix_regressions -v` | `Ran 10 tests ... OK` |
| 4 | `git diff --check` / `git diff --check ae5eb3c5` | exit 0 / exit 0 |
| 5 | throwaway harness (`/tmp/vfy_slots.cpp`, same header, deleted after use) | `independent checks passed: alloc=2 free=1 live=1 sync=4`, exit 0 |

Harness #5 checked properties the shipped tests do not: 200 acquire/free cycles with permanently failing
`cudaDeviceSynchronize` produce **exactly one** allocation and **zero** frees; 50 repeated `free_owned`
calls on a quarantined table issue **zero** `cudaFree`; `acquire` with failing `set_device` allocates
nothing; empty-aggregate init of `PipeSlotTransport` yields `p2p_buf == nullptr, src_dev == -1`
(scalar and inside a `[4] = {}` array).

## 2. Item-by-item verdicts

### 2.1 Failed device selection or sync cannot free an unsafe allocation — CORRECT

`include/maya/core/glm_p2p_slots.hpp`:
`sync_device()` (:200-215) requires `set_device(dev) == 0` **and** `device_sync() == 0`; either failure
reports and returns false. Every free path is gated on it:
- `free_owned()` (:110-171): step 1 drains each non-quarantined `dst` (:139-148), step 2 drains `src`
  **once before any free** (:151-160) and quarantines all owned slots on failure, step 3 frees only
  slots with `dst_drained[dst] == true` and not quarantined (:163-176). A failed `free_dev` quarantines
  and retains the pointer (:169-175) instead of clearing bookkeeping.
- `acquire()` grow path (:67-71 → `drain_and_free_locked` :218-238) drains `dst` then `src` before
  freeing; any failure quarantines and returns `nullptr` (host staging), never a freed pointer.
- Call-site invariant holds: `free_p2p_buf(dev_)` (`src/core/glm_window.cu:550`) is the last statement of
  `win_free()`, which opens with `win_crew_stop()` (:519-520) joining every worker; `win_free()` is
  reached from `Glm5Model::fast_destroy()` (`src/core/glm_fast_path.cu:5458`) after `cudaSetDevice(dev_)`.

No path frees a buffer whose peer readers were not proven quiescent. Confirmed by inspection and by
harness checks #2/#3 (failing sync → 0 frees).

### 2.2 Quarantined slots are not reused; failures do not accumulate memory — CORRECT

`acquire()` returns `nullptr` before any device work when `slot.quarantined` (:57), so a quarantined
`[src][dst]` pair falls back to pinned host staging for the process lifetime and never allocates again.
`free_owned()` early-returns when no non-quarantined buffer exists (:117-124) and skips quarantined slots
in every later loop, so repeated teardown cannot double-free (harness: 50 calls → 0 frees).
Retention is bounded: one buffer per `(src,dst)` pair, table capped at `kMaxDevs = 16` pairs/side, and
in this topology only the lead↔helper pair is ever allocated. 200 failing cycles → 1 allocation total
(harness). This is a deliberate leak-instead-of-corruption tradeoff; see finding F1 for the operator-facing
consequence.

### 2.3 Producer and consumer share one transport decision — CORRECT

`src/core/glm_window.cu:1773-1792` (producer, part with `split_next_`): the **only** `acquire()` call site.
`W.hop_tr[sl] = {pbuf, pbuf != nullptr ? m->dev_ : -1}` is written unconditionally at :1776 — including
`pbuf == nullptr` — before the D2D/H2D copy and before `cudaEventRecord(W.ev_tok[sl], F->cs)` (:1791).
Both post-publish copy failures reset `hop_tr[sl] = {}` (:1781, :1792) before returning false.

`src/core/glm_window.cu:1740-1756` (consumer): waits `prev->fast_->win.ev_tok[sl]`, then reads
`const PipeSlotTransport tr = prev->fast_->win.hop_tr[sl]` and branches **only** on `tr.p2p_buf !=
nullptr`. No consumer-side allocation exists: the old `get_p2p_buf` lambda is gone (`grep` finds zero
references in `src/`). Therefore an allocation or grow failure on the producer cannot be "undone" by a
later successful allocation on the consumer — the exact Codex blocker 2 race is closed.

- Allocation failure → `hop_tr[sl] = {nullptr, -1}` → consumer reads `hop_h` (which the producer filled).
- Slot reuse / repeated transfers: `sl = W.bank * kPipeMax + t` (`kPipeMax = 16`, `kPipeSlots = 32`,
  `include/maya/core/glm_model.hpp:1111-1112`); `W.bank ^= 1` per window (:1994) and every publish
  overwrites `hop_tr[sl]`, so no stale entry survives a publish. `hop_tr[32]` exactly covers
  `bank ∈ {0,1} × t ∈ [0,16)`.
- Interrupted / error requests: `crew_->failed` short-circuits `win_pipe_part` (:2082-2088), teardown
  goes through `win_crew_stop()` first, and `win_free()` ends with `W = FastState::Win{}` (:543) which
  value-initialises `hop_tr` to `{nullptr, -1}` (host staging, never a dangling pointer read).
- The batched (non-pipelined) crossover at :1500-1518 decides P2P-vs-host **once** per boundary inside a
  single statement (`if (enable_peer_cached(...)) { peer copy } else { hop_h copy }`), so it cannot
  diverge between the two devices either.

### 2.4 Transport metadata lifetime and memory ordering — CORRECT

Producer write of `hop_tr[sl]` is program-order-before `wk->done.store(t + 1, std::memory_order_release)`
(`src/core/glm_window.cu:2088`); the consumer worker spins on
`before->done.load(std::memory_order_acquire) <= t` (:2082) where `before` is exactly the worker of part
`k-1`, i.e. the model boundary producer (`before = crew_->w[k-1]`, :2052). Worker `k` maps to the model at
chain position `k` (`:2027-2031`, `:1711-1714`), so the release/acquire pair links the publishing thread
to the reading thread — a valid happens-before edge for the plain (non-atomic) `PipeSlotTransport`.
Serial mode (`MAYA_GLM_WIN_THREADS=0`, `crew_on == false` at :1983) runs parts on one thread, giving the
same ordering trivially.

Lifetime: `hop_tr` lives in `FastState::Win`, reset by `W = FastState::Win{}` in `win_alloc` (:277-291,
which preserves `ev_tok`/`ev_pick`/`bank`/… but not `hop_tr`) and in `win_free` (:543). Every `win_alloc`
call site (`:492`, `:1409`, `:1987`) runs in the per-model setup loop **before** the crew threads are
created (`:2038+`), so a realloc can never zero `hop_tr` while parts are in flight. Empty-aggregate
init uses the NSDMIs, so a reset entry means host staging with `src_dev == -1`, not device 0 (verified by
harness #4 — this is the property that makes `hop_tr[32] = {}` safe).

### 2.5 Test quality of the seven C++ tests — ADEQUATE for the extracted logic, not the wiring

The tests inject real engine failure modes (failed `cudaSetDevice`, failed `cudaDeviceSynchronize` on dst
and on the owner, failed `cudaFree`, failed grow-drain) and assert the engine-relevant consequences
(buffer not freed, slot quarantined, slot not reused, host-staging transport, exact payload delivered,
recovery on the next slot). Test 6 exercises the grow path, which is the only in-service free path. Test 7
reproduces the Codex blocker-2 sequence (producer `malloc` fails, consumer must still read `hop_h`, next
slot recovers to peer) rather than a tautology.

Limitation (finding F2): zero references to `win_pipe_part`/`cudaEventRecord` in
`tests/glm_p2p_slots_test.cpp` — the `glm_window.cu` call sites, event ordering and `hop_h`/arena sizing
are covered by static review here, not by a runnable test; they need ROCm.

### 2.6 EXL3_WMMA_GFX12 opt-in and absent from generated defaults — CORRECT

- `grep EXL3_WMMA_GFX12 maya.py` → no match (only `helper_env["EXL3_WMMA"] = "1"` at `maya.py:10361`,
  set for EXL3 quants).
- Retaining `EXL3_WMMA=1` does **not** change gfx1201 numerics: `wmma_now()`
  (`src/kernels/cuda/exl3.cu:4188-4206`) selects WMMA on HIP for `gfx11*` unconditionally, for `gfx950`
  only with `EXL3_WMMA_GFX950`, and for `gfx12*` **only** when `EXL3_WMMA_GFX12` is set non-zero
  (:4197-4198, :4202-4204). A gfx1201 lead stays on the portable path with the shipped default.
- `examples/kestrel-ds4-r9700-8060s.json` and the JSON block in `docs/KESTREL_LINUX_AMD.md` contain no
  `EXL3_WMMA_GFX12`; the remaining doc mentions are prose/table rows explicitly marked
  *(opt-in, not in the block above)* (`docs/KESTREL_LINUX_AMD.md:154,174-175`, `examples/README.md:78-81`),
  and they state the accuracy reason (different accumulator grouping/rounding).
- Python tests assert absence in generated and example configs plus that an explicit
  `--env EXL3_WMMA_GFX12=1` opt-in is still honoured.

## 3. Findings

| ID | Severity | Blocking | Location | Evidence / recommendation |
| --- | --- | --- | --- | --- |
| F1 | S4 (doc) | no | `docs/VALIDATION_ROCM_STRIX_R9700.md:219-225` | §6 tells the operator "teardown must not leak — VRAM returns to baseline each cycle", but the corrected design *intentionally* retains one slot buffer per quarantined `[src][dst]` pair when a drain errors (`glm_p2p_slots.hpp:169-175, 231-236`). A residual of ~`kPipeSlots × hc × n_embd × 4 B` per pair with a `glm_window: p2p <op> failed` log line is now the expected fail-closed outcome, not a leak regression. Add one sentence so a safe quarantine is not filed as a defect on hardware. |
| F2 | S5 (coverage) | no | `tests/glm_p2p_slots_test.cpp` | Tests cover `P2pSlotTable` in isolation; the `glm_window.cu` wiring (publish-before-record, `hop_h` sizing, event reuse across banks, teardown order) is only statically reviewed. Cover it on the ROCm host with the `MAYA_GLM_P2P=0` vs `=1` parity and stop-mid-window steps already in §6; optionally a debug knob to force `cudaDeviceSynchronize` failure at teardown to observe quarantine in vivo. Fold harness checks #2–#4 (allocation accounting under repeated failure, `free_owned` idempotence, `PipeSlotTransport{}` defaults) into the shipped test. |
| F3 | theoretical, pre-existing | no | `src/core/glm_window.cu:1776-1779` vs `:1745` | Writes into slot `sl` are enqueued on the producer's stream; the *previous* peer read of the same slot was enqueued on the consumer's stream, with no cross-device event ordering the new write after it. Mitigations: bank alternation per window (`:1994`), each window settling every part's stream before returning, and `needed_p2p_bytes = kPipeSlots × hcE × 4` being geometry-constant so the grow path never runs in service. Unchanged by this diff; keep it under the §6 soak (soak + `dmesg` watch). |
| F4 | theoretical, pre-existing | no | `src/core/glm_window.cu:519-550` | `win_free()` destroys this model's `ev_tok[]` and frees this model-owned slots, while another split member's `Win` can still hold `hop_tr`/`ev_tok` values pointing at them. Only reachable if one member of a live split is torn down while another still runs windows; not introduced here. Verify under the §6 repeated start/stop and SIGINT-mid-request steps. |

No correctness blocker found in the three corrections. Items F3/F4 are ordering/teardown uncertainties that
only physical ROCm execution can settle, consistent with the documented procedure.

## 4. Deferred to physical hardware (unchanged procedure)

1. Dual-arch HIP build `gfx1151;gfx1201` + full `ctest` GPU set, including `glm_p2p_slots_test`
   (`CMakeLists.txt:2053-2056`, registered, not runnable on this host).
2. GLM split-window with `MAYA_GLM_P2P=1`: bit-identical output vs `=0` (host staging), zero
   `glm_window: p2p ... failed` lines, no `amdgpu` reset/teardown hang over 3 start/stop cycles, and a stop
   while a window is in flight (§6).
3. Repeated teardown VRAM-return check, interpreted per F1 (intentional quarantine residual vs true leak).
4. DS4 helper layout startup with derived `MAYA_DS4_HELPER`/`HELPER_GB`/`WARM_CAP_GB`, `3072 MiB` reserve,
   env clean of `EXL3_WMMA_GFX12` / `DS4_INDEX_TC_GFX12` / `DS4_PROMPT_LIGHT*` / `RESIDENT_TOPK` (§5), then
   golden-token parity A/B against `ae5eb3c5` before any performance measurement.
5. No numerical-equivalence or throughput claim is made here; none is supportable without these runs.

## 5. Disposition

**READY FOR HARDWARE VALIDATION**

No further host-side static work is warranted on these three corrections; F1 is a one-sentence doc fix and
F2–F4 are hardware-procedure items.
