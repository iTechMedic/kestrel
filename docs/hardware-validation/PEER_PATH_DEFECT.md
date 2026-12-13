# H1 — `MAYA_GLM_P2P=1` silently corrupts generation on the pipelined split window

**Severity: blocker for the peer feature. Quality-breaking and silent.** Found on physical hardware
(rig-01: Strix Halo 8060S `gfx1151` + Radeon AI PRO R9700 `gfx1201`, OCuLink PCIe 4.0 x4).
**Pre-existing: the pristine baseline `ae5eb3c5` fails identically** (see “It is not an MTP
interaction”), so this is not a regression introduced by the corrected tree — but the corrected
tree's transport work lives exactly here and cannot be called validated by it.

## What was run

GLM pack `maya-glm-s24-f16ee4ba50d8`, split `MAYA_GLM_SPLIT=24` (24 layers on the R9700, 25 on the
8060S), `--dflash GLM-5.3-Flash-DFlash2-Q4_K_M.gguf` (sha256 `f4158ffb…017c`),
`MAYA_GLM_WIN_PIPE=1`, `MAYA_GLM_MTP_DECODE=1`, temp 0, seed 13, 64 new tokens, eight distinct
1 024-token prompts. Binary `~/khval/hip-B/maya` (tree B = the corrected working tree). Peer API
calls counted with an `LD_PRELOAD` interposer (`tools/hardware-validation/p2p-shim.c` equivalent).

| arm | `MAYA_GLM_P2P` | peer calls observed | output |
| --- | --- | --- | --- |
| `df0` | 0 | `canAccessPeer=0/0 enablePeer=0(ok=0)` | coherent, 8/8: *“It looks like you’ve pasted a README (or a draft of one)”*, *“This looks like the tail end of a README (it starts mid-…”* |
| `df1` | 1 | `canAccessPeer=1/1 enablePeer=1(ok=1,fail=0)` | **garbage**: `']]]]…'`, `' models models models …'`, `'the the the'` |
| `df1r` (repeat) | 1 | same | **garbage**, and different again — 1/8 answer hashes match `df1` |
| `dfs` (20-request stress) | 1 | same | **garbage**, incl. cross-prompt content: `' question question …'`, `'… ug ug …'`, `' HIP HIP HIP …setupsetup'`, `' port project  port port   HIP HIP HIP project '` |
| `dfc` (3 teardown cycles) | 1 | same | **garbage**, repeating: cycle 1 req 0 = `e5f68092e2…` = `df1r` req 0; cycle 2 req 0 = `9b384f272e…` = `df1` req 0 |

## Why this points at the peer hop and nothing else

* Same binary, same model, same prompts, same seed, same split: the **only** difference between
  coherent and corrupt is `MAYA_GLM_P2P`.
* The pipelined window itself is healthy: with the flag off, the same pipelined path answers
  correctly and reproducibly (the staged twin of every corrupt arm is coherent).
* The peer transport really engaged, so this is not an inert-flag artefact: `hipDeviceCanAccessPeer`
  answered 1/1 and `hipDeviceEnablePeerAccess` succeeded once, per the interposer.
* The corruption is not random memory damage: tokens stay in-vocabulary, whole answers repeat across
  runs in a small set, and content from *other* prompts bleeds through. That is the signature of a
  consumer reading a hop buffer that holds somebody else's state, not of a bad allocation or a
  corrupted weight.
* Nothing reports it: no engine error line, no HIP error, zero `amdgpu` entries in the kernel
  journal, throughput looks normal (7–8 tok/s, ~10 tok/s on short prompts).

## Where to look

Peer branch of the split's pipelined window:

* `src/core/glm_window.cu:1772-1795` — producer: `enable_peer_cached()`,
  `p2p_slots.acquire()`, `W.hop_tr[sl] = {pbuf, m->dev_}`, then the D2D copy into the producer's own
  device buffer and `cudaEventRecord(W.ev_tok[sl], F->cs)`.
* `src/core/glm_window.cu:1740-1760` — consumer: waits `prev->fast_->win.ev_tok[sl]`, then
  `cudaMemcpyPeerAsync(m->state_, m->dev_, tr.p2p_buf + sl * hcE, tr.src_dev, …)`.
* `include/maya/core/glm_p2p_slots.hpp` — the slot pool, including the quarantine path that keeps a
  buffer alive when device selection or synchronisation fails.

Host-side publication of the decision is **not** the suspect: `hop_tr[32] = {}` is zero-initialised
(`src/core/glm_fast_state.hpp:1015`), the producer publishes before recording the event, and the
consumer's worker thread is gated by `before->done.load(acquire)` against the producer's
`done.store(t + 1, release)` (`src/core/glm_window.cu:2082-2091`), so the read happens after the
write.

Remaining hypotheses, in order:

1. **Slot lifetime on the peer branch.** `hop_h` uses a host ring with an explicit wait (the engine
   prints `ring wait …` for it); the peer branch hands a device slot to another device's stream, and
   nothing here appears to wait for the *consumer's* peer copy to retire before the producer reuses
   `sl` 32 tokens later. With 32 slots and 64-token windows that is reachable at exactly the
   repetition period seen.
2. **Direction of peer enablement.** `enable_peer_cached()` caches a per-pair answer; if it enables
   access in one direction only, a copy issued from the other device can be enqueued without error
   while reading the wrong address space.
3. **Quarantine interaction** — a slot quarantined after a failed `set_device`/`device_sync` is
   deliberately never reused; if the consumer still holds the older `hop_tr[sl]` value, it would read
   the previous occupant.

Reproducing with a slot trace plus `HIP_LAUNCH_BLOCKING=1` distinguishes (1) from (2) quickly.

### Ruled out by static review of the actual code

* **Buffer sizing.** `sl = W.bank * kPipeMax + t` with `bank ^= 1` per window, `kPipeMax = 16`,
  `kPipeSlots = 2 * kPipeMax = 32` (`include/maya/core/glm_model.hpp:1111-1112`), and the peer buffer
  allocated as `kPipeSlots * hcE * sizeof(float)` — the index cannot pass the allocation.
* **Peer direction.** `enable_peer_cached(dst_dev, src_dev)` does `cudaSetDevice(dst_dev)` then
  `cudaDeviceEnablePeerAccess(src_dev)` (`src/core/glm_window.cu:130-152`) — the consumer enables
  access to the producer's memory, which is the direction the copy needs, and the table's own comment
  (`:96-102`) states the intended ownership: allocated on `src_dev`, written on `src_dev`'s stream,
  read by `dst_dev`'s peer copy.
* **Decision publication.** covered above (release/acquire + zero-init).

So the defect is in the device-side lifetime of the slot, or in what the peer copy actually delivers
on this driver — not in the bookkeeping the patch introduced.

### Measurements that separate the remaining hypotheses

1. `HIP_LAUNCH_BLOCKING=1` on the corrupt arm: serialising the copies makes an overwrite race
   disappear and a wrong-bytes defect stay.
2. Reverse the split (8060S as lead, R9700 second) with the flag on: if the garbage follows the
   consumer being the APU rather than following the peer branch, the read path on the unified-memory
   side is implicated.
3. Shrink the verify window to one draft token: slot reuse per bank then only happens every other
   window, so a lifetime bug narrows sharply while a wrong-bytes bug is unaffected.
4. Instrument the hop with the 4 MB pattern check described below — that is the fix's self-test, and
   running it once per window turns the hypothesis into a measurement per copy.

### A guard the engine already has elsewhere

The engine already knows how to catch this class of failure: `MAYA_GLM_DUAL_PREFILL` runs a start-up
check that "peer copies arrive intact (a 4 MB pattern each way)" and keeps the feature off on a
machine that reports peer access but delivers wrong bytes (`docs/SETTINGS.md`). The window hop has no
equivalent, which is why H1 is silent. Whatever the root cause turns out to be, the same idea belongs
on `win_pipe_part`: verify the hop once at start-up, and ideally carry a checksum of the `hcE` floats
with each slot and compare it on arrival in debug builds.

## Consequences for this validation

* `MAYA_GLM_P2P=1` is **not usable** on this rig and must not be presented as validated. The default
  remains off (`docs/SETTINGS.md`), so shipped configurations are unaffected.
* Every statement of the form “the peer transport produced the same answers” is restricted to the
  MTP / batched-window path, where the peer branch is never entered at all — see the correction in
  `NUMERICAL_PARITY.md`.
* The two-GPU split with the staged hop — the configuration users actually run — is numerically
  correct and reproducible: 8/8 identical between the pristine baseline `ae5eb3c5` and the patched
  tree, and 8/8 identical across the two staging arms.
* Fix ownership: the patch's transport-decision change verifies clean (host-side ordering, sizing,
  peer direction), and the baseline fails the same way, so this is an upstream defect in the window
  hop that the patch left in place. What is left is the device-side lifetime of the buffer the
  decision names, plus a missing self-test that would have caught it. Report upstream with this file
  as the reproducer.

## Confirmed without the interposer (2026-12-12)

The one objection left against everything above was that the `LD_PRELOAD` interposer that made the corruption
visible could be what caused it. It is not. `tools/hardware-validation/khv-h1noshim.sh` runs the same six prompts on
the same binary with `MAYA_GLM_P2P=1` and **no shim at all**:

| arm | shim | starts | incoherent answers | answer hashes |
| --- | --- | --- | --- | --- |
| `noshim1` | none | 1 | 12 of 16 | `0-8,12,14,15` coherent |
| `noshim2` | none | 2 | 16 of 16 | differs from `noshim1` on 15 of 16 |
| `shim` | `khv-peer-path-shim.so` | 1 | 12 of 16 | **identical to `noshim1` on 16 of 16** |

The garbage is the same either way (`]]]]]]]]`, `------`, `01032da0aa7a`: the same signatures recorded in the first
night's run, `run-df1r` and `run-dfq2`), it is reproducible start to start without any instrumentation, and removing
the shim changes nothing but the log line. The peer hop corrupts greedy generation on its own; the shim only reads
the pointer that is already wrong.

## It is not an MTP interaction, and the baseline has it too

The first batch left `MAYA_GLM_MTP_DECODE=1` next to `--dflash`. Re-run with the configuration
`maya.py` actually ships for a drafter (`MAYA_GLM_MTP_DECODE=0`), on the ROCm 10.1 binaries, same
pack, prompts, seed and sampling — `tools/hardware-validation/khv-df2.sh`:

| arm | tree | window | transport | median decode | answers |
| --- | --- | --- | --- | --- | --- |
| `dfq0` | B | batched | staged hop | 8.02 tok/s | coherent: *“This looks like a README for **Kestrel**, a local LLM inference…”* |
| `dfq1` | B | pipelined | staged hop | 8.21 tok/s | coherent, 8/8 sensible |
| `dfq2` | B | pipelined | **peer hop** | 7.70 tok/s | **garbage**, one request answered the empty string (`e3b0c44298fc…`) |
| `dfq2r` | B | pipelined | **peer hop** | 7.79 tok/s | **garbage**, 1/8 answer hashes match `dfq2` |
| `dfA2` | **A, pristine `ae5eb3c5`** | pipelined | **peer hop** | 7.55 tok/s | **garbage**, 3/8 match `dfq2`; the first three requests are byte-identical to `dfq2` (`ceafa9b6a368…`, `5a85c86f7cdc…`, `01032da0aa7a…`) |

Three conclusions:

1. **The peer hop is the fault**, not MTP speculation stacked on a DFlash drafter — the shipped
   combination corrupts output exactly the same way.
2. **The defect predates this patch.** The pristine baseline produces the same corruption, including
   the identical corrupted strings for the first requests. So the patch did not break the peer hop;
   it failed to make it correct, which is what its transport-decision change was for.
3. **The peer hop is not faster here either**: 7.70 / 7.79 tok/s against 8.21 tok/s staged on the
   same pipelined window (−5 %), with the two staging arms and two peer arms spread by less than the
   A-vs-B gap. The ~10 % per-copy saving measured standalone (`PERFORMANCE_RESULTS.md` §1) does not
   reach end-to-end decode in this configuration.

Two side observations, both pre-existing and both harmless once the transport is fixed:

* `dfq0` (batched) and `dfq1` (pipelined), both staged, are coherent but **not identical** to each
  other (0/8 hashes). The two window pipelines are not bit-identical, so a parity test must compare
  peer against staged **at the same window mode**; comparing stage 4 with stage 5 would look like a
  regression when it is arithmetic order.
* The corrupt arms are deterministic for the first requests of a process and diverge later — a timing
  dependent race over a small set of slots, consistent with the lifetime hypothesis.
