# [DRAFT, NOT FILED] `MAYA_GLM_P2P=1` silently corrupts generations on the AMD split window

Filed-against: `mw00/project-maya` v1.2.12 code (measured) — the hop source is byte-identical in
`upstream/main` @ `7feea0ab` (v1.2.14), so it is still reachable.
Hardware: AMD Strix Halo 128 GB (Radeon 8060S, `gfx1151`) + Radeon AI PRO R9700 32 GB (`gfx1201`) over
OCuLink PCIe 4.0 x4. ROCm 7.2 (distro) and `/opt/rocm-10.1`, `CMAKE_HIP_ARCHITECTURES=gfx1151;gfx1201`.
Class: silent wrong output. No error, no HIP failure, no kernel fault, no `amdgpu` journal entry.

## Summary

Across a two-GPU GLM layer split, `MAYA_GLM_P2P=1` (opt-in direct GPU-to-GPU window hop) produces
incoherent greedy generations. The peer transport provably engages. The staged transport — the same
binary, same model, same prompts, same split, flag off — answers coherently. The only difference
between the coherent and incoherent arms is that one environment variable.

## Reproduce

```sh
bash repro/h1-peer-hop.sh          # TREE=<build root> PACK=<glm pack> DRAFT=<dflash2 .gguf>
```

Both arms use the shipped drafter configuration (`MAYA_GLM_MTP_DECODE=0` in the report's second batch,
`=1` in the first — H1 appears with both), `MAYA_GLM_SPLIT=24`, `MAYA_GLM_WIN_PIPE=1`,
`temperature=0`, `max_tokens=64`, eight distinct 1 024-token prompts, one engine process per arm.

## Observed (v1.2.12 binary)

The `df0`/`df1`/`df1r` batch with the interposer counts is recorded in
`docs/hardware-validation/PEER_PATH_DEFECT.md`; the later robustness batch is filed under
`docs/hardware-validation/raw/dflogs/` (`run-dfs.json`, `run-dfs0.json`, `cycles-dfc.json`,
`sigint-dfsig.json`, `df3.log`).

| arm | `MAYA_GLM_P2P` | peer calls, `LD_PRELOAD` interposer | output |
| --- | --- | --- | --- |
| `df0` | 0 | `canAccessPeer=0/0 enablePeer=0` | coherent 8/8: *"It looks like you've pasted a README (or a draft of one)"* |
| `df1` | 1 | `canAccessPeer=1/1 enablePeer=1(ok=1,fail=0)` | **garbage**: `']]]]…'`, `' models models models …'`, `'the the the'` |
| `df1r` | 1 | same | garbage again, and **different again** — 1 of 8 answer hashes matches `df1` |
| `dfs` | 1 | same | garbage across 20 back-to-back requests, including cross-prompt content (`' question question …'`, `'… ug ug …'`, `' HIP HIP HIP …setupsetup'`) |
| `dfc` | 1 | same | garbage reproduced across 3 start→answer→stop cycles: cycle 1 req 0 hash = `df1r` req 0, cycle 2 req 0 = `df1` req 0 |

It reproduces on the **pristine** tree (`ae5eb3c5` = upstream v1.2.12), so it is not a downstream
modification. Character counts, timing and the peer-call profile are in the artefacts.

## Confirmed without instrumentation (2026-12-12)

The interposer was the obvious candidate for "you are looking at your own probe". It is not one: the reproducer run
without `LD_PRELOAD` (`MAYA_GLM_P2P=1`, same binary, same six prompts, `tools/hardware-validation/khv-h1noshim.sh`)
gives incoherent generations in **12 of 16** answers, with hashes identical to the shimmed arm in **16 of 16**, and a
second uninstrumented start differing from the first in 15 of 16. The garbage shapes are the same as those below. So
the report stands on the transport, not on the probe.

## What the corruption is not

* not a sizing error — slot index is `sl = W.bank * kPipeMax + t` with `bank ^= 1` per window,
  `kPipeMax = 16`, buffer `kPipeSlots × hc × n_embd × 4` bytes, and the hop's payload verified intact
  on arrival by an independent transfer probe (`tools/hardware-validation/khv-peerprobe.cu`: 512 MiB,
  byte-exact, 7.01/7.07 GB/s peer, both directions);
* not a peer-direction error — `enable_peer_cached(dst, src)` does `cudaSetDevice(dst)` then
  `EnablePeerAccess(src)`, which is the documented order, and `preflight` passes both ways;
* not random memory damage — tokens stay in vocabulary, whole answers repeat across runs, and the
  staged arm is bit-identical to itself in the same session;
* not an MTP/drafter interaction — the flag alone flips it with `MTP_DECODE` both on and off.

## What the code does, and where the hole is

`src/core/glm_window.cu` (`is_p2p_enabled` L98, `enable_peer_cached` L124, `free_p2p_buf` L110):

1. **Pipelined hop** (`win_pipe_part`, upstream L1918-1979): the producer writes its own device's
   `pbuf`, records `ev_tok[sl]` on its stream; the consumer does a cross-device
   `cudaStreamWaitEvent(F->cs, prev->fast_->win.ev_tok[sl], 0)` and then `cudaMemcpyPeerAsync` pulls
   the slot. **There is no consumer-side completion event anywhere.** Slot recycle relies on the host
   pick chain.
2. **Batched hop** (`fast_window_layers`, upstream L1697-1713): one `ev_hop` + cross-device wait, again
   with no consumer completion.
3. **The producer and the consumer choose the transport independently.** `get_p2p_buf()` is called on
   each side; if the producer's `cudaMalloc` fails (the error is swallowed) it writes the host-staged
   buffer while the consumer's later call succeeds and it peer-**reads an uninitialised `pbuf`**. That
   is a mechanism for exactly the observed class: plausible tokens, wrong content, nothing reported.
4. `free_p2p_buf()` switches device and frees unconditionally, `(void)`-discarding every error,
   including a still-mapped peer read.
5. `e0a9e6be` (v1.2.14) adds a third peer consumer, `mtp_head_split`, doing raw `cudaMemcpyPeerAsync`
   with **no event ordering at all** — the exposure is growing, not shrinking.

The engine already accounts the hop (`pcie 7.4 GB (ram 7.40, …)`), so it knows bytes moved; nothing
checks that what arrived is what was written, or that both ends agreed on the transport.

## Proposal

* A per-window **sequence/tag word written by the producer into the peer buffer and verified by the
  consumer**, loud on mismatch: fall back to the staged transport and say so in the log. A silent
  wrong answer should be structurally impossible, the way `aa265098` made a vacuous `--graphs-check`
  impossible to report as IDENTICAL.
* Publish **one** transport decision per slot (producer decides, consumer obeys), so allocation failure
  cannot split the two ends.
* Fail-closed teardown: only free a peer-visible buffer after both devices are proven idle, and keep the
  allocation instead of risking a use-after-free when a device cannot be selected.
* Until then: `MAYA_GLM_P2P` off (which it is by default — please keep it that way and consider marking
  it experimental in `docs/SETTINGS.md` next to the existing "consumer AMD cards' peer access over PCIe
  can be unreliable" row, which is identical in the baseline and, from this measurement, understated).

## Performance note, so nobody defends this path on speed grounds

On this rig the peer hop is **9.6-12.6 % slower** than the staged hop (`PERFORMANCE_RESULTS.md`), and
the geometry says why: a token's hop is 65 536 bytes ≈ 9 µs at 7 GB/s against a ~125 ms decode token,
so the whole path is worth under 0.01 % of decode. There is no throughput argument for it over OCuLink.
