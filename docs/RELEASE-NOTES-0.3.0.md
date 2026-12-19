# Kestrel 0.3.0 — release notes (2026-12-19)

Kestrel 0.3.0 brings the validated DeepSeek-V4.1-Flash-1214 Maya-XS GGUF route on Linux/ROCm to a
release, on the Project Maya v1.2.19 engine base plus a small, explicitly listed set of upstream
fixes taken from the v1.2.32 line (see `docs/hardware-validation/PHASE10A2_UPSTREAM_INTEGRATION_AUDIT.md`).

## What ships

- **DeepSeek-V4.1-Flash-1214 Maya-XS (GGUF) on AMD ROCm 10.1**, validated on a Radeon AI PRO R9700
  (gfx1201) lead with a Radeon 8060S (gfx1151) APU helper, P2P off, DSpark drafting on.
  Setup default context is **32768**; **65536 is a measured opt-in** for this pack and stays the
  user's to ask for (the reserve warning explains what is not known). **262144 was demonstrated on
  this one machine and is experimental**: a 261 716-token prompt read whole with exact needles, and
  two near-full-window contexts (261 702 and 261 720 prompt tokens) ran concurrently from one start —
  at about half the solo decode rate, with a conversation that finishes reading while the other still
  prefills decoding at a trickle (0.58 tok/s measured). The optional cone-plus-rounds tuning pair
  (`DS4_YOCO_CONE=1` with `MAYA_DS4_READ_ROUNDS=3`, experimental and off by default) raised the waiting
  conversation's output during the other's 24 K read, but the worst single streaming interruption
  measured with it stayed about 10 seconds (Phase 9L-C). Nothing
  here claims anything for another card, pack or reserve (Phases 8A, 9B, 9C).
- **Upstream fixes backported from Project Maya v1.2.20–v1.2.22** (original SHAs recorded in the
  commits): the corrected DeepSeek 1214 Maya-XS download pin (`789e7b60`), tool names that carry a
  `::` (in the name or the namespace) or conflict with an explicit namespace answered with a 400 on
  the DeepSeek encoding path instead of killing the request handler — the rejection conditions
  covered by the conformance suite; other renderings pass such names through as before (`fbff62e5`),
  loop-guard detection of repeated multi-tool batches (`ccb009bd`), the concurrent-conversation
  indexer correctness fix (#1743, `1e5b51f9`), and the AMD/NVIDIA mixed-GPU reserve-restart fix
  (`c8c42859`).
- **1214 EXL3 is deferred**: the checkpoint's EXL3 route is offered nowhere; a PC that set it up
  before keeps its row and its config. GGUF quants are the offered route.
- Kestrel branding, dashboard and update behavior, GLM Quality/Turbo profiles, ROCm 10.1 device
  selection and the discrete-primary + APU-helper memory policy are unchanged from the validated
  development line.

## Known limitations

- The engine-internal `DS4_HELPER_PROMPT` path does not work on the shipped pack (its scratch never
  grows past the first chunk; the engine errors explicitly, never presenting wrong text as an
  answer). It is off by default and no installer route writes it. Upstream fixed it in v1.2.21; the
  fix rides a bundle this release defers. Do not enable it.
- Greedy answers are not guaranteed identical across starts (upstream-tracked condition); scored
  validation uses the golden harness's tolerance rules.

## Deferred to a later release

Full v1.2.32 integration, the v1.2.21 RDNA3/helper bundle (including `DS4_HELPER_GB=auto` and
`DS4_PROMPT_FAST`), the ROCm self-check fallback (#1803, which depends on that bundle),
`MAYA_DS4_DRAFT_MAX`, `--repeatable`, `id_slot`, Mistral 5 Nano / Qwen4 Metal / new model and quant
support, and any 1214 EXL3 reintroduction.
