# [DRAFT, NOT FILED] Greedy answers are not reproducible start to start on a Strix Halo + R9700 split

Target: `mw00/project-maya`. Measured on our baseline `ae5eb3c5` (= upstream v1.2.12 code); no commit in
`c3aeeefd..upstream/main` (v1.2.13, v1.2.14) touches `vram_slots` or `src/core/vram_late.hpp`
(`git log -S vram_slots` → 0 commits; `git log -- src/core/vram_late.hpp` → empty), so this stands at
`7feea0ab`.

This is a question plus a measurement, not a fix request: **is there a supported deterministic mode for
A/B validation, and is the mechanism we can see the mechanism you intend?**

## What we measured

The repository's own golden-answer tool, run against **itself** — one `--capture`, then `--check` runs
with the same binary, same pack, same sampling (`temperature=0`), separate process starts:

| start | build | `vram_slots` | RAM-tier slots | CUDA0 free MiB | result |
| --- | --- | --- | --- | --- | --- |
| round 1 | patched | 10 795 | 3 140 | 3 110 | **5 of 10 requests differ from this build's own capture** |
| round 2 | baseline | 10 753 | 3 182 | 3 394 | differs from its own capture at the same positions |
| paired run | both | 10 774 vs 10 774 | — | equal | exactly one pairing is token-identical — **the pairing with equal `vram_slots`** |

The engine prints the layout it loaded on every start, which is what makes the comparison readable. Full
table and the divergence positions: `docs/hardware-validation/NUMERICAL_PARITY.md`:188-199.

`tools/maya_golden.py`'s own driver already says the quiet part — paraphrased in our report at line 181:
*a build that differs from itself between starts; this engine is not repeatable start to start on this
PC, so a difference between the builds is not proof of an answer change.* Upstream documents the same
thing as accepted rather than fixed: `docs/RELEASE-CHECKS.md:116-121` carries `"answers_vary": true` —
"its greedy answers are not the same on every start (measured: 1 to 3 of the 3 requests differ between
two starts of one build)".

## Why it matters here

It caps every correctness claim made on this hardware. Our A-vs-B parity result had to rest on three
independent order-controlled batches plus a same-build control, because one capture/check pair cannot
separate "the patch changed an answer" from "the engine answered differently than an hour ago". Anyone
reviewing a PR on an APU box hits the same wall, and `maya_golden`'s exit code currently invites the
reading that a difference is a regression.

## What we are *not* claiming

No root cause is established. The obvious story — free VRAM at load varies, so `vram_slots` and therefore
expert placement differ — is a correlation over three starts, and these alternatives are not excluded:

1. **In-run residency drift / async refill.** `aca025a7` (v1.2.14, "deterministic static-profile refill
   after prefill lending for exact split drafting") claims to remove exactly this on the HIP helper path.
   If the variance disappears once that commit is present, load-time sizing was not the mechanism.
2. **Page-cache warmth.** This box had ~102 GiB resident before any engine started, and the expert pool
   streams from the RAM the APU shares.
3. **Drafter/window-mode confounds.** MTP vs DFlash2 arms differ; `110b54a8` had to make
   `--draft off`/`on` share a slot layout, so drafting mode was a live confound in our own batches.
4. **Genuine logit ties**, where two placements score equally and the tie-break is placement.

## The discriminator we will run

`MAYA_GLM_VRAM_GB=<n>` is the lever the code already offers — `src/core/glm_fast_path.cu:1508-1516`:
*"behave like a card with n GB — the cap counts everything this process already holds on the device, so
the pool gets what such a card would have"*, and the comment at `:8706-8709` says the prompt path and the
layer-split search size from the same number **before the pool is carved**. Pinned, the pool stops
tracking how much VRAM happened to be free — with one caveat worth stating: `used = total - free` is
device-wide, so a co-tenant's VRAM still leaks into the number, and the test has to run on a quiet box.

```sh
MAYA_GLM_VRAM_GB=<n> MAYA_GLM_RESERVE_MB=<fixed> MAYA_GLM_POOL_GB=<fixed> \
MAYA_GLM_SAME_ANSWERS=1 MAYA_GLM_FIXED_MOVES=1 MAYA_GLM_REPEATABLE=1 MAYA_GLM_MTP_FIXED=1 \
bash docs/upstream-drafts/repro/h4-placement-replay.sh
```

All of those exist in `upstream/main` (`glm_fast_path.cu`, `glm_fast_state.hpp`, `glm_window.cu`,
`glm_mtp.cu`). If divergence disappears with the cap pinned, load-time slot count is the mechanism. If it
survives, it is not, and this report gets rewritten around what `MAYA_GLM_DUMP_LOGITS` (bit-for-bit logit
dumps, `include/maya/core/glm_model.hpp`) shows at the first divergent token.

## Three questions

1. Is `MAYA_GLM_VRAM_GB` the intended way to make the memory plan independent of ambient VRAM, and is it
   expected to be sufficient for golden-answer reproducibility?
2. Should `tools/maya_golden.py` assert **layout equality** (`vram_slots`, RAM-tier slots, free MiB per
   device — it has the numbers) before comparing answers, and report `INCONCLUSIVE` rather than `differs`
   when the layouts differ? That one change would stop a very common false accusation against patches.
3. Is per-start variance accepted deliberately (`RELEASE-CHECKS.md` reads that way), or is
   reproducibility a goal that `same_answers()` / `MAYA_GLM_FIXED_MOVES` / `MAYA_DS4_LANE_PARITY` are
   supposed to deliver, with this rig simply outside their assumptions?

## Reproduce

```sh
TREE=/path/to/checkout CFG=/path/to/maya-glm-....json \
  bash docs/upstream-drafts/repro/h4-placement-replay.sh
```

One capture, three checks with the same binary, printing each start's layout, then three more checks with
`MAYA_GLM_VRAM_GB` pinned from the first start. Divergence that survives the pin is not placement.
(Derived from the runs recorded in `docs/hardware-validation/NUMERICAL_PARITY.md` and
`docs/hardware-validation/raw/golden/`; the standalone script has not itself been re-run yet.)
