# Kestrel 0.3.2 — release notes (2026-12-22)

Kestrel 0.3.2 adds one optional, experimental model — Mistral's **NemoChonk-Nano-95B-A7B-Preview**
on the AMD/HIP path — and the tool-recovery work around failed and malformed tool calls. It sits on
the same Project Maya **v1.2.19 engine base** as 0.3.0/0.3.1; the NemoChonk engine and its build come
from the upstream v1.2.35 line, taken selectively. **DeepSeek-V4.1-Flash-1214 stays the default, the
recommended install and the model the release gate is measured against; nothing about it changed in
this release except where listed.**

## What ships

- **NemoChonk-Nano-95B-A7B-Preview (Maya-L) — optional and experimental, AMD only.** The
  `maya-nemochonk` engine runs the Maya-L GGUF (MXFP4 routed experts, BF16 dense layers, ~60 GB,
  read in place) with the model's MTP drafting block, its BF16 vision projector for pictures,
  reasoning (`reasoning_effort` low/high/max), streaming and tool calling. `./kestrel.sh --setup
  --model nemochonk-maya-l` picks it from the model picker or by name. It is never the recommended
  row, and Kestrel refuses to set it up on NVIDIA, Intel, Apple Silicon, the CPU reference or WSL2 —
  the refusal is what was tested there, not the model. Maya-L is the only published size; Maya-M and
  Maya-S are pinned in the manifest but not offered, because nobody has measured them.
  Full support matrix: [docs/KESTREL_NEMOCHONK.md](KESTREL_NEMOCHONK.md).
- **Hardware-aware RAM tier for NemoChonk.** The expert pool is sized from the PC's real RAM at
  setup (the tier, the KV cache and the headroom are written into the config as plain integers)
  instead of the engine guessing from `MemAvailable` at start. On the reference rig this is the
  difference between the model answering at 41–92 tok/s decode during the 32K validation windows
  and 8.6 tok/s in an earlier run where the engine sized its own tier — individual smoke readings on
  one rig, not a benchmark.
- **Recovery from unavailable and malformed tool calls.** Three closed gaps: a run-claim that could
  survive the message rewrite and be repeated verbatim; a blocked tool call reported to the client
  as completed; and the loop guard firing on the server's own note about a repeat instead of only
  the model's repeat. Each has a test that fails on the unfixed code.
- **Failed tool-call history is preserved.** A tool call no tool covers, or one the guard stopped,
  stays in the conversation as what it was rather than being rewritten or dropped, so the next turn
  sees the truth.
- **The installer names the DeepSeek version it is setting up.** A DeepSeek-V4.1-Flash-1214 setup
  downloaded the right 1214 files and wrote the right 1214 config while its header still read
  "Set up DeepSeek-V4.1-Flash-1017 on your own GPUs" — the family's screen title had been the 1017's
  own name. The header now shows a neutral DeepSeek-V4.1-Flash until the quant is chosen, then the
  selected version — 1214 or 1017 — through download, packing and calibration, and a start from an
  existing config names the version that config's files are of.
- **The AMD model picker is aligned again.** Adding the NemoChonk family had shifted every picker row
  after it out of place on HIP builds (picking one model set up another). The row, its key and every
  other row are now checked against the family each answers to.
- **The NemoChonk start path reads its own config.** The start-time file check asked every family it
  did not know for a `--pack`, so a freshly set-up NemoChonk refused its own launcher with "the pack
  is missing". Found by the interactive installer smoke test on the reference rig; the GGUF is now
  checked as the file it is.

## What was measured, stated plainly

- **Tested hardware:** Radeon AI PRO R9700 (gfx1201, 32 GB) with a Ryzen AI Max+ 395's Radeon
  8060S (gfx1151) as expert helper. Nothing else has run this route.
- **Integrated validation was at the 32K default:** setup → start → health → normal, streaming,
  tool-call and vision requests → clean shutdown, end to end through the public installer and
  launcher, plus the full 9-check runtime window earlier in development (decode 41–92 tok/s, expert
  cache 100.0 % hit, drafting active). The 256K context was tested only as an **isolated
  configuration test**: it showed the configured context loading and answering — a full 256K prompt
  was not ingested. 256K stays the offered maximum and experimental; 512K and 1M are not offered at
  all.
- **ROCm:** the engine is compiled with the system ROCm (10.1 on the rig) and runs on the ROCm user
  space its config names (`lib_dirs`, per model). Both have been run for this engine: the native
  TheRock 10.2.0 user-space tree during development, and a pure ROCm 10.1 runtime in the release
  smoke test. DeepSeek's ROCm status is unchanged from the 0.3.1 notes and their addendum: 10.1
  native-validated and the tested fallback, the isolated native TheRock 10.2 user-space tree
  validated, the 10.2 container validated; **other native 10.2 distributions and other GPU
  combinations remain unverified.**
- **The RAM table's 64 GB and 32 GB-only rows are computed, not measured.** The memory policy, not a
  benchmark.

## Unchanged

DeepSeek-V4.1-Flash-1214 Maya-XS remains the default install, the recommended model and the
gate-measured route, with the 0.3.1 behaviour pins. **1214 EXL3 remains deferred** (offered nowhere;
existing local rows keep working). No new quantizations, no scheduler changes, no new platforms.
Quality profiles, model management and the installer behaviour of 0.3.1 are unchanged except where
listed above.
