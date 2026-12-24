# Kestrel 0.3.4 — release notes (2026-12-23)

Kestrel 0.3.4 is a memory-accounting and reliability release. It sits on the same Project Maya
**v1.2.19 engine base** as 0.3.0–0.3.3; nothing was mass-merged from upstream. **DeepSeek-V4.1-
Flash-1214 Maya-XS stays the default, the recommended install and the model the release gate is
measured against.** NemoChonk Maya-L stays optional and experimental. The 1214 EXL3 option stays
deferred. Several reliability fixes below were adapted from upstream Project Maya pull requests;
the merged ones are credited by number, and the ones still open upstream when this release was
prepared were hand-applied and regression-tested here — Kestrel carries the only tested copies of
those until upstream merges them. Credit to the upstream authors for the underlying work.

## NemoChonk: the driver's retained memory is now counted

**The issue in plain language.** When a GPU engine exits on Linux with AMD graphics, the driver
does not hand the memory it used straight back to the system: it keeps it in a reusable pool so
the next GPU program can take those pages directly. That pool is real, reusable memory, but
ordinary available-memory reporting deliberately does not include it. So a NemoChonk start right
after, say, a DeepSeek session ends read a small "available memory" figure, planned far too few
experts onto the fast paths, and ran slowly until the machine was rebooted or the pool was
drained by hand.

**What Kestrel now does.** On supported Linux AMD configurations, NemoChonk now accounts for the
eligible reusable pool memory when it plans placement, bounded by what the kernel's own counters
can prove is unaccounted — it never takes a reported figure on faith, and it credits nothing when
the telemetry is missing, unreadable or inconsistent. This is *accounting*, not freeing: no
memory is released, no kernel leak is fixed (there is not one here), and no physical RAM is
added. The pages were always there and reusable; the planner can now see them. The emergency
override is `MAYA_NC_GPU_RECLAIM=0` (also `off`/`false`), which restores the previous behaviour
exactly.

**A measured example.** On the reference rig (Radeon AI PRO R9700 + Radeon 8060S, Ryzen AI
Max+ 395) in the affected condition — a NemoChonk start right after a DeepSeek-V4.1-Flash
session, with the driver pool holding most of the machine's memory — the matched before/after
comparison measured:

| measure (Maya-L, same config) | before | after |
| --- | --- | --- |
| sustained decode | ~12 tok/s | ~70 tok/s |
| short-prompt prefill (2k) | ~789 tok/s | ~3,469 tok/s |
| longer-prompt prefill (8k) | ~606 tok/s | ~3,136 tok/s |

with full expert placement (no SSD tier), zero major faults, and recovery without rebooting or
manually draining driver memory. A second confirmation ran the shipping default (no environment
variable set at all) under the strongest retained-pool condition yet observed: the engine credited
97.2 GiB of pool memory, planned full placement, and measured 66.9–69.4 tok/s decode and
3190–3472 tok/s prefill — the machine's clean-boot baseline, with the pool still full.

**Read this honestly.** This is not a universal sixfold speedup. On a machine that already
reports its memory honestly (a clean boot, for instance) nothing changes: the credit is zero and
the numbers are the same. What this does is **restore the expected performance on configurations
that were silently degraded** by the retained-pool condition, instead of requiring a reboot.
Other GPUs, driver stacks and engines were not measured; the accounting is bounded and
fail-closed, but the measured evidence is from the configuration above.

## Reliability and compatibility

- **A dead engine comes back.** If the engine process stops unexpectedly, the request in flight
  gets a clean error naming the cause, and the **next** request restarts the engine and is
  answered (upstream #2094, #2093). A failed restart returns HTTP 503 with a reason instead of
  hanging. A wedged engine start is now bounded by `MAYA_START_TIMEOUT_S` (upstream #2098)
  instead of blocking forever.
- **Request lifecycle and streaming.** A queued request no longer adopts the token figures of
  the previous request's completion (upstream #2095); a held stop-string prefix is released
  before a quoted marker so streamed text is not swallowed (upstream #2097).
- **MCP reliability.** Transport faults in the MCP HTTP path surface as proper MCP errors
  (upstream #2092), and a malformed JSON-RPC response fails cleanly instead of crashing the
  exchange (upstream #2134).
- **Per-request reasoning budgets.** A request can now set `thinking_budget`,
  `reasoning_budget` or `answer_reserve` without touching the server-wide budget (upstream
  #2148, which fixes #2109). DeepSeek's existing answer-reserve behaviour and reasoning-family
  defaults are preserved: unset means exactly what it meant before.
- **More robust DeepSeek tool-call parsing.** A DSML tool call that arrives inside quoted text
  stays data (it is no longer mis-executed as a call), and the last complete call is salvaged
  from truncated reasoning output (upstream #2143). Kestrel's own tool-recovery corrections are
  kept on top.
- **Experimental Inkling memory accounting.** The same bounded pool accounting is available for
  `maya-ik2`'s integrated-GPU budgets behind `MAYA_IK2_GPU_RECLAIM=1`. It is **off by default**:
  it is unit-tested and its plumbing is proven, but the credit path was not exercised end-to-end
  on hardware, so it stays opt-in until the Inkling route is validated. The RAM-side budgets
  (host KV cache, pinned experts) keep reading raw availability by design — the pool cannot back
  a host allocation.

## What stays as it was

- **DeepSeek-V4.1-Flash-1214 Maya-XS** remains the recommended model and default selection; its
  answer reserves, DSpark defaults, context defaults and existing configs and launchers are
  unchanged. Long-context measurements and ROCm status from earlier releases stand — see the
  0.3.3 notes; the 0.3.4 serve code passed the full production-route smoke (completion,
  streaming, tools, vision, 262144-context config) on the reference rig.
- **NemoChonk Maya-L** remains optional and experimental.
- **EXL3 remains deferred** — offered nowhere; existing local rows keep working.
- **ROCm:** engines keep building and running on ROCm 10.1 and on our validated native
  TheRock-based ROCm 10.2 user-space tree (selected per model config). The 10.2 validation
  applies to that tested configuration; other 10.2 distributions are unverified.
- **Qwen4 MoE** is unchanged in this release; no memory-accounting claim is made for it.

## Upstream

Adopted from Project Maya this cycle: #2092, #2093, #2094, #2095, #2097, #2098 (merged upstream
in v1.2.37), #2134, #2148 (merged in v1.2.38, fixes #2109) and #2143. The engine base version
(`VERSION`) stays **1.2.19**: these are selective, individually tested backports, not an upstream
upgrade. Two open upstream performance PRs (an RDNA4 MXFP4 WMMA operand-load experiment and a
NemoChonk EXL3 dense-fold change) were reviewed and left out: neither is merged, neither is
reachable on Kestrel's shipped configuration as it stands, and neither has measurements we could
reproduce — they stay on the watch list for 0.3.5.
