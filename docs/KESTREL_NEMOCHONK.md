# NemoChonk-Nano-95B-A7B-Preview in Kestrel — an experimental model

**Status: optional and experimental. It is not the recommended model, and nothing about it changes the
DeepSeek-V4.1-Flash route**, which stays Kestrel's default, its recommended install and the model its release
gate is measured against.

Kestrel 0.3.2 adds Mistral's **NemoChonk-Nano-95B-A7B-Preview** ("Mistral 5 Nano"), run by the `maya-nemochonk`
engine on Project Maya's lossless **Maya-L** GGUF: MXFP4 routed experts with BF16 dense layers, read in place, with
the model's MTP block built in and its own vision projector for pictures.

The engine comes from upstream Project Maya v1.2.35 unchanged. What is Kestrel's own is the AMD-only gating, the
RAM-tier sizing, the context policy and the install/config integration — all of it because the model had already
been measured here and the plain upstream route did not work on this hardware.

---

## What is supported, exactly

| | |
| --- | --- |
| **Model files** | **Maya-L only** (`nemochonk-maya-l`, ~60 GB: two MXFP4 shards). Kestrel publishes no other size. |
| **GPU** | **AMD, on a HIP build.** RDNA 3 and RDNA 4. Measured on a Radeon AI PRO R9700 (gfx1201, 32 GB) with a Ryzen AI Max+ 395's Radeon 8060S (gfx1151) as expert helper. |
| **Not offered** | NVIDIA/CUDA, Intel Arc/SYCL, Apple Metal, the CPU reference, and WSL2. Upstream builds the engine for all of these; nobody here has run Maya-L on them, so `--setup --model nemochonk-maya-l --backend cuda` stops rather than installing something untested. |
| **ROCm** | 10.1 and native TheRock 10.2, the same two Kestrel already validates. The engine runs on whichever ROCm its own build was configured against — the config's `lib_dirs` carries that, per model. |
| **Context** | 8K, 32K (default), 64K, 128K, 256K. **256K is the largest measured here and is experimental.** The model is trained to 1M and the engine takes 1M; Kestrel does not offer 512K or 1M, because an unmeasured size on a picker is not a promise anyone can keep. |
| **KV cache** | `auto` (F16 up to 512K, then Q8), `f16`, `q8`. |
| **Pictures** | Yes — the model's BF16 vision projector (`mmproj`, ~3.3 GB), downloaded by the setup unless `--no-vision`. |
| **Drafting** | MTP, built into the GGUF. `auto` (the engine decides and says so at start), `mtp`, or off. |
| **Concurrency** | One answer at a time. No `--parallel`. |
| **Endpoints** | OpenAI `/v1/chat/completions`, `/v1/models`, `/health`; Anthropic `/v1/messages`; streaming; reasoning with `reasoning_effort` low / high / max; tool calling. Since 0.3.4 a request may also cap its own thinking: `thinking_budget` (alias `reasoning_budget`, `0` = no cap) and `answer_reserve` on any of the three endpoints (upstream #2148) — the server-wide budget is never changed by them, and Anthropic `thinking.budget_tokens` stays a level, not a cap. |

## Install

```bash
./kestrel.sh --setup --model nemochonk-maya-l
```

That is the whole thing: it checks the PC, builds `maya-nemochonk` into `build-hip/` beside the other AMD engines,
downloads and sha256-checks the model and the vision file against the pinned commit in
`tools/nemochonk/download.json`, extracts the tokenizer and the model's own chat template from the GGUF, sizes the
RAM tier, and writes `maya-nemochonk-maya-l.json` and its start script. Your existing DeepSeek config is not
touched, and `--setup` without `--model` still offers DeepSeek as the recommendation.

Useful switches: `--context 262144`, `--kv q8`, `--drafting off`, `--no-vision`,
`--ram-gb 40` (override the tier), `--port`, `--host`, `--api-key`, `--env NAME=value`.

Re-running the setup keeps what you had set — port, host, API key, context, cache type, drafting, `--ram-gb`, and
the ROCm runtime the engine was built against.

## Why Kestrel sizes the RAM tier itself

This is the reason the model is not simply upstream's setup with a new name.

`maya-nemochonk` sizes its RAM expert tier from `MemAvailable` read at its own start. On the reference rig — 128 GiB
of RAM, a 57.7 GiB model — that read came back at **17 GiB**, because the model had just been read through the page
cache with the desktop and the server live. The tier it planned was a fifth of what the model needs. The result,
measured in Phase 13B and found a second time in Phase 13F: **8.6 tok/s decode with 55 GiB of RAM sitting unused.**

A machine's *free* RAM at one instant is not its *usable* RAM. So Kestrel works the tier out from what the machine
has:

```
total RAM
  − 12 GiB of headroom (the OS, the desktop, the server, the engine's own buffers)
  − the KV and sparse-index cache this context and cache type reserves
  − capped at what the experts still need once the discrete card has its share
```

On the reference rig that gives an explicit **~30 GiB** tier — enough, with the 26 GiB the R9700 holds, for the
whole model to be resident. It is never one written-down number: it moves with the machine's RAM, the context, the
cache type and the cards. A PC that cannot hold the model is told so before it starts, with the shortfall and the
remedy:

```
[!]  NemoChonk Nano 95B at 32K wants 29.8 GiB of RAM for its experts and only 19.6 GiB is
     safely free: some experts stay on SSD and decode will be slower. Pass --ram-gb 20 to
     use more of this PC, or set a shorter context
```

Your own number wins: `--ram-gb` is passed straight to the engine, and a config's value survives a re-setup.  It
reaches the engine as **whole GiB, rounded down**: `--ram-gb` is read with `strtoll` over the whole string, so
`30.0` is not a number to it and the engine stops before it loads anything.  On the reference rig the tier
computed above is passed as `--ram-gb 29`.

## The GPU driver's page pool counts as memory (Linux, AMD; since 0.3.4)

Memory a GPU program frees does not go back to the kernel right away — it stays in the driver's page pool, shown
as **`GPUReclaim`** in `/proc/meminfo` (kernels 6.13 and newer). `MemAvailable` deliberately leaves that pool out,
so a NemoChonk start right after another engine ends — DeepSeek, say — sees ~22 GiB free on a 128 GiB PC, budgets
the experts into the slow RAM tier, and decodes at ~12 tok/s instead of ~70, with 100 GiB of the pool sitting
unused. The kernel hands those same pages to the next GPU allocation first, so for the GPU's own plans they *are*
available memory. (Reference rig, Phases 16C/16D: one DeepSeek run leaves ~87–120 GiB in the pool; counting it
took sustained decode from 11.6 to 69.7 tok/s with no reboot, no pool drain and no root.)

On Linux with an AMD (HIP) build the engine therefore counts the pool back in — **by default since 0.3.4**, the
same accounting its DeepSeek/Hy4/GLM engines already use. The credit is the pool, bounded so it can never promise
memory twice or invent any: never more than the RAM no other accounting line explains (total, less available, less
what processes and the kernel hold, less the live GTT of running programs), and less any cgroup limit. Only the
GPU-side plan gets the credit — the RAM expert tier and the host KV cache keep reading the raw `MemAvailable`,
because pool pages are proven reusable for GPU allocations, not for host ones — so the same memory is never
promised to both. A missing, malformed or zero counter credits nothing, and the engine budgets exactly as it used
to. One line at start says what happened:

```
nemochonk: GPUReclaim accounting on: pool 120.5 GiB, live GTT 0.0 GiB, unaccounted room 99.4 GiB,
           credited 99.4 GiB -> effective RAM avail 121.6 GiB (raw 22.2 GiB)
```

**Emergency opt-out:** `MAYA_NC_GPU_RECLAIM=0` (also `off`/`false`) returns the engine to the old raw-`MemAvailable`
budgeting; it says so once at startup. `=1` is the same as the default. This is a budgeting decision only: no
root, no debugfs, no pool draining, no kernel change, no reboot. Explicit memory limits (`--ram-gb`, the headroom
knob) are untouched by it.

## Memory

| PC | What happens |
| --- | --- |
| 128 GB RAM + a 32 GB card | the whole model resident; the tier is ~30 GiB |
| 128 GB RAM, a Ryzen AI Max+ 395 alone | every expert in RAM (~56 GiB tier); no discrete card to hold any |
| 64 GB RAM + a 32 GB card | resident, tighter headroom |
| 32 GB RAM + a 32 GB card | **does not fit.** Warned at setup; experts spill to SSD and decode is slow |

Add ~3 GB for the KV and sparse-index cache at 256K context (F16), ~1.6 GiB in Q8, plus the 3.3 GB vision file if
pictures are on.

## Measured on the reference rig (Phase 14A)

Radeon AI PRO R9700 (gfx1201, 32 GB) with the Ryzen AI Max+ 395's Radeon 8060S (gfx1151) as expert helper, 128 GB
RAM, the engine built here for gfx1151+gfx1201 and run on the native TheRock 10.2 user-space through its config's
`lib_dirs`, at 32K context, Maya-L, `--ram-gb 29`:

| | |
| --- | --- |
| Decode | **41–92 tok/s** across the run's requests (the engine's own lines), with **expert cache 100.0 % hit** on every one |
| Against Phase 13B | the same model, same machine, at **8.6 tok/s** with the engine's own `MemAvailable`-sized tier and 55 GiB unused |
| Prompt read | 138–620 tok/s |
| Drafting | MTP active, `drafts 48 of 66 kept` typical — the built-in draft block is earning its keep |
| Runtime checks | non-streaming and streaming completions, `usage` tokens, reasoning separated from the answer with `reasoning_effort` honoured, a real tool call and its result read back into the next answer, Anthropic `/v1/messages`, `/v1/models`, `/health`, and a picture answered from the engine's own vision tower — 9 of 9 required checks, plus the loop guard seen firing on this engine |

The picture check names the answering model in the response (`nemochonk-nano-95b`) on purpose: the same port runs
DeepSeek when this model is not up, and an answer that cannot say which engine gave it is not evidence.

## Known limitations

- **Experimental.** The engine is upstream's, unchanged, and was never run on this hardware by upstream. Kestrel
  ran it here (Phases 13A–13F) and it works, but it has a fraction of DeepSeek's measurement behind it.
- **One quant.** Maya-M and Maya-S are pinned in `tools/nemochonk/download.json` and offered by upstream. Kestrel
  offers neither, because nobody here has measured them; the pins are kept so a later decision needs no re-pinning.
- **One answer at a time.** No parallel requests.
- **No `--mixed-gpus`.** The server-side cross-vendor helper (an AMD lead with an NVIDIA helper, or the reverse) is
  not enabled for this engine. Both of this rig's GPUs are AMD and the engine places experts across them itself.
- **256K context is experimental** — measured here, not the default, and the Models page says so.
- **The RAM tier's card constant is one measured guess.** `NEMOCHONK_VRAM_KEEP_GB = 6.0` is what Kestrel assumes a
  discrete card needs to keep free of experts for its caches, graphs and activations. It is a single named constant
  with a comment, and it is the number to change if measurement says the tier should be bigger or smaller.
- **Not offered on NVIDIA, Intel, Apple Silicon, the CPU reference, or WSL2** — see the table above.
- **The clean-room guard does not watch the other engines for copies from this one.** `maya-nemochonk` is a sibling
  of `maya-qwen4moe`, and upstream's rule for that (a sibling-provenance file pinning each accepted shared pair) is
  not in Kestrel 0.3.3, so the sibling tree is left out of that comparison. Everything else the guard checks, it
  still checks — including the attribution licence over the whole tree.

## Licensing

The engine is under the **Project Maya Attribution License 1.0** with its own Attribution Notice, which condition 2
requires wherever a program describes its engines:

> Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

`maya-nemochonk --version` prints it as its second line, `maya-nemochonk --licence` prints the licence, and the
About page shows it while the engine runs. [LICENSES.md](../LICENSES.md) lists the paths.

The **weights** are Mistral's, under the **Mistral 5 Ecosystem Open-Weight License** (a modified MIT): free for
local evaluation and internal use, with a separate commercial licence needed only for MaaS operators and groups
over $1B in revenue. `tools/nemochonk/chat_template.jinja` is Mistral's own and keeps Mistral's terms, not Maya's.

## Turning it off, and removing it

It is a model, not a subsystem — so there is nothing to switch off.

- **Stop offering it:** `./kestrel.sh --setup --model nemochonk-maya-l` is the only thing that installs it. A PC
  that never ran that command never sees it.
- **Stop running it:** delete its config, `maya-nemochonk-maya-l.json`, or use the Models page's Delete. The
  DeepSeek config, its engine and its start script are separate files and are not read or rewritten by it.
- **Leave it installed but unbuilt:** `-DMAYA_NEMOCHONK=OFF` on a HIP build skips the target entirely; the other
  engines do not depend on it (the engine links no other Maya library).
- **Remove the code:** revert the two commits that added it. Nothing else in Kestrel calls into it except the shared
  server's family dispatch, which is inert without a config.
