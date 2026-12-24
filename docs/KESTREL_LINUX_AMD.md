# Kestrel on Linux with AMD: setup and the tuned DeepSeek config

This is how Kestrel's reference PC is set up, and how to get the numbers in the
[README](../README.md#how-fast-is-it) on yours: DeepSeek-V4.1-Flash-1017 at a 262,144-token context, a 250K-token
prompt read at about 1,480 tokens/s and answered at about 50 tokens/s.

Everything here is what runs on that PC today. Some of it is specific to its hardware (an external GPU on OCuLink, a
Kingston NVMe drive): those steps say so. Change one thing at a time and measure (see [Check it](#6-check-it)).

## 1. The reference PC

| Part | What it is |
| --- | --- |
| Main GPU | AMD Radeon AI PRO R9700, 32 GB (`gfx1201`), in an OCuLink dock (PCIe 4.0 x4), stock 300 W |
| Helper GPU and CPU | AMD Ryzen AI MAX+ 395 with its Radeon 8060S (`gfx1151`), 128 GB of unified memory |
| Disk | an NVMe SSD; the model takes 353 GB (the EXL3 files, the Engram tables and the pack) |
| System | Fedora 45 Server, kernel 7.3, ROCm 10.1 (the DeepSeek route here has run native ROCm 10.2 since 2026-12-21 - see [Which ROCm](#which-rocm)) |
| Model | DeepSeek-V4.1-Flash-1017, [turboderp's EXL3 quant at 2.25 bits](https://huggingface.co/turboderp/DeepSeek-V4.1-Flash-1017-exl3/tree/2.25bpw) |

The R9700 holds the attention, the shared layers and the most-used experts. The 8060S is a **helper**: about 100 GB
of the next most-used experts sit in its share of the unified memory, and it computes them there instead of copying
them over the PCIe link. The rest are read from the SSD as prompts need them.

Other AMD setups (an RX 7900 XTX, two cards, a Strix Halo alone) work with the same steps; the numbers will differ.
[The AMD guide](AMD_MAYA.md) covers every supported AMD GPU.

### Which ROCm

| ROCm | Status on this layout |
| --- | --- |
| 10.1, native | **supported and validated** - the install this guide's settings were written against, and the tested fallback |
| 10.2, native | **validated** since 2026-12-21 for the DeepSeek 1214 Maya-XS route on these two cards, from an isolated, user-owned TheRock 10.2.0 user-space tree ([compatibility record](hardware-validation/PHASE12_ROCM_102_PRODUCTION.md)); the rig's primary DeepSeek development and testing target |
| 10.2, container | **validated** in the Kestrel ROCm 10.2 dev container - still supported, and no longer the only way to run 10.2 |
| any other native 10.2 install | **unverified** - another distribution, another package layout, another GPU pairing |

Three things matter for a 10.2 install on a machine that also runs 10.1:

- **It is chosen per model, never system-wide.** Each config's `lib_dirs` becomes that engine's
  `LD_LIBRARY_PATH`; there is no `/opt/rocm` symlink and no `ld.so.conf.d` entry. Moving one model to
  10.2 leaves the others on whatever they ran before (on the reference rig the DeepSeek route runs
  10.2, the GLM / Hy4 / Ling / MiniMax / Qwen4 configs still run 10.1, and one config still runs the
  distribution's own ROCm). Never assume two engines share a ROCm.
- **Build out of tree with that tree's own compiler and headers ahead of the distribution's:**
  `-DCMAKE_HIP_COMPILER=<tree>/lib/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=<tree>` and
  `"-DCMAKE_HIP_FLAGS=-isystem <tree>/include"`, with the same feature flags and the same
  `gfx1151;gfx1201` architecture set as the 10.1 build. A ROCm prefix that picks up the
  distribution's `/usr/include/hip` headers is the usual way to get a build that will not start.
- **Check what the running engine actually mapped** (`/proc/<pid>/maps`) before trusting any
  measurement: several `libamdhip64.so.7` providers can coexist on one host, and only that says which
  one a given engine loaded.

## 2. BIOS

- **The OCuLink / PCIe port enabled and fixed at Gen4** (only with an external GPU). Without it the port may not show
  up at all.
- **PSPP (PCIe speed power policy) disabled**, so the link does not slow down to save power.
- Resizable BAR can stay off: amdgpu resizes the card's BAR to its full 32 GB when it loads.

## 3. Linux settings

### Kernel command line

On Fedora, add them with `grubby` and reboot:

```sh
sudo grubby --update-kernel=ALL --args="amdgpu.gttsize=126976 ttm.pages_limit=32505856 ttm.page_pool_size=28835840 \
  amdgpu.lockup_timeout=300000 amdgpu.ppfeaturemask=0xfff7fffb nvme_core.apst_primary_timeout_ms=5000"
```

On Ubuntu and Debian: add them to `GRUB_CMDLINE_LINUX_DEFAULT` in `/etc/default/grub`, then `sudo update-grub` and
reboot. `cat /proc/cmdline` shows what the running kernel got.

| Setting | Why |
| --- | --- |
| `amdgpu.gttsize=126976`, `ttm.pages_limit=32505856` | the 8060S may map up to 124 GiB of system RAM, so the helper's ~100 GB expert pool fits (on a 128 GB Strix Halo) |
| `ttm.page_pool_size=28835840` | keeps up to 110 GiB of those pages pooled between runs, so the next start maps them again quickly. Side effect: after Kestrel stops, `free` shows ~100 GB as used until the kernel needs it back |
| `amdgpu.lockup_timeout=300000` | a long GPU kernel (a big prompt chunk) is not mistaken for a hang |
| `amdgpu.ppfeaturemask=0xfff7fffb` | keeps the PCIe link at full speed (no PCIe power states) and unlocks the power-limit controls |
| `nvme_core.apst_primary_timeout_ms=5000` | our Kingston NVMe sometimes drops to ~2 GB/s reads under heavy load; letting it enter its power states after 5 s idle clears that. Other drives may not need it |

**Only with an external GPU** (OCuLink or Thunderbolt), to keep the link from power-saving or dropping:

```sh
sudo grubby --update-kernel=ALL --args="amdgpu.runpm=0 amdgpu.aspm=0 pcie_port_pm=off thunderbolt.clx=0 iommu=off amd_iommu=off"
```

`iommu=off amd_iommu=off` also removes the IOMMU's DMA protection: use it only on a machine you trust. Our PC also has
`pci=realloc,resource_alignment=35@pci:<the dock bridge's vendor:device>`; it did not change any measured result, so
leave it out unless your dock needs it.

If the external GPU is sometimes missing after a boot, a second reboot brings it back; we use a small boot service
that checks `lspci` for the card and reboots once if it isn't there.

### Memory settings

```sh
echo 'vm.watermark_scale_factor = 200' | sudo tee /etc/sysctl.d/90-kestrel.conf
sudo sysctl --system
```

- `vm.watermark_scale_factor = 200`: the kernel frees memory earlier and in the background. A fresh 20K-token prompt
  went from 38.6-40 s with frequent 44-75 s outliers to a steady ~33.7 s.

**Turn swap off: at this context it is safe and faster.** Even a full 262,144-token conversation fits in RAM on the
reference PC without swap (about 10 GB stays free, see below), and every number in the README was measured with swap
off. Fedora swaps to compressed RAM (zram) by default. With it, the engine's own memory was swapped out and faulted
back in mid-answer; with it off, a day of live coding decoded about 7 tokens/s faster at the same context, and the slow
answers mostly went away. Turn it off for good on Fedora (an empty file overrides the default; delete it to undo),
then reboot:

```sh
sudo touch /etc/systemd/zram-generator.conf
```

`swapon --show` then prints nothing. On other distributions, turn off whatever swap is set up (`swapoff`, and its line
in `/etc/fstab`). Without swap, `vm.swappiness` makes no difference; a lower one (10, or 1) with swap on did not help.

Why it fits: the engine's own memory grows about 13 KB a token of context (about 4 GB at a full 262K conversation),
which on the reference PC (128 GB, the helper's 100 GB pool included) still leaves about 10 GB free. On a PC with less
RAM to spare, or with other big programs running beside Kestrel, keep swap on and expect the slower answers.

**The GPU driver's page pool (`GPUReclaim`).** When a GPU engine exits, its freed GTT / system pages stay in the
kernel's TTM page pool (`GPUReclaim` in `/proc/meminfo` — ~87 GiB after one DeepSeek run on this PC) and
`MemAvailable` deliberately leaves them out, even though the kernel reclaims them under pressure and the next GPU
allocation takes them from the pool first. Kestrel's engines that budget an integrated device count the pool back
in, bounded by the room no other meminfo line accounts for: DeepSeek, Hy4, GLM and Ling have for a while; NemoChonk
does by default since 0.3.4 (`MAYA_NC_GPU_RECLAIM=0` is the emergency opt-out; measured 11.6 → 69.7 tok/s decode for
a NemoChonk start right after a DeepSeek run, Phase 16D). Inkling 2 counts it with **`MAYA_IK2_GPU_RECLAIM=1`**
(opt-in: validated on this PC's DeepSeek route, not on Inkling 2 yet; `=0`/`off`/`false` keep the raw `MemAvailable`,
and missing or unreadable telemetry always falls back to it). Qwen4moe keeps its own host-side accounting and does
not credit the pool yet. Host-side budgets (pinned RAM tiers, host KV) keep the raw `MemAvailable` everywhere: pool
pages are proven reusable by GPU allocations, not promised to host ones.

### GPU order and power

- **The R9700 must be HIP device 0 and the 8060S device 1** (`rocminfo | grep -E "Marketing Name|gfx"` lists them in
  that order). If yours are the other way round, start Kestrel with `HIP_VISIBLE_DEVICES=1,0`.
- **Power:** the R9700 at its stock 300 W limit, power profile `auto`. The `profile_peak` profile
  (`power_dpm_force_performance_level`) was slower here: a 20K-token prompt took ~3 s longer. Higher power limits were
  not tested.

## 4. Install Kestrel and the model

Install ROCm first ([the AMD guide](AMD_MAYA.md) lists the packages per distribution), then:

```sh
git clone -b development https://github.com/iTechMedic/kestrel.git && cd kestrel
./kestrel.sh --setup --backend hip --model DeepSeek-V4.1-Flash-1017 --ds4-quant exl3-2.25 --gpus 0,1 --context 262144
```

The setup checks the PC, builds the engines for both GPUs (`gfx1201` and `gfx1151`), shows the download (about
160 GB of EXL3 files plus DeepSeek's Engram tables) and asks before it starts, builds the model's pack and writes the
config file it then starts from (its path is printed at the end).

### DeepSeek-V4.1-Flash-1214 · Maya-XS (the newer checkpoint, Kestrel's own quant)

The same two cards run the 1214 checkpoint in Maya's GGUF quant - 278 GB in five shards (its two Q6_K Engram
tables are shards 4 and 5), plus the DSpark drafter (4.25 GB) and the vision tower (0.97 GB): about 264 GiB on the
SSD, with 121 GB of VRAM + RAM holding the model. On the forty scored items it graded 37/40, the same as
LibertAIDAI's EXL3 quant of the same checkpoint, in three starts each
([the comparison](hardware-validation/DEEPSEEK_1214_EXL3_VALIDATION.md)) - that quant's offering is deferred as of
18 Dec 2026, pending a suitable alternative quant of this checkpoint and renewed validation, so on these cards the 1214
runs Maya-XS ([its page](MODELS.md#deepseek-v41-flash-1214-in-libertaidais-exl3-deferred)).

```sh
./kestrel.sh --setup --backend hip --model deepseek-1214-maya-xs --gpus 0,1 --context 32768
```

Five things mark this route, and they are measurements, not taste:

- **Context: 32768 is what the setup offers; 65536 is measured, and stays the user's to ask for.** This pack fills
  the R9700 with experts and no start of it has held the reserve its setup asked for, at either context - so "until
  the reserve holds" is not a condition 32768 meets either. The 590-629 MiB figures are starts at
  `--vram-reserve-mib 1024`, which this mixed discrete+APU box does not ship with (it ships 3072); at 3072 a 32768
  start leaves 2515.6 MiB free on the layer card and a 65536 start leaves 2511.6 MiB. Doubling the window moved 7 of
  15744 experts *off* that card and cost the plan 4 MiB; a 65 090-token prompt (99.3 % of the window) was read and
  answered with its three retrieval needles exact at 1 %, 50 % and 98 % of the document, a prompt past the window was
  refused with HTTP 400 rather than cut, and the first token of a full prompt took 46.3 s instead of 25.5 s. That
  last pair of numbers is the **prompt's** read, not the window's: 65 090 tokens against 32 331 is 2.0x the tokens in
  1.8x the time, so the bigger window prefilled *faster* per token, and the bill for doubling the window itself is
  the 4 MiB and the 7 experts named above. Longer prompts cost time; a longer configured context, at the same prompt,
  costs the memory the pack's plan already accounts for. That
  reading is scoped to one machine and one pack - DeepSeek-V4.1-Flash-1214 Maya-XS in its **GGUF** form, ROCm 10.1,
  R9700 + 8060S, `--reserve-mib 3072`, P2P off, **one conversation at a time** - and it claims nothing for another
  card, another reserve, several conversations, or this checkpoint's EXL3 pack
  ([the 65536 measurement](hardware-validation/PHASE8A_1214_LONG_CONTEXT.md);
  [the 1024-reserve runs whose 590-629 MiB set the earlier bar](hardware-validation/DEEPSEEK_1214_EXL3_VALIDATION.md);
  [the eight starts at 65536 at 1024 asked, which planned 966-986 MiB](hardware-validation/DEEPSEEK_1214_65K_VALIDATION.md),
  whose §6 explains why that phase left the shipped figure at 32768).
- **Above 65536: 262144 has been demonstrated on this PC, and stays experimental.** On this one machine - the same
  pack, these two cards, ROCm 10.1, P2P off - a 261 716-token prompt (99.8 % of the window) was read whole, answered
  with its needles exact, cached, and a longer prompt refused. The +60 % decode improvement measured for DSpark
  drafting belongs to the Phase 9B benchmark at the 32768 configured context (64.11 against 40.06 tok/s); at 262144
  itself the measured decode was 62.4 tok/s, 2.7 % under the 32K rate
  ([Phase 9B](hardware-validation/PHASE9B_1214_SPECDEC_256K.md)). With `--parallel 2` two near-full-window
  conversations - 261 702 and 261 720 prompt tokens, 99.83 % and 99.84 % of the window - ran at once from one start: 6/6 needles across the two contexts, no cross-conversation leakage, the
  second full context costing 8 MiB of VRAM and nothing measurable in RAM - but each conversation decodes at about
  half the solo rate (~30 tok/s against ~64), two full prompts filling together took 480 s against 238 s for one,
  and a conversation that finishes reading while the other still prefills decodes at a trickle (0.58 tok/s measured)
  ([Phase 9C](hardware-validation/PHASE9C_1214_PARALLEL_256K.md)). None of this moves a default: the setup still
  offers 32768 and 65536 stays the measured opt-in; nothing here claims anything for another card or reserve.
- **Optional multi-agent tuning (experimental, off by default, not written by the setup):** with the two conversations
  above, `DS4_YOCO_CONE=1` together with `MAYA_DS4_READ_ROUNDS=3` raised the tokens a waiting conversation wrote
  during the other's 24 K read from 11 to 43 (full-window 1.06 tok/s against 0.27), kept the cone's ~7 % shorter tail
  piece, and cost nothing measurable in prefill, memory or delivery ([Phase 9L-C](hardware-validation/PHASE9L_C_GGUF_HELPER_AND_COMBINED.md)
  §4). The worst single silence stayed ~10 s. Each key alone is described in [SETTINGS.md](SETTINGS.md); the pair was
  measured only in this scenario, on this rig.
- **The §5 tuning block is EXL3's.** `--mmap-experts`, `--ssd-cache` and the engine's own split carry a GGUF pack;
  the `*_EXL3` settings and `EXL3_WMMA` do nothing here, and `KESTREL_DS4_HELPER` / `KESTREL_DS4_HELPER_GB` /
  `KESTREL_DS4_WARM_CAP_GB` are written by the setup for this route by itself.
- **Where the experts land is part of the result.** `--vram-experts 1.0` (the default) and `0.7` each reproduce
  themselves start after start exactly, but differ from each other in 4 of 7 greedy prompts: comparing two runs
  means naming the placement and the binary as well as the model. `--vram-experts 0.7` is also the supported cure
  when the reserve warning will not go away (7372 MiB free here, no warnings), as is the learned keep-aside file
  the engine writes after a second start.

**Known limitation - the engine-internal `DS4_HELPER_PROMPT` does not work on this route.** It is off by default and
no supported installer route writes it. On this pack it initializes and runs the warm-up chunk, but its scratch is
sized by the first chunk the server sees and never grows: every larger prompt chunk then fails with an explicit
engine error (`DS4_HELPER_PROMPT: chunk size grew past N`) and an empty answer, and the engine's read-progress line
can still print the failed rows as read. Nothing wrong is ever presented as an answer - the request ends as an error
with zero generated tokens - but the path is unusable for any real request order
([Phase 9L-C](hardware-validation/PHASE9L_C_GGUF_HELPER_AND_COMBINED.md) §3). The scratch-allocation defect was
subsequently corrected upstream in v1.2.21, which this release's engine base (v1.2.19 plus listed backports) does
not carry. Do not enable it.

## 5. The tuned config

Stop Kestrel (Ctrl+C), open the config file the setup wrote and set its `"args"` and `"env"` to these. Paths in
`<...>` are yours; keep the rest of the file as the setup wrote it.

You can also start from a complete file instead:
[examples/kestrel-ds4-r9700-8060s.json](../examples/kestrel-ds4-r9700-8060s.json) is this config with the server
settings filled in. [examples/README.md](../examples/README.md) shows how to fill in your paths, GPUs and network
access.

The settings are written here under Kestrel's names (`KESTREL_...`). The setup and the dashboard write the same
settings under the engine's own prefix (`MAYA_`, from upstream); either prefix works. Replace the setup's `"env"`
with this one rather than adding to it: where a file has a setting under both prefixes, the `MAYA_` one counts. When
the setup or the dashboard later saves the file, it writes these settings back under `MAYA_`; they mean the same.

```json
"args": ["--pack", "<the pack folder, as the setup wrote it>", "--max-context", "262144", "--tp", "1",
         "--threads", "on", "--mmap-experts", "on", "--reserve-mib", "1024", "--prefill-chunk", "32768",
         "--vision", "on", "--dspark", "on", "--ssd-cache", "auto", "--dspark-conf", "0.4"],
"gpu": [0, 1],
"env": {
  "KESTREL_DS4_HELPER": "1", "KESTREL_DS4_HELPER_GB": "100", "KESTREL_DS4_HELPER_EXL3": "1",
  "KESTREL_DS4_FLOW_HELPER": "1", "KESTREL_DS4_WARM_CAP_GB": "14", "KESTREL_DS4_DSPARK_CUM": "0.2",
  "KESTREL_DS4_PROMPT_PICK": "length:1024", "KESTREL_DS4_ROUTE_FUSE": "2", "KESTREL_DS4_DECODE_TRIM": "12",
  "KESTREL_DS4_LANE_SPIN_US": "200", "KESTREL_DS4_AHEAD_EXL3": "1",
  "EXL3_WMMA": "1",
  "DS4_RING_MB": "auto", "DS4_STREAM_PRIO": "0", "KESTREL_DS4_SLOT_KEEP": "1",
  "DS4_ENGRAM_PREFETCH": "1", "DS4_ENGRAM_CACHE_MB": "4096",
  "KESTREL_DS4_SPEC_STAGED": "1", "KESTREL_DS4_SPEC_STAGED_MIN": "4096",
  "DS4_FILE_HOT_GB": "16", "DS4_X3_FAT_ROWS": "256"
}
```

> **Exactness and opt-in tuning:** The config above runs all 6 routed experts per token for full model quality.
> Optional opt-in settings not enabled by default here: `KESTREL_DS4_RESIDENT_TOPK=3` computes only the 3 heaviest of
> each decoded token's 6 routed experts (faster decode, slightly different answers, like the dashboard's Turbo button);
> `EXL3_WMMA_GFX12=1` enables RDNA 4 matrix-core EXL3 prefill kernels (different FP accumulator grouping/rounding
> than the portable path; see [EXL3_RDNA4.md](EXL3_RDNA4.md)); `DS4_INDEX_TC_GFX12=1` runs the sparse-attention indexer
> on RDNA 4 matrix cores (different FP accumulation order; last bits can differ on long greedy runs); and
> `DS4_PROMPT_LIGHT=64` / `DS4_PROMPT_LIGHT_FILES=64` compute lightly used prompt experts on the helper instead of
> copying them to the lead GPU (not bit-identical to lead-only sum order).

What each one does (more in [SETTINGS.md](SETTINGS.md)):

| Setting | What it does |
| --- | --- |
| `"gpu": [0, 1]` | HIP's GPU numbers, the R9700 first and the 8060S second. `./kestrel.sh --check` shows them; `rocm-smi` numbers the GPUs its own way and can show them reversed. Where HIP numbers the 8060S as GPU 0, write `[1, 0]` (and set up with `--gpus 1,0`) |
| `KESTREL_DS4_HELPER=1`, `KESTREL_DS4_HELPER_GB=100` | the second GPU in `"gpu"` (visible GPU 1, the 8060S) is the helper, with a 100 GB pool of the most-routed experts |
| `KESTREL_DS4_HELPER_EXL3=1` | the helper keeps and computes EXL3 experts itself |
| `KESTREL_DS4_FLOW_HELPER=1` | in a prompt, an expert the helper holds is copied from its pool instead of read from the SSD |
| `KESTREL_DS4_WARM_CAP_GB=14` | 14 GB of experts in host RAM beside the helper's pool |
| `--dspark on`, `--dspark-conf 0.4`, `KESTREL_DS4_DSPARK_CUM=0.2` | DSpark drafting: up to 5 drafted tokens a round (the drafter's own limit), each kept above 0.4 confidence, verified while their combined chance stays above 0.2 (the same tokens as without drafting) |
| `KESTREL_DS4_PROMPT_PICK=length:1024` | prompts of 1,024 tokens or more take the chunked prompt path, shorter ones (most tool outputs) the decode-window path. At 512 the chunked path took ~1K-token tool outputs ~25% faster when their experts were in the page cache, but up to 2x slower when they came from the SSD, and it read ~12 GB from the SSD each time |
| `KESTREL_DS4_ROUTE_FUSE=2`, `KESTREL_DS4_DECODE_TRIM=12` | fewer, fused kernel launches per decoded token (the same results, checked at load) |
| `KESTREL_DS4_LANE_SPIN_US=200` | the CPU lane's threads sleep sooner when idle, leaving the APU more of its shared power for the 8060S |
| `KESTREL_DS4_AHEAD_EXL3=1` | while decoding, the next layer's likely experts are read ahead from the files |
| `EXL3_WMMA=1` | matrix-core prompt kernels for EXL3 on validated architectures (`gfx1151` 8060S); RDNA 4 (`gfx1201`) stays on the portable path unless opted in with `EXL3_WMMA_GFX12=1` |
| `EXL3_WMMA_GFX12=1` *(opt-in, not in the block above)* | matrix-core EXL3 prompt kernels on RDNA 4 (R9700); different accumulator grouping/rounding than the portable path (see [EXL3_RDNA4.md](EXL3_RDNA4.md)) |
| `DS4_INDEX_TC_GFX12=1` *(opt-in, not in the block above)* | the sparse attention's indexer on the R9700's matrix cores: prompts from 64K up read 7-21% faster (250K in 170 s instead of 206 s), shorter ones 1-3% faster, answers the same speed (different FP accumulation order). The log says "the indexer's scores on the WMMAs" at the first prompt |
| `KESTREL_DS4_SLOT_KEEP=1` | conversations are kept across requests and restarts, so a returning agent session isn't read again |
| `DS4_ENGRAM_PREFETCH=1`, `DS4_ENGRAM_CACHE_MB=4096` | a prompt's Engram rows are read ahead, with a 4 GB cache of them |
| `KESTREL_DS4_SPEC_STAGED=1`, `KESTREL_DS4_SPEC_STAGED_MIN=4096` | in prompt chunks of 4,096 rows or more, a layer's first experts are copied while its attention still runs |
| `DS4_PROMPT_LIGHT=64`, `DS4_PROMPT_LIGHT_FILES=64` *(opt-in, not in the block above)* | a prompt chunk's lightly used experts (under 64 rows) are computed on the helper instead of copied to the R9700, including ones read from the files (not bit-identical to lead-only sum order) |
| `DS4_FILE_HOT_GB=16` | the 16 GB of file experts prompts use most are read through the page cache (and read ahead after loading), the rest unbuffered |
| `DS4_X3_FAT_ROWS=256` | a prompt chunk's busiest experts (256 rows or more) are decoded once to FP16 and multiplied with the GPU library's matrix routines |
| `DS4_RING_MB=auto`, `DS4_STREAM_PRIO=0` | the copy ring sized from the measured link; copies at the default stream priority |
| `--mmap-experts on`, `--ssd-cache auto`, `--reserve-mib 1024`, `--prefill-chunk 32768` | experts read from the files in place, a RAM store of whole experts sized to the free RAM, 1 GB of VRAM kept free, prompts read in chunks of up to 32K tokens |

Then start it again with `./kestrel.sh`. It starts the config used most recently in the Kestrel folder, so with
other models installed too, name this one: `./kestrel.sh --config <the config file>`.

You can also keep the tuned config outside the Kestrel folder, as the reference PC does: copy it anywhere (for
example `~/kestrel-configs/kestrel-ds4.json`) and always start it by name:

```sh
cd ~/kestrel && ./kestrel.sh --config ~/kestrel-configs/kestrel-ds4.json
```

A setup run again then leaves your copy alone. A config can carry its own port and address (`"port": 8000`,
`"host": "0.0.0.0"` with an `"api_key"`), or give them on the command line (`--port`, `--host`, `--api-key`).

### What the setup turns off on purpose

v1.2.14 turned several AMD prompt-path optimizations on by themselves. None of them has been measured bit-for-bit
the plain path on this PC's cards (`gfx1151` + `gfx1201`), and greedy decode turns a last-ULP different sum order
into a different answer, so a setup here writes them off and each is an opt-in instead:

| | what it changes | turn it on with |
| --- | --- | --- |
| `MAYA_GLM_HIP_SPLIT_HELPER` | picks the discrete card as lead with the 8060S as its expert helper, instead of splitting the layers | `--env MAYA_GLM_HIP_SPLIT_HELPER=1` |
| `MAYA_GLM_PF_OUT_FP16` | that helper's prompt answers cross to the lead as F16 instead of FP32 | `--env MAYA_GLM_PF_OUT_FP16=1` |
| `MAYA_GLM_PF_X_QUANT` | its activation rows cross pre-quantized (q8_1) instead of in FP32 | `--env MAYA_GLM_PF_X_QUANT=1` |
| `MAYA_GLM_PREFILL_F16_MOE` | a prompt's IQ2 / IQ3 experts through the F16 RDNA kernels | `--env MAYA_GLM_PREFILL_F16_MOE=1` |
| `MAYA_GLM_RDNA_GEMM` | the GLM projections through the built-in WMMA GEMMs instead of hipBLAS / hipBLASLt; left alone for a card with no tuning tables of its own, where it is the only GEMM stock ROCm runs there | `--env MAYA_GLM_RDNA_GEMM=1` |

These are the setup's own keys: the setup after a turn writes them off again for the GPUs chosen now, rather than
carrying one card's answer over to another. `kestrel.sh --report` shows what a config actually runs with.

## 6. Check it

- **A quick test:** `./kestrel.sh --bench` (a few short prompts; decode and prompt speed). Add
  `--config <the config file>` to test a config kept elsewhere, here and with `--report`.
- **Long prompts:** the first prompt after a start is the slowest while the caches fill; time the second one. Watch
  the dashboard's Monitor for where experts are read from (VRAM, helper, RAM, SSD) and for SSD reads that don't stop.
- **If something is slow or fails:** `./kestrel.sh --report` writes a report of the PC, the config and the engine's
  speed lines and prints where it put it; attach that file to a [GitHub issue](https://github.com/iTechMedic/kestrel/issues).

## GLM-5.3-Flash on this PC

The quant, drafter and settings for GLM, with every measurement behind them: [KESTREL_GLM_EXL3.md](KESTREL_GLM_EXL3.md).

## NemoChonk-Nano-95B-A7B-Preview on this PC (experimental)

The reference PC also runs Mistral's NemoChonk-Nano-95B-A7B-Preview on the Maya-L GGUF, as an **optional,
experimental** model — it changes nothing about the DeepSeek route above, which stays the recommended one.

```sh
./kestrel.sh --setup --backend hip --model nemochonk-maya-l --gpus 0,1 --context 32768
```

Two things about it belong with this document's measurements rather than with the engine's:

- **The RAM expert tier is Kestrel's, not the engine's.** Left alone the engine sizes that tier from `MemAvailable`
  read at its own start; on this PC that came back at 17 GiB of 128 GiB, straight after the 57.7 GB model had gone
  through the page cache, and the tier it planned gave **8.6 tok/s with 55 GiB unused** (Phase 13B, and again in
  13F). Kestrel works the tier out from this PC's RAM, the context and the cache type instead — about 30 GiB here,
  which with the R9700's 26 GiB leaves the model resident. `--ram-gb` overrides it.
- **256K is the largest context measured here**, and it is experimental; 32K is the default, and 512K/1M are not
  offered even though the engine takes them.

[Supported quants, GPUs, ROCm versions, memory, limitations, licensing and removal](KESTREL_NEMOCHONK.md).
