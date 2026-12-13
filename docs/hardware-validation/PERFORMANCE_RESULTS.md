# Performance — Strix Halo 8060S + R9700 over OCuLink

Two kinds of number live here. §1 (interconnect) and §3 (quiet-box A/B throughput) are the ones to
quote: measured with no other engine on the box and no instrumentation attached. §2 and §2b are
**diagnostic only** — those runs carried an `LD_PRELOAD` HIP interposer and/or a 14-way compile, and
their rates are several times below the clean figures for that reason. §4 is how to re-measure.
Every caveat sits next to the number it limits.

## 1. Interconnect — measured, idle box

Tool: `tools/hardware-validation/khv-peerprobe.cu` (standalone HIP, built with
`/opt/rocm-10.1/bin/hipcc -O2`), raw output `raw/peerprobe.txt`.

PCIe topology, from sysfs (`current_link_speed` / `current_link_width`):

```
00:03.1  Strix Halo root port                 16.0 GT/s PCIe x4   <- the OCuLink uplink
65:00.0  enclosure upstream port              16.0 GT/s PCIe x4
66:00.0  enclosure downstream port            32.0 GT/s PCIe x16  <- card's own capability
67:00.0  Radeon AI PRO R9700 (gfx1201)        32.0 GT/s PCIe x16
c0:00.0  Radeon 8060S (gfx1151)               16.0 GT/s PCIe x16
```

The enclosure advertises Gen5 x16 inside; the uplink to the APU is **Gen4 x4**, ≈ 7.9 GB/s payload
per direction, and that is what everything else has to fit.

512 MiB buffer, filled on the R9700 from an index-derived pattern, payload verified by reading the
whole buffer back and summing on the CPU (the first version summed on the GPU and its own total
moved between runs of an untouched buffer, so it certified nothing — see the header comment):

| measurement | best of 5 | throughput | verdict |
| --- | --- | --- | --- |
| `canAccessPeer` R9700→APU / APU→R9700 | — | — | **1 / 1**, `hipDeviceEnablePeerAccess` rc=0 both ways |
| peer copy R9700 → APU | 76.58 ms | 7.01 GB/s | at the x4 ceiling |
| peer copy APU → R9700 | 75.97 ms | 7.07 GB/s | symmetric |
| peer copy, async API | 76.52 ms | 7.02 GB/s | same |
| staged: R9700 → pinned host → APU | 86.30 ms | 6.22 GB/s effective | 76.5 + 6.7 ms legs |
| leg: R9700 → pinned host | 76.53 ms | 7.02 GB/s | the only leg that crosses the link |
| leg: pinned host → APU | 6.71 ms | 79.99 GB/s | stays in APU DRAM |
| local copy on R9700 | 1.99 ms | 270.07 GB/s | timer sanity, ≈ GDDR6 |
| local copy on 8060S | 5.07 ms | 105.93 GB/s | timer sanity, ≈ LPDDR5X |
| payload integrity, all four transfers | — | — | **byte-exact** (host-summed checksum MATCH) |

What it means for the engine: the split's window hop moves `hc × n_embd × 4` bytes per token
(`src/core/glm_window.cu:1710`), and today each hop pays the crossing leg *plus* a second host-side
copy that the engine itself accounts as `pcie 7.4 GB (ram 7.40, …)`. A peer hop is **~10 % cheaper**
on the bytes (76.6 vs 86.3 ms per 512 MiB) and removes the host copy and its pinned-buffer traffic.
On a 7.4 GB prefill-shaped hop sequence that is roughly 0.1 s saved — real, but it will not
out-argue a slow link. The link, not the transport choice, dominates.

## 2. Throughput so far — indicative only

Every arm below ran while `ninja -j14` was compiling the ROCm 10.1 trees (load average 12–16), and
GLM decode is partly CPU-side (expert routing, draft verification). Reproduce the mistake before
trusting these: the same arm measured twice under different load moved by more than any A/B gap.

| run | config | median decode | note |
| --- | --- | --- | --- |
| `mix0` / `mix0r` | B, 1 322-token prompt, 16 new | 2.23 / 2.23 tok/s | build load |
| `mixA` / `mixA1` | A, same | 2.21 / 2.21 tok/s | build load |
| `mix1p` | B, same, peer flag on | 2.65 tok/s | build load easing |
| `p-B1` | B, 8 short forced-answer prompts, ~300 new | 13.2–22.1 tok/s | build load |
| `p-A1` | A, same prompts | 15.6–22.1 tok/s | later, lighter load |
| `stress` | B, 256-token prompts | 12.16 tok/s median | build load |
| `cycles` | B, warm, 1 024-token prompt | 24.5–24.8 tok/s | one cycle only |
| `sigint` | B, 5 112-token prompt | 16.69 tok/s | interrupted at 701 tokens |

First-token latency followed the same pattern (6.8 s under load for a 1 322-token prompt, 1.2 s for
a short prompt once the compile finished). Model load there appeared to take ~150 s; the clean
sweep of §3 measures **55-65 s** from process start to `/health ok`, so the 150 s figure was the
interposer and the compile load, not the loader.

**No A-versus-B performance claim is made from these.** The `p-B1` versus `p-A1` pair in particular
differs by run order, not by code.

## 2b. Drafter-configuration arms (interposer loaded — answer quality only, not throughput)

The `khv-df2.sh` batch ran with no other engine and no compile load, but **with the interposer
loaded**, so its column of decode rates is about four times too low (§2, correction below) and only
its answer-quality column is evidence. Configuration of the batch: eight 1 024-token prompts, 64 new
tokens, temp 0, sequential arms, ROCm 10.1 binaries, `--dflash` with `MAYA_GLM_MTP_DECODE=0`. The
equivalent interposer-free arms are `Bd` and `Bd_p2p` in §3.

| arm | tree | window | transport | median decode | stream TTFT | answer quality |
| --- | --- | --- | --- | --- | --- | --- |
| `dfq0` | B | batched | staged | 8.02 tok/s | 5.454 s | coherent |
| `dfq1` | B | pipelined | staged | **8.21 tok/s** | 5.471 s | coherent |
| `dfq2` | B | pipelined | peer | 7.70 tok/s | 5.475 s | **corrupt (H1)** |
| `dfq2r` | B | pipelined | peer | 7.79 tok/s | 5.420 s | **corrupt (H1)** |
| `dfA2` | A | pipelined | peer | 7.55 tok/s | 5.479 s | **corrupt (H1)** |

* **No speed-up from the peer hop is visible** in this batch (7.70 and 7.79 tok/s against 8.21 tok/s
  staged, TTFT within 1 %) — see the correction below before reading any of these rates as
  performance. The geometry says why the flag was never going to move decode: the pack has
  `n_embd = 4096` (`token_embd.weight`) and four hyper-connection rows (`blk.N.hc_*` carry 16 384
  rows), so a token's hop is 65 536 bytes — the interposer records the hop as exactly that size —
  which at 7 GB/s is ≈ 9 µs out of the ≈ 125 ms a decode token costs at 8 tok/s: **0.008 %**. Making
  that copy 10 % cheaper is worth about 1 µs a token, i.e. nothing measurable. The apparent −5 % is
  not the copy either: the corrupt arms stream different tokens, which route to different experts and
  change the expert-cache hit rate, so peer-versus-staged rate is confounded while H1 stands. The
  honest reading is *no measurable gain in this configuration*; where the 4×x4 OCuLink link really
  costs time is the prompt path and expert staging, which move megabytes and gigabytes per token
  batch (`pcie 7.7 GB` per prefill in the engine's own accounting).
* Pipelined against batched, both staged: +2.4 % decode. Small, on a two-part split where the
  documented win belongs to three parts and up.
* A-vs-B spread in the same configuration is 1.9 %, i.e. below the run-to-run spread of the corrupt
  arms (5 %) — consistent with "the patch changes throughput by nothing measurable".

### Correction: those five arms carried the interposer

Every `khv-df2.sh` config sets `LD_PRELOAD=/tmp/khv/p2p-shim.so` to count peer calls, and the shim
intercepts every HIP call — a first arm run **without** it on the same pack, split and prompt size
decodes at **31.9 tok/s** (`khv-bench-quiet.sh smoke 1024 2 128 A`), roughly four times the 8 tok/s
those arms report. So the numbers in the table above are valid as *answer-quality* and *peer-counter*
evidence, and as a comparison within that batch only. They are **not** throughput measurements, and the
"peer hop is 5 % slower" line drawn from them does not stand: with the shim in both arms the
difference is inside a perturbed baseline, and the corrupt arms stream different tokens anyway. The
defensible A/B and peer/staged throughput numbers are the `khv-bench-quiet.sh` sweep in §3, which loads
no interposer at all — and there the peer arm's *output is corrupt*, so its rate is reported as
unusable rather than as a number.

## 3. Quiet-box throughput - the defensible numbers

Measured 2026-11-28 16:12-16:21 (host local) with `tools/hardware-validation/khv-bench-quiet.sh
`quiet 1024,8192 2 128``, after the script's own idle-box check passed (no engine, no validation
wrapper running). One warm-up request per size, then two measured requests, `temperature: 0`,
`stream: true`, 129 streamed tokens; decode rate = `(tokens-1)/(t_last_token - t_first_token)`;
identical pack, args, port assignment, production `/opt/rocm-10.1/lib` runtime, **no `LD_PRELOAD`**.

| arm | binary | draft | `MAYA_GLM_P2P` | decode @1024 | decode @8192 |
| --- | --- | --- | --- | --- | --- |
| `A` | pristine | MTP | 0 | 33.11 (32.71-33.51) | 32.43 (32.12-32.74) |
| `B` | corrected | MTP | 0 | 32.48 (32.38-32.57) | 31.62 (31.57-31.67) |
| `A` again, last in the sweep | pristine | MTP | 0 | 32.47 (32.40-32.54) | 31.62 (31.57-31.66) |
| `A`, third pass, prompt cache off | pristine | MTP | 0 | 34.30 | 34.21 |
| `B`, third pass, prompt cache off | corrected | MTP | 0 | 35.10 | 33.66 |
| `Bd` | corrected | DFlash2 + pipelined window | 0 | 24.62 (23.84-25.41) | 25.25 (24.45-26.05) |
| `Bd_p2p` | corrected | DFlash2 + pipelined window | **1** | 22.26 (22.24-22.28) | 22.06 (22.02-22.10) |

Rates are tok/s. Raw: `raw/perf/bench-quiet-*.json`.

**A versus B: no measurable difference, and here is the control that proves it.** The single-pass
delta is -1.9 % and -2.5 %, which would normally invite a "regression" reading. The sweep happened
to run arm `A` a second time at the end, and that repeat lands on **B's numbers to 0.03 %**
(32.47/31.62 against 32.48/31.62). The first arm of a sweep is about 2 % faster than every later
arm on this box, whatever it is. So: single-pass A-vs-B differences under ~2 % on this rig are run
order, and the patch is throughput-neutral within measurement noise in the configuration where its
new paths are inert.

**The drafter choice matters roughly ten times more than the patch.** DFlash2 with
`MAYA_GLM_WIN_PIPE=1` decodes at 24.6-25.3 tok/s against MTP's 32.5 - about **-24 %**. The comment
in `maya.py:10311-10313` (DFlash 2 "+16-20 % on a 7900 XT and Strix Halo split-24 layout") does not
reproduce on this rig in the configuration tested; both `Bd` arms run the patched binary, so this is
not a patch effect, but it is worth a look before anyone ships that default change.

**Peer hop: no gain measured, and this arm's answer is not usable.** `Bd_p2p` is -9.6 % at 1024 and
-12.6 % at 8192 against `Bd`. Treat the size of that number as indicative only: finding **H1** shows
the peer arm's output is corrupt, so it streams a different token sequence and executes a different
expert set. What survives is the direction, plus the geometry argument of §2b (a ~64 B/token hop
against ~60 MB/token of local expert traffic) and the standalone probe's result that a 512 MiB peer
copy runs at PCIe line rate with **zero bytes of GTT traffic**, i.e. nothing in this engine's
steady state that the mapping could accelerate.

### Power, clocks and temperature during decode

`khv.py power` samples both cards' hwmon sensors every 2 s while one 512-token greedy generation
runs (`cfg-Bd`, DFlash drafter, staged hop): 27.88 s wall, first token at 6.5 s, ~23.9 tok/s. Raw:
`raw/perf/power-power-Bd.json`. Idle before the run: R9700 27.3 W.

| sensor | min | median | max | ceiling |
| --- | --- | --- | --- | --- |
| R9700 `power1_average` | 100 W | 125 W | 176 W | software cap 210-330 W, default 300 W |
| R9700 `freq1_input` | 1.83 GHz | 2.36 GHz | 3.22 GHz | — |
| R9700 `temp1_input` | 37 °C | 39 °C | 41 °C | critical 110 °C |
| R9700 `gpu_busy_percent` | 67 | 73 | 100 | 100 |
| 8060S `power1_average` | 141 W | 144 W | 147 W | — |
| 8060S `freq1_input` | 2.82 GHz | 2.84 GHz | 2.85 GHz | — |
| 8060S `temp1_input` | 50 °C | 54 °C | 58 °C | — |
| 8060S `gpu_busy_percent` | 100 | 100 | 100 | 100 |

Two things worth more than the numbers themselves. **Nothing here is thermal or power throttled**:
the discrete card peaks at 176 W of a 300 W default cap and 41 °C of a 110 °C limit, and its clock
swings 1.8-3.2 GHz token by token, which is DVFS chasing a workload that waits on memory rather than
on the shader. **And the APU side is the saturated one**: `gpu_busy_percent` pinned at 100 with the
R9700 at 73 % median, at a constant 2.84 GHz — the Strix half of the split-24 layout is where the
sustained work sits (expert streaming out of shared LPDDR), so a "put more layers on the R9700"
tuning instinct should be tested against this, not assumed.

### Load, memory and GPU state

Median of the arm's own samples; `raw/sysfs-quiet-*.csv` holds the 2 s series.

| metric | `A` | `B` |
| --- | --- | --- |
| wrapper start -> `/health` `ok` (includes model load) | 55 s | 65 s |
| first request (cold: 1024-token prefill + 64 tokens) | 10.3 s | 10.4 s |
| R9700 VRAM in use while serving | 31.19 GB (87 % busy) | 31.04 GB (87 % busy) |
| R9700 GTT in use while serving | 18.8 MB | 18.8 MB |
| Strix Halo GTT in use (expert pool in shared LPDDR) | 53.65 GB | 53.65 GB |
| Strix Halo iGPU VRAM in use | 0.21 GB | 0.21 GB |
| system RAM used (`dfc`, whole box) | ~33 GB | ~33 GB |
| after a clean stop | R9700 back to 59 MB, GTT 0 | same |

Two observations. The 10 s gap between the two load times (55 s vs 65 s) is one sample each and the
page cache was warmer for the later arm in both passes, so no claim is made from it. And the R9700
GTT counter sitting at 18.8 MB while a 24-layer split serves traffic is the runtime counterpart of
the probe result: the peer mapping exists, the staged path never puts window data through it.

### Prompt throughput

Neither the TTFT nor the "prompt tok/s" of the sweep above is a prefill measurement, and the reason
is worth recording because it made two earlier drafts of this document wrong: **time-to-first-token
here measures the stream, not the model.** With the MTP drafter the first `data:` event arrives
~0.2 s after submit whatever the prompt — 8 192 nominal tokens over 0.216 s is a nominal 38 000
tok/s, which no prefill on this hardware does — while the same probe against the DFlash window
reports 6.5 s for 1 024 tokens. Turning the engine's prompt cache off (`PC=0`) changed nothing,
because the cache was never the explanation.

So prefill is measured directly: one greedy `max_tokens=1`, non-streaming request per size, on a
*different slice* of the corpus so nothing is cached, wall time from submit to complete response,
numerator from the server's own `usage.prompt_tokens`. Raw: `raw/perf/bench-pf-*.json`.

| arm | nominal | tokens counted | prefill wall | prefill tok/s |
| --- | --- | --- | --- | --- |
| `A` pristine | 1 024 | 1 385 | 6.23 s | **222.3** |
| `B` corrected | 1 024 | 1 385 | 6.31 s | **219.5** (-1.3 %) |
| `A` pristine | 8 192 | 9 265 | 28.12 s | **329.5** |
| `B` corrected | 8 192 | 9 265 | 28.21 s | **328.4** (-0.3 %) |

`nominal` is what the harness asks for at ~4 characters per token; the engine's tokenizer counts
1.35x that for this corpus, which is why the numerator is 1 385 and not 1 024. Prefill is *faster per
token* on the longer prompt (streaming the experts up amortises), and 220-330 tok/s is the cost of
the split layout reading experts out of shared LPDDR rather than anything the patch touches. **No
A-versus-B difference is present**: -1.3 % and -0.3 % at two sizes, and the decode rates of this
third pass (A 34.30/34.21, B 35.10/33.66 tok/s) straddle zero the same way §3's first two passes did.

## 4. How to re-measure this box without any measurement traffic of its own

**Who else was on the box.** For part of this session a llama.cpp server was resident here
(`~/qwen-bench/llama.cpp/build/bin/llama-server`, ~6.7 GB RSS, `127.0.0.1:11434`). It took no requests
and showed 0 % GPU utilisation between arms, and by the end of the session it was gone; whether it had
anything to do with the tooling running this validation is unresolved, and
`HARDWARE_ENVIRONMENT.md` ("Contention") keeps the whole account rather than a confident one. What can
be bounded is the part under control: our own engine never ran twice at once, and the harness enforces
that.

Before measuring on a box you care about, check for tenants rather than assuming their absence — and
match the process exactly, because `pgrep -f` also matches your own command line:

```sh
uptime                                              # somebody else's load
pgrep -a -x llama-server                            # a resident model server
ss -tln | grep -E ':11434|:8080'
```

If one is present, and it is **not** what your own session depends on, stop it with its own tooling
(here `~/qwen-bench/off --yes`, back with `~/qwen-bench/on --yes`). That command kills whatever that
server serves, including an agent session, so check before running it.

The script refuses to start while another engine or validation wrapper is live, writes
`~/khval/perf/bench-<tag>-<arm>.json` per arm, and prints the B/A, Bd/A and Bd_p2p/Bd deltas.
Arms: `A` (pristine + MTP), `B` (corrected + MTP), `Bd` (corrected + DFlash2 staged),
`Bd_p2p` (corrected + DFlash2 + `MAYA_GLM_P2P=1`). Prefill comes from the `max_tokens=1` probe, so it
is unaffected by the engine's prompt cache; `PC=0` additionally writes `--prompt-cache 0` into the arm's
config, which is what makes the repeated decode requests honest about their TTFT.
