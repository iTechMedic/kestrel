# Phase 9L-A — bandwidth headroom and single-variable configuration arms (hardware)

Authorised hardware phase on rig-01, within a 900 s cumulative experiment budget. No engine was
modified, rebuilt or restarted in a new configuration beyond the declared arm variables; no package was
installed; no production setting changed; no prior evidence altered. Worktree
`kestrel-phase8b`, branch `integrate/phase8b-context-guidance`, HEAD `46513732`, the pre-existing
uncommitted `serve/server.py`/`docs/SETTINGS.md` hunks preserved (they are the 9I delivery knobs; the rig
served from its own byte-identical copy of 9J's tree, `a335579e54603f05`). The 9K report was corrected
first, per the review's five points (its "Revision (9L-A preamble)" block).

Labels: `[measured]` = this phase's instrumented number; `[source]` = read from the pristine tree;
`[estimate]` = arithmetic on measured constants; `untested` = not established here.

## 1. Preflight (before any inference)

| check | result |
|---|---|
| rig idle, production stopped | no `maya-ds4`/`server.py` processes, no kestrel systemd unit; nothing was terminated `[measured]` |
| engine identity | `~/phase8a/kestrel/build-hip/maya-ds4`, sha256 `e2e834d00ab5c0c4…` — verified per start from `/proc/<pid>/exe`, not from a banner |
| model / config | Maya-XS 1214 GGUF, `--parallel 2`, 262 144 a slot, `--prefill-chunk 4096` (engine-reported and gate-checked), DSpark on, `DS4_DRAFT_COST` unset, thinking off (9C's arm config `cfg-9j.json`, read never written) |
| environment inheritance | engine env is `start_command`'s, built from the bench config — **not** the shell's `[source]`; serving env from `/proc` (`--expect-front-env`); both gates active from C-2 on |
| GPUs / topology | dev0 R9700 gfx1201 32 GiB (layer lane, PCIe LnkSta 32 GT/s ×16), dev1 8060S gfx1151 UMA (helper, "no target layers", pool 93.7 GB host RAM); `amd_iommu=off` |
| memory at rest | MemAvailable 24.7 GiB, SwapTotal 0 |
| runtime estimate | planned B/C/D/E + A ≈ 800 s; actual accounting in §7 — the budget bound what ran |
| timeouts / cleanup | per-start `timeout`, probe's engine-budget watchdog, floor stops (8 GiB / 2 048 MiB), SIGTERM teardown — exercised for real by the two aborted wiring starts (§6) |

Two starts (15:28:31, 15:29:42) were aborted by my own 60 s wiring-check timeout while the engine was
loading — they ran no workload but did load the engine; they are counted in the runtime accounting (§7)
and kept as `LA-*.aborted-by-timeout`.

## 2. Experiment A — transfer-bandwidth headroom (measured)

`rocm-bandwidth-test` and `rocm-smi` are not installed and installing is not authorised, so the
measurement is a 200-line HIP-runtime diagnostic (`tools/hardware-validation/phase9la-bw.cpp`, built
with g++ against `/opt/rocm/lib/libamdhip64`; loads no model; peer access queried, never enabled:
`can-access lane←dev1: 1`). Evidence: `raw/phase9la-bandwidth-config/bw-run2.txt` (19 rows, `fails=0`).

| path | size | GB/s |
|---|---|---|
| host→R9700, pageable | 64–1024 MiB | 7.15–7.21 |
| host→R9700, pinned | 64–1024 MiB | 7.16–7.22 |
| R9700→host, pinned / pageable | 64–1024 MiB | 7.21–7.22 |
| pinned, 4 transfers in flight | 256 MiB–1 GiB | 7.21–7.22 |
| 8 MiB item, synchronous DMA | repeated | 7.03 |
| host→host `memcpy`, 1 thread (the io leg) | 8 MiB items | 35.05 |
| host→host `memcpy`, 4 threads | 8 MiB items | 41.63 |
| engine's helper branch serialized (memcpy→DMA per item) | 8 MiB items | **5.83** |
| same, double-buffered | 8 MiB items | **7.13** |

Three rates, now separated `[measured]`:

1. **Synthetic transfer ceiling ≈ 7.2 GB/s**, flat across direction, memory type, size and pipelining
   `[measured]`. The ceiling itself is established; **the underlying bottleneck is not identified** — the
   device advertises Gen5 ×16 (≈ 63 GB/s) so the limit sits somewhere in the host↔device path (SoC fabric
   or upstream port, the DMA engine, or the platform route), and nothing measured here distinguishes
   them. Pinned memory buys nothing here (pageable ≈ pinned), and the single-threaded staging `memcpy`
   (35 GB/s) is not the limit. *(9L-B correction: an earlier revision of this report attributed the
   ceiling to the SoC fabric; that attribution was not established by any measurement.)*
2. **The engine's actual memory path** (pool → 1-thread memcpy → pinned staging → DMA, serialized per
   item, as `flow_push` runs it) measures **5.83 GB/s**; double-buffering recovers **7.13 GB/s** —
   99 % of the ceiling. So the *achievable* engine-path rate is ~7.1 GB/s, and the headroom over the
   serialized path is **×1.22**, not ×2.
3. **Effective expert-streaming inside the engine**: B's piece walls against 9H-B's measured piece bytes
   give 27.1–31.1 GB ÷ 5.55–6.07 s ≈ **4.5–5.6 GB/s** (tail: 57.7 GB ÷ 11.36 s ≈ 5.1) `[estimate from
   measured bytes ÷ measured walls]` — already within ~15 % of the serialized-path simulation.

Consequence for the 9K gate: its "≥ ~9 GB/s sustained" precondition **cannot be met by transfer-path
work** — the synthetic peak is 7.2, and the review's own rule applies: the synthetic number is not
authorization. Any ~2× byte-time improvement must come from moving fewer bytes (LIGHT, cone, keep
shaping), not from a faster pipe. Helper-DMA/pipelining is worth at most ~1.2–1.4× on the bytes leg.

## 3. Experiment B — matched baseline (chunk 4096, default scheduler, guard on, hold 64)

One start, `LA-B-1`; guard attestation per request `9hA A … guard=True hold_max=64` `[measured]`.
Workload exactly 9F arm C / 9H / 9J's asymmetric 24 K; thinking off; greedy.

| metric | value | note |
|---|---|---|
| solo decode | **55.1 tok/s** | 500 tokens, 0 gaps > 1 s; matches 9F's 54.1–55.5 |
| solo 24 K prefill @ 4096 | **438 tok/s** (read 54.8 s, one run) | the first big read of the session — cold; see §4/§8 |
| concurrent prefill | **594 / 606 tok/s** (read wall 40.4 / 39.6 s) | n = 2 repeats |
| retention vs 9F reference (1 060) | **56 %** | the established ≥ 80 % criterion, unchanged basis |
| concurrent decode (during read window) | **0.295 / 0.301 tok/s full-window** (12 tokens per 40.68 / 39.85 s window); the first-to-last active-span rate reads 0.47 / 0.48 | engine-side starvation, as 9F–9J; 9L-B review point 1: the historical `tok_s_in_window` key was the active-span rate and understated starvation |
| max client silence | **11.40 / 10.99 s** | = engine piece wall +38…+84 ms; the tail piece |
| cumulative silence (> 1 s) | **40.75 / 39.92 s** | 6 silences per repeat, one per piece |
| full-piece walls | 5.51–6.07 s | engine `READ_PROF`, 5 per read |
| final-piece wall | **11.36 / 10.95 s** | the 3 520/3 534-row remainder — 9K §3's `kYocoMin` edge, reproduced |
| liveness canary | 1 653 hits, p50 2 ms, **max 8 ms** | process responsive throughout |
| floors | vram_free min 2 607 MiB; MemAvailable min 21.8 GiB | above 2 048 MiB / 8 GiB; no OOM, no GPU fault, no fallback |
| answers | decode sha identical across repeats (`c62d2ddaa963`); needles 2/2 HIT; arrive `finish=stop`, decode `finish=length` (350/350); no marker cross-contamination; solo24k answer `51.5571` byte-identical across starts B/C-2/D-1 | |
| prefix reuse / warm-up | decode prompt `cached=208` (warm); arriving prompt `cached=0` (fresh, by design); one unmeasured warm-up before any timed phase | |

## 4. Experiment C — `MAYA_DS4_READ_ROUNDS=3` (partial; concurrent arm untested)

**C-1 is withdrawn** `[source]`: the shell export never reached the engine (the engine's environment is
`ds4-scored-run.py`'s `start_command` env, built from the bench config's `env` dict, not `os.environ`;
`verify_engine` can only check what is *declared*, and nothing was). C-1's numbers are kept as
default-scheduler variance data (§6). The harness was fixed for the rest of the campaign: the arm
variable rides in a derived bench config (`cfg-9la-c.json`, original untouched) and a new
`--expect-engine-env` gate refuses the start unless the config carries it — after which `verify_engine`
checks every declared pair against the engine's `/proc/<pid>/environ`.

**C-2** (`LA-C-2`): `MAYA_DS4_READ_ROUNDS` **verified present in the engine's /proc environ** `[measured]`.
The solo 24 K read ran: **436 tok/s / 55.05 s / needle hit / answer byte-identical to B's** — rounds do
not touch a solo read, as the source says they cannot (`piece_due` only matters while another slot
answers) `[source+measured]`. The concurrent repeat was **skipped whole by the probe's own budget gate**
(42 s of engine budget left, 76 s needed): the concurrent effect of `READ_ROUNDS=3` is **untested**.

## 5. Experiments D and E — untested

**D (`DS4_PROMPT_LIGHT=8`): untested.** D-1 is withdrawn for the same env-injection reason as C-1 — the
engine never saw the variable and printed no LIGHT line, so nothing about the light path's behaviour on
this pack is established. Its solo read (435 tok/s, answer identical) counts as a third cold-solo
default-engine replicate. Unverified prerequisites remain unverified: `light_ok`'s format gate
(`fmt != kFmtMXFP4`) and `file_experts` for this pack are not answerable from the load log `[source]`.
One offline positive: the helper carries **no layers** (`helper CUDA1 … no target layers`), so all layers
sit on the R9700 and `yoco_one_gpu()` — the cone's precondition — is satisfied `[source+evidence]`;
`DS4_YOCO_CONE=1` (which bypasses the `kYocoMin` edge with a per-layer ramp, 9K §3-rev) is therefore a
zero-code byte-reduction candidate that 9L-B can test exactly like C did, with the fixed harness.

**E (`MAYA_LOOP_HOLD_MAX=0`, guard on): untested — budget.** The mechanism is ready and safe to run
(`--expect-front-env MAYA_LOOP_HOLD_MAX=0` reads the serving process's `/proc`; the knob is import-time,
so it needs its own start), but the remaining budget (~70 s) is below the ~115 s a valid start costs.
9J's guard-off substitution therefore still stands unconfirmed live; offline equivalence (§9J §7)
remains the only evidence.

## 6. Methodology incidents (what this phase learned the hard way)

1. **Env injection failure** (C-1/D-1 withdrawn, ~310 s of budget spent on invalid arms). Fixed in-tree:
   config-borne arm variables + `--expect-engine-env` + `/proc` verification; a start can no longer
   silently degrade to the baseline.
2. **Large session-state variance on tokens-per-window**: C-1 (default scheduler, cold session, first
   big read) delivered **35 tokens** in the read window (0.748 tok/s full-window) vs B's **12/12** warm
   (0.295/0.301) — ~3× spread with the *same* engine configuration. 9L-B found one mechanism of this
   family — a near-fully-cached decode prompt lets the decode finish before the read starts, so the read
   runs alone as one full-prompt turn and the window records nothing (the B0-1-r2 class; 9L-B §3) — and
   the probe now gates on measured overlap. **But C-1 itself was fully queued (cached=0, six pieces), so
   its 35-vs-12 remains a session-state variance (cold pacing, draft-policy history) without an
   established mechanism.** Any claim about tokens-per-window needs n ≥ 2 warm repeats.
3. **The cold/warm split of the solo 24 K read at chunk 4096 — answered after this report (9L-B B0)**: three
   cold first-reads measured 435–438 tok/s (54.8–55.2 s, n = 3, same seed, byte-identical answers)
   `[measured]`; 9L-B's warm reads with `cached_tokens=0` measured 424–447 tok/s — **cold ≈ warm**, which
   points at chunk-processing overhead rather than cold pages as the reason the solo read is slow at
   chunk 4096; the precise mechanism (e.g. per-chunk expert re-streaming) is **suggested, not
   independently established**. Warm *concurrent* reads run 39.1–40.4 s.
4. Two aborted wiring starts are counted honestly (§7) and their evidence kept, renamed
   `*.aborted-by-timeout`.

## 7. Comparison table and target evaluation

| arm | solo prefill tok/s | conc. prefill tok/s | solo decode tok/s | conc. decode tok/s | max silence | cum. silence | full / final piece | eff. stream GB/s | min VRAM free / MemAvail | answers | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **B baseline** | 438 (cold, §6.3) | 594 / 606 | 55.1 | 0.295 / 0.301 full-window (active-span 0.47/0.48) | 11.40 / 10.99 s | 40.75 / 39.92 s | 5.5–6.1 s / 11.36 / 10.95 s | 4.5–5.6 `[est]` | 2 607 MiB / 21.8 GiB | needles 3/3, shas stable | 2 |
| C-2 rounds=3 | 436 (cold) | untested | — | untested | untested | untested | untested | — | 2 603 MiB / 19.0 GiB | needle 1/1, sha = B's | 1 (solo only) |
| C-1 (withdrawn) | — | (520, cold, invalid arm) | — | (0.748 full-window, invalid arm) | (12.1 s, invalid) | — | — | — | — | needle 1/1 | variance datum |
| D (LIGHT=8) | untested | untested | — | untested | untested | untested | untested | — | — | — | 0 |
| E (hold=0) | untested | untested | — | untested | untested | untested | untested | — | — | — | 0 |
| A bandwidth | — | — | — | — | — | — | — | path ceiling 7.2; serialized 5.83; pipelined 7.13 | — | — | 19 rows |

Against the original objectives (criteria unchanged after seeing results):

| target | verdict |
|---|---|
| max concurrent silence ≤ 6 s | **not met** in any measured arm (best measured: 10.99 s, baseline tail piece) |
| ≥ 80 % of the 9F reference prefill | **not met**: 56 % (n = 2). Retention vs the matched cold solo@4096 (438) would read 136 % — an artifact of cold-vs-warm and one-run-vs-pieces, reported separately and **not** a substitute criterion |
| solo decode preserved | **met**: 55.1 tok/s (floor ≥ 46) |
| answer quality / slot isolation | **met** in what ran: byte-identical answers within and across starts at fixed config, needles 5/5, no cross-slot markers |
| 256 K capacity per slot | **met** (unchanged config; 262 144 × 2 loaded every start) |
| no GPU faults / OOM / fallback | **met**: floors held (min 2 602.9 MiB / 19.03 GiB), canary max 8 ms, zero failures recorded |

**Hardware runtime accounting**: aborted wiring starts ≈ 126 s; experiment A 12 s (two 6 s runs; the
first crashed on a harness bug — a `CK` macro inside void lambdas — fixed before the measured run);
B 226 s; C-1 154 s (withdrawn); D-1 154 s (withdrawn); C-2 156 s. **Total ≈ 828 s of 900 s.** A valid
start costs ≥ ~115 s, so D-2/C-3/E were left unrun rather than truncating the budget mid-measurement.
Rig restored: no engine or front-end processes, MemAvailable 27.2 GiB at idle, nothing installed, no
system setting touched, all prior evidence untouched; new evidence lives only in
`raw/phase9la-bandwidth-config/` and `~/phase9la/`.

## 8. Recommendations (independent, per the five questions)

1. **`READ_ROUNDS=3` — promising, still unproven.** Its concurrent effect went unmeasured (budget), and
   C-1's "35 tokens" is void as an arm but proves the metric's variance. The knob is free, verified
   end-to-end to `/proc`, and does not touch solo behavior (C-2). One warm repeat (≈ 120 s) settles it;
   do not bank the 9K estimate (~×3 tokens, ~−2 % prefill) as measured until then.
2. **`DS4_PROMPT_LIGHT=8` — viability unknown, not refuted.** It never ran. Before any hardware time,
   settle `light_ok`'s gates (`fmt != MXFP4`, `file_experts`, non-empty per-layer helper set) for this
   pack from source + pack metadata; then one gated start like C-2. Treat numerical drift as expected
   (the source says the sums differ) and gate on the answer-quality suite, not on byte-identity.
3. **Expert-transfer headroom — measured, and smaller than hoped.** The host↔R9700 path is a hard
   ~7.2 GB/s `[measured]`, bottleneck stage unconfirmed (see §2.1's correction); the engine's serialized helper branch runs at
   5.83 and double-buffers to 7.13. Realistic gain from transfer-path work alone: **×1.2–1.4**, and the
   engine is already within ~15 % of its serialized-path simulation. **The ≥ 9 GB/s gate from 9K §7-rev
   is unreachable via bandwidth; only fewer bytes can move both targets.**
4. **Scheduler improvement without an engine change — possible but unproven here.** The knobs exist
   (`READ_ROUNDS`, `READ_SHARE`, `DS4_YOCO_CONE` — the cone's `yoco_one_gpu()` precondition is satisfied
   on this rig `[source+evidence]`, and it directly attacks the tail piece's `kYocoMin` amplification);
   none was exercised concurrently under a valid arm this phase. The baseline's silence is, once more,
   exactly the engine's piece walls (+38…+84 ms), so no delivery-layer change can reach 6 s.
5. **Phase 9L-B should investigate byte-reduction configurations first, not the DMA or yield patch.**
   Ordered: (a) cone (`DS4_YOCO_CONE=1`) and (b) LIGHT (`DS4_PROMPT_LIGHT=8`) as two gated config starts
   (each ~120–170 s, harness already fixed), plus one warm solo read and one `READ_ROUNDS=3` warm
   repeat; (c) helper-DMA/pipelining only as a ~1.2–1.4× micro-lever, explicitly **not** justified by
   the synthetic 7.2 GB/s alone; (d) the O2′ yield patch only after (a)/(b) demonstrate a real byte-rate
   gain — at 7.2 GB/s it still cannot meet ≤ 6 s at ≥ 80 % (9K §6-rev stands, now with the ceiling
   measured rather than assumed).

Stop. Phase 9L-A complete within budget; nothing implemented, committed, pushed or deployed; the rig is
idle; awaiting authorization for 9L-B.
