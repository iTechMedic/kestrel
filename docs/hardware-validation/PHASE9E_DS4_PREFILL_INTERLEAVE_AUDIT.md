# Phase 9E — Why a decoding conversation stops while another slot reads a long prompt (DS4, `--parallel 2`)

Audit date 2026-12-19. **Read-only**: no engine run, no rebuild, no download, no upstream pull, no commit, no
production change. Tree audited: this worktree, branch `integrate/phase8b-context-guidance` — the source of the
validated engine `maya-ds4` `e2e834d0…` (built from its ancestor `46513732…`, per 9B §2). Provenance reference:
`upstream/main` = `f8cbd3e0` (Maya v1.2.19), an ancestor of `HEAD`.

**Answer in one line.** Nothing is broken and nothing Kestrel added is at fault: DS4 interleaves decode with prefill
**only between read pieces**, a piece is `chunk × pipeline stages` = **32 768 tokens** on this machine (GGUF file-experts
+ single layer device + `chunk_default`'s silent raise to `kMaxChunk`), and the only finer seam inside a run —
`Model::set_yield` — is armed solely when the reader is alone and can fire only at a chunk boundary. A 24 000-token
prompt is therefore *one* piece inside *one* unbreakable run, which is exactly the 22.8 s / 24.2 s of total silence that
Phase 9D measured. The mechanism can be made fine-grained; **the two performance targets as written
(< 1 s interruption with ≥ 90 % of prefill throughput) cannot both be met on this rig by interleaving**, because every
extra piece costs a chunk-refill of the streamed experts.

---

## 1. Root cause, link by link (measured on 9D, cited to source)

| # | Link | Where |
|---|---|---|
| 1 | The serve loop is **one thread running one event at a time**; a turn cannot be preempted. Reader lines outrank turns, but a running turn owns the engine until it returns | `src/ds4/ds4_main.cpp:2645-2648` (comment), events `kTurn`/`kLine` `:2649`, `eng.run()` `:3226`, `ds4_evt.hpp:3, 119` |
| 2 | Turns alternate **piece → round → piece → round**: a read turn runs whenever a prompt is being read and the rounds since the last piece are due; a decode round runs only in the `else` | `queue_turn` `ds4_main.cpp:3110-3131`, the gate `:3117` `if (!read_line.empty() && (!answering \|\| piece_due())) read_turn_next(answering); … else round_turn();`, `piece_due` `:2657-2661` (`kReadRounds` = 1, `:2373, 2382`) |
| 3 | `round_turn` **excludes reading acts** (`if (a.reading \|\| a.inflight) continue;` `:2743`): a reading slot's tokens never join a decode step. There is no mixed prefill+decode batch anywhere in this engine — the family contract says so verbatim: *"the prompt path and the decode cannot share a step"* (`include/maya/core/prefill_pieces.hpp:5`) | `ds4_main.cpp:2737-3085`; `step_runs` (`ds4_model.cu:28325`) refuses a step of more than `kWin` = 16 rows (`:28363`) |
| 4 | A piece's size has a **floor of one chunk × one stage**: `read_piece = prompt_chunk() × pipeline_stages() × MAYA_DS4_READ_PIECE(1)`, and `prompt_piece` feeds `min(feed_unit, remaining, piece)` in one `feed` call, with `feed_unit() = max(chunk, max_context)` = 262 144 | `ds4_main.cpp:2379-2380`, `one_piece` `:2537`, `read_turn_next` `:3089-3095`, the feed and `Model::fed()` hand-back `:2000-2019`; `ds4_model.cu:29069`, `src/ds4/ds4_model.hpp:273` |
| 5 | **On rig-01 that floor is 32 768 tokens.** GGUF pack ⇒ `file_experts` ⇒ `chunk = kVlRows` = 8 192 (`ds4_model.cu:4709, 4730`; `ds4_kernels.cuh:175`), then `chunk_default()` silently raises it to `kMaxChunk` = 4 × 8 192 = **32 768** (`:4734`, `:6165-6200`, `:1367`) because `borrow_wanted()` is true for one layer device (`:3076-3079`); the multi-GPU CPU-lane sizing block that could pick a smaller chunk never runs, since it needs `devs.size() > 1` and the 8060S is an expert *helper*, not a layer device (`:4743-4767`; `helper_parse` removes it from the layer ids, `:17135`; 9D config `MAYA_DS4_HELPER=1`, "40 layers on 1 GPU(s)"), and the gfx11 cap is inert on gfx1201 (`:6204`). `pipeline_stages()` = 1 (`:29125`) | measured, not inferred: `raw/phase9d-draft-cost-parallel/B-2/engine.log:14` — *"prompts in chunks of 32768"* — and 9B §"Liveness": the `reading the prompt: N of 261 716 tokens` lines advance in 32K steps |
| 6 | So `one_piece(24 000 tokens)` is true, the whole prompt goes into one `feed`, and inside a run of **one** chunk the only exits are `cancel` (STOP of that rid) and `yield`. The yield is armed only when `yield == alone`, and its predicate is "an input line was posted" — never "a decode round is pending" | `read_turn` `ds4_main.cpp:2516-2519` (`if (yield) m.set_yield([&] { return lines_posted != lines_taken; })`), call site `:3094` (`…, alone)`); model side `ds4_model.cu:24983` (`run_yields = yield_to != nullptr && !lm && !logits_all`), the yield's chunk-boundary halt and its short count `:23040-23048, 25096-25105` |
| 7 | Device level confirms it: **one compute stream per device**, used by both paths, and a decode step ends with a whole-stream `cudaStreamSynchronize` | `d.st` created at `ds4_model.cu:4258`; the chunk path runs on it in `run_dev_chunks` (`:22797`, called `:25007`), the decode step's helper share and its whole-stream wait are `:28426, 28452` |

Consequence, and it matches every number 9C and 9D measured: at 24 K the reader produces **one** boundary in 22.8 s
(the single token the decoding slot did emit, with `itl_p50` 0.1 ms, is the round that ran at that boundary — arm B's
own metric: `longest_silence_ms` 24 142.3 = 100 % of the prefill window, `tokens_in_window` 1). At 262 K the read is
8 chunks, i.e. 8 boundaries in ~240 s — the same effect seen in 9C as the answering slot's **0.58 tok/s** trickle.
`DS4_DRAFT_COST` cannot touch this (9D §5, and `round_turn` never consults it for scheduling).

**Upstream, not Kestrel.** `maya-ds4` is written in-tree by Project Maya (Kestrel tracks `mw00/project-maya`;
`third_party/` holds licences, `ggml` headers/patches and EXL3, not a forked engine). Every link above is upstream code,
present unchanged in `upstream/main` (`read_piece`, `piece_due`, `queue_turn`, `one_piece`, `MAYA_DS4_READ_*`,
`feed_unit`, `kMaxChunk`, the borrow raise): the scheduler and piece rule arrived in `a73bdbcb` (2026-10-29, PR #587),
the chunk-borrow sizing in `bc6143fe` + `1ab2829d` (2026-11-02). Nothing was dropped from upstream: Maya never had
mixed batches, and its finer mechanism (below) exists only for the GLM/qwen4-family engine.

---

## 2. Can existing knobs already interleave? Mostly no; two config-only levers exist

| Knob (read at) | True effect | Use here |
|---|---|---|
| `MAYA_DS4_READ_ROUNDS=<n>` (`ds4_main.cpp:2382`) | n decode rounds per running answer **between pieces** | useful, powerless while a piece = the whole prompt |
| `MAYA_DS4_READ_SHARE=<percent>` (`:2383`, `piece_due` `:2657-2661`) | answers write for that *share of time* between pieces; shipped docs: helps a short answer beside a long read (20 %: 15-30 s instead of 56 s for a 24-token answer beside a 101 K read) but delays long reads' first token (`docs/SETTINGS.md:745-747`) | same limitation |
| `MAYA_DS4_READ_PIECE=<n>` (`:2373, 2379-2380`) | piece = n chunks a stage; `env_count` falls back to the default unless n > 0 (`:2374-2378`) ⇒ **floor 1 chunk** | cannot go below 32 768 here |
| `MAYA_DS4_READ_SLOTS=<n>`, `MAYA_DS4_READ_ORDER`, `MAYA_DS4_READ_PROF` (`:2366-2398`) | width / order / logging of the read turn | unrelated to granularity |
| `--prefill-chunk N` (arg `:4250` → `ds4_model.cu:4730`) | sets the chunk outright ⇒ sets the piece floor ⇒ **the only shipped lever that splits a ≤ 32 K prompt** | works, but retunes *every* read, including a lone request's |
| `DS4_CHUNK` (`:4732`, "tests: down to 16") | same, test override | the cheap way to measure the cost curve |
| `DS4_BORROW=0` (`ds4_model.cu:3076-3079`: unset means on for one layer device; gate of the raise at `:6168`) | would leave chunk at 8 192 ⇒ piece 8 192 < 24 000 ⇒ a 24 K read becomes 3 pieces with rounds between | plausible env-only mitigation, unmeasured; also a lone-read cost |
| `--prefill-chunk 0` | `chunk = 0` (`ds4_model.cu:4731`) ⇒ `feed_unit()` returns `kWin` = 16 (`:29069`): reads run as windows of 16 tokens, so they self-interleave constantly | prefill collapses; the engine treats "windows of 16" as the last-resort path (`:1491, 4666-4667`) |
| `MAYA_GLM_PREFILL_INTERLEAVE` / `_GAPS` / `_MIN_CHUNKS` | the *GLM/qwen4* engine's versions of this feature (`src/program/generate.cpp:1260-1269`, `include/maya/core/prefill_pieces.hpp`, `prefill_gaps.hpp`, `docs/SETTINGS.md:145-147`) | **DS4 never reads them** |

`MAYA_DS4_PIPE` pipelines decode rounds only, needs a layer split (≥ 2 layer groups) and `MAYA_DS4_PIPE_MIN`
conversations (default 4); with one layer device and a helper it is off (`ds4_main.cpp:2670-2682`).

---

## 3. The design already exists in this repository — for the sibling engine

`MAYA_GLM_PREFILL_INTERLEAVE=<tokens>[,<rounds>[,cut]]` (contract in `include/maya/core/prefill_pieces.hpp:1-16`) is
exactly the requested behaviour, described as *"Sarathi-Serve's chunked prefill, done as alternating calls here: the
prompt path and the decode cannot share a step"*: pieces of N tokens (≥ 256), `rounds` decode steps for every running
request between pieces, `exact` pieces aligned to the uncut read's chunks or `,cut` pieces of exactly N tokens for
shorter stalls. `MAYA_GLM_PREFILL_GAPS=<percent>[,max gap ms]` (`include/maya/core/prefill_gaps.hpp:1-30`, engine side
`src/core/glm_prefill.cu:6033-6120`) goes one step further: the read stays **one** call and the other requests decode in
the pipeline's idle boundaries, with a default gap ceiling of 4 000 ms and a due-policy
(`prefill_gap_due`) so short chunks do not spend the whole share on gaps. Both carry the same honest caveat, quoted:
interleaving is **"not bit-exact"** because *"a gap's decode can move experts into this card's spare slots, so the next
chunk can find other experts resident, staged or on the CPU lane than the uncut read does, and sum their outputs in
another order"*.

DS4 already has the pieces of a port: a resumable part-reader (`Model::feed_plan` / `Model::feed_part`,
`src/ds4/ds4_model.hpp:112, 274-288`) that keeps the borrowed expert room between its parts (`lend_hold`,
`ds4_model.cu:24012, 25109-25110`; `DS4_PROMPT_KEEP_LEND=0` hands it back), the yield seam end-to-end (`set_yield` →
halt at a chunk every device reaches → `Model::fed()` short count → resumed by the next piece, `ds4_model.cu:23040-23048,
25096-25105`; `src/ds4/ds4_main.cpp:2003-2018, 3094`), and three
purpose-built self-checks upstream wrote for precisely these invariants: `--parts-check` (a prompt read whole vs in
parts **with another conversation read and stepped between every two parts**, asserting identical last-row logits, same
greedy continuation, same checkpoint state), `--multi-check` (N conversations' rows vs each alone), `--marks-check`
(restore points inside one read) — `ds4_main.cpp:4323-4325`, bodies `:3266`, `:3852`, `:4007`. The policy math has a
unit-test template in `tests/core/prefill_pieces_test.cpp`, and upstream tuned the READ_* family with
`tools/ds4/agent_bench.py`.

---

## 4. Device-level constraints any implementation inherits

* **One stream per device.** The chunk path launches on `d.st` in `run_dev_chunks` (`:22797`) and so does the decode
  step, whose expert share is the same `helper_window` the chunk path uses (`:28426`); the step then ends in a
  whole-stream `cudaStreamSynchronize(d.st)` (`:28452`). Overlap is impossible today in either direction: host-side
  (blocking turn) and device-side (FIFO stream + whole-stream wait). True concurrency needs a second compute
  stream plus replacing that step-wide sync with event-scoped waits — an engine change well above the scheduler.
* **Scratch is keyed by (device, stream)** and is shared by both paths — correct only because the stream is FIFO
  (`src/ds4/ds4_gguf.cu:1530`; `ready`-event hand-offs exist where a scratch buffer crosses streams, `src/ds4/ds4_iq.cu:3012, 3062`).
* **The expert lane is a single ordered queue shared by both paths.** Decode's per-layer `helper_window` jobs
  (`:17780`, called from the step at `:28426` and from the multi path at `:25476`, both commented "in seq order") and the
  prefill's light-expert jobs (`rh_p_early` / `rh_p_lead` / `rh_p_join`, `:22185, 22257, 22351`) are served one at a time
  by the single `helper_loop` thread in publish order (`:5893, 17794`). An
  interleaved design that does not give decode's lane jobs priority will make the decode step inherit the prefill's
  queue latency — the round gets scheduled and still arrives late.
* **Chunk buffers shrink with the chunk; nothing must grow.** `Chunk`'s arena is laid out at chunk size (`:6124`,
  `:6438-6442`) or borrowed from the VRAM experts' tail slots (`:865-870`) and returned per run (`borrow_begin` /
  `borrow_end`, `:2503-2506`); `chunk_fallback` already halves the chunk when VRAM is short (`:6268, 6315`). Per-slot
  state (rings, `ckv`/`ik`, drafter rings, checkpoints) is separate by construction (`alloc_seqs` `:11905-11963`) and
  swapping it is pointer-repointing plus host moves, no copies (`seq_park`/`seq_unpark`/`seq_point`, `:11985-12010`) — so
  more piece boundaries cost microseconds, not memory.
* **Per-piece fixed cost is the whole story.** Each chunk-streams the CPU-lane experts it needs
  (`:4708-4711`), pays the routing→bounds `cudaStreamSynchronize` round trip (`:22212`), the streamed-expert ring ramp
  and the Engram waits, and `c.items` is cleared at every run start (`:22838`) so a separate piece-run re-pulls the
  hot experts **unless the lend is kept across pieces** (`lend_hold` `:24012, 25109-25110`, already the `feed_part` behaviour).
  Expert *placement* (2 611 in VRAM / 13 133 in the helper pool) is fixed at load and is not changed by chunk size.

---

## 5. Options

| # | Change | Granularity reached | Effort | Risk |
|---|---|---|---|---|
| O0 | **Measure first, no code**: sweep `DS4_CHUNK` / `--prefill-chunk` (32 768 → 8 192 → 4 096 → 2 048) × `MAYA_DS4_READ_ROUNDS`/`_READ_SHARE`, plus `DS4_BORROW=0`, on the 9D asymmetric harness (it already reports `longest_silence_ms`, `silence_pct_of_window`, per-slot tok/s) and re-run `--parts-check`/`--marks-check` per setting | interruption = one piece: ~31 s → ~7.7 / 3.9 / 1.9 s at 8 192 / 4 096 / 2 048 | ~1 h, ~45 min engine | none to the tree; changes lone-read numerics per setting (checked by `--parts-check`) |
| O1 | Arm `set_yield` while an answer runs, predicate "a decode round is pending" (today armed only when the reader is alone, and only for "a line is waiting"): `ds4_main.cpp:2516-2519` + the `alone` call site `:3094`; opt out on layer-major runs (`ds4_model.cu:24983`) | interruption ≤ one **chunk** (≈ 31 s here; ≈ 7.7 s if the chunk is 8 192) — no finer than the chunk | ~10 lines, low | low: the seam is already exercised by STOP; needs `beat()` for the watchdog |
| O2 | **Recommended.** Port the sibling's interleave policy to DS4 as an opt-in env, e.g. `MAYA_DS4_READ_PIECE_TOKENS=<tokens>[,<rounds>]` (parse style from `prefill_pieces.hpp`), capping the piece **only while an answer is decoding**: `read_turn_next` `:3089-3095` + `one_piece` `:2537` (keep placement consistent), reuse `feed_plan`/`feed_part` so the expert lend is held across pieces, keep `alone` = full chunk untouched | interruption ≈ piece/rate + one round: ~2-6 s with pieces of 4-8 K | ~30-60 lines + a `docs/SETTINGS.md` paragraph; upstream PR to `mw00/project-maya` (this is upstream's scheduler; a private Kestrel fork of it would drift) | medium-low: piece-boundary interactions with restore points (`ds4_main.cpp:1973-1995`, `ds4_marks.hpp:76`), `DS4_YOCO` skip counting from the prompt end (documented piece-aware), the kept lend (`DS4_PROMPT_KEEP_LEND`), and lane priority (§4) |
| O3 | Port `MAYA_GLM_PREFILL_GAPS` into `forward_chunks`: decode in the chunk-boundary gaps of one run (`chunk_done`/`chunk_rec` already track boundaries) | bounded by one chunk's stage time ⇒ needs smaller chunks too, and a second stream + bounded step waits | days to ~2 weeks | medium-high: two streams sharing FIFO-assumed scratch, `wait_seq` under a prefill-loaded lane, `part_link` mirroring, `!lm` exclusion, numerics |
| O4 | Mid-chunk pause/resume (halt a chunk at a layer boundary with all device workers quiesced, resume later, keeping ring/Engram/lend state) | the only route toward < 1 s at unchanged chunk | 2-4 weeks, research-grade | high: numerics, multi-device quiesce, helper-lane flags, watchdog; `run_yields` refuses layer-major runs today |
| O5 | No engine change: have the front-end feed a long prompt as several appends (each ≤ the piece), so the existing round-robin interleaves them (prefix reuse makes the continuations cheap) | same tax as O0/O2, one adapter change | small, Kestrel-side | chat-template/prefix-cache care; per-append cost identical to pieces; visible in TTFT |

---

## 6. Consequences of interleaving finer, item by item

* **KV cache / slot isolation** — unchanged: per-conversation rings and KV are allocated at load and repointing is
  copy-free (`ds4_model.cu:11905-11963, 11985-12010`); 9C measured the second full 256 K context at 8 MiB of VRAM.
* **DSpark** — decode-side only; drafts/verify (`step_multi_spec` `ds4_model.cu:29244`, the verify window at `:28469`) and
  the prompt-lookup band are untouched by piece size. With more rounds per read, the DSpark cost bands (9D §6) simply
  get more samples. Keep `DS4_DRAFT_COST` off (9D §10).
* **HIP streams / synchronisation** — nothing for O0/O1/O2 (piece boundaries are run boundaries; the turn loop stays
  single-threaded). O3/O4 break the "one stream, whole-stream sync" assumption that today guarantees correctness
  implicitly (`ds4_model.cu:28452`, `ds4_gguf.cu:1530`).
* **Shared scratch** — no new allocation classes below the current chunk; the per-run `c.items` clear is the cost to
  avoid, and `feed_part`'s kept lend is the existing answer (`:22838, 25109-25110`).
* **Expert placement / memory pressure** — placement is fixed at load; the only pressure is the optional tuning axis
  `DS4_RECENT` (VRAM slots caching recently used CPU-lane experts; default 32 where prompts stream them by DMA, `:4773`,
  with `DS4_RECENT_FILLS/NEED/WIN` documented at `:2429-2432`) — the natural lever for flattening the per-piece cost, at
  a VRAM cost that must respect the 3 010 MiB-at-load / 2 048 MiB-floor discipline of 9B/9C.
* **Numerical correctness / answer consistency** — cannot be assumed: both sibling engines state that piece/gap
  interleaving is not bit-exact because expert residency (and so summation order) changes. Mitigation: upstream's
  `--parts-check` asserts bit-identical last-row logits and identical greedy continuation for a part-wise read with
  another conversation stepped between parts; our validation must run it on rig-01 with the 1214 pack and re-run the
  9D corpus at each candidate piece, comparing answers byte for byte (the method is already written).
* **Single-slot performance** — protected by construction in O2 (a lone read keeps `alone` → the whole rest in one run,
  `ds4_main.cpp:3092-3094`); O0-style `--prefill-chunk`/`DS4_BORROW=0` changes every read including a lone one, which is
  why they belong in the measurement, not in the shipped configuration.
* **Cancellation / fairness** — STOP is honoured between pieces and between rounds
  (`ds4_main.cpp:3092, 3143-3147`) and inside a run through the `halt` machinery (`ds4_model.cu:1377-1402`), so finer
  pieces make cancellation *faster*; the watchdog (`MAYA_DS4_WATCHDOG_S`, default 600 s, `ds4_main.cpp:854-876`) is
  already beaten at every read call (`beat()` `:860`, called `:1764, 1774`). Fairness valves already exist:
  `READ_ROUNDS`, `READ_SHARE` (documented to lengthen long reads' first token), `READ_SLOTS` (width of the read turn).

---

## 7. Are the proposed targets realistic?

Arithmetic on this rig's measured rates (24 K read in 22.78 s = 1 054 tok/s, 9D §5; 261 716 tokens in 237.5 s = 1 102 tok/s,
9B §5; decode solo 55.5 tok/s, two slots 35.4 / 30.5 tok/s, 9D §4): an interruption of *T* seconds needs a piece of ≈ 1 050 × *T*
tokens, and the pieces needed per read scale as 24 000 ÷ piece. The per-piece penalty is not hypothetical — the engine's
own published chunk table for this model family on a two-GPU rig with a CPU expert lane gives a 29 K prompt at
**675 tok/s with chunk 4 096 vs 994 tok/s with 16 384** (`ds4_model.cu:4737-4742`), and upstream's measurement of
piece-sized reads in the sibling engine is the same shape (*"Pieces of one chunk were slower (7.13 s, the wall 212 s):
each piece fills the pipeline again"* — first token 6.14 s whole → 5.23 s mean with pieces of a tuned size → 7.13 s with
pieces of one chunk, wall 190.5 → 212 s, `docs/SETTINGS.md:761-765`).

| piece (tokens) | predicted worst interruption of the decoding slot | pieces per 24 K read | aggregate prefill, expected | meets "< 1 s"? | meets "≥ 90 % prefill"? |
|---|---|---|---|---|---|
| 32 768 (today) | 21-24 s at 24 K; ~31 s per chunk at 256 K | 1 | 100 % (reference) | no | yes |
| 8 192 | ~7-8 s | 3 | ~80-90 % | no | marginal |
| 4 096 | ~4 s | 6 | ~65-80 % | no | no |
| 1 024 | ~1-1.5 s | 24 | ~30-50 % | borderline | far off |

:::warning Verdict on the four targets
1. **< 1 s maximum interruption** — not reachable by alternating prefill/decode calls on this machine: it requires pieces
   of ≈ 1 000 tokens, whose 24 pipeline/expert-lane refills per read cost far more than 10 % of prefill. It is reachable
   only by O3/O4 (decode *inside* a read, or mid-chunk pause), and O3 as specified upstream is still bounded by one
   chunk's stage time, so it too needs smaller chunks. Note upstream caps a gap at 4 000 ms by default — that is what
   the authors consider an acceptable stall.
2. **≥ 90 % of aggregate prefill throughput** — plausible at pieces of ~8 192 (still a 7-8 s stall), not at the piece
   sizes that would deliver target 1. On this rig the tension is amplified because 13 133 of 15 744 experts live on the
   CPU/helper lane, and each piece re-streams them unless its lend is held.
3. **No measurable single-slot regression** — achievable, and only via O2 (cap pieces while an answer is decoding; a lone
   read stays one run). Config-only fixes violate this.
4. **Preserve dual-slot 256 K capacity and correctness** — capacity is safe (no new buffers); correctness must be
   re-earned per piece setting with `--parts-check` + byte-identical answers, not assumed.

A defensible target set to adopt instead: **cut the worst interruption from 21-31 s to 2-6 s at ≤ 10-20 % aggregate
prefill cost, with single-slot unchanged and dual-256 K correctness re-verified** — a 4-10× responsiveness gain. Treat
"< 1 s" as a separate, larger research effort (O4), not as a scheduling fix.
:::

---

## 8. Recommended approach and validation plan (awaiting approval)

1. **O0 first, no code** (~1 h; ~45 min of engine time on rig-01, one start per chunk setting): the 9D asymmetric
   harness already measures exactly the quantity in question. Grid: chunk ∈ {32 768, 8 192, 4 096} ×
   (`READ_ROUNDS` ∈ {1, 4} or `READ_SHARE` ∈ {20, 50}), plus `DS4_BORROW=0` and one `DS4_RECENT` raise. Record: the
   decoding slot's `longest_silence_ms` / `silence_pct_of_window`, aggregate prefill tok/s, the reader's TTFT, per-piece
   ms (`MAYA_DS4_READ_PROF=1`), free VRAM, and answer hashes. This produces the cost curve the decision rests on,
   including whether keeping the lend across pieces (already `feed_part` behaviour) flattens it.
2. **Then O2** (opt-in `MAYA_DS4_READ_PIECE_TOKENS`, default off = today's behaviour), sized from step 1, submitted
   upstream as a small PR with the SETTINGS.md paragraph; land it in Kestrel as a merge. Validation: `--parts-check`,
   `--marks-check`, `--multi-check` on the 1214 pack; the 9D matched corpus (3 concurrent + 3 asymmetric repeats) at the
   chosen piece with byte-identical answers; then one 9C-style dual-256 K re-run to confirm capacity, plus a solo-run
   regression check that proves target 3 holds.
3. **O1 as a companion** (≈ 10 lines): arm `set_yield` when an answer is pending so a read that is *already* in flight
   stops at its next chunk instead of its next piece — it converts the tail case, and it is the piece of the work that
   upstream will most readily take.
4. **Do not** ship `--prefill-chunk`/`DS4_BORROW=0` as the production configuration: it fixes the stall by slowing every
   read, including single-user ones.
5. If sub-second stalls become a hard product requirement, that is O4 and deserves its own feasibility phase
   (mid-chunk pause/resume, second compute stream, lane priority) — this audit's judgement is that it is a multi-week
   engine project, not a scheduler patch.

---

## 9. Restraint kept

Source reading, `git log`/`blame`/`show` and the evidence 9B/9C/9D already preserved — nothing else. No engine start, no
benchmark, no build, no download, no upstream fetch, no source edit, no production or rig change, no commit, push, tag
or release; rig1 untouched. The engine binary is unchanged (`~/phase8a/kestrel/build-hip/maya-ds4` = `e2e834d0…`).
This file is the only addition, and it is uncommitted like its predecessors.
