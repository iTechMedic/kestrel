# Phase 5, proposed: the 1214 Maya-XS GGUF against the 1214 EXL3 2.9 bpw on the frozen 40-item subset

Status: **a plan, nothing run.**  No engine was started for this document, no item was asked, no rig state was touched.
It exists because `DEEPSEEK_1214_EXL3_VALIDATION.md` §12 can only call the EXL3 route "optional, pending quality
testing": the only correctness evidence so far is the observed text of seven prompts.

## 1. The question, and what an answer would be worth

One difference per arm: `--pack`.  Everything else is the same binary, the same front end, the same config, the same
32768 context, the same greedy decoding, the same frozen engine state.

* **Does the cheaper quant change scored accuracy**, on 40 text items with deterministic scorers (14 coding,
  12 numeric, 9 constraints, 5 exact) rather than on seven prompts read by a human?
* **What does the route cost** on a real workload: prefill, decode, time to first token, wall time, RSS, VRAM/GTT
  peaks, per item and per start.
* **Is the EXL3 route stable enough to be scored at all.**  §9 found all seven prompts differing start to start; the
  subset turns that into a rate over 40 items and names the items that flip verdict between starts.  That number is
  the release question, not the mean score.

It cannot answer: anything about vision, tool calling, long-context recall, refusal or repetition (the subset holds
none); anything about other quants (`EXL3-sc_*`, 1017); or whether §11's prefill gap is the exl3 kernels or the
placement - both arms here run at default placement, so the gap will show up with its cause still unsplit.

## 2. Harness audit, done against the code

| component | reuse | why |
|---|---|---|
| `bench-subset-40/` (items, answers, `RULES.md`, `manifest.json` `scored-1-subset`, digest `f22f24e4…`) | as is | 40 items, frozen 2026-12-16, model-agnostic plain-text prompts (median 424 characters, longest 1418) |
| `khv-scored-score.py` | as is | `score(item, answer)`; verdicts `pass`/`fail`/`malformed`/`timeout`/`infra`, and `strip_engine_markers` already copes with a quant that leaks its own end-of-turn marker |
| `khv-scored-sandbox.py` | as is | 14 coding items execute model-written code; built for this rig (`unshare --user --mount --net --pid` + `setpriv`), and it measures every denial before the scorer is allowed to trust it |
| `khv-scored-report.py` | as is | exactly two arms, N starts each: Wilson intervals per category, the items the arms disagree on with both answers, and the items whose verdict is **unstable across starts** - the §9 metric, already implemented |
| `khv-exe-verify.py --foreign` | as is | refuses to start while an engine that is not this run's is live (detection only; it never stops anything) |
| `khv-scored-run.py` | **not reusable** | it drives the GLM engine over its native pipe protocol (`GEN <n> temperature=0 <ids>`), renders prompts through `serve.frontend.ChatTemplate` + `strata_tokenizer` of a GLM tree, reads its argv from `serve.server.engine_args` of a GLM production config, and its `--arm` choices are values of `MAYA_GLM_RESIDENT_TOPK` |
| `~/ds4-1214-exl3/validate.py` | the pattern to copy | it already starts the DS4 stack the way production does (`serve/server.py --engine maya --config <run cfg>`), pins the engine state, samples memory, and writes one directory per start |

So Phase 5 needs one new file - `tools/hardware-validation/ds4-scored-run.py` - that keeps every gate from
`khv-scored-run.py` (corpus digest must match the manifest, `/proc/<pid>/exe` digest must match `--expect-sha`, the
process environment must match what the arm declares, an output directory that already holds evidence is refused,
each answer appended the moment it returns) and asks the items the way `validate.py` does.

What the audit found that has to be handled in that file, each one measured or read, not assumed:

1. **`thinking` must be turned off per request.**  The bench config carries `reasoning_effort: "high"` and Phase 4
   ran with `thinking_budget: 400`; the corpus was built for `enable_thinking=False`.  A DS4 request therefore needs
   `"thinking": "off"` in the body in both arms, or a coding item's 640-token budget is spent on a thinking block
   and the answer is scored on its truncation.
2. **The chat template is the pack's own.**  There is no shared rendering: each arm is asked through the template its
   pack ships, which is what production does with it.  The items are identical text; the wrapped turn is not, and
   that is part of what "the route" means.
3. **TTFT needs `stream: true`.**  Phase 4's `post()` was non-streaming, so `seconds` covered the whole completion
   and prefill/decode rates had to be derived from `usage` after the fact.  The front end speaks SSE
   (`serve/model_api.py` sets `stream` unless the caller says otherwise; `serve/server.py:6683` already handles
   `return_progress` with it), so first-delta time is measurable - but it must be verified in the preflight, because
   nothing in Phase 4's evidence exercised that path.
4. **RSS is available in both arms now.**  Phase 4's sampler pattern was hard-coded to the GGUF folder name and
   recorded no engine RSS for the 2.9 bpw starts (§3, §13); `validate.py` now takes `--pack <PACK>` as the pattern,
   so Phase 5 gets the first real RSS comparison of these two routes.
5. **Record least-free VRAM, not only peak used.**  §6 needed a second sampler file to catch 593 MiB where the engine
   admitted 729; `mem_info_vram_total - mem_info_vram_used` as a minimum in the same sampler removes that gap.
6. **Arm identity must include the learned-file state.**  The runner keeps `--profile-readonly`, copies the frozen
   profile into a per-start directory, and removes `lane-times.txt` from the pack before each start, exactly as
   `validate.py` does - otherwise the second start of an arm differs from the first by learned state rather than by
   the quant.  `MAYA_DS4_LATE_FILE=none`, `DS4_LANE_CAL=none`, `MAYA_GLM_P2P=0`, `MAYA_NO_OPEN=1` unchanged.
7. **The subset has no vision or tool item**, so Phase 5 says nothing about those paths.  They stay a separate
   functional check (`validate.py`'s seven prompts), which is cheap enough to run once per arm anyway.
8. **Nothing has to be downloaded or built**: both packs are installed, the engine binary is Phase 4's
   (`5ac524d2…`), and the front end is production's venv.  Disk is untouched, which matters while §12's disk blocker
   stands.

## 3. Matched configuration

| setting | value, both arms |
|---|---|
| engine binary | `~/kestrel-build-f8cbd3e0-hip/maya-ds4`, sha256 `5ac524d2…15de202b` (Phase 4's; no rebuild) |
| front end | `~/kestrel/.venv` running `serve/server.py` from `~/kestrel-src-f8cbd3e0` (tokenizers 0.23.3) |
| `--pack` | A: `~/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS/maya-ds4` · B: `~/models/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw/maya-ds4` |
| `--max-context` | 32768 (the production-supported context; §12's reserve blocker rules 65536 out) |
| placement | default (no `--vram-experts`), `--tp 1`, `--threads on`, `--mmap-experts on`, `--reserve-mib 1024`, `--dspark on` |
| request body | `{"model": "m", "messages": [{"role": "user", "content": <item prompt>}], "temperature": 0, "max_tokens": <item budget>, "thinking": "off", "stream": true}`, one fresh conversation per item |
| front config | `fit_max_tokens: true`, `thinking_budget: 400` (inert with thinking off, kept so the config is Phase 4's), per-start `MAYA_DS4_SLOT_DIR`, `--profile-readonly`, `--profile-out` into the run directory |
| state | `MAYA_DS4_LATE_FILE=none`, `DS4_LANE_CAL=none`, `MAYA_GLM_P2P=0`, `MAYA_NO_OPEN=1`; `lane-times.txt` removed from the pack before every start |
| ports | one per start, clear of production's (Phase 4 used 8211/8221/8231) |

## 4. Recorded per item, per start

`answer text`, `finish_reason` (`length` is the truncation signal), prompt/completion tokens from `usage`,
time-to-first-delta, total seconds, and the scorer's verdict with its reason; plus the sampler's peaks for
`card1`/`card2` vram and gtt, `MemAvailable` (minimum), `GPUReclaim` (maximum, with §8's caution that it is not a
byte count), and engine RSS; plus the engine's own budget lines (`RAM available`, the placement plan, the reserve
warnings) from `engine.log`.

Derived per arm and per start: category accuracy with Wilson intervals, verdict mix (a `malformed`/`timeout`/`infra`
is never folded into an accuracy), truncation rate, mean and p50 prefill/decode tok/s, TTFT, wall time for the whole
start, peak memory, and the set of items whose verdict moves between starts.

## 5. Order and gates

1. `khv-scored-sandbox.py --probe` on rig-01, then `khv-scored-corpus.py --validate --sandbox` for the subset:
   CPU only, no engine.  A sandbox that fails open, or a scorer that passes its own `bad` answers, stops Phase 5
   before it costs a minute of GPU.
2. `khv-exe-verify.py --foreign` before every start; production stays idle throughout, and nothing outside the run
   directories is written.
3. Preflight: `--limit 8` in both arms (two short starts) to confirm streaming TTFT, thinking-off behaviour, and the
   truncation rate.  This is the go/no-go on §8's open question.
4. Three starts per arm, **alternating** (A1, B1, A2, B2, A3, B3) so machine-state drift is shared rather than
   assigned to one arm, a fourth B start if B shows unstable items (given §9, expect it to).
5. `khv-scored-report.py --run arm=A,<i>=<dir> --run arm=B,<i>=<dir>` for the comparison, plus the per-start table
   for the instability list.

## 6. Runtime estimate, before executing anything

Generation is bounded by the frozen budgets: 14 x 640 + 6 x 128 + 9 x 320 + 11 x 384 = **16,832 tokens** per start,
and the prompts total ~22,000 characters (~6-7k tokens including each pack's template wrapper).  At the rates §7
measured for these two packs (decode 58-110 GGUF / 18-40 EXL3 tok/s, prefill 142-217 / 17-52 tok/s), which are
bandwidth-bound and so will not improve much at 32768:

| step | GGUF arm, per start | EXL3 arm, per start |
|---|---|---|
| engine ready | 54 s (Phase 4 control) | 60-81 s |
| prefill of ~6.5k prompt tokens | 30-45 s | 135-390 s |
| generation of <= 16,832 tokens | 150-290 s | 420-935 s |
| per-request and slot overhead | ~40 s | ~40 s |
| **one start** | **~5-7 min** | **~11-25 min** |
| three starts, alternating | ~18 min | ~35-75 min |

Preflight (~1 + ~3 min), sandbox probe and corpus validation (~2 min, CPU), scoring and report (~5 min, CPU) and a
second preflight round of slack put the whole phase at **1.5-2 h of rig time**, one engine at a time.  Nothing in it
needs the network, and no cache dropping, rebuild or model change is involved.

## 7. Stop conditions

Stop and report, without retrying, if: the sandbox probe fails; a scorer disagrees with its own `validation.good` or
`validation.bad`; the exe digest is not the one recorded; an engine that is not this run's appears; either arm fails
to reach ready; a start records `infra` on more than 5 % of items; or free VRAM crosses below 256 MiB (below §6's
593 MiB observed floor, where a new allocation could fail rather than merely warn).  Every stop leaves the run
directory in place as evidence and writes nothing else.

## 8. Open before anyone runs it

1. **Do the frozen budgets fit a thinking-off 1214?**  `scored-1-subset` was frozen for the GLM turbo-vs-legacy
   question.  Phase 4's `reason` prompt produced 526/526/499 tokens *with* thinking enabled; the subset gives a
   reasoning item 384 with thinking off.  If the preflight shows `finish_reason: "length"` on more than a few items
   in either arm, the truncations will carry the accuracy difference rather than the answers.  The boring answer is
   to keep `scored-1-subset` frozen and report truncation as its own column, comparable with the GLM numbers;
   raising the budgets would need a new corpus version (the manifest chain supports one) and breaks that comparability.
2. **How many B starts.**  §9's divergence means a three-start mean for the EXL3 arm may be meaningless; the report
   already lists unstable items, so a fourth and fifth B start is the honest answer if the first three disagree.
3. **Which GGUF pack folder is arm A.**  `Maya-XS` is the route §12 prefers; the same pack also exists with a
   per-pack expert profile now.  Arm A should be exactly the installed Maya-XS directory production uses.
4. Whether to keep the seven functional prompts (vision, both tool calls) in the same session as a smoke check - they
   cost ~4 min per arm and buy the only non-text evidence available.
