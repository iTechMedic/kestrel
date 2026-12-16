# Integration record: `integrate/golden-strict-gate` ← `harness/golden-strict-gate1`

The diagnostic branch `harness/golden-strict-gate1` (frozen at `5ff429cc`) is **historical evidence**:
its rig drivers, E1/H4 instruments and findings documents stay exactly as they are and are never
re-opened, rewritten or back-ported to.  What this branch integrates from it, and where the integrated
copies now diverge, is recorded here; corrections found after the freeze live on this branch only.

## What was taken, package by package

| package | commits from `5ff429cc` | files on this branch |
| --- | --- | --- |
| 1 — golden release gate | `56926fb8 66f7248d b26c5104 124528ea 9f176f01` (file states, rig parts excluded) | `maya.py`, `tools/maya_bench.py`, `tools/maya_golden.py`, `tools/test_golden.py` |
| 1b — route profiles | `4cac7ca2 5ff429cc` | `tools/kestrel-route-profile.py`, `tools/test_kestrel_route_profile.py` |
| 2 — scored benchmark | `60cd1353 4cac7ca2 3d59750a ab339b3a 1cf527b0 19653375` | `tools/hardware-validation/`: frozen corpus `bench-corpus/` (140 items, `scored-1`, manifest `502f1313ecbb…`, prompts and gold answers in separate files, amendments file, SHA-256 freeze verified by `khv-scored-corpus.py`), frozen smoke subset `bench-subset-40/` (manifest `f22f24e4…`), `khv-scored-corpus/score/report/run/sandbox/sensitivity/subset/regress` + `khv-scored-abba.sh` (opt-in hardware driver), the restart trio (`khv-restart-probe/analyze`, `khv-scored-state-match`), CPU tests `test-khv-scored.py` + `test-khv-scored-regress.py` + `test-khv-restart-analyze.py`.  Item-level paired statistics (McNemar, Wilson) and truncation sensitivity are preserved exactly; the sandbox is namespace-based, *measures* every denial before scoring (`--probe` non-zero ⇒ scoring refuses to start), and `khv-scored-abba.sh` refuses to run beside a live production engine rather than stopping it.  **Corpus provenance: entirely self-authored** — extraction passages are invented, reasoning golds are computed twice with `fractions.Fraction`/`datetime` by the checked-in deterministic builders, coding/instruction items and their tests are hand-written; no third-party dataset content, so in-repository redistribution is unencumbered. |
| 3 — production stability validation | `be07d7f9 3d22ec0d 5e5fc805 1cf527b0 19653375` | `tools/hardware-validation/`: `khv-prod-stability.sh` (fail-closed production repeatability driver: binary identity by digest + `/proc/<pid>/exe`, declared-deviation-only config copy proven by taking it back, three-way setting verification, refuses pinned/instrumented/credential-named settings, detects foreign engines and **never kills anything**), `khv-exe-verify.py` (executable identity gate), `cmp-run-tokens.py` (run-vs-run comparison on CPU), `khv-state-audit.py` (placement-vs-answers audit) + `run-prod-legacy.sh` / `run-non-turbo-legacy.sh` (parameterized runners), CPU tests `tools/test_khv_prod_stability.py` + `test-khv-state-audit.py`.  Hardware execution is opt-in: the driver runs engines only when invoked, and `PREFLIGHT=1` rehearses everything without starting one. |

Deliberately **not** taken: the pinned rig golden driver (`khv-golden-pinned.sh`) and its per-start
evidence commits, the E1/H4 diagnostic instruments (`h4-e1-*`, `sgemm-probe/`, the `maya-kda-fp4`
patch chains), the samplers with rig paths, and the H4 findings documents.  See the 59-commit ledger
in the integration report.

**Measurement distinction (all packages):** every accuracy number produced by this tooling moved
`MAYA_GLM_RESIDENT_TOPK` alone.  The Models page's Turbo sets three settings
(`RESIDENT_TOPK=4` + `MISS_SKIP_W=0.16` + `MISS_SKIP_FROM=23`, `serve/models.py:TURBO_ENV`) and remains
unbenchmarked; `RULES-AMENDMENTS.md` and the route-profile warnings say so where the numbers live.

## Hardening pass after Package 2 (post-review, this branch only)

Three review findings were fixed on `integrate/golden-strict-gate` after `658d7236`, none of them
touching the frozen branch or any collected evidence:

1. **One directory, one engine start.**  `khv-scored-run.py` no longer resumes into an output
   directory that holds answers: appending a second engine process under one `--arm/--start-index`
   would combine independent starts under one identity, with a `start-summary.json` describing only
   the later process.  Existing evidence is never rewritten; recovery is a new `--out` (or a
   deletion done by hand), and `khv-scored-abba.sh`'s resume guidance says the same.  A follow-up
   review caught the driver itself violating the rule (`tee "$out/runner.log"` opened its file
   inside the start directory before the runner ran, so fresh starts refused their own log and
   re-runs truncated the previous one): the driver now claims each start directory with an atomic
   `mkdir`, keeps the piped log outside that directory until the runner has finished - pass or
   fail - and moves it in afterwards; `pipefail` still propagates a failing runner.
2. **Live-engine detection is fail-closed everywhere and runs at the fork.**  The standalone runner
   had none, the ABBA preflight used `pgrep -f` (missing binary or unmatched command line looked
   like an empty machine), and `khv-prod-stability.sh` passed a stage when the process table could
   not be read.  All three now use `khv-exe-verify.py --foreign` (the GLM serve-start shape, not one
   fixed path) immediately before every engine launch, and refuse when detection is unavailable or
   inconclusive.  Detection only: no tool here terminates an engine it did not start.
3. **The restart probe certifies the whole Quality family.**  It checked `RESIDENT_TOPK=0` and P2P;
   it now applies Package 1's approximation-family semantics (`kestrel-route-profile.py`: all seven
   approximation keys across config, installer snapshot and the engine's effective
   `/proc/<pid>/environ`, alias names and conflicts included) to the process that answers, and
   records the certification in `start-summary.json` (`quality_profile`).  Older summaries keep the
   `route_setting`/`p2p` keys the analyzer reads.

The manifest hashed the runner, so the corpus froze forward as **`scored-2`** (`015d2904dd339bc7…`):
`RULES.md`/`items.jsonl`/`answers.jsonl` byte-identical to `scored-1`, scorer and sandbox tools
untouched, `scored-1` frozen manifest and baseline archived unchanged and honoured through the
manifest's `compatible` chain — `RULES-AMENDMENTS.md` carries the full statement.  CPU tests:
`test-khv-hardening.py` (27), including the ABBA launcher driven against the real directory guard
with a stubbed engine: fresh claim, existing evidence untouched, competing drivers, and a failing
runner whose log survives while the order stops.

## Divergences from the frozen branch (fixes found after the freeze)

1. **`kestrel-route-profile.py` pins the whole route-approximation family** (commit 3 on this
   branch, 2026-12-16).  The frozen copy certified any config whose `MAYA_GLM_RESIDENT_TOPK`
   matched, so a config carrying `MAYA_GLM_MISS_SKIP_W=0.16` + `MAYA_GLM_MISS_SKIP_FROM=23` —
   approximations that change every answer (`src/core/glm_fast_path.cu:2549-2558`) — passed
   `check --profile quality`.  Quality/Turbo now pin all eight route approximations
   (`APPROX_KEYS`) resolved through config env, installer snapshot and process environment, and
   the Models page's three-key Turbo (`serve/models.py:TURBO_ENV`) is explicitly uncertifiable by
   either profile because no measurement covers it — every quoted accuracy number moved
   `RESIDENT_TOPK` alone.
2. **`check` certifies the file, not the shell** (this commit).  A config with an empty `env`
   plus a matching shell export used to pass; persistence now requires the config itself to carry
   the profile, and `show` reports what the next start would use (export included).

Both divergences came from independent review during integration, not from branch work; the branch
stays frozen with the old behavior, and its evidence remains what it measured, not this tooling's
later verdicts.

## Standing limitations

- The Models page's three-key Turbo (`MAYA_GLM_MISS_SKIP_W=0.16`, `MAYA_GLM_MISS_SKIP_FROM=23`,
  `MAYA_GLM_RESIDENT_TOPK=4`) has **never been benchmarked**; the quoted Quality-vs-Turbo numbers
  describe `RESIDENT_TOPK` alone.  A statement about the trio needs its own ABBA run.
- Greedy output is repeatable within an engine start and not across starts at either profile;
  the association with per-tier expert counters stands, the cause is open (H4, see the frozen
  branch's evidence).

## Close-out (2026-12-16): merge into the development line, hardware smoke

`407c2a51` was reviewed and accepted; the hardware smoke test on **rig-01**
(Linux Fedora 45, ROCm 10.1) **PASSED** with no release blockers:

- harness staged from the exact commit (`git archive 407c2a51` → `rig-01:~/khval/integrate-407c2a51/`);
  scored-2 manifest verified on the rig (`015d2904dd339bc7…`, frozen copy matched, scored-1 baseline in
  the compatibility chain);
- production idle, installed engine `/proc`-verified `c4834081b95a2459…e9f06f1b`, sandbox probe green
  (every denial measured) before any inference;
- one bounded start (`ORDER="nonturbo:1" LIMIT=6`, fresh evidence, 92 s of a 15-minute budget):
  6/6 complete answers all `finish=stop`, effective environment pinned Quality (`RESIDENT_TOPK=0`,
  no other approximation family key, `P2P=0`), `runner.log` and `start-summary.json` in the claimed
  directory; evidence kept at **`rig-01:~/khval/smoke-407c2a51/`**;
- scoring exercised separately on the collected items: 6/6 pass under RULES v2 with coding items
  executed inside the measured sandbox;
- a replayed command was refused at the directory claim with every artifact byte-identical, and the
  production config, binary and run-script digests are unchanged afterwards.

This branch (`integrate/golden-strict-final`) is that merge, taken in an isolated worktree
(`~/code/kestrel-devmerge`) from the development-line tip
`integrate/upstream-7feea0ab@c05e0199` with `--no-ff`: content-wise a fast-forward (zero conflicts,
zero overlap with the main checkout's dirty paths).  Advancing `integrate/upstream-7feea0ab` itself is
left as an explicit step because that branch is checked out by the dirty main worktree, and moving a
branch out from under a dirty checkout would misrepresent its operator's 39 uncommitted entries.
When ready, from a clean-enough main checkout: `git merge --ff-only integrate/golden-strict-final`.
