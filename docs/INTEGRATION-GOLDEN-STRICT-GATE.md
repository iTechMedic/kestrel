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
| 3 — production stability validation | `be07d7f9 3d22ec0d 5e5fc805 ab339b3a 1cf527b0 19653375` (rig paths parameterized) | `tools/hardware-validation/` validation tools + their CPU tests |

Deliberately **not** taken: the pinned rig golden driver (`khv-golden-pinned.sh`) and its per-start
evidence commits, the E1/H4 diagnostic instruments (`h4-e1-*`, `sgemm-probe/`, the `maya-kda-fp4`
patch chains), the samplers with rig paths, and the H4 findings documents.  See the 59-commit ledger
in the integration report.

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
