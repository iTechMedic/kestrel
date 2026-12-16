# Scoring amendments to corpus `scored-1`

`RULES.md` is hashed into `manifest.json` and was frozen before either arm ran, so it is not edited: an amendment is a
versioned behaviour of `khv-scored-score.py`, applied identically to every answer in a comparison, and `RULES.md` plus
every collected answer stay exactly as they were.  `--rules-version 1` reproduces the frozen verdicts.

## Amendment 1 — `strip-template-tokens-1` (rules version 2)

**What was observed.**  GLM-5.3-Flash ends its turn by generating the next-turn marker, and the engine puts that marker
in the response text it reports: a one-line extraction answer arrives as `2026-01-19` followed by the marker, a code
answer as its closing fence followed by the marker.  It is the stop condition, not content — 125 of 140 Turbo answers
and 139 of 140 non-Turbo answers carry it, always at the end, always followed by `finish=stop`.

**Why the frozen rules could not score it.**  `exact` reads the last non-empty line, so the marker became part of the
value and 19 of 20 extraction items failed on an answer that was correct; `max_chars`, `line_count` and `ends_with`
counted the marker as part of the answer too.

**The change.**  Before any check runs, delete ChatML-style markers: `<|` plus one name token plus `|>` — the user-turn
opener that ends these answers and the end-of-text marker.  Prose that merely contains `<|` or `|>`, or a name left
open, is not a marker and is left alone; a response carrying *nothing but* a marker is `malformed`, not an
empty-string match.  No gold answer, prompt, checker or threshold changed, and the corpus contains no `<` followed by
`|` anywhere, so nothing on the gold side can be reached by the pattern.

**Symmetry.**  Both arms, all four starts, one scorer process per report: the amendment cannot favour a setting.

**Both verdict sets are available.**  The headline tables use version 2.  Version 1 (bytes as collected) is one flag
away, because that is what the pre-registration froze:

    python3 khv-scored-report.py --corpus bench-corpus --runs "$SPEC" --rules-version 1

## Manifest version `scored-2` (2026-12-16) — tooling, not a scoring amendment

The manifest now reads `scored-2` (`015d2904dd339bc7…`, archived as `manifest-scored-2-frozen.json`).
Nothing in the scoring contract above moved: `khv-scored-score.py` and `khv-scored-sandbox.py` are
byte-identical to the ones the superseded live manifest (`502f1313ecbb646e…`) hashed — they were not
re-hashed differently, only the corpus, runner and report tools were — and `RULES.md`, `items.jsonl`
and `answers.jsonl`, every file that decides an answer, hash exactly as that manifest recorded.
The `manifest-scored-1-frozen.json` archive, untouched, snapshots an earlier point of `scored-1`
(before the amendment above amended the scorer without a manifest version): its own digest differs
from the live manifest's, which is the very situation the report's collected-note machinery names.
Comparability is granted from the manifest a run was collected under, chain entry by chain entry.

What changed is the runner's refusal behaviour, after an integration review:

* `khv-scored-run.py` files one engine process per start directory and refuses an output directory
  that already holds evidence, instead of resuming into it — answers from two independent engine
  starts can no longer be combined under one start identity.
* The same runner, `khv-restart-probe.py` and `khv-scored-abba.sh` read the process table for a
  live engine that is not theirs immediately before every fork, and refuse when the table cannot
  be read (a fail-open `pgrep` preflight and a pass-on-unavailable stage check were the review
  findings).

`compatible` in the manifest carries the superseded digest and this reason; `report` says so on the
page when answers were collected under `scored-1`, and `regress` accepts the `scored-1` baseline
(`baseline-scored-1-c4834081.json`, recorded against `502f1313ecbb…`) against a `scored-2` corpus
with a note.  Any other digest pairing stays an error: comparability is granted by content identity,
version by version, never assumed.
