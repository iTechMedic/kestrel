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
