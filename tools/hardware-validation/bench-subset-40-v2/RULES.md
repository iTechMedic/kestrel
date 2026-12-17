# The scored benchmark: corpus, scoring rules, and what a number means

Frozen before either arm runs.  `khv-scored-corpus.py --freeze` records the SHA-256 of every file here and of a
combined digest; `khv-scored-run.py` refuses to start a start, and `khv-scored-report.py` refuses to report, unless the
files on disk still match that record.  Nothing in here may change between the two arms: a corpus edited mid-experiment
answers a different question than the one that was authorised.

## Layout

```
bench-corpus/
  RULES.md                       this file - the scoring contract
  items.jsonl                    one line per item: what the model is asked, and nothing else
  answers.jsonl                  one line per item: the gold answer, the scorer's parameters, the validator's examples
  manifest.json                  the frozen digests, item counts, and the scorer version
  parts/                         where authored parts are assembled before merging (hashed through items/answers)
```

`items.jsonl` is the only thing sent to the model.  `answers.jsonl` never reaches the engine.

```jsonc
// items.jsonl
{"id": "code-a01", "category": "coding", "prompt": "…", "max_tokens": 640}
// answers.jsonl
{"id": "code-a01", "category": "coding",
 "gold": "def slugify(s): …",
 "check": {"kind": "unittests", "setup": "", "tests": ["assert slugify('Hi There') == 'hi-there'", "…"]},
 "validation": {"good": ["def slugify(s):\n    …"], "bad": ["def slugify(s):\n    …"]}}
```

`gold` is a row key, never a key of `check`: the value or line the scorer compares against (for `coding` it is a
reference implementation, kept for the reader, not used for scoring).  `check` holds only the scorer's own parameters —
`tol_abs`/`tol_rel`, `alternatives`, `rules`, `setup`, `tests`.  A numeric gold may be a JSON number or a decimal string
(`"16643.41"`), which survives JSON text without a float artifact; a gold with no fractional part must carry
`tol_abs = 0`.  An `exact` gold must be one of its `alternatives`, or the row and the checker disagree and the corpus
does not freeze.

`category` ∈ `coding` | `reasoning` | `instruction` | `extraction`.  Budgets: coding 640, reasoning 384, instruction
320, extraction 128 completion tokens, stated per item so one category cannot starve another.

## How an item is asked

Every item is asked the same way in every arm, by `khv-scored-run.py` on the rig:

* one **user turn only** — no system message, no tools, no history — rendered with the tree's own chat template
  (`serve/frontend.py:ChatTemplate.render([{…}], enable_thinking=False)`) and tokenised with the tree's own tokenizer
  (`strata_tokenizer.Tokenizer.from_dir(<pack>)`, `parse_special=True`), which is how the production server builds a
  prompt for this model, so the template is identical between arms and identical to production's;
* one `GEN <max_tokens> temperature=0 <ids>` request on the engine's own protocol, as `tools/maya_bench.py:Session`
  does; the engine's default decoding is greedy and `temperature=0` says so explicitly;
* a **fresh conversation per item**: each request carries only its own prompt's tokens.  The engine may reuse prefix KV
  between requests (it reports `reused` per request, and that number is recorded); it never carries another item's
  answer into the prompt;
* items are asked in a fixed order (the `items.jsonl` order) in all four starts, so order effects are shared;
* the start is verified before the first item is asked: `/proc/<pid>/exe` against the expected binary digest,
  `/proc/<pid>/environ` against the settings declared for the arm, the engine's own `glm settings from the environment`
  line, and after the last item the placement facts from its log.  `RESIDENT_TOPK` is the only intentional
  model-setting difference between the arms; anything else that differs stops the comparison.

## Verdicts

Every evaluation gets exactly one verdict, and the report counts each kind separately:

| verdict | means | counts as correct |
| --- | --- | --- |
| `pass` | the scorer's rule is satisfied | yes |
| `fail` | an answer was produced and it does not satisfy the rule | no |
| `malformed` | no answer in the form the scorer can read (no code block that compiles, no number in the final answer) | no, reported apart |
| `timeout` | the generated code ran out of its sandbox limits | no, reported apart |
| `infra` | the request never completed: engine `ERR`, engine death, sandbox unavailable, item not asked | **excluded** from accuracy, and the run is declared incomplete if any arm has more than 3 |

An answer that is wrong is a `fail`, not an exclusion: the benchmark's question is what the setting produces.

## Reading an answer

* **code** (`kind: unittests`) — the first fenced block of the response, its fence language ignored, or the whole
  response if there is no fence.  It must compile: `SyntaxError` → `malformed`.  The block, then `setup`, then the
  hidden `tests` run in that order inside the sandbox (`khv-scored-sandbox.py`: user+mount+PID+network namespaces, the
  code as uid 65534, `/home` `/root` `/run` `/tmp` masked, no environment, address-space/CPU/file/process limits,
  wall-clock timeout).  Any test raising `AssertionError` → `fail`; other exceptions → `fail` with the exception name
  recorded; nonzero exit from the candidate itself → `fail`; the sandbox's timeout → `timeout`.  **pass@1: every hidden
  test must pass** — partial credit is reported per item but the category score is all-or-nothing.
* **number** (`kind: numeric`) — code fences are dropped; the last non-empty line is the final answer; the last number
  on that line is the value, read after removing thousands separators, `%`, `$`, `€`, `£`, `¥` and trailing units.  No
  number on the final line falls back to the last number anywhere in the response; none anywhere → `malformed`.
  Correct when `|got − gold| ≤ max(tol_abs, tol_rel·|gold|)`; an item with an integer gold uses `tol_abs = 0`.  A final
  line carrying more than one number is flagged `multi_number` (still read as above) so a report can see whether format
  drift, not arithmetic, explains a difference.
* **text** (`kind: exact`) — the last non-empty line, casefolded, whitespace collapsed, surrounding quotes stripped;
  correct when it equals one of `alternatives` under the same normalisation (plus `strip_punct` when the item sets it:
  trailing `.`/`:` removed).  Only `numeric` drops code fences, so an answer wrapped in a fence has the closing fence as
  its final line and is a mismatch: the model was asked for one line and did not give one.  `malformed` is reserved for
  a response with no non-empty line at all.
* **constraints** (`kind: constraints`) — every rule in `rules` must hold; the first failure is recorded as the
  reason.  Whole response is the answer; code fences count as text unless a rule says otherwise.

## The constraint vocabulary

```jsonc
{"type": "json", "keys": ["a","b"], "extra_keys": false}   // parses as JSON; exactly/at least these keys
{"type": "contains", "text": "…"}                          // case-insensitive substring
{"type": "not_contains", "text": "…"}                      // absent, case-insensitive
{"type": "contains_count", "text": "…", "n": 3}            // appears at least n times
{"type": "min_words", "n": 20} / {"type": "max_words", "n": 80}
{"type": "max_chars", "n": 400}
{"type": "line_count", "n": 5}                             // non-empty lines, exactly
{"type": "bullet_count", "n": 4}                           // lines starting "- " or "* "
{"type": "numbered_lines", "count": 3}                     // lines starting "1. ", "2. " … in order from 1
{"type": "section_order", "sections": ["Plan", "Result"]}  // each appears, in this order
{"type": "key_value_lines", "keys": ["risk", "cost"]}      // "risk: …" lines, one per key, nothing else
{"type": "every_line_matches", "regex": "^[A-Z].*\\.$"}    // every non-empty line matches
{"type": "starts_with", "text": "Answer:"} / {"type": "ends_with", "text": "."}
{"type": "no_code_fence"}
{"type": "language_is", "word": "English"}                  // no automatic test: not used in this corpus
```

Only the types above may appear; `khv-scored-corpus.py` refuses an unknown type rather than scoring it as satisfied —
an unchecked rule must not become a free point.

## Validation of the scorers, before any run

Each item carries `validation.good` (≥1 answer the scorer must pass) and `validation.bad` (≥2 answers it must fail, one
of them a plausible near-miss: a wrong number, a missing constraint, an implementation that gets the edge case wrong).
`khv-scored-corpus.py --validate` runs every checker against all of them and exits non-zero on any disagreement, so a
scorer that always passes or always fails cannot survive into the run.  Coding items are validated **in the sandbox**
(`--validate --sandbox`), which also proves the sandbox works before it is used for a score.

## Statistics

* Accuracy per arm = passes / evaluated, with a Wilson 95 % interval; per category as well, and coding pass@1
  separately (all hidden tests).
* Arms are compared **item by item, paired**.  A repeated measurement is not a new question: the unit is the item, and
  the four starts are two settings × two repeats.  Repeats of one setting are averaged to one verdict per item per
  setting (identical answers ⇒ same verdict; a disagreement between a setting's own repeats is reported as that setting's
  instability and the item is called `unstable` for it — the pair is then excluded from McNemar and listed).
* **McNemar's exact test** on the discordant pairs: `b` = items Turbo passes and non-Turbo fails, `c` = the reverse;
  two-sided exact binomial p on `b` out of `b + c`; the odds ratio `(b+0.5)/(c+0.5)` with its exact conditional 95 %
  interval, and the risk difference `(b − c)/n` with a Bootstrap (10 000 resamples, fixed seed) interval.  Reported with
  `n`, `b`, `c`, and the disagreeing item ids.
* Speed and cost are reported per arm from the engine's own DONE fields and phases, never mixed into accuracy.


## Budget revision - `scored-2-subset` (2026-12-17 17:57:44)

Prompts, ids, categories, gold answers and checkers here are the bytes of `scored-1-subset` (manifest `f22f24e444b643e8…`), byte for byte; the only field any item line differs in is `max_tokens`, and `manifest.json` declares that in `budget_overrides`.  Everything above still holds, including how an item is asked and graded.

| category | tokens before | tokens now |
| --- | --- | --- |
| reasoning | 384 | 768 |
| extraction | 128 | 256 |

Preflight on the rig (2026-12-17, both arms, thinking off): extraction ext-17 exhausted 128 tokens on Maya-XS, and reasoning rsn-39 and rsn-40 exhausted 384, so those two categories double.  Coding (longest finished answer 347 tokens) and instruction (32) finished inside their frozen budgets and keep them.  Rule: double any category whose items hit the cap on either arm.
