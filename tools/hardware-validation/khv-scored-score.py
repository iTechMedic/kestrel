#!/usr/bin/env python3
"""The executable form of the scoring contract in `bench-corpus/RULES.md`.

One item in, one verdict out, and the verdict is decided by the item's own rule - never by a reader's judgement of the
prose.  Four verdicts are possible and they mean different things (RULES.md "Verdicts"): `pass`, `fail`,
`malformed` (no answer in a readable form), `timeout`, plus `infra` for anything that prevented the scorer from
running at all.  Keeping them apart is the point: an engine that dies and an engine that answers wrongly are not the
same finding, and a report that merges them cannot be believed.

Everything here is deliberately dull arithmetic on strings.  The only piece of it that executes model code is the
`unittests` kind, and that goes through `khv-scored-sandbox.py`, which measures its own denials before it will run
anything.

    --selfcheck parts/reasoning     every gold and `good` answer must pass, every `bad` one must fail
    --selfcheck --no-sandbox ...    the same, skipping coding items (they need the rig)
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KINDS = ("unittests", "numeric", "exact", "constraints")

# The only constraint types the corpus may use.  An unknown type is a scorer error, never a free point.
CONSTRAINT_TYPES = {
    "json", "contains", "not_contains", "contains_count", "min_words", "max_words", "max_chars",
    "line_count", "bullet_count", "numbered_lines", "section_order", "key_value_lines", "every_line_matches",
    "starts_with", "ends_with", "no_code_fence",
}

CURRENCY = "€£¥$"
_NUM = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


# ------------------------------------------------------------------ reading an answer
def without_fences(text):
    """The response with ``` fenced blocks removed, so a code sample in a numeric answer is not read as its value."""
    out, keep = [], True
    for line in (text or "").splitlines():
        if line.strip().startswith("```"):
            keep = not keep
            continue
        if keep:
            out.append(line)
    return "\n".join(out)


def first_block(text):
    """The first fenced code block's body, its language ignored; None when the response has no fence."""
    body, keep, seen = [], False, False
    for line in (text or "").splitlines():
        if line.strip().startswith("```"):
            if keep:
                break
            keep, seen = True, True
            continue
        if keep:
            body.append(line)
    return "\n".join(body) if seen else None


def numeric_tokens(line):
    """Numbers in a line, with thousands separators folded and a trailing currency sign or unit ignored."""
    cleaned = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", line)
    cleaned = cleaned.translate(str.maketrans("", "", CURRENCY))
    found = []
    for m in _NUM.finditer(cleaned):
        try:
            found.append(float(m.group(0)))
        except ValueError:
            pass
    return found


def read_numeric(text):
    """(value, flag) as RULES.md describes: last number on the final non-empty line, else last number anywhere.

    `flag` is "" or one of `multi_number` (the final line held more than one number - format drift, worth seeing in
    the report) and `fallback` (the value came from an earlier line).
    """
    body = without_fences(text)
    lines = [l for l in body.splitlines() if l.strip()]
    flag = ""
    if lines:
        nums = numeric_tokens(lines[-1])
        if nums:
            if len(nums) > 1:
                flag = "multi_number"
            return nums[-1], flag
    nums = numeric_tokens(body)
    if nums:
        return nums[-1], "fallback"
    return None, "no_number"


def as_number(value):
    """A gold as a float.  A gold may be a JSON number or a decimal string; a string keeps 0.1 exact and survives a
    trip through JSON text without an artifact, which is why a corpus author may prefer one."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError("gold %r is not a number" % (value,))
    try:
        return float(value)
    except ValueError:
        raise ValueError("gold %r is not a number" % (value,))


def norm_text(value, strip_punct=False):
    t = " ".join((value or "").split()).casefold()
    t = t.strip("\"'` \u201c\u201d")
    if strip_punct:
        t = t.rstrip(".:;,")
    return t


# ------------------------------------------------------------------ constraints
def _lines(text):
    return [l for l in (text or "").splitlines() if l.strip()]


def check_rule(text, rule):
    """(ok, reason) for one constraint.  Unknown types raise: a rule we cannot check must not silently pass."""
    kind = rule.get("type")
    if kind not in CONSTRAINT_TYPES:
        raise ValueError("unknown constraint type %r" % kind)
    body = text or ""
    if kind == "contains":
        return norm_text(rule["text"]) in norm_text(body), "missing %r" % rule["text"]
    if kind == "not_contains":
        return norm_text(rule["text"]) not in norm_text(body), "contains %r" % rule["text"]
    if kind == "contains_count":
        got = norm_text(body).count(norm_text(rule["text"]))
        return got >= rule["n"], "found %r %d times, wanted %d" % (rule["text"], got, rule["n"])
    if kind == "min_words":
        n = len(body.split())
        return n >= rule["n"], "%d words, wanted at least %d" % (n, rule["n"])
    if kind == "max_words":
        n = len(body.split())
        return n <= rule["n"], "%d words, wanted at most %d" % (n, rule["n"])
    if kind == "max_chars":
        return len(body.strip()) <= rule["n"], "%d characters, wanted at most %d" % (len(body.strip()), rule["n"])
    if kind == "line_count":
        n = len(_lines(body))
        return n == rule["n"], "%d non-empty lines, wanted %d" % (n, rule["n"])
    if kind == "bullet_count":
        n = sum(1 for l in _lines(body) if l.strip().startswith(("- ", "* ")))
        return n == rule["n"], "%d bullet lines, wanted %d" % (n, rule["n"])
    if kind == "numbered_lines":
        got = [l for l in _lines(body) if re.match(r"^\d+[.)]\s", l.strip())]
        want = rule["count"] if "count" in rule else rule["n"]
        ok = len(got) == want and all(g.strip().startswith("%d." % (i + 1)) or
                                      g.strip().startswith("%d)" % (i + 1)) for i, g in enumerate(got))
        return ok, "%d numbered lines, wanted %d in order from 1" % (len(got), want)
    if kind == "section_order":
        low = norm_text(body)
        pos = [low.find(norm_text(s)) for s in rule["sections"]]
        if any(p < 0 for p in pos):
            return False, "missing section: %s" % [s for s, p in zip(rule["sections"], pos) if p < 0]
        return pos == sorted(pos), "sections out of order: %s" % rule["sections"]
    if kind == "key_value_lines":
        keys = [norm_text(k) for k in rule["keys"]]
        got = []
        for l in _lines(body):
            m = re.match(r"^\s*([^:]+):\s*(.*)$", l)
            if not m or not m.group(2).strip():
                return False, "line is not 'key: value': %r" % l.strip()
            got.append(norm_text(m.group(1)))
        return got == keys, "keys %s, wanted exactly %s in order" % (got, keys)
    if kind == "every_line_matches":
        pat = re.compile(rule["regex"])
        bad = [l for l in _lines(body) if not pat.search(l)]
        return not bad and bool(_lines(body)), "lines not matching %s: %r" % (rule["regex"], bad[:2])
    if kind == "starts_with":
        return (body.strip().startswith(rule["text"]), "does not start with %r" % rule["text"])
    if kind == "ends_with":
        return (body.rstrip().endswith(rule["text"]), "does not end with %r" % rule["text"])
    if kind == "no_code_fence":
        return "```" not in body, "contains a code fence"
    if kind == "json":
        try:
            data = json.loads(re.sub(r"^```[a-zA-Z]*|```$", "", body.strip(), flags=re.M).strip())
        except Exception as e:
            return False, "not JSON: %s" % type(e).__name__
        if not isinstance(data, dict):
            return False, "JSON is %s, not an object" % type(data).__name__
        keys = [norm_text(k) for k in rule.get("keys", [])]
        have = [norm_text(k) for k in data]
        missing = [k for k in keys if k not in have]
        if missing:
            return False, "missing JSON keys %s" % missing
        if not rule.get("extra_keys", False) and [k for k in have if k not in keys]:
            return False, "unexpected JSON keys %s" % [k for k in have if k not in keys]
        return True, ""
    raise ValueError("constraint %r has no implementation" % kind)


# ------------------------------------------------------------------ scoring

# Scoring amendment 1 (RULES-AMENDMENTS.md): the engine terminates a turn by emitting the next-turn marker, and that
# marker arrives inside the answer text (`…</code>\n<|user|>`, or glued to the last line of a one-line answer).  Rules
# version 1 scores the bytes exactly as they were collected; version 2 deletes template markers before applying the
# frozen checks, so a correct short answer is not failed for an artifact the model never wrote.  Both arms of a
# comparison go through the same version, and version 1 stays reachable so the frozen verdicts stay reproducible.
RULES_VERSION = 2
RULES_AMENDMENTS = {2: "strip-template-tokens-1"}
# A ChatML-style marker is `<|` plus one name token plus `|>` — the turn delimiters of this model's template, e.g. the
# user-turn opener or the end-of-text marker.  A prose string like "a <| b |> c" is not a marker and must survive.
ENGINE_MARKER = re.compile(r"<\|/?[A-Za-z][A-Za-z0-9_-]{0,31}\|>")


def strip_engine_markers(text):
    return ENGINE_MARKER.sub("", text or "")


def score(item, answer, run=None, rules_version=RULES_VERSION):
    """Verdict for one answer.  Returns {verdict, reason, passed, total, flag}.

    `run` executes candidate code and defaults to the project sandbox; a caller that only checks its own gold answers
    can pass a plain `exec` runner (the corpus self-check does exactly that on a Mac, where the rig's sandbox cannot
    be built).  `rules_version` selects the amendment level documented above.
    """
    check = item["check"]
    kind = check.get("kind")
    if kind not in KINDS:
        raise ValueError("item %s has unknown check kind %r" % (item.get("id"), kind))
    text = answer or ""
    if rules_version >= 2:
        text = strip_engine_markers(text)

    if kind == "constraints":
        for rule in check["rules"]:
            ok, reason = check_rule(text, rule)
            if not ok:
                return {"verdict": "fail", "reason": reason, "passed": 0, "total": len(check["rules"]), "flag": ""}
        if not check["rules"]:
            raise ValueError("item %s has no constraints to check" % item.get("id"))
        return {"verdict": "pass", "reason": "", "passed": len(check["rules"]), "total": len(check["rules"]),
                "flag": ""}

    if kind == "exact":
        # RULES.md: only `numeric` drops fences, so a fenced answer's final line is its closing fence — a mismatch.
        # `malformed` is reserved for a response that carries no line at all.
        final = [l for l in text.splitlines() if l.strip()]
        if not final:
            return {"verdict": "malformed", "reason": "no answer line", "passed": 0, "total": 1, "flag": ""}
        got = norm_text(final[-1], check.get("strip_punct", False))
        alts = [norm_text(a, check.get("strip_punct", False)) for a in check["alternatives"]]
        ok = bool(got) and got in alts
        return {"verdict": "pass" if ok else "fail", "reason": "" if ok else "got %r" % got,
                "passed": int(ok), "total": 1, "flag": ""}

    if kind == "numeric":
        got, flag = read_numeric(text)
        if got is None:
            return {"verdict": "malformed", "reason": "no number in the answer", "passed": 0, "total": 1,
                    "flag": flag}
        # `gold` is on the row, `check` holds only the scorer's parameters (RULES.md)
        gold = as_number(item["gold"])
        tol = max(float(check.get("tol_abs", 0.0)), float(check.get("tol_rel", 0.0)) * abs(gold))
        ok = abs(got - gold) <= tol + 1e-12
        return {"verdict": "pass" if ok else "fail", "reason": "" if ok else "got %g, wanted %g" % (got, gold),
                "passed": int(ok), "total": 1, "flag": flag}

    # unittests: the candidate's code, then the item's setup, then every hidden test.
    block = first_block(text)
    source = block if block is not None else text
    try:
        compile(source, "<answer>", "exec")
    except SyntaxError as e:
        return {"verdict": "malformed", "reason": "does not compile: %s" % e.msg, "passed": 0,
                "total": len(check["tests"]), "flag": "syntax"}
    program = build_test_program(source, check)
    if run is None:
        run = sandbox_runner()
    try:
        res = run(program)
    except Exception as e:                                       # the sandbox itself refused or died
        return {"verdict": "infra", "reason": "sandbox: %s: %s" % (type(e).__name__, e), "passed": 0,
                "total": len(check["tests"]), "flag": "sandbox"}
    markers = parse_markers(res.get("stdout") or "")
    total = len(check["tests"])
    if res.get("timed_out") and not markers:
        return {"verdict": "timeout", "reason": "ran past its sandbox limits", "passed": 0, "total": total,
                "flag": ""}
    if not markers:
        return {"verdict": "fail", "reason": "no test ran (exit %s): %s" % (res.get("returncode"),
                                                                            (res.get("stderr") or "")[-200:]),
                "passed": 0, "total": total, "flag": "crash"}
    passed = sum(1 for m in markers if m[1] == "ok")
    missing = total - len(markers)
    first_bad = next((m for m in markers if m[1] != "ok"), None)
    if first_bad is None and missing == 0:
        return {"verdict": "pass", "reason": "", "passed": passed, "total": total, "flag": ""}
    if first_bad is None:
        return {"verdict": "fail", "reason": "the suite stopped after %d tests" % passed, "passed": passed,
                "total": total, "flag": "aborted"}
    reason = "test %d/%d: %s" % (first_bad[0] + 1, total, first_bad[1])
    if missing:
        reason += "; %d tests never ran" % missing
    return {"verdict": "fail", "reason": reason, "passed": passed, "total": total, "flag": ""}


TEST_MARK = "KHVTEST"


_SANDBOX = None


def sandbox_runner():
    """`run_code` from `khv-scored-sandbox.py`, loaded by path: the hyphenated file name is not an importable module
    name, and the scorer must work on a machine where the sandbox cannot be built (the load itself is lazy, so a
    prose-only self-check on a Mac never touches it)."""
    global _SANDBOX
    if _SANDBOX is None:
        import importlib.util
        path = HERE / "khv-scored-sandbox.py"
        spec = importlib.util.spec_from_file_location("khv_scored_sandbox", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _SANDBOX = module.run_code
    return _SANDBOX


def build_test_program(candidate, check):
    """Candidate code, then setup, then each hidden test wrapped so the whole suite runs and reports per test.

    Running every test rather than stopping at the first failure is what makes `passed` out of `total` meaningful:
    pass@1 still demands all of them, but a report can see whether one edge case or the whole approach is missing.
    """
    parts = [candidate.rstrip("\n"), "", check.get("setup") or ""]
    for i, test in enumerate(check["tests"]):
        parts.append("try:")
        # every line of the test is indented, not just its first: an item may state a test as a setup line plus an
        # assert, and indenting only the first line would leave the rest at column 0 - a SyntaxError in *our* harness
        # that reads as a wrong answer (measured on the corpus's own coding-a items).
        parts.extend("    %s" % line for line in test.splitlines())
        parts.append('    print("%s %d ok")' % (TEST_MARK, i))
        parts.append("except AssertionError:")
        parts.append('    print("%s %d AssertionError")' % (TEST_MARK, i))
        parts.append("except BaseException as _khv_e:")
        # the exception's own type and message, evaluated inside the sandbox: an earlier version of this line quoted
        # the expressions and printed their text, which reported every crash as `type(_khv_e).__name__: _khv_e`
        parts.append('    print("%s %d", type(_khv_e).__name__, str(_khv_e)[:120])' % (TEST_MARK, i))
    return "\n".join(parts) + "\n"


def parse_markers(stdout):
    out = []
    for line in stdout.splitlines():
        if line.startswith(TEST_MARK):
            bits = line.split(None, 2)
            if len(bits) >= 2:
                try:
                    idx = int(bits[1])
                except ValueError:
                    continue
                out.append((idx, bits[2] if len(bits) > 2 else "ok"))
    return out


# ------------------------------------------------------------------ self-check of a part
def read_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_part(stem):
    """`parts/reasoning` -> the items and answers of `reasoning.items.jsonl` paired by id."""
    stem = Path(stem)
    for suffix in (".items", ".answers"):
        if stem.name.endswith(suffix):
            stem = stem.with_name(stem.name[: -len(suffix)])
    items = read_jsonl(stem.parent / (stem.name + ".items.jsonl"))
    answers = read_jsonl(stem.parent / (stem.name + ".answers.jsonl"))
    by_id = {a["id"]: a for a in answers}
    merged = []
    for it in items:
        if it["id"] not in by_id:
            raise SystemExit("%s: item %s has no answer line" % (stem, it["id"]))
        merged.append({**it, **by_id.pop(it["id"])})
    if by_id:
        raise SystemExit("%s: answer lines with no item: %s" % (stem, sorted(by_id)))
    return merged


def selfcheck(item, run=None):
    """Prove the scorer discriminates on this item: gold and every `good` pass, every `bad` fails.

    Returns a list of problems; empty means the checker for this item is trustworthy in both directions.
    """
    problems = []
    for label, text, want in ([("gold", item.get("gold"), "pass")] +
                              [("good%d" % i, g, "pass") for i, g in enumerate(item["validation"]["good"])] +
                              [("bad%d" % i, b, "fail") for i, b in enumerate(item["validation"]["bad"])]):
        if text is None:
            problems.append("%s: no answer text" % label)
            continue
        if not isinstance(text, str):
            # a numeric gold written as a JSON number is scored on its decimal form, which is what the model types
            text = repr(text) if isinstance(text, float) else str(text)
        got = score(item, text, run=run)
        if want == "pass" and got["verdict"] != "pass":
            problems.append("%s: scorer rejected a correct answer (%s: %s)" % (label, got["verdict"], got["reason"]))
        if want == "fail" and got["verdict"] == "pass":
            problems.append("%s: scorer accepted a wrong answer" % label)
    if len(item["validation"].get("bad", [])) < 2:
        problems.append("fewer than two known-wrong answers, so the checker is barely tested")
    return problems


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--selfcheck" not in argv or len(argv) < 2:
        print(__doc__)
        return 2
    stem = argv[-1]
    use_sandbox = "--no-sandbox" not in argv
    run = None
    if not use_sandbox:
        def run(program, timeout_s=30):          # local, unsandboxed: only for gold-answer checking of prose items
            import io
            import contextlib
            buf = io.StringIO()
            env = {}
            try:
                with contextlib.redirect_stdout(buf):
                    exec(compile(program, "<answer>", "exec"), env)
                return {"returncode": 0, "stdout": buf.getvalue(), "stderr": "", "timed_out": False}
            except BaseException as e:
                return {"returncode": 1, "stdout": buf.getvalue(), "stderr": "%s: %s" % (type(e).__name__, e),
                        "timed_out": False}
    items = load_part(stem)
    bad = 0
    for item in items:
        if item["check"]["kind"] == "unittests" and not use_sandbox:
            print("%-12s skip (coding items need the sandbox)" % item["id"])
            continue
        problems = selfcheck(item, run=run)
        if problems:
            bad += 1
            print("%-12s FAIL" % item["id"])
            for p in problems:
                print("    " + p)
        else:
            print("%-12s ok" % item["id"])
    print("selfcheck %s: %d items, %d with problems" % (stem, len(items), bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
