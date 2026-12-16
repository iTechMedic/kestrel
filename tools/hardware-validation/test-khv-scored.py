#!/usr/bin/env python3
"""CPU regression tests for the scored benchmark's instruments: the scorer, the corpus gate, the statistics.

    python3 test-khv-scored.py            # no GPU, no network, no engine; runs on a laptop or the rig

These exist because every one of these tools can fail by being *quietly permissive*: a scorer that reads the wrong
number, a constraint the checker never evaluates, a report that pairs items that were never asked.  Each test below
pins a behaviour that a wrong answer here would turn into a wrong conclusion in the benchmark's report, and the
negative tests matter more than the positive ones.
"""

import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAILURES = []


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(label, condition, detail=""):
    if condition:
        print("ok   %s" % label)
    else:
        FAILURES.append(label)
        print("FAIL %s%s" % (label, (": " + detail) if detail else ""))


def expect_systemexit(label, fn):
    try:
        fn()
    except SystemExit as e:
        check(label, True)
        return e
    except Exception as e:                                   # noqa: BLE001 - a wrong exception type is a failure too
        check(label, False, "raised %s: %s" % (type(e).__name__, e))
        return None
    check(label, False, "no SystemExit")
    return None


# ------------------------------------------------------------------ the scorer
def test_numeric(score):
    item = {"id": "x-1", "category": "reasoning", "gold": 1204.5, "check": {"kind": "numeric", "tol_abs": 0.01}}
    cases = [
        ("plain", "Some reasoning.\n\nANSWER: 1204.5", "pass", ""),
        ("thousands separator", "ANSWER: 1,204.50", "pass", ""),
        ("currency and unit", "The total is $1,204.50 USD.", "pass", ""),
        ("percent sign", "ANSWER: 1204.5 %", "pass", ""),
        ("within tolerance", "ANSWER: 1204.51", "pass", ""),
        ("outside tolerance", "ANSWER: 1204.53", "fail", ""),
        ("negative", "ANSWER: -1204.5", "fail", ""),
        # the last number on the final line is the value, so a worked line ending in the answer still reads right
        ("final line has several numbers", "900 + 304.5 = 1204.5", "pass", "multi_number"),
        ("final line ends on the wrong number", "1204.5 = 900 + 304.5", "fail", "multi_number"),
        ("fallback to earlier line", "The answer is 1204.5.\nI am done.", "pass", "fallback"),
        ("number only inside a code fence", "```python\n1204.5\n```", "malformed", "no_number"),
        ("no number at all", "I cannot determine it.", "malformed", "no_number"),
    ]
    for label, answer, verdict, flag in cases:
        got = score.score(item, answer)
        check("numeric %s" % label, got["verdict"] == verdict and got["flag"] == flag,
              "%s/%s from %r" % (got["verdict"], got["flag"], answer))
    integer = {"id": "x-2", "category": "reasoning", "gold": 60, "check": {"kind": "numeric", "tol_abs": 0}}
    check("numeric exact integer gold rejects 60.4", score.score(integer, "60.4")["verdict"] == "fail")
    check("numeric exact integer gold accepts 60", score.score(integer, "60")["verdict"] == "pass")


def test_exact(score):
    item = {"id": "x-3", "category": "extraction",
            "check": {"kind": "exact", "alternatives": ["Sunday", "INV-2026-0413"], "strip_punct": True}}
    # fences are dropped for a numeric answer and are *text* for an exact one (RULES.md): the last line of a fenced
    # answer is the closing fence, and an item that asked for a weekday in one line gets what it asked for
    for answer, verdict in (("SUNDAY", "pass"), ("  sunday.  ", "pass"), ('"Sunday"', "pass"),
                            ("It was Sunday.", "fail"), ("INV-2026-0413:", "pass"), ("", "malformed"),
                            ("```text\nSunday\n```", "fail")):
        got = score.score(item, answer)
        check("exact %r -> %s" % (answer, verdict), got["verdict"] == verdict, got["verdict"])
    no_punct = {"id": "x-4", "category": "extraction",
                "check": {"kind": "exact", "alternatives": ["sunday"], "strip_punct": False}}
    check("exact keeps a trailing period when strip_punct is false",
          score.score(no_punct, "Sunday.")["verdict"] == "fail")


def test_rules_amendments(score):
    """The engine ends a turn by emitting the next-turn marker inside the answer text.  Amendment 1 (rules version 2)
    deletes template markers before the frozen checks run; version 1 must keep scoring the bytes as collected."""
    exact = {"id": "x-am", "category": "extraction", "check": {"kind": "exact", "alternatives": ["2026-01-19"]}}
    glued = "2026-01-19<|user|>"
    check("v2 scores a correct one-line answer carrying the engine marker as a pass",
          score.score(exact, glued, rules_version=2)["verdict"] == "pass")
    check("v1 failed that same answer, so the frozen verdicts stay reproducible",
          score.score(exact, glued, rules_version=1)["verdict"] == "fail")
    check("v2 still fails a wrong value that carries the marker",
          score.score(exact, "2026-01-18<|user|>", rules_version=2)["verdict"] == "fail")
    check("v2 does not let the marker become the last line",
          score.score(exact, "2026-01-19\n<|user|>\n", rules_version=2)["verdict"] == "pass")
    check("an answer that is nothing but the marker is malformed under v2, not an empty-string match",
          score.score(exact, "<|user|>", rules_version=2)["verdict"] == "malformed")
    length = {"id": "x-len", "category": "instruction",
              "check": {"kind": "constraints", "rules": [{"type": "max_chars", "n": 12}]}}
    answer = "twelve chars"
    check("v2 counts the answer, not the marker, against a character budget",
          score.score(length, answer + "<|user|>", rules_version=2)["verdict"] == "pass")
    check("v1 counted the marker and failed it",
          score.score(length, answer + "<|user|>", rules_version=1)["verdict"] == "fail")
    code = {"id": "x-code", "category": "coding", "check": {"kind": "unittests", "setup": "",
                                                            "tests": ["assert f(1) == 2"]}}

    def runner(program, timeout_s=30):
        return {"returncode": 0, "stdout": "KHVTEST 0 ok\n", "stderr": "", "timed_out": False}

    check("v2 leaves a fenced answer's first block intact when the marker follows the fence",
          score.score(code, "```python\ndef f(x):\n    return x + 1\n```<|user|>",
                      run=runner, rules_version=2)["verdict"] == "pass")
    for harmless in ("a <| b and c", "5 > 3", "a <|im_start b", "ends with |>", "C|pipe|D", "no marker here"):
        check("the marker pattern leaves %r alone" % harmless,
              score.strip_engine_markers(harmless) == harmless)
    check("the amendment strips a real end-of-text marker too",
          score.strip_engine_markers("2026-01-19<|endoftext|>") == "2026-01-19")
    check("the default rules version is the amended one", score.RULES_VERSION == 2)


def test_constraints(score):
    rules = [
        ({"type": "contains", "text": "Thursday"}, "moved to THURSDAY", "pass"),
        ({"type": "contains", "text": "Thursday"}, "moved to Friday", "fail"),
        ({"type": "not_contains", "text": "the word API"}, "nothing here", "pass"),
        ({"type": "not_contains", "text": "API"}, "the API is a contract", "fail"),
        ({"type": "contains_count", "text": "vs", "n": 3}, "a vs b\nc vs d\ne vs f", "pass"),
        ({"type": "contains_count", "text": "vs", "n": 3}, "a vs b\nc vs d", "fail"),
        ({"type": "min_words", "n": 4}, "one two three four", "pass"),
        ({"type": "min_words", "n": 4}, "one two three", "fail"),
        ({"type": "max_words", "n": 4}, "one two three four", "pass"),
        ({"type": "max_words", "n": 4}, "one two three four five", "fail"),
        ({"type": "max_chars", "n": 10}, "short", "pass"),
        ({"type": "max_chars", "n": 10}, "far too long for ten", "fail"),
        ({"type": "line_count", "n": 2}, "a\n\nb\n", "pass"),
        ({"type": "line_count", "n": 2}, "a\nb\nc", "fail"),
        ({"type": "bullet_count", "n": 2}, "- one\n* two\nprose", "pass"),
        ({"type": "bullet_count", "n": 2}, "- one\n- two\n- three", "fail"),
        ({"type": "numbered_lines", "count": 3}, "1. a\n2. b\n3. c", "pass"),
        ({"type": "numbered_lines", "count": 3}, "1. a\n3. b\n2. c", "fail"),
        ({"type": "section_order", "sections": ["Plan", "Result"]}, "PLAN first\nthen the result", "pass"),
        ({"type": "section_order", "sections": ["Plan", "Result"]}, "the result\nthen a plan", "fail"),
        ({"type": "section_order", "sections": ["Plan", "Result"]}, "only a plan", "fail"),
        ({"type": "key_value_lines", "keys": ["risk", "cost"]}, "risk: fire\ncost: 3", "pass"),
        ({"type": "key_value_lines", "keys": ["risk", "cost"]}, "cost: 3\nrisk: fire", "fail"),
        ({"type": "key_value_lines", "keys": ["risk", "cost"]}, "risk: fire\ncost: 3\nextra note", "fail"),
        ({"type": "every_line_matches", "regex": r"^[A-Z].*\.$"}, "Alpha.\nBeta.", "pass"),
        ({"type": "every_line_matches", "regex": r"^[A-Z].*\.$"}, "Alpha.\nbeta.", "fail"),
        ({"type": "every_line_matches", "regex": r"^.*$"}, "   \n  ", "fail"),
        ({"type": "starts_with", "text": "Answer:"}, "Answer: 4", "pass"),
        ({"type": "starts_with", "text": "Answer:"}, "The answer is 4", "fail"),
        ({"type": "ends_with", "text": "."}, "Done.", "pass"),
        ({"type": "ends_with", "text": "."}, "Done", "fail"),
        ({"type": "no_code_fence"}, "plain prose", "pass"),
        ({"type": "no_code_fence"}, "```py\nx=1\n```", "fail"),
        ({"type": "json", "keys": ["a", "b"]}, '{"a": 1, "b": 2}', "pass"),
        ({"type": "json", "keys": ["a", "b"]}, '{"a": 1}', "fail"),
        ({"type": "json", "keys": ["a", "b"]}, '{"a": 1, "b": 2, "c": 3}', "fail"),
        ({"type": "json", "keys": ["a"], "extra_keys": True}, '{"a": 1, "z": 0}', "pass"),
        ({"type": "json", "keys": ["a"]}, 'not json', "fail"),
        ({"type": "json", "keys": ["a"]}, '[{"a": 1}]', "fail"),
        ({"type": "json", "keys": ["a"]}, '```json\n{"a": 1}\n```', "pass"),
    ]
    for rule, answer, verdict in rules:
        got = score.score({"id": "x-c", "category": "instruction", "check": {"kind": "constraints", "rules": [rule]}},
                          answer)
        check("constraint %s %r -> %s" % (rule["type"], answer[:24], verdict), got["verdict"] == verdict,
              "%s (%s)" % (got["verdict"], got.get("reason")))
    # an unknown or empty rule set must be a scorer error, never a silent pass
    for label, ruleset in (("unknown type", [{"type": "is_poetic"}]), ("empty", [])):
        try:
            score.score({"id": "x-c", "category": "instruction",
                         "check": {"kind": "constraints", "rules": ruleset}}, "anything")
            check("constraints %s raises" % label, False, "scored silently")
        except ValueError:
            check("constraints %s raises" % label, True)
    try:
        score.score({"id": "x-c", "category": "coding", "check": {"kind": "mystery"}}, "x")
        check("unknown check kind raises", False, "scored silently")
    except ValueError:
        check("unknown check kind raises", True)


def test_unittests(score):
    item = {"id": "x-5", "category": "coding", "check": {"kind": "unittests", "setup": "BASE = 10",
                                                         "tests": ["assert f(1) == 11",
                                                                   "data = [1, 2]\nassert f(data[0]) == 11"]}}

    def runner(reply, timed_out=False, raise_error=None):
        def run(program):
            if raise_error:
                raise raise_error
            state = {}
            try:
                exec(compile(program, "<a>", "exec"), state)
                out = []
                import io
                import contextlib
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    exec(compile(program, "<a>", "exec"), state)
                out = score.parse_markers(buf.getvalue())
                return {"returncode": 0, "stdout": buf.getvalue(), "stderr": "", "timed_out": timed_out}
            except SyntaxError:
                raise
        return run

    good = "def f(x):\n    return x + BASE"
    got = score.score(item, good, run=runner(good))
    check("unittests gold passes both tests", got["verdict"] == "pass" and got["passed"] == 2, str(got))
    wrapped = "Here is a function:\n\n```python\n" + good + "\n```\n\nIt adds BASE."
    check("unittests reads the fenced block", score.score(item, wrapped, run=runner(good))["verdict"] == "pass")
    broken = "def f(x):\n    return x"
    got = score.score(item, broken, run=runner(broken))
    check("unittests reports the first failing test", got["verdict"] == "fail" and "test 1/2" in got["reason"],
          str(got))
    got = score.score(item, "def f(x):\n  return (", run=runner(broken))
    check("unittests calls a non-compiling answer malformed", got["verdict"] == "malformed" and
          got["flag"] == "syntax", str(got))
    def hung(program):
        return {"returncode": 124, "stdout": "", "stderr": "", "timed_out": True}
    check("unittests calls a sandbox hang a timeout", score.score(item, good, run=hung)["verdict"] == "timeout")
    check("unittests still counts tests that did finish before the clock ran out",
          score.score(item, good, run=runner(good, timed_out=True))["verdict"] == "pass")

    def silent(program):
        return {"returncode": 9, "stdout": "", "stderr": "ImportError: no module", "timed_out": False}
    check("unittests calls no-test-run a fail", score.score(item, good, run=silent)["flag"] == "crash")

    def exploding(program):
        raise RuntimeError("sandbox refused")
    check("unittests calls a broken sandbox infra",
          score.score(item, good, run=exploding)["verdict"] == "infra")

    def partial(program):
        return {"returncode": 0, "stdout": "KHVTEST 0 ok\n", "stderr": "", "timed_out": False}
    got = score.score(item, good, run=partial)
    check("unittests marks an aborted suite as a fail with partial credit",
          got["verdict"] == "fail" and got["passed"] == 1 and got["flag"] == "aborted", str(got))

    # the generated program must indent every line of a multi-line test, not just its first
    program = score.build_test_program(good, item["check"])
    compile(program, "<generated>", "exec")
    check("generated test program compiles with multi-line tests", True)
    check("exception markers carry the real type",
          "type(_khv_e).__name__" in program and '"%s %d", type' not in program)


def test_selfcheck(score):
    honest = {"id": "x-6", "category": "extraction", "gold": "Sunday",
              "check": {"kind": "exact", "alternatives": ["Sunday"]},
              "validation": {"good": ["sunday"], "bad": ["Monday", "Friday"]}}
    check("selfcheck passes a discriminating checker", score.selfcheck(honest) == [])
    always_pass = {"id": "x-7", "category": "instruction", "gold": "anything",
                   "check": {"kind": "constraints", "rules": [{"type": "min_words", "n": 0},
                                                              {"type": "max_words", "n": 1000}]},
                   "validation": {"good": ["one"], "bad": ["one"]}}
    problems = score.selfcheck(always_pass)
    check("selfcheck catches a checker that always passes",
          any("accepted a wrong answer" in p for p in problems), str(problems))
    always_fail = {"id": "x-8", "category": "extraction", "gold": "Sunday",
                   "check": {"kind": "exact", "alternatives": ["Wednesday"]},
                   "validation": {"good": ["Sunday"], "bad": ["Monday", "Tuesday"]}}
    problems = score.selfcheck(always_fail)
    check("selfcheck catches a checker that rejects its own gold",
          any("rejected a correct answer" in p for p in problems), str(problems))
    thin = dict(always_pass, id="x-9", validation={"good": ["one"], "bad": ["one"]})
    check("selfcheck requires two known-wrong answers",
          any("two known-wrong" in p for p in score.selfcheck(thin)))


# ------------------------------------------------------------------ the corpus gate
def prose_corpus(dirpath):
    """A tiny corpus with one item per kind, in the shape `parts/` expects."""
    parts = Path(dirpath) / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    items = [
        {"id": "num-01", "category": "reasoning", "prompt": "What is 2 + 2? End with ANSWER: <value>",
         "max_tokens": 384},
        {"id": "txt-01", "category": "extraction", "prompt": "Which weekday is the 20th of July 1969? ANSWER: <value>",
         "max_tokens": 128},
        {"id": "ins-01", "category": "instruction", "prompt": "Answer in exactly two words.", "max_tokens": 320},
    ]
    answers = [
        {"id": "num-01", "category": "reasoning", "gold": "4",
         "check": {"kind": "numeric", "tol_abs": 0, "tol_rel": 0},
         "validation": {"good": ["ANSWER: 4"], "bad": ["ANSWER: 5", "ANSWER: 4.2"]}},
        {"id": "txt-01", "category": "extraction", "gold": "Sunday",
         "check": {"kind": "exact", "alternatives": ["Sunday"], "strip_punct": True},
         "validation": {"good": ["sunday"], "bad": ["Monday", "It was a Saturday."]}},
        {"id": "ins-01", "category": "instruction", "gold": "Two words",
         "check": {"kind": "constraints", "rules": [{"type": "min_words", "n": 2}, {"type": "max_words", "n": 2}]},
         "validation": {"good": ["Two words"], "bad": ["Three words here", "One"]}},
    ]
    (parts / "prose.items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf-8")
    (parts / "prose.answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in answers), encoding="utf-8")
    return items, answers


def write_parts(dirpath, items, answers, name="prose"):
    parts = Path(dirpath) / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    (parts / (name + ".items.jsonl")).write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf-8")
    (parts / (name + ".answers.jsonl")).write_text("".join(json.dumps(r) + "\n" for r in answers), encoding="utf-8")


def test_corpus_gate(corpus):
    dirpath = tempfile.mkdtemp(prefix="khv-test-corpus-")
    try:
        items, answers = prose_corpus(dirpath)
        corpus.CORPUS = Path(dirpath)
        merged_items, merged_answers, problems, counts = corpus.merge(report=False)
        check("a well-formed corpus merges without problems", problems == [] and len(merged_items) == 3,
              str(problems))
        check("counts come out per category", counts == {"reasoning": 1, "extraction": 1, "instruction": 1},
              str(counts))
        check("validate finds no scorer problem in a good corpus",
              corpus.validate(use_sandbox=False, quiet=True) == 0)

        bad_cases = [
            ("wrong budget for the category", 0, dict(items[0], max_tokens=999), None),
            ("a missing prompt", 0, dict(items[0], prompt="hmm"), None),
            ("an id that is not word-word", 0, dict(items[0], id="num01"), None),
            ("a key the schema does not know", 0, dict(items[0], temperature=0), None),
            ("an integer gold carrying a tolerance", 0, None,
             dict(answers[0], gold=4, check={"kind": "numeric", "tol_abs": 0.5, "tol_rel": 0})),
            ("a numeric gold that is not a number", 0, None, dict(answers[0], gold="four")),
            ("an exact gold outside its alternatives", 1, None, dict(answers[1], gold="Monday")),
            ("a numeric gold that is a list", 0, None, dict(answers[0], gold=[4])),
            ("too few known-wrong answers", 0, None,
             dict(answers[0], validation={"good": ["ANSWER: 4"], "bad": ["ANSWER: 5"]})),
            ("an unknown constraint type", 2, None,
             dict(answers[2], check={"kind": "constraints",
                                     "rules": [{"type": "sounds_nice"}, {"type": "min_words", "n": 2}]})),
            ("a constraint rule missing its argument", 2, None,
             dict(answers[2], check={"kind": "constraints",
                                     "rules": [{"type": "contains"}, {"type": "min_words", "n": 2}]})),
            ("a constraint check filed as reasoning", 2, dict(items[2], category="reasoning"),
             dict(answers[2], category="reasoning")),
            ("a unittests check filed as extraction", 1, None,
             dict(answers[1], check={"kind": "unittests", "setup": "",
                                     "tests": ["assert f(1) == 1", "assert f(2) == 2", "assert f(3) == 3"]})),
            ("an item and an answer of different categories", 1, dict(items[1], category="instruction"), None),
        ]
        for label, index, item_new, answer_new in bad_cases:
            fresh = tempfile.mkdtemp(prefix="khv-test-corpus-")
            rows_i = [dict(r) for r in items]
            rows_a = [dict(r) for r in answers]
            if item_new:
                rows_i[index] = item_new
            if answer_new:
                rows_a[index] = answer_new
            write_parts(fresh, rows_i, rows_a)
            corpus.CORPUS = Path(fresh)
            _i, _a, problems, _c = corpus.merge(report=False)
            check("schema rejects %s" % label, bool(problems), "no problem reported")
            shutil.rmtree(fresh, ignore_errors=True)

        # duplicate ids across parts, and answers with no item
        fresh = tempfile.mkdtemp(prefix="khv-test-corpus-")
        write_parts(fresh, items, answers, name="a")
        write_parts(fresh, [dict(items[0])], [dict(answers[0])], name="b")
        corpus.CORPUS = Path(fresh)
        _i, _a, problems, _c = corpus.merge(report=False)
        check("schema rejects an id used in two parts", any("also used in" in p for p in problems), str(problems))
        shutil.rmtree(fresh, ignore_errors=True)

        fresh = tempfile.mkdtemp(prefix="khv-test-corpus-")
        write_parts(fresh, items[1:], answers[1:])
        write_parts(fresh, [], [answers[0]], name="orphan")
        corpus.CORPUS = Path(fresh)
        _i, _a, problems, _c = corpus.merge(report=False)
        check("schema rejects an answer with no item", any("no item" in p for p in problems), str(problems))
        shutil.rmtree(fresh, ignore_errors=True)

        # a scorer that would pass a wrong answer must stop --validate
        fresh = tempfile.mkdtemp(prefix="khv-test-corpus-")
        rows_a = [dict(r) for r in answers]
        rows_a[0] = dict(rows_a[0], check={"kind": "numeric", "tol_abs": 100, "tol_rel": 0})
        write_parts(fresh, items, rows_a)
        corpus.CORPUS = Path(fresh)
        check("validate fails when a tolerance swallows a wrong answer",
              corpus.validate(use_sandbox=False, quiet=True) > 0)
        shutil.rmtree(fresh, ignore_errors=True)
    finally:
        shutil.rmtree(dirpath, ignore_errors=True)


# ------------------------------------------------------------------ statistics
def test_statistics(report):
    p, lo, hi = report.wilson(0, 0)
    check("wilson on nothing is 0 and does not crash", (p, lo, hi) == (0.0, 0.0, 0.0))
    p, lo, hi = report.wilson(70, 100)
    check("wilson 70/100 is 0.7 with a sane interval", abs(p - 0.7) < 1e-9 and 0.60 < lo < 0.70 and
          0.70 < hi < 0.79, "%.4f [%.4f, %.4f]" % (p, lo, hi))
    check("wilson interval contains the point estimate", lo <= p <= hi)
    check("mcnemar on no discordance is p=1", report.binom_two_sided(0, 0) == 1.0)
    check("mcnemar on a balanced split is p=1", abs(report.binom_two_sided(5, 5) - 1.0) < 1e-9)
    p20 = report.binom_two_sided(1, 19)
    check("mcnemar 1/19 is significant", p20 < 0.01, "%g" % p20)
    b, c = 10, 4
    pm = report.binom_two_sided(b, c)
    # exact two-sided binomial p: twice the probability, under p = 1/2, of a split at least as lopsided as min(b, c)
    math = __import__("math")
    expected = 2 * sum(math.comb(b + c, i) for i in range(0, min(b, c) + 1)) / 2.0 ** (b + c)
    check("mcnemar exact p matches the closed form", abs(pm - expected) < 1e-12, "%g vs %g" % (pm, expected))
    check("mcnemar never exceeds 1", report.binom_two_sided(0, 1) <= 1.0)
    lo, hi = report.odds_ratio_ci(b, c)
    point = (b + 0.5) / (c + 0.5)
    check("odds ratio interval brackets 1 when discordance is mild", lo < 1 < hi, "[%.3f, %.3f]" % (lo, hi))
    check("odds ratio interval is wide with few discordant pairs", hi / lo > 3, "[%.3f, %.3f]" % (lo, hi))
    lo2, hi2 = report.odds_ratio_ci(30, 2)
    check("odds ratio interval excludes 1 for a lopsided split", lo2 > 1, "[%.3f, %.3f]" % (lo2, hi2))
    lo0, hi0 = report.odds_ratio_ci(0, 0)
    check("odds ratio of nothing is undefined", math.isnan(lo0) and math.isnan(hi0), "%s %s" % (lo0, hi0))
    diffs = [1, -1, 0, 1, 0, -1, 1, 1, 0, 0] * 25
    a = report.bootstrap_rd(diffs)
    b2 = report.bootstrap_rd(diffs)
    check("bootstrap is deterministic across calls (fixed seed)", a == b2, "%s %s" % (a, b2))
    check("bootstrap interval contains the observed difference", a[0] <= sum(diffs) / len(diffs) <= a[1], str(a))
    check("median of an even list is the mean of the middle two", report.median([1, 2, 4, 7]) == 3.0)
    check("median of nothing is 0", report.median([]) == 0.0)


def test_compare(report):
    """A synthetic four-start result with a known answer: wins, instability, exclusions."""
    def rec(verdict, answer="a"):
        return {"verdict": verdict, "reason": "", "answer": answer, "passed": 1 if verdict == "pass" else 0,
                "total": 1, "flag": "",
                "speed": {"produced": 10, "prompt_tokens": 20, "reused": 0, "prompt_ms": 100.0, "decode_ms": 500.0,
                          "finish": "eos", "draft_accepted": 4, "draft_offered": 8, "wall_s": 1.0,
                          "truncated": False}}

    ids = ["i-%02d" % n for n in range(1, 11)]
    categories = {"coding": ids[:5], "reasoning": ids[5:]}
    turbo_1 = {i: rec("pass") for i in ids}
    turbo_2 = dict(turbo_1)
    turbo_1["i-01"] = rec("fail")
    turbo_2["i-01"] = rec("pass")                       # Turbo disagrees with itself on i-01 -> unstable
    non_1 = {i: rec("pass") for i in ids}
    non_2 = dict(non_1)
    # i-02: passed by Turbo in both repeats, lost by non-Turbo in both -> a clean Turbo-only win
    turbo_1["i-02"] = turbo_2["i-02"] = rec("pass")
    non_1["i-02"] = non_2["i-02"] = rec("fail")
    # i-03: lost by both arms, so it belongs in neither win column
    turbo_1["i-03"] = turbo_2["i-03"] = rec("fail")
    non_1["i-03"] = non_2["i-03"] = rec("fail")
    del turbo_1["i-09"]                                 # never asked in one repeat -> infra, excluded
    runs = {"turbo": {1: (turbo_1, {"start_index": 1, "load_s": 40.0,
                                    "identity": {"sha256": "ab" * 32}}, Path("/tmp/t1")),
                      2: (turbo_2, {"start_index": 2, "load_s": 41.0,
                                    "identity": {"sha256": "ab" * 32}}, Path("/tmp/t2"))},
            "nonturbo": {1: (non_1, {"start_index": 1, "load_s": 39.0,
                                     "identity": {"sha256": "cd" * 32}}, Path("/tmp/n1")),
                         2: (non_2, {"start_index": 2, "load_s": 39.5,
                                     "identity": {"sha256": "cd" * 32}}, Path("/tmp/n2"))}}
    cmp_ = report.compare(runs, categories, None)
    check("the arm that disagrees with itself is reported unstable",
          cmp_["per_setting"]["turbo"]["unstable"] == ["i-01"], str(cmp_["per_setting"]["turbo"]["unstable"]))
    check("an item missing from a repeat is excluded from the pairing",
          cmp_["excluded"] == ["i-09"], str(cmp_["excluded"]))
    check("the paired set drops the excluded and keeps the rest",
          len(cmp_["paired"]) == 9 and "i-09" not in cmp_["paired"], str(cmp_["paired"]))
    # the arms come back sorted: a = nonturbo, b = turbo.  i-01 is passed by non-Turbo and lost by Turbo (whose two
    # repeats disagree, so its merged verdict is a fail), i-02 is Turbo's alone, i-03 is lost by both.
    check("the discordant pairs are attributed to the arm that passed them",
          cmp_["arms"] == ["nonturbo", "turbo"] and cmp_["a_only"] == ["i-01"] and cmp_["b_only"] == ["i-02"],
          "%s %s %s" % (cmp_["arms"], cmp_["a_only"], cmp_["b_only"]))
    check("an item neither arm passes appears in neither column",
          "i-03" not in cmp_["a_only"] and "i-03" not in cmp_["b_only"], str(cmp_["a_only"] + cmp_["b_only"]))
    acc = report.accuracy({arm: cmp_["per_setting"][arm]["merged"] for arm in cmp_["arms"]}, categories)
    check("accuracy counts the merged verdicts, not the raw starts",
          acc["turbo"]["overall"]["asked"] == 9 and acc["turbo"]["overall"]["passed"] == 7,
          str(acc["turbo"]["overall"]))
    check("per-category accuracy is computed per category",
          acc["turbo"]["coding"]["asked"] == 5 and acc["turbo"]["coding"]["passed"] == 3,
          str(acc["turbo"]["coding"]))
    mix = report.verdict_mix(runs)
    check("the verdict mix counts every evaluation of every start",
          mix["turbo"]["pass"] == 16 and mix["turbo"]["fail"] == 3, str(mix["turbo"]))
    spd = report.speed(runs)
    check("decode speed comes from the engine's own fields", abs(spd["turbo"]["decode_tps"] - 20.0) < 1e-6,
          str(spd["turbo"]))
    check("draft acceptance is accepted/offered", abs(spd["turbo"]["draft_accept"] - 0.5) < 1e-9, str(spd["turbo"]))
    check("start identity is carried into the report", spd["turbo"]["starts"]["1"]["engine"] == "ab" * 8,
          str(spd["turbo"]["starts"]))


def test_render(report):
    """The report is a machine reading a machine: if it throws on a real comparison, no answer gets delivered."""
    def rec(verdict, answer="the model said this"):
        return {"verdict": verdict, "reason": "test 2/6: AssertionError" if verdict == "fail" else "",
                "answer": answer, "passed": 0, "total": 6, "flag": "",
                "speed": {"produced": 40, "prompt_tokens": 120, "reused": 0, "prompt_ms": 200.0,
                          "decode_ms": 1000.0, "finish": "eos", "draft_accepted": 5, "draft_offered": 9,
                          "wall_s": 2.0, "truncated": False}}
    ids = ["num-01", "num-02"]
    categories = {"reasoning": ids}
    def settings(topk):
        return {"MAYA_GLM_RESIDENT_TOPK": topk, "MAYA_GLM_P2P": "0"}
    runs = {"alpha": {1: ({i: rec("pass") for i in ids}, {"start_index": 1, "load_s": 40.0,
                                                           "identity": {"sha256": "e" * 64},
                                                           "arm_settings": settings("4")}, Path("/tmp/a1"))},
            "beta": {1: ({ids[0]: rec("pass"), ids[1]: rec("fail")}, {"start_index": 1, "load_s": 42.0,
                                                                      "identity": {"sha256": "f" * 64},
                                                                      "arm_settings": settings("0")},
                           Path("/tmp/b1"))}}
    cmp_ = report.compare(runs, categories, None)
    cmp_["raw"] = {arm: {1: runs[arm][1][0]} for arm in runs}
    items_map = {"num-01": {"id": "num-01", "category": "reasoning", "prompt": "Q one", "max_tokens": 384,
                            "_answer": {}},
                 "num-02": {"id": "num-02", "category": "reasoning", "prompt": "Q two", "max_tokens": 384,
                            "_answer": {}}}
    acc = report.accuracy({arm: cmp_["per_setting"][arm]["merged"] for arm in cmp_["arms"]}, categories)
    text = report.render(items_map, {}, cmp_, acc, report.verdict_mix(runs), report.speed(runs),
                         {"version": "t", "items": 2, "created": "now", "manifest_sha256": "0" * 64})
    for fragment in ("## Accuracy", "| reasoning |", "McNemar exact two-sided p", "## Where the arms disagree",
                     "### num-02", "alpha only", "decode tok/s"):
        check("the report contains %r" % fragment, fragment in text, text[:200])
    check("the report names the losing arm's reason", "test 2/6" in text, "no reason shown")
    check("the report prints the setting each start recorded", "MAYA_GLM_RESIDENT_TOPK=4" in text and
          "MAYA_GLM_RESIDENT_TOPK=0" in text, [l for l in text.splitlines() if l.startswith("Starts")])
    check("arms that differ are not accused of measuring nothing", "measures nothing" not in text)
    same = {arm: {1: (runs[arm][1][0], dict(runs[arm][1][1], arm_settings=settings("4")), runs[arm][1][2])}
            for arm in runs}
    same_cmp = report.compare(same, categories, None)
    same_cmp["raw"] = {arm: {1: same[arm][1][0]} for arm in same}
    same_text = report.render(items_map, {}, same_cmp,
                              report.accuracy({a: same_cmp["per_setting"][a]["merged"] for a in same_cmp["arms"]},
                                              categories), report.verdict_mix(same), report.speed(same),
                              {"version": "t", "items": 2, "created": "now", "manifest_sha256": "0" * 64})
    check("two arms that recorded the same setting are called out as measuring nothing",
          "measures nothing" in same_text, same_text[-400:])
    empty = report.compare({"alpha": {1: ({}, {}, Path("/tmp/e"))}, "beta": {1: ({}, {}, Path("/tmp/e"))}},
                           categories, None)
    check("an empty comparison says so instead of dividing by zero",
          "no comparison to make" in report.verdict_sentence(dict(empty, raw={})), report.verdict_sentence(empty))


def test_report_refuses_moved_corpus(report, corpus):
    dirpath = tempfile.mkdtemp(prefix="khv-test-freeze-")
    try:
        items, answers = prose_corpus(dirpath)
        (Path(dirpath) / "RULES.md").write_text("# contract\n", encoding="utf-8")
        corpus.CORPUS = Path(dirpath)
        corpus.validate(use_sandbox=False, quiet=True)
        # freeze() insists on the full 140, so write the manifest by the same code path with the wanted counts
        corpus.WANTED = {"reasoning": 1, "extraction": 1, "instruction": 1}
        corpus.freeze()
        manifest = json.loads((Path(dirpath) / "manifest.json").read_text(encoding="utf-8"))
        check("freeze records every corpus file", {"RULES.md", "items.jsonl", "answers.jsonl"} <=
              set(manifest["files"]), str(sorted(manifest["files"])))
        _items, _answers, again = report.check_corpus(dirpath)
        check("an untouched corpus passes the report's check", len(again) > 0)
        (Path(dirpath) / "items.jsonl").write_text(
            (Path(dirpath) / "items.jsonl").read_text(encoding="utf-8") + "\n", encoding="utf-8")
        expect_systemexit("the report refuses a corpus whose bytes moved after freezing",
                          lambda: report.check_corpus(dirpath))
    finally:
        shutil.rmtree(dirpath, ignore_errors=True)


# ------------------------------------------------------------------ loading a start's answers
def test_load_runs(report, score):
    """A run directory is evidence only if it says which engine produced it, and says it once."""
    dirpath = tempfile.mkdtemp(prefix="khv-test-runs-")
    try:
        root = Path(dirpath)
        items = {"num-01": {"id": "num-01", "category": "reasoning", "prompt": "What is 2 + 2?", "max_tokens": 384,
                            "_answer": {"id": "num-01", "category": "reasoning", "gold": "4",
                                        "check": {"kind": "numeric", "tol_abs": 0, "tol_rel": 0},
                                        "validation": {"good": ["4"], "bad": ["5", "6"]}}}}

        def start(name, index, answer="ANSWER: 4", with_summary=True):
            d = root / name
            d.mkdir(parents=True)
            (d / "answers.jsonl").write_text(json.dumps({"id": "num-01", "category": "reasoning", "answer": answer,
                                                         "produced": 3, "prompt_tokens": 10, "reused": 0,
                                                         "prompt_ms": 5.0, "decode_ms": 50.0, "finish": "eos",
                                                         "draft_accepted": 0, "draft_offered": 0, "wall_s": 0.5,
                                                         "truncated": False}) + "\n", encoding="utf-8")
            if with_summary:
                (d / "start-summary.json").write_text(json.dumps({"arm": "turbo", "start_index": index}),
                                                      encoding="utf-8")
            return d

        a, b = start("a", 1), start("b", 2, answer="ANSWER: 5")
        runs = report.load_runs("turbo=%s,turbo=%s" % (a, b), items, score)
        check("two starts of one arm are kept apart by the index the start recorded",
              sorted(runs["turbo"]) == [1, 2], str(sorted(runs["turbo"])))
        check("every answer is scored against the frozen gold as it is loaded",
              runs["turbo"][1][0]["num-01"]["verdict"] == "pass" and
              runs["turbo"][2][0]["num-01"]["verdict"] == "fail",
              str((runs["turbo"][1][0]["num-01"]["verdict"], runs["turbo"][2][0]["num-01"]["verdict"])))
        expect_systemexit("a start index given twice is refused",
                          lambda: report.load_runs("turbo=%s,turbo=%s" % (a, start("c", 1)), items, score))
        expect_systemexit("answers with no start-summary are refused",
                          lambda: report.load_runs("turbo=%s" % start("d", 3, with_summary=False), items, score))
        empty = root / "e"
        empty.mkdir()
        expect_systemexit("a run directory with no answers is refused",
                          lambda: report.load_runs("turbo=%s" % empty, items, score))
        (root / "f").mkdir()
        (root / "f" / "answers.jsonl").write_text(json.dumps({"id": "zz-99", "answer": "x"}) + "\n", encoding="utf-8")
        (root / "f" / "start-summary.json").write_text(json.dumps({"start_index": 9}), encoding="utf-8")
        expect_systemexit("an answer for an item that is not in the corpus is refused",
                          lambda: report.load_runs("turbo=%s" % (root / "f"), items, score))
    finally:
        shutil.rmtree(dirpath, ignore_errors=True)


# ------------------------------------------------------------------ the runner
def test_runner(run):
    """The runner is the only instrument that touches the production engine, so its line, its arm and its refusals
    are pinned here: a wrong field index or a stray MAYA_* would silently compare two different configurations."""
    check("the request is the engine's own greedy GEN line",
          run.gen_line(8, [1, 2, 3], False) == "GEN 8 temperature=0 1,2,3\n", repr(run.gen_line(8, [1, 2, 3], False)))
    check("an engine running several conversations gets its request id",
          run.gen_line(8, [1], True).startswith("GEN 8 temperature=0 rid=0 "), repr(run.gen_line(8, [1], True)))
    done = run.parse_done("DONE 12 340 5.5 600.5 eos 3 5 90".split())
    check("DONE fields are read in the engine's order",
          (done["produced"], done["prompt"], done["prompt_ms"], done["decode_ms"], done["finish"], done["d_acc"],
           done["d_off"], done["reused"]) == (12, 340, 5.5, 600.5, "eos", 3, 5, 90), str(done))
    short = run.parse_done("DONE 4 30 1.0 20.0 length".split())
    check("an older DONE without the cache fields still reads",
          short["produced"] == 4 and short["finish"] == "length" and short["reused"] == 0, str(short))

    base = {"MAYA_GLM_RESIDENT_TOPK": "0", "MAYA_GLM_CTX": "131072", "MAYA_GLM_P2P": "1"}
    turbo = run.arm_environment(base, "turbo")
    check("the arm moves the setting under test, turns P2P off and leaves the production config alone",
          turbo["MAYA_GLM_RESIDENT_TOPK"] == "4" and turbo["MAYA_GLM_P2P"] == "0" and
          turbo["MAYA_GLM_CTX"] == "131072" and run.undeclared_changes(base, turbo) == [], str(turbo))
    nonturbo = run.arm_environment(base, "nonturbo")
    check("the two arms differ in exactly the one setting",
          list(run.environment_diff(turbo, nonturbo)) == ["MAYA_GLM_RESIDENT_TOPK"],
          str(run.environment_diff(turbo, nonturbo)))
    check("a setting nobody declared stops the start",
          run.undeclared_changes(base, dict(turbo, MAYA_GLM_SWAP="1")) == ["MAYA_GLM_SWAP"],
          str(run.undeclared_changes(base, dict(turbo, MAYA_GLM_SWAP="1"))))
    check("the pack that renders the prompt comes from the engine's own command line",
          run.glm_pack_of(["maya", "--serve", "--glm-pack", "/models/pack", "--port", "1"]) == Path("/models/pack"))
    expect_systemexit("a command line with no --glm-pack is a refusal", lambda: run.glm_pack_of(["maya", "--serve"]))
    check("every arm names a top-k value the engine understands as a number",
          all(v.isdigit() for v in run.ARMS.values()), str(run.ARMS))


def test_runner_refuses_an_edited_corpus(run):
    """The runner must not ask 140 questions of a corpus that is not the frozen one."""
    dirpath = tempfile.mkdtemp(prefix="khv-test-runner-corpus-")
    try:
        corpus_dir = Path(dirpath)
        items = [{"id": "num-01", "category": "reasoning", "prompt": "What is 2 + 2?", "max_tokens": 384}]
        (corpus_dir / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf-8")
        (corpus_dir / "RULES.md").write_text("# the contract\n", encoding="utf-8")
        expect_systemexit("an unfrozen corpus is refused", lambda: run.check_corpus(corpus_dir))
        files = {name: run.sha256_file(corpus_dir / name) for name in ("items.jsonl", "RULES.md")}
        # a scoring tool is not inside the corpus directory: the runner hashes the one it loaded next to itself
        tool = Path(run.__file__).resolve().with_name("khv-scored-score.py")
        files[tool.name] = run.sha256_file(tool)
        # the keys are the frozen manifest's own: `items` counts them, `items_file` names the file
        (corpus_dir / "manifest.json").write_text(json.dumps({"items_file": "items.jsonl", "items": len(items),
                                                              "files": files, "manifest_sha256": "0" * 64}),
                                                  encoding="utf-8")
        read, manifest = run.check_corpus(corpus_dir)
        check("a corpus matching its manifest is accepted", read == items and manifest["items"] == 1, str(read))
        (corpus_dir / "manifest.json").write_text(json.dumps({"items_file": "items.jsonl", "items": len(items) + 5,
                                                              "files": files, "manifest_sha256": "0" * 64}),
                                                  encoding="utf-8")
        expect_systemexit("a manifest whose count does not match the file is refused",
                          lambda: run.check_corpus(corpus_dir))
        (corpus_dir / "items.jsonl").write_text(json.dumps(dict(items[0], prompt="What is 2 + 3?")) + "\n",
                                                encoding="utf-8")
        err = expect_systemexit("an item edited after freezing is refused", lambda: run.check_corpus(corpus_dir))
        check("the refusal names the file that moved", err is not None and "items.jsonl" in str(err), str(err))
    finally:
        shutil.rmtree(dirpath, ignore_errors=True)


def main():
    score = load("khv-scored-score")
    corpus = load("khv-scored-corpus")
    report = load("khv-scored-report")
    run = load("khv-scored-run")
    for fn in (lambda: test_numeric(score), lambda: test_exact(score), lambda: test_constraints(score),
               lambda: test_rules_amendments(score),
               lambda: test_unittests(score), lambda: test_selfcheck(score),
               lambda: test_corpus_gate(corpus), lambda: test_statistics(report),
               lambda: test_compare(report), lambda: test_render(report),
               lambda: test_report_refuses_moved_corpus(report, corpus),
               lambda: test_load_runs(report, score),
               lambda: test_runner(run), lambda: test_runner_refuses_an_edited_corpus(run)):
        fn()
    print("\n%d checks failed" % len(FAILURES))
    for label in FAILURES:
        print("  " + label)
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
