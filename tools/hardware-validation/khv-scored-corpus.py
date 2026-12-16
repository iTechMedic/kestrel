#!/usr/bin/env python3
"""Assemble the parts, prove the scorers discriminate, and freeze the corpus so nobody can move it mid-experiment.

Three commands, in this order, before any model is asked anything:

    python3 khv-scored-corpus.py --merge      parts/*.jsonl -> items.jsonl + answers.jsonl, schema and counts enforced
    python3 khv-scored-corpus.py --validate   every gold and `good` answer passes its checker, every `bad` one fails
    python3 khv-scored-corpus.py --freeze     record the SHA-256 of everything that decides a score

`khv-scored-run.py` refuses to start a start and `khv-scored-report.py` refuses to report unless the files on disk
still match `manifest.json`, which is why the digests are taken over the corpus *and* the scorer: a checker quietly
loosened between the two arms would be caught by a hash, not by memory.

The schema checks are strict on purpose (`--merge` fails rather than normalising): items that drift in shape are how a
benchmark ends up scoring something other than what it says it scores.
"""

import argparse
import hashlib
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORPUS = HERE / "bench-corpus"
SCORER = HERE / "khv-scored-score.py"

BUDGET = {"coding": 640, "reasoning": 384, "instruction": 320, "extraction": 128}
WANTED = {"coding": 50, "reasoning": 40, "instruction": 30, "extraction": 20}
KINDS_BY_CATEGORY = {
    "coding": {"unittests"},
    "reasoning": {"numeric", "exact"},
    "instruction": {"constraints"},
    "extraction": {"numeric", "exact"},
}
ITEM_KEYS = {"id", "category", "prompt", "max_tokens"}
ANSWER_KEYS = {"id", "category", "gold", "check", "validation"}
# scored-2 (2026-12-16): the runner hardened - one directory one engine start, and a fail-closed live-engine check
# before every fork.  The files that decide an answer (items, answers, RULES) are byte-identical to scored-1, and
# freeze() carries the superseded digests forward, so results collected under scored-1 stay comparable (the chain
# and the reasoning live in RULES-AMENDMENTS.md).
VERSION = "scored-2"
CONTENT_KEYS = ("RULES.md", "items.jsonl", "answers.jsonl")
COMPATIBLE_WHY = ("answer-deciding files byte-identical; only runner tooling changed (one directory one engine "
                  "start, fail-closed pre-launch engine detection)")


def scorer():
    spec = importlib.util.spec_from_file_location("khv_scored_score", SCORER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_jsonl(path):
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise SystemExit("%s:%d: %s" % (path.name, n, e))
    return rows


# ------------------------------------------------------------------ schema
def check_item(row, where, problems):
    keys = set(row)
    if keys != ITEM_KEYS:
        problems.append("%s: keys are %s, wanted exactly %s" % (where, sorted(keys), sorted(ITEM_KEYS)))
        return
    if not re.fullmatch(r"[a-z]+-[a-z0-9]+", str(row["id"])):
        problems.append("%s: id %r is not `word-word`" % (where, row["id"]))
    if row["category"] not in BUDGET:
        problems.append("%s: category %r is not one of %s" % (where, row["category"], sorted(BUDGET)))
    elif row["max_tokens"] != BUDGET[row["category"]]:
        problems.append("%s: max_tokens %s, the budget for %s is %d"
                        % (where, row["max_tokens"], row["category"], BUDGET[row["category"]]))
    if not isinstance(row["prompt"], str) or len(row["prompt"].strip()) < 20:
        problems.append("%s: the prompt is empty or too short to carry a task" % where)


def check_answer(row, where, problems):
    keys = set(row)
    if keys != ANSWER_KEYS:
        problems.append("%s: keys are %s, wanted exactly %s" % (where, sorted(keys), sorted(ANSWER_KEYS)))
        return
    check = row["check"]
    kind = check.get("kind")
    if kind not in KINDS_BY_CATEGORY.get(row["category"], set()):
        problems.append("%s: check kind %r cannot score a %s item" % (where, kind, row["category"]))
        return
    if kind == "unittests":
        if not isinstance(check.get("setup"), str):
            problems.append("%s: setup must be a string (possibly empty)" % where)
        tests = check.get("tests")
        if not isinstance(tests, list) or not (3 <= len(tests) <= 8):
            problems.append("%s: tests must be 3..8 assertions, got %s"
                            % (where, len(tests) if isinstance(tests, list) else type(tests).__name__))
        elif not all(isinstance(t, str) and t.strip() for t in tests):
            problems.append("%s: a test is not a string" % where)
    elif kind == "numeric":
        # gold is a row key (a number or a decimal string); check carries only the tolerances
        try:
            gold = scorer().as_number(row["gold"])
        except ValueError as e:
            problems.append("%s: %s" % (where, e))
            gold = None
        for key in ("tol_abs", "tol_rel"):
            if key in check and not isinstance(check[key], (int, float)):
                problems.append("%s: %s must be a number" % (where, key))
        whole = gold is not None and float(gold).is_integer() and "." not in str(row["gold"])
        if whole and check.get("tol_abs", 0) != 0:
            problems.append("%s: an integer gold must use tol_abs 0, not %s" % (where, check["tol_abs"]))
    elif kind == "exact":
        alts = check.get("alternatives")
        if not isinstance(alts, list) or not alts or not all(isinstance(a, str) and a.strip() for a in alts):
            problems.append("%s: exact needs at least one non-empty alternative" % where)
        elif not isinstance(row["gold"], str) or not row["gold"].strip():
            problems.append("%s: exact needs the expected line as gold" % where)
        elif row["gold"] not in alts:
            problems.append("%s: gold %r is not one of the alternatives, so the row and the checker disagree"
                            % (where, row["gold"]))
    elif kind == "constraints":
        rules = check.get("rules")
        if not isinstance(rules, list) or not (2 <= len(rules) <= 6):
            problems.append("%s: constraints needs 2..6 rules, got %s"
                            % (where, len(rules) if isinstance(rules, list) else type(rules).__name__))
            return
        for rule in rules:
            rtype = rule.get("type") if isinstance(rule, dict) else None
            if rtype not in scorer().CONSTRAINT_TYPES:
                problems.append("%s: unknown constraint type %r" % (where, rtype))
                continue
            required = {"contains": "text", "not_contains": "text", "contains_count": "text", "min_words": "n",
                        "max_words": "n", "max_chars": "n", "line_count": "n", "bullet_count": "n",
                        "every_line_matches": "regex", "starts_with": "text", "ends_with": "text",
                        "section_order": "sections", "key_value_lines": "keys", "json": None}
            key = required.get(rtype)
            if key and key not in rule:
                problems.append("%s: constraint %r needs %r" % (where, rtype, key))
            if rtype == "contains_count" and not isinstance(rule.get("n"), int):
                problems.append("%s: contains_count needs an integer n" % where)
            if rtype in ("min_words", "max_words", "max_chars", "line_count", "bullet_count") and \
                    not isinstance(rule.get("n"), int):
                problems.append("%s: %s needs an integer n" % (where, rtype))
    good, bad = row["validation"].get("good"), row["validation"].get("bad")
    if not isinstance(good, list) or len(good) < 1:
        problems.append("%s: validation.good needs at least one answer the scorer must pass" % where)
    if not isinstance(bad, list) or len(bad) < 2:
        problems.append("%s: validation.bad needs at least two answers the scorer must fail" % where)


# ------------------------------------------------------------------ commands
def load_parts():
    parts = sorted((CORPUS / "parts").glob("*.items.jsonl"))
    if not parts:
        raise SystemExit("no parts/*.items.jsonl to merge")
    items, answers, problems = [], [], []
    seen_ids = {}
    for items_path in parts:
        answers_path = items_path.with_name(items_path.name.replace(".items.jsonl", ".answers.jsonl"))
        if not answers_path.exists():
            raise SystemExit("%s has no answers file" % items_path.name)
        rows_i, rows_a = read_jsonl(items_path), read_jsonl(answers_path)
        by_id = {}
        for row in rows_a:
            if row.get("id") in by_id:
                problems.append("%s: duplicate answer id %s" % (items_path.name, row["id"]))
            by_id[row.get("id")] = row
        for row in rows_i:
            where = "%s %s" % (items_path.name, row.get("id"))
            check_item(row, where, problems)
            if row["id"] in seen_ids:
                problems.append("%s: id also used in %s" % (where, seen_ids[row["id"]]))
                continue
            seen_ids[row["id"]] = items_path.name
            answer = by_id.pop(row["id"], None)
            if answer is None:
                problems.append("%s: no answer line" % where)
                continue
            check_answer(answer, where, problems)
            if answer.get("category") != row["category"]:
                problems.append("%s: the answer says category %r, the item says %r"
                                % (where, answer.get("category"), row["category"]))
            for label, text in ([("gold", answer.get("gold"))] +
                                [("good", g) for g in answer["validation"].get("good", [])] +
                                [("bad", b) for b in answer["validation"].get("bad", [])]):
                if answer["check"]["kind"] == "unittests" and not isinstance(text, str):
                    problems.append("%s: %s answer is not a string" % (where, label))
                elif isinstance(text, str) and not text.strip():
                    problems.append("%s: %s answer is empty" % (where, label))
            items.append(row)
            answers.append(answer)
        for left in by_id:
            problems.append("%s: answer id %s has no item" % (items_path.name, left))
    return items, answers, problems


def merge(report=True):
    items, answers, problems = load_parts()
    counts = {}
    for row in items:
        counts[row["category"]] = counts.get(row["category"], 0) + 1
    if report:
        for problem in problems:
            print("  SCHEMA " + problem)
        print("merged: %d items %s" % (len(items), counts))
    return items, answers, problems, counts


def write_merged(items, answers):
    order = {c: i for i, c in enumerate(["coding", "reasoning", "instruction", "extraction"])}
    items.sort(key=lambda r: (order.get(r["category"], 9), r["id"]))
    answers.sort(key=lambda r: (order.get(r["category"], 9), r["id"]))
    (CORPUS / "items.jsonl").write_text("".join(json.dumps(r, ensure_ascii=True) + "\n" for r in items),
                                        encoding="utf-8")
    (CORPUS / "answers.jsonl").write_text("".join(json.dumps(r, ensure_ascii=True) + "\n" for r in answers),
                                          encoding="utf-8")
    return items, answers


def validate(use_sandbox=True, quiet=False):
    """Run every checker over its own known answers.  This is the step that catches a scorer that always passes."""
    items, answers, problems, counts = merge(report=False)
    by_id = {a["id"]: a for a in answers}
    score = scorer()
    run = None
    if not use_sandbox:
        def run(program, timeout_s=20):
            import contextlib
            import io
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    exec(compile(program, "<answer>", "exec"), {})
                return {"returncode": 0, "stdout": buf.getvalue(), "stderr": "", "timed_out": False}
            except BaseException as e:
                return {"returncode": 1, "stdout": buf.getvalue(), "stderr": "%s: %s" % (type(e).__name__, e),
                        "timed_out": False}
    bad, skipped = 0, 0
    for item in items:
        full = {**item, **by_id[item["id"]]}
        if full["check"]["kind"] == "unittests" and not use_sandbox:
            skipped += 1
            continue
        for problem in score.selfcheck(full, run=run):
            bad += 1
            print("  SCORER %s %s" % (full["id"], problem))
    if not quiet:
        for problem in problems:
            print("  SCHEMA " + problem)
        print("validated: %d items%s; %d scorer problems"
              % (len(items), " (%d coding skipped without a sandbox)" % skipped if skipped else "", bad + len(problems)))
    return bad + len(problems)


def freeze():
    # validate() reports the schema problems it found on the way, so they are counted once here, not twice
    problems = validate(use_sandbox=True, quiet=False)
    items, answers, _schema_problems, counts = merge(report=False)
    missing = {c: n for c, n in WANTED.items() if counts.get(c, 0) != n}
    if missing:
        print("  COUNT  wrong item counts: %s (wanted %s)" % (counts, WANTED))
        problems += 1
    if problems:
        raise SystemExit("the corpus cannot be frozen with %d problems" % problems)
    write_merged(items, answers)
    previous = None
    if (CORPUS / "manifest.json").exists():
        previous = json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))
    body = manifest_body(items, counts, previous=previous)
    (CORPUS / "manifest.json").write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print("frozen: %d items, manifest %s" % (len(items), body["manifest_sha256"][:16]))
    for name in sorted(body["files"]):
        print("  %s  %s" % (body["files"][name][:16], name))
    return 0


def manifest_body(items, counts, previous=None):
    """The manifest body for the corpus on disk, digested the same way freeze() has always digested it.

    `compatible` is the chain of superseded manifest digests this version replaces.  A successor version may call
    old results comparable only while the files that decide an answer - items, answers, RULES - hash identically in
    both; the chain is built from the previous manifest at freeze time (carried forward, so the chain never
    forgets), and `report`/`regress` honour it instead of re-opening frozen evidence.  A content difference breaks
    the chain rather than papering over it: old runs against a different corpus are a different question.
    """
    files = {name: sha(CORPUS / name) for name in CONTENT_KEYS}
    tools = {"khv-scored-corpus.py": HERE / "khv-scored-corpus.py",
             "khv-scored-score.py": SCORER,
             "khv-scored-sandbox.py": HERE / "khv-scored-sandbox.py",
             "khv-scored-run.py": HERE / "khv-scored-run.py",
             "khv-scored-report.py": HERE / "khv-scored-report.py"}
    for name, path in tools.items():
        if path.exists():
            files[name] = sha(path)
    compatible = list(previous.get("compatible", [])) if previous else []
    if previous and previous.get("version") != VERSION:
        if all(previous.get("files", {}).get(c) == files[c] for c in CONTENT_KEYS):
            compatible.append({"version": previous.get("version", "?"),
                               "manifest_sha256": previous.get("manifest_sha256"), "why": COMPATIBLE_WHY})
    body = {"version": VERSION, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "items": len(items),
            "counts": counts, "budgets": BUDGET, "wanted": WANTED, "files": files,
            "items_file": "items.jsonl", "answers_file": "answers.jsonl", "compatible": compatible}
    canonical = json.dumps(body, sort_keys=True)
    body["manifest_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return body


def sha(path):
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--merge", action="store_true", help="assemble parts/ and report (does not write)")
    ap.add_argument("--write", action="store_true", help="write items.jsonl and answers.jsonl (no freeze)")
    ap.add_argument("--validate", action="store_true", help="check every scorer against its known answers")
    ap.add_argument("--no-sandbox", action="store_true", help="skip coding items in --validate (a machine that "
                                                              "cannot build the sandbox)")
    ap.add_argument("--freeze", action="store_true", help="validate, merge, count and record the digests")
    args = ap.parse_args()
    if args.freeze:
        return freeze()
    if args.validate:
        return 1 if validate(use_sandbox=not args.no_sandbox) else 0
    items, answers, problems, counts = merge()
    if args.write:
        write_merged(items, answers)
        print("written: items.jsonl, answers.jsonl")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
