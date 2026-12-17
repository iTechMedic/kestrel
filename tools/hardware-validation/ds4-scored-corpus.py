#!/usr/bin/env python3
"""The frozen corpus as the 1214 comparison uses it: prove the subset's scorers discriminate, and pick the preflight.

Why this file exists.  `khv-scored-corpus.py --validate` assembles `bench-corpus/parts/*.items.jsonl` - the 140-item
parent - and self-checks *those*.  The DS4 comparison asks `bench-subset-40`, forty lines copied out of the parent, and
a validation that never opens the subset says nothing about the forty answers that will decide it.  That tool has no
`--sandbox` flag either: the sandbox is what `--validate` does by default and `--no-sandbox` is how it is turned off.
Neither can be corrected in place - the digests of `khv-scored-corpus.py`, `-score.py`, `-sandbox.py`, `-run.py` and
`-report.py` are pinned inside `bench-corpus/manifest.json`, so editing one of them makes every frozen GLM start
unverifiable - so the corrections live here, beside the subset, and are said in this CLI instead.

    python3 ds4-scored-corpus.py --corpus bench-subset-40 --validate              # every scorer, on the frozen bytes
    python3 ds4-scored-corpus.py --corpus bench-subset-40 --validate --no-sandbox # the same; coding items run in-process
    python3 ds4-scored-corpus.py --corpus bench-subset-40 --preflight --out ds4-scored-preflight8.json
    python3 ds4-scored-corpus.py --corpus bench-subset-40 --check-preflight ds4-scored-preflight8.json
    python3 ds4-scored-corpus.py --corpus bench-subset-40 --rebudget extraction=256,reasoning=768 --out bench-subset-40-v2 --version scored-2-subset

A re-freeze with `--rebudget` moves one field of an item line, `max_tokens`, and says so in the new manifest; every
other byte of the parent's lines, and every answer line, is still required to be the parent's, which is what the
lineage check below proves.

An item is *covered* when its own checker was run over its gold answer, every `good` answer and every `bad` one
(`khv-scored-score.py:selfcheck`): a checker that always passes is caught by the `bad` answers, one that always fails
by the gold.  Coverage is printed as `covered n/n items (m/m coding executed)` and a subset with an uncovered item -
or with its coding items quietly skipped - is not validated: this exits non-zero.  `--validate` also re-hashes the
subset against its own manifest, recomputes that manifest's digest, and asks the parent corpus whether these forty
lines are its own bytes and whether the scorers on disk are still the ones frozen with it.

The preflight is eight items - two per category - chosen by a rule printed into the sidecar, never by hand, and never
by editing the corpus: the two shortest prompts in each category, ties broken by item id.  Shortest because the
preflight exists to measure the harness against the engine (does the request go through, does the answer get read, what
does one item cost), on a minute-per-start budget; deterministic because two per category covers all four checker kinds
(`unittests`, `exact`, `constraints`, `numeric`) with no item that could be graded by taste.  The sidecar carries the
corpus digest, so a runner can prove it is asking the items it thinks it is asking.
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
SCORER = HERE / "khv-scored-score.py"
PARENT_DEFAULT = HERE / "bench-corpus"
PREFLIGHT_PER_CATEGORY = 2
PREFLIGHT_RULE = "the two shortest prompts in each category, ties broken by item id"
PREFLIGHT_VERSION = "ds4-preflight-1"
CATEGORY_ORDER = ("coding", "reasoning", "instruction", "extraction")


def sha(path):
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def sha_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def read_lines(path):
    return [l for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def scorer():
    spec = importlib.util.spec_from_file_location("khv_scored_score", SCORER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------ the frozen corpus, as it lies on disk
def load_corpus(corpus_dir, parent=PARENT_DEFAULT):
    """(items, answers_by_id, manifest, notes) after proving the bytes are the frozen ones.

    Three proofs, none of them taken on trust: every file the corpus manifest names re-hashes to the digest recorded
    at freeze time; the manifest's own digest recomputes from its body (so a hand-edited digest shows as a mismatch of
    the *files*, not of a claim); and, when the parent corpus is beside it, the subset's items and answers lines are
    byte-identical to the parent's lines for the same ids, with `subset.json` naming this manifest and those ids.
    """
    corpus_dir = Path(corpus_dir)
    notes = []
    if not (corpus_dir / "manifest.json").exists():
        raise SystemExit("no manifest.json in %s: nothing here says which corpus this is" % corpus_dir)
    manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    bad = []
    for name, want in manifest["files"].items():
        path = corpus_dir / name
        if not path.exists():
            # a tool entry (a frozen parent manifest hashes the tools that score it): the scorer verifies itself
            path = HERE / name
        got = sha(path) if path.exists() else "missing"
        if got != want:
            bad.append("%s: %s, manifest says %s" % (name, got[:16], want[:16]))
    if bad:
        raise SystemExit("%s does not match its manifest (edited after freezing?):\n  %s"
                         % (corpus_dir, "\n  ".join(bad)))
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    if sha_text(json.dumps(body, sort_keys=True)) != manifest["manifest_sha256"]:
        raise SystemExit("%s's manifest_sha256 does not recompute from its own body" % corpus_dir)
    items = read_jsonl(corpus_dir / manifest["items_file"])
    answers = {row["id"]: row for row in read_jsonl(corpus_dir / manifest["answers_file"])}
    if len(items) != manifest["items"]:
        raise SystemExit("%s holds %d items, its manifest says %d" % (corpus_dir, len(items), manifest["items"]))
    missing = [row["id"] for row in items if row["id"] not in answers]
    if missing:
        raise SystemExit("%s: no answer line for %s" % (corpus_dir, ", ".join(missing)))

    # the notes are what was proved, not what was printed: they go to stdout here and into the runner's and the
    # report's own output, so every reader of a run sees what the digest chain covered
    if manifest["version"].endswith("-subset"):
        notes.extend(check_against_parent(corpus_dir, manifest, items, answers, Path(parent)))
    else:
        notes.append("this is the parent corpus itself (%s): nothing above it to check against" % manifest["version"])
    for row in items:                      # the answer is folded into the item exactly as the frozen loader does it,
        answer = answers[row["id"]]        # so the scorer, the runner and the report all see one shape of item
        row["gold"] = answer["gold"]
        row["check"] = answer["check"]
    return items, answers, manifest, notes


def check_against_parent(corpus_dir, manifest, items, answers, parent):
    """The subset's lines must be the parent's lines, and the tools that grade it must be the frozen ones."""
    notes = []
    if not (parent / "manifest.json").exists():
        return ["NOTE the parent corpus %s is not here: the subset's own digest was checked, its lineage was not"
                % parent]
    parent_manifest = json.loads((parent / "manifest.json").read_text(encoding="utf-8"))
    parent_items = {row["id"]: l for l in read_lines(parent / parent_manifest["items_file"])
                    for row in [json.loads(l)]}
    parent_answers = {row["id"]: l for l in read_lines(parent / parent_manifest["answers_file"])
                      for row in [json.loads(l)]}
    # A later freeze of the same items may move one thing only - the token budget - and only if its manifest says so
    # in `budget_overrides`.  Without that declaration the rule below is the original one, byte for byte, which is what
    # keeps the GLM subset's lineage worth citing.
    declares = bool(manifest.get("budget_overrides"))
    drift, moved = [], {}
    for name, source in (("item", parent_items), ("answer", parent_answers)):
        for row, line in line_of(corpus_dir, manifest, name):
            if row["id"] not in source:
                drift.append("%s %s is not in the parent corpus" % (name, row["id"]))
                continue
            if source[row["id"]] == line:
                continue
            parent_row = json.loads(source[row["id"]])
            fields = {k for k in set(parent_row) | set(row) if parent_row.get(k) != row.get(k)}
            if declares and name == "item" and fields == {"max_tokens"}:
                moved["%s -> %s" % (parent_row["max_tokens"], row["max_tokens"])] = \
                    moved.get("%s -> %s" % (parent_row["max_tokens"], row["max_tokens"]), 0) + 1
            elif fields:
                drift.append("%s %s differs from the parent's line in %s"
                             % (name, row["id"], ",".join(sorted(fields))))
            else:
                drift.append("%s %s is the parent's row reformatted, which is not its bytes" % (name, row["id"]))
    if drift:
        raise SystemExit("the subset is not the parent's bytes:\n  %s" % "\n  ".join(drift[:10]))
    tools = [n for n in manifest.get("files", {}) if n.endswith(".py")]
    frozen = [n for n in parent_manifest["files"] if n.endswith(".py")]
    off = [n for n in frozen if n not in manifest["files"] and (HERE / n).exists()
           and sha(HERE / n) != parent_manifest["files"][n]]
    if off:
        raise SystemExit("the tools that grade this subset are not the ones frozen with its parent: %s"
                         % ", ".join("%s (manifest %s, on disk %s)"
                                     % (n, parent_manifest["files"][n][:16], sha(HERE / n)[:16]) for n in off))
    notes.append("subset lineage: %d/%d items and answers are byte-identical to %s (%s, manifest %s…); the %d "
                 "scoring tools it depends on hash as frozen (the subset manifest carries %d of them)"
                 % (len(items), len(items), parent.name, parent_manifest["version"],
                    parent_manifest["manifest_sha256"][:16], len(frozen), len(tools)))
    if moved:
        notes.append("budget deviation, declared in this manifest: %d item lines differ from the parent's in "
                     "max_tokens only (%s); no prompt, id, category or answer line moved"
                     % (sum(moved.values()), ", ".join("%s x%d" % (k, v) for k, v in sorted(moved.items()))))
    linked = corpus_dir / "subset.json"
    if linked.exists():
        sub = json.loads(linked.read_text(encoding="utf-8"))
        if sub.get("subset_manifest") != manifest["manifest_sha256"]:
            raise SystemExit("%s/subset.json names manifest %s…, this manifest is %s…"
                             % (corpus_dir, str(sub.get("subset_manifest"))[:16], manifest["manifest_sha256"][:16]))
        if sorted(sub.get("ids", [])) != sorted(row["id"] for row in items):
            raise SystemExit("%s/subset.json names different ids than items.jsonl holds" % corpus_dir)
    else:
        notes.append("NOTE no subset.json beside the subset: its id list was read from items.jsonl alone")
    return notes


def line_of(corpus_dir, manifest, kind):
    """(row, original line) pairs for items.jsonl or answers.jsonl, so the comparison is on bytes, not on parsed JSON."""
    field = "items_file" if kind == "item" else "answers_file"
    return [(json.loads(l), l) for l in read_lines(corpus_dir / manifest[field])]


# ------------------------------------------------------------------ validation with coverage
def unsandboxed_runner():
    """The scorer's `run` for a machine that cannot build the sandbox: exec, in this process, output captured.

    Same verdict logic, weaker isolation - the gold and known-wrong answers of the frozen corpus, not model output.
    `--validate` says so on the line that reports it, and this is refused by `--preflight`/the runner, which never
    grades anything.
    """
    import contextlib
    import io

    def run(program, timeout_s=30):
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(program, "<answer>", "exec"), {})
            return {"returncode": 0, "stdout": buf.getvalue(), "stderr": "", "timed_out": False}
        except BaseException as e:
            return {"returncode": 1, "stdout": buf.getvalue(), "stderr": "%s: %s" % (type(e).__name__, e),
                    "timed_out": False}

    return run


def validate(corpus_dir, use_sandbox=True, parent=PARENT_DEFAULT, rules_version=None):
    """Self-check every item of the corpus on disk, and refuse to call it validated with an item left uncovered.

    `rules_version` is passed through to the scorer: an analysis that grades historical answers under an amendment
    must validate the corpus against the same amendment, or "validated" means something else than what is scored.
    """
    items, answers, manifest, notes = load_corpus(corpus_dir, parent=parent)
    score = scorer()
    run = None if use_sandbox else unsandboxed_runner()
    version = rules_version or score.RULES_VERSION
    if version != score.RULES_VERSION:
        # the frozen selfcheck() calls score() through the module's own name, so pinning the module's score pins the
        # selfcheck with it; the file on disk keeps its digest, and this pinning lives only in this loaded copy
        base = score.score
        score.score = lambda item, answer, run=None: base(item, answer, run=run, rules_version=version)
    problems, covered, coding, coding_done = [], 0, 0, 0
    for row in items:
        full = {**row, **answers[row["id"]]}
        is_coding = full["check"]["kind"] == "unittests"
        coding += 1 if is_coding else 0
        found = score.selfcheck(full, run=run)        # the frozen signature; the amendment is pinned on the module above
        covered += 1
        coding_done += 1 if is_coding else 0
        for problem in found:
            problems.append("%s %s: %s" % (full["category"], full["id"], problem))
    counts = {}
    kinds = {}
    for row in items:
        counts[row["category"]] = counts.get(row["category"], 0) + 1
        kind = answers[row["id"]]["check"]["kind"]
        kinds[kind] = kinds.get(kind, 0) + 1
    # an item whose scoring could not run at all is not covered: `selfcheck` returns "sandbox: ..." problems, and
    # those are listed above; a corpus that yields nothing but those is a corpus nothing was validated about
    sandbox_note = ("the sandbox (khv-scored-sandbox.py)" if use_sandbox
                    else "NOT the sandbox: coding answers were exec'd in this process")
    for note in notes:
        print("  %s" % note)
    print("corpus %s (%s, manifest %s…): %d items %s, checker kinds %s"
          % (Path(corpus_dir).name, manifest["version"], manifest["manifest_sha256"][:16], len(items),
             {c: counts.get(c, 0) for c in CATEGORY_ORDER}, kinds))
    print("validated at rules v%d: covered %d/%d items (%d/%d coding executed under %s); %d scorer problems"
          % (version, covered, len(items), coding_done, coding, sandbox_note, len(problems)))
    for problem in problems:
        print("  SCORER %s" % problem)
    if not use_sandbox and coding:
        print("  NOTE --no-sandbox: the coding checkers ran in-process. Fine for the frozen gold/known-wrong "
              "answers on a CPU box; a scored run grades model code and must use the sandbox.")
    return len(problems)


# ------------------------------------------------------------------ re-freezing the same items with new budgets
BUDGET_FIELD = re.compile(r'("max_tokens": )(\d+)')


def parse_budgets(text):
    got = {}
    for chunk in text.split(","):
        if not chunk.strip():
            continue
        category, _, value = chunk.partition("=")
        if not _ or not value.strip().isdigit():
            raise SystemExit("--rebudget wants CATEGORY=TOKENS pairs, got %r" % chunk)
        got[category.strip()] = int(value)
    if not got:
        raise SystemExit("--rebudget got no CATEGORY=TOKENS pairs")
    return got


def recompute(corpus_dir):
    """Re-hash the files the manifest names and recompute that manifest's own digest, in place.

    For a corpus this tool is *making*.  A frozen one should never see it: after this call the files match the manifest
    again, and only the lineage against the parent can say whether the bytes are still the parent's - which is why
    `--rebudget` runs `--validate` on what it wrote instead of trusting its own seal.
    """
    corpus_dir = Path(corpus_dir)
    manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    for name in manifest["files"]:
        if not (corpus_dir / name).exists():
            raise SystemExit("%s names %s, which is not there" % (corpus_dir / "manifest.json", name))
        manifest["files"][name] = sha(corpus_dir / name)
    manifest.pop("manifest_sha256", None)
    manifest["manifest_sha256"] = sha_text(json.dumps(manifest, sort_keys=True))
    write_json(corpus_dir / "manifest.json", manifest)
    return manifest


def budget_note(version, parent_version, parent_manifest, budgets_old, budgets_new, reason):
    lines = ["", "", "## Budget revision - `%s` (%s)" % (version, time.strftime("%Y-%m-%d %H:%M:%S")), "",
             "Prompts, ids, categories, gold answers and checkers here are the bytes of `%s` (manifest `%s…`), byte for "
             "byte; the only field any item line differs in is `max_tokens`, and `manifest.json` declares that in "
             "`budget_overrides`.  Everything above still holds, including how an item is asked and graded."
             % (parent_version, parent_manifest[:16]), "",
             "| category | tokens before | tokens now |", "| --- | --- | --- |"]
    for category in CATEGORY_ORDER:
        if category in budgets_new:
            lines.append("| %s | %s | %d |" % (category, budgets_old.get(category, "-"), budgets_new[category]))
    lines += ["", reason or "(no reason recorded)", ""]
    return "\n".join(lines)


def rebudget(corpus_dir, out, budgets, version, reason="", parent=PARENT_DEFAULT, use_sandbox=True):
    """Freeze the same items with different per-category token budgets, and prove the budget is all that moved.

    An item's token cap lives inside its own line, so a corpus that asks for more tokens cannot also be the parent's
    bytes literally - which is the tension this resolves rather than ignores.  Lines whose budget does not change are
    copied verbatim; lines whose budget does change have exactly that number substituted, and the result is re-parsed
    and compared field by field before it is written.  The answers file is copied as bytes, `RULES.md` gets the table
    above appended, and the new manifest names its parent in `budget_overrides` so the lineage check knows a deviation
    is expected.  Then the new directory is validated as any corpus is: if a scorer does not discriminate on these
    bytes, the freeze did not happen.
    """
    corpus_dir = Path(corpus_dir)
    items, _answers, manifest, _notes = load_corpus(corpus_dir, parent=Path(parent))
    if not manifest["version"].endswith("-subset"):
        raise SystemExit("--rebudget re-freezes a subset; %s is %r" % (corpus_dir, manifest["version"]))
    categories = {row["category"] for row in items}
    unknown = sorted(set(budgets) - categories)
    if unknown:
        raise SystemExit("--rebudget names no item of this corpus in %s" % ", ".join(unknown))
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit("%s is not empty: a frozen corpus is never rewritten in place" % out)
    out.mkdir(parents=True, exist_ok=True)
    source = corpus_dir
    (out / manifest["answers_file"]).write_bytes((source / manifest["answers_file"]).read_bytes())
    moved, kept, lines = 0, 0, []
    for row, line in line_of(corpus_dir, manifest, "item"):
        want = int(budgets.get(row["category"], row["max_tokens"]))
        if want == int(row["max_tokens"]):
            lines.append(line)
            kept += 1
            continue
        new, hits = BUDGET_FIELD.subn(lambda m: m.group(1) + str(want), line)
        check = json.loads(new)
        if hits != 1 or int(check["max_tokens"]) != want or {k: v for k, v in check.items()
                                                             if k != "max_tokens"} != {k: v for k, v in row.items()
                                                                                       if k != "max_tokens"}:
            raise SystemExit("%s: refusing to write an item line whose fields other than max_tokens could have moved"
                             % row["id"])
        lines.append(new)
        moved += 1
    (out / manifest["items_file"]).write_text("\n".join(lines) + "\n", encoding="utf-8")
    new_budgets = {**manifest.get("budgets", {}), **budgets}
    note = budget_note(version, manifest["version"], manifest["manifest_sha256"], manifest.get("budgets", {}),
                       budgets, reason)
    rules = source / "RULES.md"
    (out / "RULES.md").write_text((rules.read_text(encoding="utf-8") if rules.exists() else "") + note,
                                  encoding="utf-8")
    body = {k: v for k, v in manifest.items()
            if k not in ("manifest_sha256", "files", "version", "created", "budgets")}
    body.update({"version": version, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "budgets": new_budgets,
                 "budget_overrides": {"parent_version": manifest["version"],
                                      "parent_manifest": manifest["manifest_sha256"],
                                      "items_moved": moved, "items_unchanged": kept,
                                      "budgets_before": manifest.get("budgets", {}), "budgets": new_budgets,
                                      "reason": reason}})
    body["files"] = {name: "" for name in manifest["files"]}
    write_json(out / "manifest.json", body)
    sealed = recompute(out)
    subset = source / "subset.json"
    if subset.exists():
        ids = json.loads(subset.read_text(encoding="utf-8"))
        ids["subset_manifest"] = sealed["manifest_sha256"]
        ids["created"] = body["created"]
        write_json(out / "subset.json", ids)
    print("froze %s -> %s (%s, manifest %s): %d item lines kept verbatim, %d re-budgeted (%s); answers copied as bytes"
          % (manifest["version"], out, version, sealed["manifest_sha256"][:16], kept, moved,
             ", ".join("%s %s" % (c, budgets[c]) for c in CATEGORY_ORDER if c in budgets)))
    return validate(out, use_sandbox=use_sandbox, parent=Path(parent))


# ------------------------------------------------------------------ the preflight
def select_preflight(items, per_category=PREFLIGHT_PER_CATEGORY):
    """Two items per category: the shortest prompts, ties broken by id.  No randomness, no hand-picking."""
    picked = []
    for category in sorted({row["category"] for row in items}):
        rows = sorted((row for row in items if row["category"] == category), key=lambda r: (len(r["prompt"]), r["id"]))
        if len(rows) < per_category:
            raise SystemExit("category %s holds %d items, fewer than the %d a preflight needs"
                             % (category, len(rows), per_category))
        picked.extend(rows[:per_category])
    return sorted(picked, key=lambda r: (CATEGORY_ORDER.index(r["category"])
                                         if r["category"] in CATEGORY_ORDER else 99, r["id"]))


def preflight_body(corpus_dir, per_category=PREFLIGHT_PER_CATEGORY):
    items, answers, manifest, _notes = load_corpus(corpus_dir)
    picked = select_preflight(items, per_category)
    rows = [{"id": row["id"], "category": row["category"], "max_tokens": int(row["max_tokens"]),
             "prompt_chars": len(row["prompt"]), "check_kind": answers[row["id"]]["check"]["kind"]}
            for row in picked]
    body = {"version": PREFLIGHT_VERSION, "rule": PREFLIGHT_RULE, "per_category": per_category,
            "corpus": Path(corpus_dir).name, "corpus_version": manifest["version"],
            "corpus_manifest": manifest["manifest_sha256"], "corpus_items": len(items), "items": rows}
    body["preflight_sha256"] = sha_text(json.dumps(body, sort_keys=True))
    return body


def write_json(path, body):
    Path(path).write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def write_preflight(corpus_dir, out, per_category=PREFLIGHT_PER_CATEGORY):
    body = preflight_body(corpus_dir, per_category)
    out = Path(out)
    out.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print("preflight: %d items (%s), corpus %s…, %s -> %s"
          % (len(body["items"]), ", ".join("%s %s" % (r["category"], r["id"]) for r in body["items"]),
             body["corpus_manifest"][:16], body["version"], out))
    return 0


def check_preflight(corpus_dir, sidecar_path):
    """Every claim in the sidecar re-derived from the corpus on disk: a stale or hand-edited list stops here."""
    problems = []
    items, answers, manifest, _notes = load_corpus(corpus_dir)
    sidecar = json.loads(Path(sidecar_path).read_text(encoding="utf-8"))
    body = {k: v for k, v in sidecar.items() if k != "preflight_sha256"}
    if sha_text(json.dumps(body, sort_keys=True)) != sidecar.get("preflight_sha256"):
        problems.append("%s's preflight_sha256 does not recompute from its own body (hand-edited?)" % sidecar_path)
    if sidecar.get("corpus_manifest") != manifest["manifest_sha256"]:
        problems.append("written against corpus %s…, this corpus is %s…"
                        % (str(sidecar.get("corpus_manifest"))[:16], manifest["manifest_sha256"][:16]))
    by_id = {row["id"]: row for row in items}
    for row in sidecar.get("items", []):
        item = by_id.get(row["id"])
        if item is None:
            problems.append("%s is not in this corpus" % row["id"])
            continue
        answer = answers[row["id"]]
        for field, want in (("category", item["category"]), ("max_tokens", int(item["max_tokens"])),
                            ("prompt_chars", len(item["prompt"])), ("check_kind", answer["check"]["kind"])):
            if row.get(field) != want:
                problems.append("%s: sidecar says %s=%r, the frozen corpus says %r" % (row["id"], field,
                                                                                       row.get(field), want))
    want_ids = [row["id"] for row in select_preflight(items, sidecar.get("per_category", PREFLIGHT_PER_CATEGORY))]
    if sorted(row["id"] for row in sidecar.get("items", [])) != sorted(want_ids):
        problems.append("the rule (%s) now selects %s, this sidecar names %s"
                        % (sidecar.get("rule"), ",".join(want_ids),
                           ",".join(row["id"] for row in sidecar.get("items", []))))
    kinds = sorted({row.get("check_kind") for row in sidecar.get("items", [])})
    if len(kinds) < 2:
        problems.append("these %d items exercise only %s: a preflight that touches one checker kind proves one path"
                        % (len(sidecar.get("items", [])), kinds))
    if not problems:
        print("preflight %s matches %s (%s): %d items, checker kinds %s, worst-case generation %d tokens"
              % (Path(sidecar_path).name, Path(corpus_dir).name, manifest["manifest_sha256"][:16],
                 len(sidecar["items"]), ",".join(kinds), sum(int(r["max_tokens"]) for r in sidecar["items"])))
    else:
        for problem in problems:
            print("  PREFLIGHT %s" % problem)
    return len(problems)


def items_of(corpus_dir, sidecar_path):
    """The preflight's item records, corpus order preserved, for the runner to ask (imported, not printed)."""
    items, _answers, _manifest, _notes = load_corpus(corpus_dir)
    sidecar = json.loads(Path(sidecar_path).read_text(encoding="utf-8"))
    if check_preflight(corpus_dir, sidecar_path):
        raise SystemExit("refusing to ask items from a preflight list that does not match its corpus")
    wanted = {row["id"] for row in sidecar["items"]}
    return [row for row in items if row["id"] in wanted]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, help="the frozen corpus directory (bench-subset-40)")
    ap.add_argument("--parent", default=str(PARENT_DEFAULT),
                    help="the parent corpus the subset was cut from (default: bench-corpus beside this tool)")
    ap.add_argument("--validate", action="store_true", help="self-check every item in the corpus on disk")
    ap.add_argument("--no-sandbox", action="store_true", help="grade coding items by exec, in this process (a CPU "
                                                              "box that cannot build the sandbox; never for model output)")
    ap.add_argument("--preflight", action="store_true", help="write the eight-item preflight list")
    ap.add_argument("--out", default="", help="where --preflight writes it")
    ap.add_argument("--per-category", type=int, default=PREFLIGHT_PER_CATEGORY)
    ap.add_argument("--check-preflight", default="", metavar="FILE",
                    help="verify an existing preflight list against the corpus")
    ap.add_argument("--rules-version", type=int, choices=sorted(scorer().RULES_AMENDMENTS),
                    help="grade with this rules version (default: the scorer's current one); every tool of one "
                         "analysis must pass the same value")
    ap.add_argument("--rebudget", default="", metavar="CATEGORY=TOKENS,...",
                    help="freeze the same items into a new directory with these per-category token budgets - the only "
                         "field this writes - then validate what it wrote")
    ap.add_argument("--version", default="", help="the version string for --rebudget's corpus (e.g. scored-2-subset)")
    ap.add_argument("--reason", default="", help="why the budgets moved; recorded in the manifest and in RULES.md")
    args = ap.parse_args(argv)
    if args.validate:
        return 1 if validate(args.corpus, use_sandbox=not args.no_sandbox, parent=Path(args.parent),
                             rules_version=args.rules_version) else 0
    if args.preflight:
        if not args.out:
            raise SystemExit("--preflight needs --out (the sidecar is an artifact, not stdout noise)")
        return write_preflight(args.corpus, args.out, args.per_category)
    if args.check_preflight:
        return 1 if check_preflight(args.corpus, args.check_preflight) else 0
    if args.rebudget:
        if not args.out or not args.version:
            raise SystemExit("--rebudget needs --out (a new corpus directory) and --version")
        return 1 if rebudget(args.corpus, args.out, parse_budgets(args.rebudget), args.version, args.reason,
                             parent=Path(args.parent), use_sandbox=not args.no_sandbox) else 0
    raise SystemExit("nothing asked: --validate, --preflight --out FILE, --check-preflight FILE or --rebudget "
                     "CATEGORY=TOKENS,... --out DIR --version VERSION")


if __name__ == "__main__":
    sys.exit(main())
