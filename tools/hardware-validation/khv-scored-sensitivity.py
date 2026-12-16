#!/usr/bin/env python3
"""Sensitivity views over an ABBA run that has already been scored — no engine, no GPU, no new answers.

    python3 khv-scored-sensitivity.py --corpus bench-corpus --runs \
        "turbo=runs/abba/turbo1,turbo=runs/abba/turbo4,nonturbo=runs/abba/nonturbo2,nonturbo=runs/abba/nonturbo3" \
        [--out runs/abba/sensitivity.md] [--rules-version 2]

Two questions the headline report does not answer on its own:

**Truncation as failure.**  `RULES.md` scores what the model answered; an answer cut off at the token budget is scored
on the text that arrived, and a cut-off answer can still pass.  Here every truncated evaluation is a failure first, so
the reader can see how much of a difference the lenient rule is carrying, and which items flip only because of it.  The
original verdicts are printed next to it, unchanged, and `report.md` is never rewritten by this tool.

**Exact output-text disagreement.**  Pass/fail repeatability hides a setting that picks different words but keeps
landing on the right answer, and one that keeps the words and flips the verdict.  This compares the two repeats of each
arm character for character (sha256 of the answer), separately from their verdicts, and cross-tabulates the two.

Both views merge each arm's repeats the same way the report does: an item passes an arm only if it passes in both.
"""

import argparse
import hashlib
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def merged(pass_maps):
    """item -> passes the arm, i.e. passes every start of that arm."""
    out = {}
    for per_start in pass_maps:
        for item_id, ok in per_start.items():
            out[item_id] = ok if item_id not in out else out[item_id] and ok
    return out


def paired(a_pass, b_pass, ids):
    """(b, c, diffs) in the report's convention: b = the first arm passes and the second fails, c = the reverse."""
    b = sum(1 for i in ids if a_pass[i] and not b_pass[i])
    c = sum(1 for i in ids if b_pass[i] and not a_pass[i])
    diffs = [1 if a_pass[i] and not b_pass[i] else -1 if b_pass[i] and not a_pass[i] else 0 for i in ids]
    return b, c, diffs


def row(report, k, n):
    p, lo, hi = report.wilson(k, n)
    return "%d/%d = %.1f %% [%.1f, %.1f]" % (k, n, 100 * p, 100 * lo, 100 * hi)


def scored_and_truncated(runs, arm, ids):
    """Per item: (strict pass over starts, truncated in any start)."""
    starts = sorted(runs[arm])
    ok, cut = {}, {}
    for item_id in ids:
        verdicts, cuts = [], []
        for index in starts:
            rec = runs[arm][index][0][item_id]
            verdicts.append(rec["verdict"] == "pass")
            cuts.append(bool(rec["speed"].get("truncated")) or rec["speed"].get("finish") == "length")
        ok[item_id] = all(verdicts)
        cut[item_id] = any(cuts)
    return ok, cut


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--runs", required=True, help="arm=dir entries, two starts per arm")
    ap.add_argument("--out", default="")
    ap.add_argument("--rules-version", type=int, default=None)
    args = ap.parse_args()

    report, scorer = load("khv-scored-report"), load("khv-scored-score")
    items, answers, manifest = report.check_corpus(args.corpus)
    for item in items:
        item["_answer"] = answers[item["id"]]
    items_map = {item["id"]: item for item in items}
    runs = report.load_runs(args.runs, items_map, scorer, rules_version=args.rules_version)
    arms = sorted(runs)
    if not arms or any(len(runs[arm]) != 2 for arm in arms):
        raise SystemExit("sensitivity needs two starts per arm, got %s"
                         % ", ".join("%s (%d)" % (a, len(runs[a])) for a in sorted(runs)))
    # One arm is a legitimate run — a Quality-only rollout check — and everything per-arm still answers; only the
    # arm-against-arm statistics need a second arm to exist.
    pair = len(arms) == 2

    ids = [item["id"] for item in items]
    by_cat = {}
    for item in items:
        by_cat.setdefault(item["category"], []).append(item["id"])
    out = ["# Sensitivity of the scored comparison\n",
           "Same answers as `report.md` for this run, corpus manifest `%s`, nothing re-run.  Setting%s: %s.\n"
           % (manifest["manifest_sha256"][:16], "" if pair else " (single)", ", ".join("`%s`" % a for a in arms))]

    # ---------------------------------------------------------------- strict vs truncation-as-failure
    strict, trunc, cut = {}, {}, {}
    for arm in arms:
        strict[arm], cut[arm] = scored_and_truncated(runs, arm, ids)
        trunc[arm] = {i: (strict[arm][i] and not cut[arm][i]) for i in ids}

    out.append("## Every truncation counted as a failure\n")
    out.append("| scope | " + " | ".join("%s %s" % (a, head) for a in arms
                                         for head in ("as scored", "truncation=fail")) + " |")
    out.append("| --- |" + " --- |" * (2 * len(arms)))
    for cat in list(report.items_category_order(items_map)) + ["overall"]:
        scope = ids if cat == "overall" else by_cat.get(cat, [])
        if not scope:
            continue
        cells = []
        for arm in arms:
            cells += [row(report, sum(1 for i in scope if strict[arm][i]), len(scope)),
                      row(report, sum(1 for i in scope if trunc[arm][i]), len(scope))]
        out.append("| %s | %s |" % (cat, " | ".join(cells)))
    out.append("")
    if pair:
        x, y = arms
        for label, table in (("as scored", strict), ("truncation=fail", trunc)):
            b, c, diffs = paired(table[x], table[y], ids)
            lo, hi = report.odds_ratio_ci(b, c)
            rlo, rhi = report.bootstrap_rd(diffs)
            out.append("```\n%s:  b=%d c=%d  McNemar exact p = %.4f   odds ratio %.2f [%.2f, %.2f]\n"
                       "%s risk difference = %+.4f [%+.4f, %+.4f]\n```"
                       % (label, b, c, report.binom_two_sided(b, c), (b + 0.5) / (c + 0.5), lo, hi,
                          label, (b - c) / len(ids), rlo, rhi))
    flipped = {arm: sorted(i for i in ids if strict[arm][i] and cut[arm][i]) for arm in arms}
    out.append("\nItems that pass on their text and are cut off at the budget — the whole effect of the rule: %s."
               % ", ".join("%s %s" % (a, flipped[a] or "none") for a in arms))
    if pair:
        only = sorted(i for i in ids if strict[x][i] and strict[y][i] and (trunc[x][i] != trunc[y][i]))
        out.append("Items whose verdict pair changes only through truncation: %s.\n" % (only or "none"))

    # ---------------------------------------------------------------- exact output-text disagreement
    out.append("## Exact output-text disagreement between the repeats of one setting\n")
    out.append("Answer text compared by sha256 of the bytes the engine reported, verdicts compared separately.\n")
    out.append("| arm | items | text differs between its two starts | verdict differs | text differs but same verdict "
               "| same text, different verdict |")
    out.append("| --- | --- | --- | --- | --- | --- |")
    for arm in arms:
        i1, i2 = sorted(runs[arm])
        dig = {}
        for index in (i1, i2):
            dig[index] = {i: hashlib.sha256((runs[arm][index][0][i]["answer"] or "").encode()).hexdigest()
                          for i in ids}
        td = sorted(i for i in ids if dig[i1][i] != dig[i2][i])
        vd = sorted(i for i in ids if (runs[arm][i1][0][i]["verdict"] == "pass")
                    != (runs[arm][i2][0][i]["verdict"] == "pass"))
        out.append("| %s | %d | %d (%.1f %%) | %d (%.1f %%) | %d | %d |"
                   % (arm, len(ids), len(td), 100 * len(td) / len(ids), len(vd), 100 * len(vd) / len(ids),
                      len(set(td) - set(vd)), len(set(vd) - set(td))))
        out.append("\n<details><summary>%s: items whose text differs</summary>\n\n%s\n\n</details>\n"
                   % (arm, "\n".join("- `%s` (%s)" % (i, items_map[i]["category"]) for i in td) or "none"))
    if pair:
        same = sum(1 for i in ids
                   if hashlib.sha256((runs[x][sorted(runs[x])[0]][0][i]["answer"] or "").encode()).hexdigest()
                   == hashlib.sha256((runs[y][sorted(runs[y])[0]][0][i]["answer"] or "").encode()).hexdigest())
        out.append("Between settings (first start of each): %d of %d items produced byte-identical answers, "
                   "%d differed.\n" % (same, len(ids), len(ids) - same))
    out.append("Token counts are a weaker proxy for the same question: items where the two starts produced different "
               "token counts: %s."
               % ", ".join("%s %d" % (arm, sum(1 for i in ids if runs[arm][sorted(runs[arm])[0]][0][i]["speed"]["produced"]
                                               != runs[arm][sorted(runs[arm])[1]][0][i]["speed"]["produced"]))
                           for arm in arms))

    text = "\n".join(out) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
