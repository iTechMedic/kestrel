#!/usr/bin/env python3
"""Turn a finished scored ABBA run into a baseline, and hold every later Kestrel, upstream or ROCm build to it.

    # once, from a run you accept as the reference:
    python3 khv-scored-regress.py record --corpus bench-corpus --runs "$SPEC" \
        --out baseline-scored-1.json --label "kestrel c4834081b95a2459 ROCm 10.1"

    # for every build afterwards (same corpus, same items, any binary):
    python3 khv-scored-regress.py check --corpus bench-corpus --runs "$SPEC" --baseline baseline-scored-1.json \
        [--tolerance 2]

The gate is accuracy per item, not an average: an item that passed the reference and fails now is named, and more than
`--tolerance` of them per arm is a non-zero exit.  Speed is reported and warned about, never a failure — a build that
gets slower has not broken anything, and a build that answers the same questions differently has.

The corpus is pinned by manifest digest: a baseline cannot be compared against a corpus that moved, and this tool says
so instead of quietly re-scoring a different benchmark.  Which engine produced the answers comes from each start's own
`start-summary.json`, so a baseline records the binary it was measured on and a check says plainly which one replaced
it.
"""

import argparse
import datetime
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEED_WARN = 0.10


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def merged_verdicts(runs, arm):
    """item -> 'pass' if every start of this arm passed it, 'fail' otherwise."""
    out = {}
    for index in sorted(runs[arm]):
        for item_id, rec in runs[arm][index][0].items():
            ok = rec["verdict"] == "pass"
            out[item_id] = ok if item_id not in out else out[item_id] and ok
    return {i: ("pass" if ok else "fail") for i, ok in out.items()}


def arm_facts(report, runs, arm, items_map):
    verdicts = merged_verdicts(runs, arm)
    by_cat = {}
    for item_id, verdict in verdicts.items():
        cat = items_map[item_id]["category"]
        by_cat[cat] = by_cat.get(cat, 0) + (verdict == "pass")
    starts = [runs[arm][index][1] for index in sorted(runs[arm])]
    # the speed figures come from the report's own function, so a baseline and a report never disagree about what
    # "decode tok/s" meant six months from now
    spd = report.speed(runs)[arm]
    return {"starts": sorted(runs[arm]),
            "identity": sorted({(s.get("identity") or {}).get("sha256") or "?" for s in starts}),
            "route_setting": sorted({(s.get("arm_settings") or {}).get("MAYA_GLM_RESIDENT_TOPK", "?") for s in starts}),
            "passed_overall": sum(1 for v in verdicts.values() if v == "pass"),
            "passed_by_category": by_cat,
            "truncated": spd["truncated"],
            "tokens": spd["tokens"],
            "decode_tps": spd["decode_tps"],
            "prefill_tps": spd["prefill_tps"],
            "draft_accept": spd["draft_accept"],
            "median_item_s": spd["median_item_s"],
            "sum_item_s": spd["sum_item_s"],
            "verdicts": verdicts}


def paired_counts(verdicts_a, verdicts_b):
    ids = sorted(set(verdicts_a) & set(verdicts_b))
    b = sum(1 for i in ids if verdicts_a[i] == "pass" and verdicts_b[i] == "fail")
    c = sum(1 for i in ids if verdicts_b[i] == "pass" and verdicts_a[i] == "fail")
    return b, c


def cmd_record(args):
    report, scorer = load("khv-scored-report"), load("khv-scored-score")
    items, answers, manifest = report.check_corpus(args.corpus)
    for item in items:
        item["_answer"] = answers[item["id"]]
    items_map = {item["id"]: item for item in items}
    runs = report.load_runs(args.runs, items_map, scorer, rules_version=args.rules_version)
    arms = sorted(runs)
    body = {"created": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "label": args.label, "corpus_manifest": manifest["manifest_sha256"], "items": len(items),
            "arms": {arm: arm_facts(report, runs, arm, items_map) for arm in arms}}
    if arms == ["nonturbo", "turbo"]:
        b, c = paired_counts(body["arms"]["nonturbo"]["verdicts"], body["arms"]["turbo"]["verdicts"])
        body["paired"] = {"a": "nonturbo", "b": "turbo", "b_count": b, "c_count": c,
                          "p": round(report.binom_two_sided(b, c), 6)}
    Path(args.out).write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print("baseline recorded: %s (%d items, arms %s)" % (args.out, body["items"], ", ".join(arms)))
    for arm in arms:
        facts = body["arms"][arm]
        print("  %-9s %d/%d  identity %s  RESIDENT_TOPK %s"
              % (arm, facts["passed_overall"], body["items"], ",".join(i[:16] for i in facts["identity"]),
                 ",".join(facts["route_setting"])))
    return 0


def cmd_check(args):
    report, scorer = load("khv-scored-report"), load("khv-scored-score")
    items, answers, manifest = report.check_corpus(args.corpus)
    for item in items:
        item["_answer"] = answers[item["id"]]
    items_map = {item["id"]: item for item in items}
    base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    subset = None
    if args.subset:
        path = Path(args.subset)
        subset = json.loads((path / "subset.json").read_text(encoding="utf-8") if path.is_dir()
                            else path.read_text(encoding="utf-8"))
    # A subset check compares the frozen ids against the full-corpus baseline, so its provenance chain is
    # baseline -> subset -> corpus on disk, and each link is a different failure worth naming separately.
    if subset is not None:
        if subset["source_manifest"] != base["corpus_manifest"]:
            print("ERROR the subset was cut from `%s`, this baseline is `%s`"
                  % (subset["source_manifest"][:16], base["corpus_manifest"][:16]))
            return 2
        if subset["subset_manifest"] != manifest["manifest_sha256"]:
            print("ERROR the runs must be answered from the subset corpus (`%s`), not `%s`"
                  % (subset["subset_manifest"][:16], manifest["manifest_sha256"][:16]))
            return 2
    elif base.get("corpus_manifest") != manifest["manifest_sha256"]:
        # a digest on the manifest's compatibility chain is not a moved corpus: the successor version records the
        # answer-deciding files byte-identical and only the tooling versioned forward (see RULES-AMENDMENTS.md).
        # Anything else - same content hashes or not - is a corpus this baseline was never asked against.
        superseded = {c.get("manifest_sha256") for c in manifest.get("compatible", [])}
        if base.get("corpus_manifest") in superseded:
            print("note: baseline recorded under superseded manifest `%s`; the current `%s` records its "
                  "answer-deciding files byte-identical, only the tooling versioned forward"
                  % (str(base.get("corpus_manifest"))[:16], manifest["manifest_sha256"][:16]))
        else:
            print("ERROR the corpus moved: baseline recorded against `%s`, this corpus is `%s`"
                  % (str(base.get("corpus_manifest"))[:16], manifest["manifest_sha256"][:16]))
            return 2
    ids = list(subset["ids"]) if subset is not None else None
    if args.arm:
        unknown = [a for a in args.arm if a not in base["arms"]]
        if unknown:
            print("ERROR this baseline has no arm %s; it records %s"
                  % (", ".join(unknown), ", ".join(sorted(base["arms"]))))
            return 2
        base["arms"] = {a: base["arms"][a] for a in args.arm}
    runs = report.load_runs(args.runs, items_map, scorer, rules_version=args.rules_version)
    missing = [arm for arm in base["arms"] if arm not in runs]
    if missing:
        print("ERROR these baseline arms are not in the runs given: %s" % ", ".join(missing))
        return 2
    if ids is not None:
        for arm in sorted(runs):
            absent = sorted(i for i in ids if any(i not in runs[arm][index][0] for index in sorted(runs[arm])))
            if absent:
                print("ERROR %s did not answer %d of the %d frozen subset items: %s"
                      % (arm, len(absent), len(ids), ", ".join(absent[:10])))
                return 2

    print("regression check against %s (%s)" % (args.baseline, base.get("label") or "unlabelled"))
    print("corpus manifest `%s` matches; tolerance %d item(s) per arm%s\n"
          % (manifest["manifest_sha256"][:16], args.tolerance,
             "" if ids is None else "; scope: the frozen %d-item subset (ids `%s`)"
             % (len(ids), subset["ids_sha256"][:16])))
    print("| arm | reference | this build | lost | gained | decode tok/s | truncated |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    failures, lost_items = [], {}
    for arm in sorted(base["arms"]):
        ref, now = base["arms"][arm], arm_facts(report, runs, arm, items_map)
        scope = ids if ids is not None else sorted(ref["verdicts"])
        ref_pass = sum(1 for i in scope if ref["verdicts"].get(i) == "pass")
        now_pass = sum(1 for i in scope if now["verdicts"].get(i) == "pass")
        lost = sorted(i for i in scope if ref["verdicts"].get(i) == "pass" and now["verdicts"].get(i) != "pass")
        gained = sorted(i for i in scope if now["verdicts"].get(i) == "pass" and ref["verdicts"].get(i) != "pass")
        lost_items[arm] = lost
        if len(lost) > args.tolerance:
            failures.append("%s: %d item(s) the reference passed now fail (tolerance %d)"
                            % (arm, len(lost), args.tolerance))
        drift = ""
        if ref["decode_tps"]:
            change = (now["decode_tps"] - ref["decode_tps"]) / ref["decode_tps"]
            drift = "%.2f (%+.1f %%)" % (now["decode_tps"], 100 * change)
            if change < -SPEED_WARN:
                print("  NOTE %s decodes %.1f %% slower than the reference; not a failure." % (arm, -100 * change))
        else:
            drift = "%.2f" % now["decode_tps"]
        print("| %s | %d/%d | %d/%d | %d | %d | %s | %d |"
              % (arm, ref_pass, len(scope), now_pass, len(scope), len(lost), len(gained), drift, now["truncated"]))
        if ref["identity"] != now["identity"]:
            print("  %s: engine %s -> %s" % (arm, ",".join(i[:16] for i in ref["identity"]),
                                             ",".join(i[:16] for i in now["identity"])))
        if ref["route_setting"] != now["route_setting"]:
            failures.append("%s: the route setting changed (%s -> %s), so this is not the same comparison"
                            % (arm, ",".join(ref["route_setting"]), ",".join(now["route_setting"])))
    for arm in sorted(lost_items):
        if lost_items[arm]:
            print("\n%s now fails: %s" % (arm, ", ".join("`%s`" % i for i in lost_items[arm])))
    if failures:
        print("\nREGRESSION")
        for line in failures:
            print("  " + line)
        return 1
    print("\nPASS: no arm lost more than %d item against the reference." % args.tolerance)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["record", "check"])
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--baseline", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--tolerance", type=int, default=2)
    ap.add_argument("--subset", default="", help="check only these frozen items: a subset directory or subset.json")
    ap.add_argument("--arm", action="append", choices=["turbo", "nonturbo"],
                    help="check this arm only (repeatable); a Quality rollout checks nonturbo alone")
    ap.add_argument("--rules-version", type=int, default=None)
    args = ap.parse_args()
    if args.command == "record" and not args.out:
        ap.error("record needs --out")
    if args.command == "check" and not args.baseline:
        ap.error("check needs --baseline")
    return cmd_record(args) if args.command == "record" else cmd_check(args)


if __name__ == "__main__":
    sys.exit(main())
