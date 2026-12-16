#!/usr/bin/env python3
"""Cut a frozen, representative subset out of the scored benchmark corpus, for a quick Quality-mode check.

    python3 khv-scored-subset.py make    --corpus bench-corpus --out bench-subset-40 --n 40 \
                                         [--baseline baseline-scored-1-c4834081.json] [--seed 20261215]
    python3 khv-scored-subset.py verify  --corpus bench-subset-40 --from bench-corpus
    python3 khv-scored-subset.py ids     --corpus bench-subset-40

The subset is itself a frozen corpus directory: `items.jsonl` and `answers.jsonl` are **byte-identical copies of the
rows in the parent corpus**, `RULES.md` is copied, and `manifest.json` hashes them the way the parent's does, so the
runner, the scorer and the report work against it unchanged and nothing about scoring changes.  `subset.json` records
which ids were selected, in what mix, from which parent manifest — that file is what `khv-scored-regress.py --subset`
holds a later run to.

Selection is deterministic (seeded) and representative in two ways, because a subset that only contains items the
reference passes can prove nothing:

* the category mix follows the parent corpus (proportional, largest remainder), and
* within a category, every item the reference baseline *failed* is taken first, then passing items in seeded order,
  so the subset keeps roughly the reference's pass rate instead of flattering it.

Without a baseline the selection is category-proportional and seeded only, and `subset.json` says so.
"""

import argparse
import datetime
import hashlib
import importlib.util
import json
import math
import random
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def row_of(path, item_id):
    """The raw JSON line a file carries for one id, exactly as frozen."""
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and json.loads(line)["id"] == item_id:
            return line
    return None


def share_counts(counts, n):
    """Largest-remainder split of `n` over a category histogram."""
    total = sum(counts.values())
    raw = {c: n * k / total for c, k in counts.items()}
    out = {c: int(math.floor(v)) for c, v in raw.items()}
    left = n - sum(out.values())
    for c in sorted(raw, key=lambda c: (-(raw[c] - out[c]), c))[:left]:
        out[c] += 1
    return out


def cmd_make(args):
    report = load("khv-scored-report")
    items, answers, manifest = report.check_corpus(args.corpus)
    src = Path(args.corpus)
    by_cat = {}
    for item in items:
        by_cat.setdefault(item["category"], []).append(item["id"])
    if args.n >= len(items):
        raise SystemExit("the subset would be the whole corpus: --n %d of %d items" % (args.n, len(items)))
    want = share_counts({c: len(v) for c, v in by_cat.items()}, args.n)

    failed = {}
    baseline = None
    if args.baseline:
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        arm = "nonturbo" if "nonturbo" in baseline["arms"] else sorted(baseline["arms"])[0]
        failed = {i for i, v in baseline["arms"][arm]["verdicts"].items() if v != "pass"}
    rng = random.Random(args.seed)
    picked = []
    for cat in sorted(by_cat):
        pool = sorted(by_cat[cat])
        hard = [i for i in pool if i in failed]
        rng.shuffle(hard)
        easy = [i for i in pool if i not in failed]
        rng.shuffle(easy)
        take = hard[: want[cat]]
        if len(take) < want[cat]:
            take += easy[: want[cat] - len(take)]
        if len(take) < want[cat]:
            raise SystemExit("category %s has only %d items, wanted %d" % (cat, len(pool), want[cat]))
        picked += sorted(take)
    if args.baseline and not failed:
        print("NOTE the baseline records no failures: the subset is category-proportional only")

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit("%s is not empty: a subset corpus is never rewritten in place" % out)
    out.mkdir(parents=True, exist_ok=True)
    lines_items, lines_answers = [], []
    for item_id in picked:
        li, la = row_of(src / manifest["items_file"], item_id), row_of(src / manifest["answers_file"], item_id)
        if li is None or la is None:
            raise SystemExit("%s is not in the frozen corpus" % item_id)
        lines_items.append(li)
        lines_answers.append(la)
    (out / "items.jsonl").write_text("\n".join(lines_items) + "\n", encoding="utf-8")
    (out / "answers.jsonl").write_text("\n".join(lines_answers) + "\n", encoding="utf-8")
    shutil.copy2(src / "RULES.md", out / "RULES.md")

    counts = {}
    for item_id in picked:
        cat = next(i["category"] for i in items if i["id"] == item_id)
        counts[cat] = counts.get(cat, 0) + 1
    hashed = ["RULES.md", "items.jsonl", "answers.jsonl"]
    files = {name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in hashed}
    # the tools that score a subset are the ones frozen with the parent: they are hashed in the parent manifest and
    # checked from there, so a subset must not pretend to carry its own copies.
    body = {"version": "%s-subset" % manifest["version"], "created": datetime.datetime.now(datetime.timezone.utc)
            .strftime("%Y-%m-%d %H:%M:%S"), "items": len(picked), "counts": counts,
            "budgets": manifest.get("budgets"), "wanted": counts, "files": files,
            "items_file": "items.jsonl", "answers_file": "answers.jsonl"}
    canonical = json.dumps(body, sort_keys=True)
    body["manifest_sha256"] = sha_text(canonical)
    (out / "manifest.json").write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    subset = {"source_corpus": str(src), "source_manifest": manifest["manifest_sha256"],
              "subset_manifest": body["manifest_sha256"], "items": len(picked), "counts": counts,
              "seed": args.seed, "baseline": args.baseline or "",
              "reference_failures_in_subset": sorted(i for i in picked if i in failed),
              "ids": picked, "ids_sha256": sha_text("\n".join(picked)),
              "created": body["created"]}
    (out / "subset.json").write_text(json.dumps(subset, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print("subset of %d items in %s (manifest %s)" % (len(picked), out, body["manifest_sha256"][:16]))
    for cat in sorted(counts):
        print("  %-12s %d of %d  (%d reference failures)"
              % (cat, counts[cat], len(by_cat[cat]), sum(1 for i in subset["reference_failures_in_subset"]
                                                         if i in by_cat[cat])))
    print("ids digest %s" % subset["ids_sha256"][:16])
    return 0


def cmd_verify(args):
    report = load("khv-scored-report")
    _items, _answers, sub_manifest = report.check_corpus(args.corpus)
    subset = json.loads((Path(args.corpus) / "subset.json").read_text(encoding="utf-8"))
    src_items, src_answers, src_manifest = report.check_corpus(args.frm)
    problems = []
    if subset["source_manifest"] != src_manifest["manifest_sha256"]:
        problems.append("subset was cut from `%s`, not from `%s`"
                        % (subset["source_manifest"][:16], src_manifest["manifest_sha256"][:16]))
    if subset["subset_manifest"] != sub_manifest["manifest_sha256"]:
        problems.append("subset.json says `%s`, the subset manifest on disk is `%s`"
                        % (subset["subset_manifest"][:16], sub_manifest["manifest_sha256"][:16]))
    if len(subset["ids"]) != sub_manifest["items"]:
        problems.append("subset.json lists %d ids, the subset corpus has %d items"
                        % (len(subset["ids"]), sub_manifest["items"]))
    for item_id in subset["ids"]:
        for name in ("items_file", "answers_file"):
            a, b = row_of(Path(args.corpus) / sub_manifest[name], item_id), row_of(Path(args.frm) / src_manifest[name],
                                                                                   item_id)
            if a is None:
                problems.append("%s is missing from the subset's %s" % (item_id, name))
            elif b is None:
                problems.append("%s is not in the parent corpus's %s" % (item_id, name))
            elif a != b:
                problems.append("%s differs from the frozen parent row in %s" % (item_id, name))
    if problems:
        for line in problems:
            print("VERIFY FAIL " + line)
        return 1
    print("VERIFY OK %s: %d items copied byte-for-byte from `%s`"
          % (args.corpus, len(subset["ids"]), src_manifest["manifest_sha256"][:16]))
    return 0


def cmd_ids(args):
    subset = json.loads((Path(args.corpus) / "subset.json").read_text(encoding="utf-8"))
    print("\n".join(subset["ids"]))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["make", "verify", "ids"])
    ap.add_argument("--corpus", required=True, help="the subset directory (verify/ids) or nothing to make into one")
    ap.add_argument("--out", default="")
    ap.add_argument("--from", dest="frm", default="", help="verify: the frozen parent corpus")
    ap.add_argument("--baseline", default="")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args()
    if args.command == "make" and not args.out:
        ap.error("make needs --out")
    if args.command == "verify" and not args.frm:
        ap.error("verify needs --from")
    return {"make": cmd_make, "verify": cmd_verify, "ids": cmd_ids}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
