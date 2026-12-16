#!/usr/bin/env python3
"""Analyze restart reproducibility: two answered runs, or the starts of a `khv-restart-probe.py` run.

    # what differed between two answered runs of one setting (no engine needed)
    python3 khv-restart-analyze.py pair --corpus bench-corpus \
        --runs "abba=runs/abba/nonturbo2,abba2=runs/abba/nonturbo3,q1=runs-quality-subset/nonturbo1,q2=runs-quality-subset/nonturbo2" \
        [--only-from bench-subset-40] [--out runs-restart-analysis.md]

    # what the probe measured
    python3 khv-restart-analyze.py probe --runs runs-restart/start1,runs-restart/start2,runs-restart/start3 \
        [--history q1=runs-quality-subset/nonturbo1] [--out runs-restart/report.md]

`pair` reports, per item: whether the answers differ, how deep the first differing character sits (as a share of the
answer, so a one-token difference at the start and a late-word difference are not the same finding), the token-count
delta, the finish reasons, the verdicts, which earlier measurement each answer matches, and where in request order the
differences fall.  `--only-from` restricts the table to the ids of a subset corpus while scoring gold from the full
one — that is how a 140-item run and a 40-item run are compared on the same items.

`probe` separates the two questions the pair cannot: within one engine process, do the two repeats of an item agree,
and across processes, does the process carry a state?  An item whose two repeats agree inside every start while the
starts disagree is process-level; an item whose repeats disagree inside one process is request-level.  It also reports
agreement against request position (does a session drift), whether any two starts produced the whole twelve-item
trajectory byte-for-byte, whether new answers reproduce answers seen in earlier sessions, and what the engine's own
counters (prompt-cache reuse, draft acceptance, prompt_ms, decode_ms) did with position.

Confidence: proportions carry Wilson intervals, and the within-versus-across question is answered with a two-sided
Fisher exact test on agreement pairs, which is the right test at these counts.  Both are stated with n so a small
sample cannot be read as a law.
"""

import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fisher_two_sided(a, b, c, d):
    """Two-sided Fisher exact for a 2x2 [[a, b], [c, d]]: sum of the tables at least as extreme as this one."""
    n, k1, row1 = a + b + c + d, a + b, a + c
    if n == 0 or not (0 <= k1 <= n and 0 <= row1 <= n):
        return 1.0

    def p_of(x):
        return (math.comb(k1, x) * math.comb(n - k1, row1 - x)) / math.comb(n, row1)

    p_obs = p_of(a)
    lo, hi = max(0, row1 - (n - k1)), min(k1, row1)
    return min(1.0, sum(p_of(x) for x in range(lo, hi + 1) if p_of(x) <= p_obs * 1.0000001))


def first_diff(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return -1 if len(a) == len(b) else n


def pct(k, n):
    lo, hi = wilson(k, n)
    return "%d/%d = %.1f %% [%.0f, %.0f]" % (k, n, 100.0 * k / n, 100 * lo, 100 * hi)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


# ------------------------------------------------------------------ pair mode
def cmd_pair(args):
    report, scorer = load("khv-scored-report"), load("khv-scored-score")
    items, answers, _manifest = report.check_corpus(args.corpus)
    for item in items:
        item["_answer"] = answers[item["id"]]
    imap = {item["id"]: item for item in items}
    runs = {}
    for chunk in args.runs.split(","):
        label, _, directory = chunk.partition("=")
        got = report.load_runs("%s=%s" % ("nonturbo", directory), imap, scorer)["nonturbo"]
        runs[label] = got[sorted(got)[0]][0]
    labels = list(runs)
    ids = [item["id"] for item in items]
    if args.only_from:
        sub_items, _a, _m = report.check_corpus(args.only_from)
        keep = {item["id"] for item in sub_items}
        ids = [i for i in ids if i in keep]
    dirs = dict((c.partition("=")[0], c.partition("=")[2]) for c in args.runs.split(","))
    orders = {label: [rec["id"] for rec in read_jsonl(Path(directory) / "answers.jsonl")]
              for label, directory in dirs.items()}
    reused = {label: max(rec.get("reused", 0) for rec in read_jsonl(Path(directory) / "answers.jsonl"))
              for label, directory in dirs.items()}
    out = ["# Reproducibility between answered runs\n",
           "Items compared: %d.  Runs: %s.  Digests are of the answer text the engine reported.\n"
           % (len(ids), ", ".join("`%s`" % l for l in labels))]
    a, b = labels[-2], labels[-1]
    textdiff = [i for i in ids if runs[a][i]["answer"] != runs[b][i]["answer"]]
    flips = [i for i in ids if (runs[a][i]["verdict"] == "pass") != (runs[b][i]["verdict"] == "pass")]
    stable = [i for i in ids if all(runs[l][i]["answer"] == runs[labels[0]][i]["answer"] for l in labels)]
    out.append("Latest pair `%s` vs `%s`: text differs %s, verdict flips %d (%s).  Identical in every run: %s.\n"
               % (a, b, pct(len(textdiff), len(ids)), len(flips), ", ".join(flips) or "none",
                  pct(len(stable), len(ids))))
    states = Counter(len({runs[l][i]["answer"] for l in labels}) for i in ids)
    out.append("Distinct answer texts per item across all runs: %s.\n"
               % ", ".join("%d text%s on %d item%s" % (k, "s" if k > 1 else "", v, "s" if v > 1 else "")
                           for k, v in sorted(states.items())))
    out.append("| item | category | order %s | order %s | first differing char | depth %% | Δ tokens | draft %s "
               "| verdict %s/%s | matches older runs | finish %s/%s |" % (a, b, a, a, b, a, b))
    out.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for i in ids:
        x, y = runs[a][i]["answer"] or "", runs[b][i]["answer"] or ""
        d = first_diff(x, y)
        matches = [l for l in labels[:-2] if runs[l][i]["answer"] == runs[a][i]["answer"]]
        out.append("| `%s` | %s | %d | %d | %s | %.0f | %d | %.2f | %s/%s | %s | %s/%s |"
                   % (i, imap[i]["category"], orders[a].index(i), orders[b].index(i),
                      "identical" if d == -1 else d,
                      100.0 * (len(x) if d == -1 else d) / max(1, max(len(x), len(y))),
                      runs[b][i]["speed"]["produced"] - runs[a][i]["speed"]["produced"],
                      runs[a][i]["speed"]["draft_accepted"] / max(1, runs[a][i]["speed"]["draft_offered"]),
                      runs[a][i]["verdict"][:4], runs[b][i]["verdict"][:4], "+".join(matches) or "none",
                      runs[a][i]["speed"]["finish"], runs[b][i]["speed"]["finish"]))
    out.append("\nDiffering positions in `%s` request order: %s.\nStable positions: %s.\n"
               % (a, sorted(orders[a].index(i) for i in textdiff),
                  sorted(orders[a].index(i) for i in stable)))
    scope = set(ids)
    restricted = {l: [i for i in orders[l] if i in scope] for l in labels}
    same = all(restricted[l] == restricted[labels[0]] for l in labels)
    out.append("These items were asked in the same relative order in every run compared: %s%s."
               % ("yes" if same else "no - position effects and item effects cannot be separated here",
                  "" if same or len(ids) == len(orders[labels[0]]) else
                  " (one run covers a larger corpus; the restriction to these %d items is what is compared)" % len(ids)))
    out.append("Prompt-cache tokens reused, maximum over items: %s." % json.dumps(reused, sort_keys=True))
    text = "\n".join(out) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


# ------------------------------------------------------------------ probe mode
def load_probe_starts(paths):
    starts = {}
    for path in paths.split(","):
        path = Path(path).expanduser()
        recs = read_jsonl(path / "probe.jsonl")
        summary = json.loads((path / "start-summary.json").read_text(encoding="utf-8"))
        starts[summary["start_index"]] = {"dir": path, "summary": summary,
                                          "by_key": {(r["id"], r["rep"]): r for r in recs}}
    return starts


def cmd_probe(args):
    starts = load_probe_starts(args.runs)
    indices = sorted(starts)
    all_recs = [r for s in indices for r in starts[s]["by_key"].values()]
    ids = sorted({r["id"] for r in all_recs}, key=lambda i: next(r["position"] for r in all_recs if r["id"] == i))
    reps = sorted({r["rep"] for r in all_recs})
    out = ["# Restart reproducibility probe\n",
           "%d items x %d repeats x %d starts = %d requests.  Binary %s, RESIDENT_TOPK %s, P2P %s.\n"
           % (len(ids), len(reps), len(indices), len(all_recs),
              ",".join(sorted({str(starts[i]["summary"]["identity"].get("sha256", ""))[:16] for i in indices})),
              ",".join(str(starts[i]["summary"].get("route_setting")) for i in indices),
              ",".join(str(starts[i]["summary"].get("p2p")) for i in indices))]

    # input identity: the same prompt must render to the same tokens everywhere, or nothing else means anything
    bad_input = [i for i in ids if len({r["input_ids_sha256"] for r in all_recs if r["id"] == i}) != 1]
    out.append("Input identity: %s of %d items rendered to one identical token-id hash in every start and repeat%s\n"
               % (len(ids) - len(bad_input), len(ids),
                  "" if not bad_input else "; these did not: %s" % ", ".join(bad_input)))

    # per item: the six observations
    out.append("| item | category | pos | observations (start.rep -> first 8 of output digest) | distinct | class |")
    out.append("| --- | --- | --- | --- | --- | --- |")
    per_item = {}
    for i in ids:
        obs = {}
        for s in indices:
            for rep in reps:
                rec = starts[s]["by_key"].get((i, rep))
                if rec:
                    obs[(s, rep)] = rec["output_ids_sha256"][:8]
        per_item[i] = obs
        within = all(obs.get((s, reps[0])) == obs.get((s, rep)) for s in indices for rep in reps)
        across = len({v for v in obs.values()})
        if across == 1:
            klass = "all identical"
        elif within:
            klass = "**process-level** (%d states)" % across
        else:
            klass = "request-level (%d states)" % across
        out.append("| `%s` | %s | %d | %s | %d | %s |"
                   % (i, next(r["category"] for r in all_recs if r["id"] == i),
                      next(r["position"] for r in all_recs if r["id"] == i),
                      " ".join("%d.%d=%s" % (k[0], k[1], v) for k, v in sorted(obs.items())), across, klass))

    # the two rates, and the test that separates them
    within_pairs = [(i, s) for i in ids for s in indices if len(reps) > 1]
    within_agree = sum(1 for i, s in within_pairs
                       if starts[s]["by_key"][(i, reps[0])]["output_ids_sha256"]
                       == starts[s]["by_key"][(i, reps[1])]["output_ids_sha256"])
    across_pairs = [(i, x, y, rep) for i in ids for x, y in itertools.combinations(indices, 2) for rep in reps]
    across_agree = sum(1 for i, x, y, rep in across_pairs
                       if starts[x]["by_key"][(i, rep)]["output_ids_sha256"]
                       == starts[y]["by_key"][(i, rep)]["output_ids_sha256"])
    out.append("\n## Within a process versus across processes\n")
    out.append("- same item, two repeats, **same** engine process: agrees %s" % pct(within_agree, len(within_pairs)))
    out.append("- same item, same repeat, **different** engine process: agrees %s"
               % pct(across_agree, len(across_pairs)))
    p = fisher_two_sided(within_agree, len(within_pairs) - within_agree,
                         across_agree, len(across_pairs) - across_agree)
    out.append("- Fisher exact (two-sided) on within vs across agreement: **p = %.4g** (n = %d and %d pairs).\n"
               % (p, len(within_pairs), len(across_pairs)))

    # trajectories: does a start carry a whole session state?
    out.append("## Whole-session trajectories\n")
    traj = {}
    for s in indices:
        joined = "".join(starts[s]["by_key"][(i, reps[0])]["output_ids_sha256"] for i in ids)
        traj[s] = hashlib.sha256(joined.encode()).hexdigest()[:12]
    out.append("Digest of every item's first-repeat output, per start: %s.  %s\n"
               % (", ".join("start %s = `%s`" % (s, traj[s]) for s in indices),
                  "Every start differs: no two starts reproduced the session."
                  if len(set(traj.values())) == len(traj) else
                  "At least two starts reproduced the session byte-for-byte."))

    # history: do new observations reproduce answers from earlier sessions?
    if args.history:
        out.append("## Against earlier sessions\n")
        for chunk in args.history.split(","):
            label, _, directory = chunk.partition("=")
            old = {r["id"]: hashlib.sha256((r["answer"] or "").encode()).hexdigest()
                   for r in read_jsonl(Path(directory) / "answers.jsonl")}
            hit_text = sum(1 for r in all_recs if old.get(r["id"]) == r["answer_sha256"])
            asked = sum(1 for r in all_recs if r["id"] in old)
            items_hit = len({r["id"] for r in all_recs if old.get(r["id"]) == r["answer_sha256"]})
            out.append("- `%s`: %s requests reproduce its answer text; %d of %d probe items match it somewhere."
                       % (label, pct(hit_text, asked), items_hit, len(ids)))
        out.append("")

    # position: does a session drift, and what do the counters say
    out.append("## Position, timing and counters\n")
    out.append("| pos | item | in rep1 | rep2 agree | reused rep1/rep2 (tokens) | prompt_ms rep1/rep2 | decode_ms rep1/rep2 | draft rep1/rep2 |")
    out.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for i in ids:
        pos = next(r["position"] for r in all_recs if r["id"] == i)
        first = starts[indices[0]]["by_key"][(i, reps[0])]
        agree = all(starts[s]["by_key"][(i, reps[0])]["output_ids_sha256"]
                    == starts[s]["by_key"][(i, reps[1])]["output_ids_sha256"] for s in indices)
        out.append("| %d | `%s` | %d | %s | %d / %d | %.0f / %.0f | %.0f / %.0f | %d/%d | %d/%d |"
                   % (pos, i, first["produced"], "yes" if agree else "no",
                      starts[indices[0]]["by_key"][(i, reps[0])]["reused"],
                      starts[indices[0]]["by_key"][(i, reps[1])]["reused"],
                      starts[indices[0]]["by_key"][(i, reps[0])]["prompt_ms"],
                      starts[indices[0]]["by_key"][(i, reps[1])]["prompt_ms"],
                      starts[indices[0]]["by_key"][(i, reps[0])]["decode_ms"],
                      starts[indices[0]]["by_key"][(i, reps[1])]["decode_ms"],
                      starts[indices[0]]["by_key"][(i, reps[0])]["draft_accepted"],
                      starts[indices[0]]["by_key"][(i, reps[0])]["draft_offered"],
                      starts[indices[0]]["by_key"][(i, reps[1])]["draft_accepted"],
                      starts[indices[0]]["by_key"][(i, reps[1])]["draft_offered"]))
    def agrees(item):
        return all(starts[s]["by_key"][(item, reps[0])]["output_ids_sha256"]
                   == starts[s]["by_key"][(item, reps[1])]["output_ids_sha256"] for s in indices)

    position = {i: next(r["position"] for r in all_recs if r["id"] == i) for i in ids}
    early_ids = [i for i in ids if position[i] < len(ids) // 2]
    late_ids = [i for i in ids if position[i] >= len(ids) // 2]
    early = [r for r in all_recs if position[r["id"]] < len(ids) // 2]
    late = [r for r in all_recs if position[r["id"]] >= len(ids) // 2]
    out.append("\nWithin-process agreement, first half of the session %s, second half %s."
               % (pct(sum(1 for i in early_ids if agrees(i)), len(early_ids) * len(indices)),
                  pct(sum(1 for i in late_ids if agrees(i)), max(1, len(late_ids) * len(indices)))))
    out.append("Mean prompt_ms %.0f early vs %.0f late; mean decode_ms %.0f vs %.0f; prompt-cache tokens reused: %d total."
               % (sum(r["prompt_ms"] for r in early) / max(1, len(early)),
                  sum(r["prompt_ms"] for r in late) / max(1, len(late)),
                  sum(r["decode_ms"] for r in early) / max(1, len(early)),
                  sum(r["decode_ms"] for r in late) / max(1, len(late)),
                  sum(r["reused"] for r in all_recs)))

    # where the trajectories part company, in tokens
    parts = []
    for i in ids:
        toks = {(s, rep): starts[s]["by_key"][(i, rep)]["output_ids"] for s in indices for rep in reps}
        for (k1, v1), (k2, v2) in itertools.combinations(sorted(toks.items()), 2):
            d = first_diff(v1, v2)
            if d != -1:
                parts.append((i, k1, k2, d, len(v1), len(v2)))
    out.append("\nDivergent pairs, by first differing **token**: %d of %d comparison pairs diverge; %d of them part at "
               "token 0 (the very first token generated), median first-diverging token %.1f."
               % (len(parts), len(ids) * len(list(itertools.combinations(range(len(indices) * len(reps)), 2))),
                  sum(1 for p_ in parts if p_[3] == 0),
                  (sorted(p_[3] for p_ in parts)[len(parts) // 2] if parts else 0)))
    text = "\n".join(out) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["pair", "probe"])
    ap.add_argument("--corpus", default="")
    ap.add_argument("--only-from", default="", help="pair: restrict the table to the ids of this subset corpus")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--history", default="", help="probe: label=dir pairs of earlier answered runs to match against")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.command == "pair" and not args.corpus:
        ap.error("pair needs --corpus")
    return {"pair": cmd_pair, "probe": cmd_probe}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
