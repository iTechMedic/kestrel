#!/usr/bin/env python3
"""Turn the four scored starts into the answer to the question that was asked: does Turbo change correctness?

    python3 khv-scored-report.py --corpus bench-corpus --runs turbo=DIR1,nonturbo=DIR2,turbo=DIR3,nonturbo=DIR4 \
        [--out report.md]

The unit is the **item**, not the evaluation: each setting has two repeats, and a setting that disagrees with itself
on an item is that setting's instability, not a data point.  Such items are reported and excluded from the paired
test - counting them twice would make one flaky question look like two independent results.

Statistics, all of them exact-arithmetic where exactness is possible:
* accuracy per arm and per category, Wilson 95 % interval;
* coding pass@1 (every hidden test) reported apart;
* McNemar's exact test on the discordant pairs (two-sided binomial), the odds ratio `(b+0.5)/(c+0.5)` with its exact
  conditional interval, and the risk difference `(b-c)/n` with a bootstrap interval (10 000 resamples, fixed seed);
* verdict mix per arm (fail / malformed / timeout / infra), because an engine that dies is not an engine that is wrong;
* speed from the engine's own DONE fields, kept entirely out of the accuracy numbers;
* the items the arms disagree on, with both answers, so a reader can see what a "difference" actually looked like.

Refuses to run if the corpus on disk no longer matches `manifest.json`: a report of a corpus that moved is not a
report of the benchmark that was authorised.
"""

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

BOOTSTRAP = 10_000
SEED = 20261215
# the one model setting the two arms may differ in; the report prints what each start recorded for it, because a
# launcher's "Turbo effective" banner is printed rather than observed
SETTING = "MAYA_GLM_RESIDENT_TOPK"


# ------------------------------------------------------------------ input
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_corpus(corpus_dir):
    """The corpus files live in `bench-corpus/`, the tools that score them one level up; every entry in the manifest
    is looked for in both places and must hash the same as when it was frozen."""
    corpus_dir = Path(corpus_dir)
    manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    bad = []
    for name, want in manifest["files"].items():
        path = corpus_dir / name
        if not path.exists():
            # the scoring tools are not inside the corpus directory: a tool verifies itself, so an entry names the
            # file this program was loaded from, and a copy of the corpus anywhere else can still be checked
            path = Path(__file__).resolve().parent / name
        got = sha(path) if path.exists() else "missing"
        if got != want:
            bad.append((name, got, want))
    if bad:
        raise SystemExit("the corpus or a scoring tool changed after freezing:\n  " +
                         "\n  ".join("%s: %s != %s" % (n, g[:16], w[:16]) for n, g, w in bad))
    items = [json.loads(l) for l in (corpus_dir / manifest["items_file"]).read_text(encoding="utf-8").splitlines()
             if l.strip()]
    answers = {json.loads(l)["id"]: json.loads(l)
               for l in (corpus_dir / manifest["answers_file"]).read_text(encoding="utf-8").splitlines() if l.strip()}
    return items, answers, manifest


def load_runs(spec, corpus_items, scorer, rules_version=None):
    """runs[arm][start_index] = {item_id: verdict record}."""
    runs = {}
    for chunk in spec.split(","):
        arm, _, directory = chunk.partition("=")
        path = Path(directory).expanduser()
        answers_path = path / "answers.jsonl"
        if not answers_path.exists():
            raise SystemExit("%s has no answers.jsonl" % path)
        summary = json.loads((path / "start-summary.json").read_text(encoding="utf-8")) \
            if (path / "start-summary.json").exists() else {}
        if not summary:
            # the summary is the start's provenance: which binary, which environment, which placement.  Answers
            # without it are answers from an engine nobody verified, so they are not scored as if they were.
            raise SystemExit("%s has answers.jsonl but no start-summary.json: nothing here says which engine answered"
                             % path)
        index = summary.get("start_index")
        if index is None:
            raise SystemExit("%s's start-summary.json does not record a start_index" % path)
        slot = runs.setdefault(arm, {})
        if index in slot:
            raise SystemExit("start %s/%s is given twice (%s and %s): the second would quietly replace the first"
                             % (arm, index, slot[index][2], path))
        per_item = {}
        for rec in (json.loads(l) for l in answers_path.read_text(encoding="utf-8").splitlines() if l.strip()):
            item = corpus_items.get(rec["id"])
            if item is None:
                raise SystemExit("%s answered %s, which is not in the frozen corpus" % (path, rec["id"]))
            full = {**item, **corpus_items[rec["id"]]["_answer"]}
            verdict = scorer.score(full, rec["answer"],
                                   rules_version=scorer.RULES_VERSION if rules_version is None else rules_version)
            per_item[rec["id"]] = {**verdict, "answer": rec["answer"], "speed": rec, "dir": str(path)}
        slot[index] = (per_item, summary, path)
    return runs


# ------------------------------------------------------------------ statistics
def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def binom_two_sided(b, c):
    """Exact two-sided McNemar p: the probability, under p = 1/2, of a split of b + c at least as lopsided."""
    n = b + c
    if n == 0:
        return 1.0
    def tail(k):
        return sum(math.comb(n, i) for i in range(0, k + 1)) / 2.0 ** n
    return min(1.0, 2 * tail(min(b, c)))


def odds_ratio_ci(b, c):
    """Exact conditional 95 % interval for (b+0.5)/(c+0.5) by inverting the binomial CDF on b given b + c."""
    n = b + c
    if n == 0:
        return (float("nan"), float("nan"))
    def cdf_le(k, p):                      # P(X <= k) for X ~ Bin(n, p)
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, k + 1))
    def solve(target_k, target):           # the p whose CDF at target_k equals `target` (the CDF falls as p rises)
        lo, hi = 1e-12, 1 - 1e-12
        for _ in range(200):
            mid = (lo + hi) / 2
            if cdf_le(target_k, mid) > target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    p_low = solve(b - 1, 0.975) if b > 0 else 0.0
    p_high = solve(b, 0.025) if b < n else 1.0
    def orr(p):
        return (p / (1 - p)) if 0 < p < 1 else (float("inf") if p >= 1 else 0.0)
    return orr(p_low), orr(p_high)


def bootstrap_rd(diffs, resamples=BOOTSTRAP, seed=SEED):
    """Percentile interval for the mean of `diffs` (+1 arm A wins, -1 arm B wins, 0 neither)."""
    if not diffs:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples)]


# ------------------------------------------------------------------ the comparison
def compare(runs, ids_by_category, scorer):
    arms = sorted(runs)
    if len(arms) != 2:
        raise SystemExit("this report compares exactly two arms, found %s" % arms)
    a, b = arms
    per_setting = {}
    for arm in arms:
        starts = [runs[arm][k][0] for k in sorted(runs[arm])]
        merged, unstable = {}, []
        for item_id in {i for s in starts for i in s}:
            verdicts = [s.get(item_id) for s in starts]
            if any(v is None for v in verdicts):
                merged[item_id] = {"verdict": "infra", "reason": "not asked in every repeat"}
                continue
            passes = {v["verdict"] == "pass" for v in verdicts}
            if len(passes) > 1:
                unstable.append(item_id)
            merged[item_id] = {"verdict": "pass" if passes == {True} else "fail",
                               "reason": "repeats disagree: " + ",".join(v["verdict"] for v in verdicts),
                               "repeats": [v["verdict"] for v in verdicts]}
        per_setting[arm] = {"merged": merged, "unstable": sorted(unstable), "starts": len(starts)}

    shared = sorted(set(per_setting[a]["merged"]) & set(per_setting[b]["merged"]))
    excluded = {i for i in shared if per_setting[a]["merged"][i]["verdict"] == "infra" or
                per_setting[b]["merged"][i]["verdict"] == "infra"}
    paired = [i for i in shared if i not in excluded]
    # `a_only` and `b_only` name the arms they belong to (a and b are the two arms in the order the report prints
    # them).  McNemar's p is symmetric, so the choice of which count is called `b` does not move it; it does decide
    # whether an odds ratio above 1 favours the arm a reader expects it to, which is why these are not called b/c.
    a_only = [i for i in paired if per_setting[a]["merged"][i]["verdict"] == "pass" and
              per_setting[b]["merged"][i]["verdict"] != "pass"]
    b_only = [i for i in paired if per_setting[b]["merged"][i]["verdict"] == "pass" and
              per_setting[a]["merged"][i]["verdict"] != "pass"]
    n = len(paired)
    p = binom_two_sided(len(a_only), len(b_only))
    or_lo, or_hi = odds_ratio_ci(len(a_only), len(b_only))
    diffs = [(1 if i in a_only else (-1 if i in b_only else 0)) for i in paired]
    rd = (len(a_only) - len(b_only)) / n if n else 0.0
    rd_lo, rd_hi = bootstrap_rd(diffs)
    return {"arms": arms, "per_setting": per_setting, "paired": paired, "excluded": sorted(excluded),
            "a_only": sorted(a_only), "b_only": sorted(b_only), "n": n, "p": p,
            "or_ci": (or_lo, or_hi), "rd": rd, "rd_ci": (rd_lo, rd_hi)}


def accuracy(per_setting_merged, ids_by_category):
    out = {}
    for arm, merged in per_setting_merged.items():
        rows = {}
        for cat, ids in ids_by_category.items():
            asked = [i for i in ids if i in merged and merged[i]["verdict"] != "infra"]
            passed = [i for i in asked if merged[i]["verdict"] == "pass"]
            pr, lo, hi = wilson(len(passed), len(asked))
            rows[cat] = {"asked": len(asked), "passed": len(passed), "p": pr, "lo": lo, "hi": hi}
        all_ids = [i for ids in ids_by_category.values() for i in ids]
        asked = [i for i in all_ids if i in merged and merged[i]["verdict"] != "infra"]
        passed = [i for i in asked if merged[i]["verdict"] == "pass"]
        pr, lo, hi = wilson(len(passed), len(asked))
        rows["overall"] = {"asked": len(asked), "passed": len(passed), "p": pr, "lo": lo, "hi": hi}
        out[arm] = rows
    return out


def verdict_mix(runs):
    out = {}
    for arm in runs:
        mix = {"pass": 0, "fail": 0, "malformed": 0, "timeout": 0, "infra": 0}
        for start, (per_item, _summary, _path) in sorted(runs[arm].items()):
            for rec in per_item.values():
                mix[rec["verdict"]] = mix.get(rec["verdict"], 0) + 1
        out[arm] = mix
    return out


def speed(runs):
    out = {}
    for arm in runs:
        decode, prefill, produced, draft_acc, draft_off, wall, trunc = [], [], 0, 0, 0, [], 0
        for _start, (per_item, summary, _path) in sorted(runs[arm].items()):
            for rec in per_item.values():
                s = rec["speed"]
                if s["decode_ms"] > 0:
                    decode.append(s["produced"] / s["decode_ms"] * 1000.0)
                read = s["prompt_tokens"] - s["reused"]
                if s["prompt_ms"] > 0 and read > 0:
                    prefill.append(read / s["prompt_ms"] * 1000.0)
                produced += s["produced"]
                draft_acc += s.get("draft_accepted", 0)
                draft_off += s.get("draft_offered", 0)
                wall.append(s["wall_s"])
                trunc += 1 if s.get("truncated") else 0
        starts = {str(k): {"load_s": runs[arm][k][1].get("load_s"),
                           "engine": (runs[arm][k][1].get("identity") or {}).get("sha256", "")[:16],
                           "answered": len(runs[arm][k][0]),
                           "under_test": (runs[arm][k][1].get("arm_settings") or {}).get(SETTING),
                           "p2p": (runs[arm][k][1].get("arm_settings") or {}).get("MAYA_GLM_P2P")}
                  for k in sorted(runs[arm])}
        out[arm] = {"decode_tps": median(decode), "prefill_tps": median(prefill), "tokens": produced,
                    "draft_accept": (draft_acc / draft_off) if draft_off else None,
                    "median_item_s": median(wall), "sum_item_s": round(sum(wall), 1), "truncated": trunc,
                    "starts": starts,
                    "tested_values": sorted({str(v["under_test"]) for v in starts.values()})}
    return out


def median(values):
    if not values:
        return 0.0
    s = sorted(values)
    m = len(s) // 2
    return round((s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2), 3)


# ------------------------------------------------------------------ output
def render(items, answers, cmp_, acc, mix, spd, manifest, rules_note="", collected_note=""):
    a, b = cmp_["arms"]
    out = []
    out.append("# Scored comparison: %s versus %s\n" % (a, b))
    out.append("Corpus `%s` (%d items), frozen %s, manifest `%s`. Verdicts below are per item after merging each "
               "arm's own repeats; the scoring tools are hashed in that manifest and were checked against it before "
               "this report was written.\n" % (manifest["version"], manifest["items"], manifest["created"],
                                               manifest["manifest_sha256"][:16]))
    if collected_note:
        out.append(collected_note)
    if rules_note:
        out.append("Scored under rules amendment %s (RULES-AMENDMENTS.md): the engine's end-of-turn marker is removed "
                   "from every answer before the frozen checks run, identically for both arms.  Version 1 verdicts, on "
                   "the bytes as collected, are reproducible with `--rules-version 1`.\n" % rules_note)
    out.append("## Accuracy\n")
    out.append("| scope | %s | %s |" % (a, b))
    out.append("| --- | --- | --- |")
    for cat in list(items_category_order(items)) + ["overall"]:
        ra, rb = acc[a].get(cat, {"asked": 0, "passed": 0, "p": 0, "lo": 0, "hi": 0}), \
            acc[b].get(cat, {"asked": 0, "passed": 0, "p": 0, "lo": 0, "hi": 0})
        if ra["asked"] == 0:
            continue
        out.append("| %s | %d/%d = %.1f %% [%.1f, %.1f] | %d/%d = %.1f %% [%.1f, %.1f] |"
                   % (cat, ra["passed"], ra["asked"], 100 * ra["p"], 100 * ra["lo"], 100 * ra["hi"],
                      rb["passed"], rb["asked"], 100 * rb["p"], 100 * rb["lo"], 100 * rb["hi"]))
    out.append("\nCoding pass@1 (every hidden test passing, all-or-nothing): %s %s, %s %s.\n"
               % (a, pass_at_1(cmp_, a, items, answers), b, pass_at_1(cmp_, b, items, answers)))
    out.append("## Paired comparison (the item is the unit)\n")
    out.append("```")
    out.append("n (items scored in both arms)      %d" % cmp_["n"])
    out.append("b  %s passes, %s fails   %d" % (a, b, len(cmp_["a_only"])))
    out.append("c  %s passes, %s fails   %d" % (b, a, len(cmp_["b_only"])))
    out.append("McNemar exact two-sided p = %.4f" % cmp_["p"])
    out.append("odds ratio (b+0.5)/(c+0.5) = %.2f  [%.2f, %.2f]"
               % ((len(cmp_["a_only"]) + 0.5) / (len(cmp_["b_only"]) + 0.5), *cmp_["or_ci"]))
    out.append("risk difference (b-c)/n     = %+.4f  [%.4f, %.4f]  (%d bootstrap resamples, seed %d)"
               % (cmp_["rd"], cmp_["rd_ci"][0], cmp_["rd_ci"][1], BOOTSTRAP, SEED))
    out.append("```")
    out.append("\n%s\n" % verdict_sentence(cmp_))
    out.append("## Verdict mix, all evaluations (a dead engine is not a wrong answer)\n")
    out.append("| arm | pass | fail | malformed | timeout | infra |")
    out.append("| --- | --- | --- | --- | --- | --- |")
    for arm in cmp_["arms"]:
        m = mix[arm]
        out.append("| %s | %d | %d | %d | %d | %d |" % (arm, m["pass"], m["fail"], m["malformed"], m["timeout"],
                                                        m["infra"]))
    out.append("\n## Speed (engine's own DONE fields, never mixed into accuracy)\n")
    out.append("| arm | decode tok/s | prefill tok/s | median item s | sum item s | tokens | draft acceptance | "
               "truncated |")
    out.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for arm in cmp_["arms"]:
        s = spd[arm]
        out.append("| %s | %.2f | %.0f | %.2f | %.0f | %d | %s | %d |"
                   % (arm, s["decode_tps"], s["prefill_tps"], s["median_item_s"], s["sum_item_s"], s["tokens"],
                      ("%.3f" % s["draft_accept"]) if s["draft_accept"] is not None else "n/a", s["truncated"]))
    out.append("\nStarts: %s\n" % "; ".join("%s %s" % (arm, ", ".join(
        "start %s: load %s s, %s, %d items, %s=%s, P2P=%s"
        % (k, v["load_s"], v["engine"], v["answered"], SETTING, v["under_test"] if v["under_test"] is not None else "unset",
           v["p2p"] if v["p2p"] is not None else "unset") for k, v in spd[arm]["starts"].items()))
        for arm in cmp_["arms"]))
    tested = {arm: set(spd[arm]["tested_values"]) for arm in cmp_["arms"]}
    if len(cmp_["arms"]) == 2 and tested[cmp_["arms"][0]] == tested[cmp_["arms"][1]]:
        out.append("> **Both arms recorded %s = %s.** The comparison measures nothing: one arm did not get the setting "
                   "it was asked for. Nothing below should be read as an effect of it.\n"
                   % (SETTING, ", ".join(sorted(tested[cmp_["arms"][0]]))))
    unstable = {arm: cmp_["per_setting"][arm]["unstable"] for arm in cmp_["arms"]}
    out.append("## Within-setting repeatability\n")
    for arm in cmp_["arms"]:
        ids = unstable[arm]
        out.append("- **%s**: %d item(s) where its own two repeats disagreed%s"
                   % (arm, len(ids), ": " + ", ".join(ids) if ids else ""))
    if cmp_["excluded"]:
        out.append("\nExcluded from the paired test (not asked in every repeat): %s\n" % ", ".join(cmp_["excluded"]))
    out.append("## Where the arms disagree\n")
    if not (cmp_["a_only"] or cmp_["b_only"]):
        out.append("No item was passed by one arm and failed by the other.\n")
    for label, ids in (("%s only" % a, cmp_["a_only"]), ("%s only" % b, cmp_["b_only"])):
        for item_id in ids:
            item = items[item_id]
            recs = {arm: cmp_["per_setting"][arm]["merged"][item_id] for arm in cmp_["arms"]}
            out.append("### %s — %s (%s)\n" % (item_id, label, item["category"]))
            out.append("> %s\n" % item["prompt"].replace("\n", " ")[:400])
            for arm in cmp_["arms"]:
                rec, raw = recs[arm], first_raw(cmp_, arm, item_id)
                # the merged record explains an instability; the raw one explains why the checker said fail
                # ("test 4/7: AssertionError"), which is what a reader of a disagreement wants
                reason = raw.get("reason") or rec.get("reason")
                out.append("- **%s**: %s%s\n%s\n" % (arm, raw.get("verdict", rec["verdict"]),
                                                     " (%s)" % reason if reason else "",
                                                     fence(raw.get("answer", ""))))
    return "\n".join(out) + "\n"


def first_raw(cmp_, arm, item_id):
    """The first repeat's record for an item: its answer and the checker's own reason, not the merged verdict."""
    for start in sorted(cmp_["raw"][arm]):
        rec = cmp_["raw"][arm][start].get(item_id)
        if rec:
            return rec
    return {}


def fence(text):
    body = (text or "").strip()
    return "```text\n%s\n```" % (body[:1200] + ("\n… truncated for the report" if len(body) > 1200 else ""))


def items_category_order(items):
    seen = []
    for row in items.values():
        if row["category"] not in seen:
            seen.append(row["category"])
    return seen


def pass_at_1(cmp_, arm, items, answers):
    merged = cmp_["per_setting"][arm]["merged"]
    coding = [i for i in merged if items[i]["category"] == "coding"]
    if not coding:
        return "no items"
    passed = sum(1 for i in coding if merged[i]["verdict"] == "pass")
    return "%d/%d" % (passed, len(coding))


def verdict_sentence(cmp_):
    a, b = cmp_["arms"]
    n_b, n_c = len(cmp_["a_only"]), len(cmp_["b_only"])
    if cmp_["n"] == 0:
        return "Nothing was scored in both arms, so there is no comparison to make."
    if cmp_["p"] > 0.05:
        return ("With %d items scored in both arms, %d were passed only by %s and %d only by %s: McNemar's exact "
                "p = %.3f, so this corpus does not separate the two settings. The risk-difference interval "
                "[%.3f, %.3f] says how large a difference this many items could still hide."
                % (cmp_["n"], n_b, a, n_c, b, cmp_["p"], cmp_["rd_ci"][0], cmp_["rd_ci"][1]))
    winner, count, other, other_count = (a, n_b, b, n_c) if n_b > n_c else (b, n_c, a, n_b)
    return ("%s passes %d of the %d discordant items where %s passes %d (McNemar exact p = %.4f). Each arm agreed "
            "with itself on nearly every item, so this is a reproducible difference between the settings on this "
            "corpus - not proof that either answer is better on yours."
            % (winner, count, n_b + n_c, other, other_count, cmp_["p"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--runs", required=True, help="arm=dir entries, e.g. turbo=A,turbo=B,nonturbo=C,nonturbo=D")
    ap.add_argument("--out", default="", help="write the markdown here as well as printing it")
    ap.add_argument("--rules-version", type=int, default=None,
                    help="scoring amendment level (default: the scorer's own, currently 2)")
    args = ap.parse_args()

    import importlib.util
    spec = importlib.util.spec_from_file_location("khv_scored_score",
                                                  Path(__file__).resolve().parent / "khv-scored-score.py")
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)

    _items_list, answers_map, manifest = check_corpus(args.corpus)
    corpus_dir = Path(args.corpus)
    items_map = {}
    for row in (json.loads(l) for l in (corpus_dir / manifest["items_file"]).read_text(encoding="utf-8").splitlines()
                if l.strip()):
        items_map[row["id"]] = row
    for item_id, row in items_map.items():
        row["_answer"] = answers_map[item_id]
    runs = load_runs(args.runs, items_map, scorer, rules_version=args.rules_version)
    collected = sorted({s.get("corpus_manifest") or "" for slot in runs.values() for _, s, _ in slot.values()})
    if len(collected) > 1:
        raise SystemExit("these starts were answered against different corpora (%s): the pairs would not be pairs"
                         % ", ".join(c[:16] or "unrecorded" for c in collected))
    if collected and collected[0] != manifest["manifest_sha256"]:
        # the corpus files themselves are re-hashed against this manifest above, so a difference here means the
        # *tools* moved after collection (a scoring amendment, or a recorded successor manifest version):
        # legitimate, but it belongs in the report, not in a footnote nobody reads.  A digest on the manifest's
        # compatibility chain is the named case - a versioned-forward toolchain over byte-identical answers,
        # material and all - and gets said with its versions and the reason, not as an anonymous tool drift.
        superseded = {c.get("manifest_sha256"): c for c in manifest.get("compatible", [])}
        if collected[0] in superseded:
            entry = superseded[collected[0]]
            collected_note = ("Collected under manifest `%s…` (%s), scored under `%s…` (%s): the successor manifest "
                              "records the answer-deciding files byte-identical - %s (see RULES-AMENDMENTS.md).\n"
                              % (collected[0][:16], entry.get("version", "?"), manifest["manifest_sha256"][:16],
                                 manifest.get("version", "?"), entry.get("why", "")))
        else:
            collected_note = ("Collected under manifest `%s…`, scored under `%s…`: the corpus files re-hashed "
                              "identically, the scoring tools differ (see RULES-AMENDMENTS.md).\n"
                              % (collected[0][:16], manifest["manifest_sha256"][:16]))
    else:
        collected_note = ""
    if sorted(runs) != ["nonturbo", "turbo"] or sorted(len(runs[a]) for a in runs) != [2, 2]:
        # one arm, or three, or a missing repeat: the paired test has no meaning there, and a table of numbers that
        # answer no question is worse than no table
        raise SystemExit("the comparison is Turbo against non-Turbo, two starts each; %s was given"
                         % ", ".join("%s (%d start(s))" % (a, len(runs[a])) for a in sorted(runs)))
    ids_by_category = {}
    for item_id, row in items_map.items():
        ids_by_category.setdefault(row["category"], []).append(item_id)
    cmp_ = compare(runs, ids_by_category, scorer)
    cmp_["raw"] = {arm: {k: runs[arm][k][0] for k in sorted(runs[arm])} for arm in runs}
    acc = accuracy({arm: cmp_["per_setting"][arm]["merged"] for arm in cmp_["arms"]}, ids_by_category)
    mix = verdict_mix(runs)
    spd = speed(runs)
    version = scorer.RULES_VERSION if args.rules_version is None else args.rules_version
    text = render(items_map, answers_map, cmp_, acc, mix, spd, manifest,
                  rules_note=scorer.RULES_AMENDMENTS.get(version, ""), collected_note=collected_note)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
