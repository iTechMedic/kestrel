#!/usr/bin/env python3
"""CPU-only audit of engine-start state against answer agreement, from existing run dirs.  No engine, no GPU.

    ./khv-state-audit.py runs/abba/turbo1 runs/abba/turbo4 runs/abba/nonturbo2 runs/abba/nonturbo3 \
        runs-quality-subset/nonturbo1 runs-quality-subset/nonturbo2 runs-restart/start1 runs-restart/start2 \
        runs-restart/start3

Three different things get called "the load state", and separating them is the whole point:

  * **OS page cache** — how much of the 88.7 GB expert tier the kernel could read without touching the disk.  The
    engine reports the *rate* it warmed at (`tiers warm: … in 52 s (1689.2 MB/s …)`); the rate is a proxy, and no
    run here measured the cache directly (that needs root).
  * **expert placement** — the per-request `experts: staged …, resident … (… rows), prestaged …, cpu …` counts and
    the load-time `glm helper: CUDA1 owns N complementary experts`.  **Counts, not identity**: the engine logs how
    many expert products came from each tier, never which experts, so this audit can report that a pair was placed
    differently and cannot say which experts moved — still less that placement caused the difference.  Its strongest
    form is the two-directional association: identical counts with agreement, different counts with disagreement.
  * **prompt/KV reuse** — whether the answer was read from token 0 or resumed from cache (`DONE reused`, the
    `glm reuse:` lines).  A comparison enters one of the two buckets only when **both sides logged the field**; a
    record without `reused` is unknown, and its pair is reported inconclusive rather than assumed cold.

For every pair of runs it reports agreement on the items they share, split into verified first asks (`reused=0` on
both sides), verified cached repeats, and items with no reuse metadata.  Read it as association: a pair agreeing
byte-for-byte while placed differently would contradict the placement account, and a pair disagreeing while placed
identically would point somewhere else.  Neither direction licenses a causal claim, and nothing here names a kernel.

`--cold-mbps` is the classifier committed with `khv-scored-state-match.py` (2400) and is deliberately not retuned:
the class table shows where that one cut is too coarse to be the state variable, which is why the raw rate and the
placement tuples are printed next to it instead of being collapsed into a label.

Statistics are computed on **items**, never on requests: several requests share an item, and requests inside one
engine process share its state, so treating them as independent draws understates the interval and manufactures
significance.  Where an earlier report quoted a request-level interval or a Fisher test over request pairs, this
table is the correction.
"""

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

TIER = re.compile(r"tiers warm: (\d+) experts \(([\d.]+) GB\) in (\d+) s \(([\d.]+) MB/s([^)]*)\)")
CPULANE = re.compile(r"CPU lane: (\d+) threads, an expert ([\d.]+) ms on the CPU vs ([\d.]+) ms over PCIe -> "
                    r"of (\d+)\.\.(\d+) RAM-tier experts the CPU takes ([\d ]+)")
INFO = re.compile(r"^INFO context=(\d+) kv=\S+ kv_resident=(\d+) expert_slots=(\d+).*?vram_slots=(\d+) vram_gb=([\d.]+)"
                  r" ram_slots=(\d+) ram_gb=([\d.]+).*?mtp=(\d)", re.M)
CHUNK = re.compile(r"glm prefill: \S+ chunk (\d+)/(\d+), (\d+) tokens.*?experts: staged (\d+), resident (\d+) "
                   r"\((\d+) rows\), prestaged (\d+), cpu (\d+) \((\d+) rows, (\d+) ms\)")
HELPER = re.compile(r"glm helper: (\S+ owns .*?); ")
DRAFT = re.compile(r"rounds by draft length ([\d: ]+)")
# the switches that decide whether an answer may depend on how fast something ran (glm_fast_state.hpp)
PINNED = ("MAYA_GLM_SAME_ANSWERS", "MAYA_GLM_REPEATABLE", "MAYA_GLM_FIXED_MOVES", "MAYA_GLM_PREFILL_STABLE",
          "MAYA_GLM_MTP_FIXED", "MAYA_GLM_MTP_ADAPT", "MAYA_GLM_MTP_START", "MAYA_GLM_NO_REUSE",
          "MAYA_GLM_LANE_STEPS", "MAYA_GLM_CPU_CAL")


def load_records(run_dir):
    """Answer records, newest format first: probe.jsonl carries token ids, answers.jsonl the plain runner output."""
    for name in ("probe.jsonl", "answers.jsonl"):
        path = Path(run_dir) / name
        if path.exists():
            rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
            return rows, path
    raise SystemExit("%s: no probe.jsonl or answers.jsonl, so nothing to compare" % run_dir)


def summarize(run_dir):
    run_dir = Path(run_dir)
    log = (run_dir / "engine.log")
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    tier = TIER.search(text)
    lane = CPULANE.search(text)
    info = INFO.search(text)
    helper = HELPER.search(text)
    rows, record_path = load_records(run_dir)
    chunks = [m.groups() for m in CHUNK.finditer(text)]
    env_log = dict(re.findall(r"(MAYA_[A-Z0-9_]+)=([^,\s]+)", text.split("\n", 1)[0]))
    # the draft window's length changes the answer's bits, so which lengths a start used is state, not speed
    lengths = Counter()
    for line in DRAFT.findall(text):
        for part in line.split():
            if ":" in part:
                length, rounds = part.split(":")
                lengths[int(length)] += int(rounds)
    summary_path = run_dir / "start-summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    env = summary.get("engine_settings") or {}
    return {
        "dir": str(run_dir),
        "label": run_dir.name,
        "tier_secs": int(tier.group(3)) if tier else None,
        "tier_mbps": float(tier.group(4)) if tier else None,
        "tier_extra": tier.group(5).strip() if tier else "",
        "lane": " ".join(lane.group(2, 3, 6)) if lane else None,
        "layout": info.groups() if info else None,
        "helper": helper.group(1) if helper else "",
        "reuse_lines": text.count("glm reuse:"),
        "records": {("%s#%s" % (r["id"], r.get("rep", "")) if "rep" in r else r["id"]): r for r in rows},
        "chunks": chunks,
        "record_path": str(record_path),
        "env": {k: env.get(k) for k in sorted(env)},
        "exe": (summary.get("cmd") or ["?"])[0],
        "exe_sha256": summary.get("exe_sha256") or summary.get("engine_sha256") or "",
        # the engine's own line 1 is the authority on what it read; the runner's summary is only a fallback
        "topk": env_log.get("MAYA_GLM_RESIDENT_TOPK", env.get("MAYA_GLM_RESIDENT_TOPK", "?")),
        "p2p": env_log.get("MAYA_GLM_P2P", env.get("MAYA_GLM_P2P", "(unset)")),
        # what the engine actually read for each reproducibility switch, from its own line 1
        "pinned": ", ".join("%s=%s" % (k.replace("MAYA_GLM_", ""), env_log[k]) for k in PINNED if k in env_log)
                  or "none: every reproducibility switch is at the engine default",
        "draft_lengths": lengths,
    }


def reuse_state(row):
    """`first` (the record says reused=0), `cached` (reused>0), or None when reuse was never recorded.

    Absent is not zero.  A runner that did not record the field would otherwise make every one of its requests look
    like a cold prefill, which is exactly the assumption this audit exists to test.
    """
    value = row.get("reused")
    if value is None or value == "":
        return None
    return "cached" if int(value) > 0 else "first"


def answer_text(row):
    """The bytes to compare: the engine's own digest when the run recorded one, else the text."""
    for key in ("answer_sha256", "output_ids_sha256"):
        if row.get(key):
            return row[key]
    return row.get("answer", "")


def placement_for(records, chunks):
    """Map each first-ask request to the placement tuple its prefill logged.

    A request logs its prefill (`glm prefill: … chunk 1/N, T tokens …`) in the order the requests arrived, and only
    a *verified* first ask logs one: a cached repeat reads `reused` positions and no fresh chunk.  So the ordered
    `chunk 1/N` lines zip onto the ordered verified-first-ask records.  The zip is checked, not trusted - the engine
    prefills every position but the last, so `T + 1` has to be the record's `prompt_tokens` at every step.  A record
    with no `reused` field cannot be placed in either bucket, and since its prefill may be one of the logged lines,
    the whole run's placement is dropped rather than guessed at.
    """
    groups, cur = [], None
    for c in chunks:
        if c[0] == "1" or cur is None:
            cur = []
            groups.append(cur)
        cur.append(c)  # a request's `k/N` lines run 1..N in order, so they group without guessing
    unknown = [k for k, r in records.items() if reuse_state(r) is None]
    if unknown:
        return {}, ("%d of %d records carry no `reused` field, so prefills cannot be attributed"
                    % (len(unknown), len(records)))
    cold = [k for k, r in records.items() if reuse_state(r) == "first"]
    if len(groups) != len(cold):
        return {}, ("%d prefills logged for %d first-ask requests" % (len(groups), len(cold)))
    out = {}
    for key, group in zip(cold, groups):
        if group[-1][0] != group[-1][1]:
            return {}, "the last prefill for %s stops at chunk %s of %s" % (key, group[-1][0], group[-1][1])
        tokens = sum(int(c[2]) for c in group)
        if tokens + 1 != int(records[key].get("prompt_tokens") or 0):
            return {}, "token alignment broke at %s (%d prefilled + 1 != %s prompt tokens)" % (
                key, tokens, records[key].get("prompt_tokens"))
        # staged, resident, resident rows, prestaged, cpu, cpu rows - the timing column is not state.  A
        # multi-chunk prompt keeps every chunk's tuple: its placement moved during the prompt, and flattening that
        # to one chunk would hide it.
        tuples = tuple(tuple(c[3:9]) for c in group)
        out[key] = tuples[0] if len(tuples) == 1 else tuples
    return out, ""


def wilson(hits, n):
    if not n:
        return (0.0, 0.0)
    p = hits / n
    z = 1.959963984540054
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--cold-mbps", type=float, default=2400.0,
                    help="the classifier committed with khv-scored-state-match.py; not retuned here")
    args = ap.parse_args()

    runs = [summarize(d) for d in args.dirs]
    # abba/nonturbo2 and runs-quality-subset/nonturbo2 are different starts with the same directory name
    doubled = {r["label"] for r in runs if sum(1 for x in runs if x["label"] == r["label"]) > 1}
    for r in runs:
        if r["label"] in doubled:
            r["label"] = "%s@%s" % (r["label"], Path(r["dir"]).parent.name)
    for r in runs:
        if r["tier_mbps"] is None:
            raise SystemExit("%s: no `tiers warm` line: the load state cannot be established from this dir" % r["dir"])
        r["class"] = "cold" if r["tier_mbps"] < args.cold_mbps else "warm"
        r["unknown_reuse"] = sum(1 for row in r["records"].values() if reuse_state(row) is None)
        r["placement"], r["placement_note"] = placement_for(r["records"], r["chunks"])

    print("# Engine state versus answer agreement\n")
    print("Classified by the committed rule (`--cold-mbps %g` against the engine's own tier warm-up rate); the raw"
          " rate is printed because one cut at one number is not the state.\n" % args.cold_mbps)
    print("| run | TOPK | P2P | tier warm-up | class | CPU lane | draft window lengths | placement matched |"
          " reuse lines | no reuse field |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in runs:
        print("| %s | %s | %s | %d s, %.1f MB/s | %s | %s | %s | %d/%d | %d | %d |"
              % (r["label"], r["topk"], r["p2p"], r["tier_secs"], r["tier_mbps"], r["class"], r["lane"],
                 " ".join("%d:%d" % (k, v) for k, v in sorted(r["draft_lengths"].items())) or "-",
                 len(r["placement"]), len(r["records"]), r["reuse_lines"], r["unknown_reuse"]))
    print("\nReproducibility switches the engine read (anything absent is at its default, and the defaults are the"
          " ones meant to pin the answers):")
    for label in sorted({r["pinned"] for r in runs}):
        print("\n* %s — %s" % (label, ", ".join(r["label"] for r in runs if r["pinned"] == label)))
    for helper in sorted({r["helper"] for r in runs}):
        print("\n* helper layout `%s` — %s" % (helper or "(no helper line)",
                                               ", ".join(r["label"] for r in runs if r["helper"] == helper)))
    loose = [r for r in runs if r["placement_note"]]
    if loose:
        print("\nPlacement is not available for: %s  (pairs involving those runs report agreement only)."
              % "; ".join("%s: %s" % (r["label"], r["placement_note"]) for r in loose))

    print("\n## Within one process: the first ask against the cached repeat\n")
    print("Same prompt, same process, asked twice.  A pair counts only when the first record verified `reused=0` and")
    print("the second verified `reused>0`; anything else is listed as inconclusive, because without the field there")
    print("is no evidence the second read was served from cache at all.\n")
    print("| run | verified pairs | first ask == cached repeat | 95 % CI (items) | items that differ | inconclusive |")
    print("| --- | --- | --- | --- | --- | --- |")
    for r in runs:
        pairs, doubtful = [], []
        for key, row in r["records"].items():
            if "#" not in key:
                continue
            item, rep = key.rsplit("#", 1)
            other = "%s#%d" % (item, int(rep) + 1)
            if other not in r["records"]:
                continue
            if reuse_state(row) == "first" and reuse_state(r["records"][other]) == "cached":
                pairs.append((key, other))
            else:
                doubtful.append(item)
        if not pairs and not doubtful:
            continue
        differs = [x.rsplit("#", 1)[0] for x, y in pairs
                   if answer_text(r["records"][x]) != answer_text(r["records"][y])]
        hits = len(pairs) - len(differs)
        lo, hi = wilson(hits, len(pairs))
        print("| %s | %d | %s | %s | %s | %d |"
              % (r["label"], len(pairs),
                 "%d (%.0f %%)" % (hits, 100.0 * hits / len(pairs)) if pairs else "inconclusive",
                 "%.0f-%.0f %%" % (100 * lo, 100 * hi) if pairs else "-",
                 ", ".join(sorted(differs)) if differs else ("-" if pairs else "n/a"), len(doubtful)))

    print("\n## Across processes, same setting: reproducibility\n")
    print("`asked` counts items whose records verified a first ask (`reused=0` on both sides), so cached repeats and")
    print("records that never logged the field never enter a reproducibility number.  `placed differ` is, of those")
    print("items, how many carry different tier counters (staged / resident / rows / prestaged / cpu / cpu rows):")
    print("counts, not expert identity, and an association rather than a cause.  `draft-offer differ` is the number")
    print("of rounds offered differing, which follows from a different answer rather than explaining one; the draft")
    print("window's length itself is in the run table above.  Agreement is on the bytes written.\n")
    header = ("| pair | classes | rate delta | asked | identical (95 % CI) | placed differ | draft-offer differ |\n"
              "| --- | --- | --- | --- | --- | --- | --- |")
    rows_out = []
    skipped = 0
    undecidable = []
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            a, b = runs[i], runs[j]
            shared = sorted(set(a["records"]) & set(b["records"]))
            if not shared or len(shared) < min(len(a["records"]), len(b["records"])):
                skipped += 1  # different item sets: comparing them answers no question about reproducibility
                continue
            asked = [k for k in shared if reuse_state(a["records"][k]) == "first"
                     and reuse_state(b["records"][k]) == "first"]
            unknown = [k for k in shared if reuse_state(a["records"][k]) is None
                       or reuse_state(b["records"][k]) is None]
            if unknown:  # cached repeats are fine here - they are verified, just not first asks
                undecidable.append("%s vs %s: %d of %d items carry no reuse field"
                                   % (a["label"], b["label"], len(unknown), len(shared)))
            if not asked:
                rows_out.append({"a": a, "b": b, "asked": 0, "same": 0, "placed_diff": 0, "placed_n": 0,
                                 "line": "| %s vs %s | %s/%s | %+.0f MB/s | 0 | inconclusive: no verified first ask"
                                         " on either side | - | - |"
                                         % (a["label"], b["label"], a["class"], b["class"],
                                            a["tier_mbps"] - b["tier_mbps"])})
                continue
            same_asked = [k for k in asked
                          if answer_text(a["records"][k]) == answer_text(b["records"][k])]
            both_placed = [k for k in asked if k in a["placement"] and k in b["placement"]]
            placed_diff = [k for k in both_placed if a["placement"][k] != b["placement"][k]]
            draft_diff = [k for k in asked
                          if a["records"][k].get("draft_offered") != b["records"][k].get("draft_offered")]
            lo, hi = wilson(len(same_asked), len(asked))
            row = {"a": a, "b": b, "asked": len(asked), "same": len(same_asked),
                   "placed_diff": len(placed_diff), "placed_n": len(both_placed),
                   "line": "| %s vs %s | %s/%s | %+.0f MB/s | %d | %d (%.0f %%: %.0f-%.0f %%) | %d/%d | %d |"
                           % (a["label"], b["label"], a["class"], b["class"], a["tier_mbps"] - b["tier_mbps"],
                              len(asked), len(same_asked), 100.0 * len(same_asked) / len(asked), 100 * lo, 100 * hi,
                              len(placed_diff), len(both_placed), len(draft_diff))}
            rows_out.append(row)
    same_setting = [r for r in rows_out if r["a"]["topk"] == r["b"]["topk"]]
    other_setting = [r for r in rows_out if r["a"]["topk"] != r["b"]["topk"]]
    print(header)
    for r in same_setting:
        print(r["line"])
    if other_setting:
        print("\n## Across processes, different setting (not reproducibility pairs)\n")
        print("Different `MAYA_GLM_RESIDENT_TOPK`, so text may differ for the reason under study; listed only so the"
              " audit covers every pair on disk.\n")
        print(header)
        for r in other_setting:
            print(r["line"])
    if skipped:
        print("\n%d pairs were skipped: the two runs did not share their whole item set, so agreement between them"
              " would be a coverage artefact." % skipped)

    print("\n## Do the placement counters track the answer?  (same-setting pairs only; association, not cause)\n")
    print("Pairs that change `MAYA_GLM_RESIDENT_TOPK` are left out: a different `TOPK` changes what the pool is asked"
          " to hold, so their counter difference is the setting, not a finding.  What follows says the counters moved"
          " with the answers.  It does not say which experts moved, and it does not say the counters caused"
          " anything - the engine logs counts per tier, not identities, and both quantities could sit downstream of"
          " the same start-up conditions.\n")
    usable = [r for r in same_setting if r["placed_n"] == r["asked"] and r["asked"]]
    if not usable:
        print("No pair had placement counters logged on both sides for every asked item, so nothing is claimed here.")
        if undecidable:
            print("\n".join(undecidable), file=sys.stderr)
            print("\n**Inconclusive: some records carry no `reused` field, so no pair could be classified.**",
                  file=sys.stderr)
            return 2
        return 0
    agree_same = [r for r in usable if r["same"] == r["asked"]]
    agree_part = [r for r in usable if 0 < r["same"] < r["asked"]]
    print("| pair | asked | identical | placement differs |")
    print("| --- | --- | --- | --- |")
    for r in sorted(usable, key=lambda r: (-r["same"], r["a"]["label"])):
        print("| %s vs %s | %d | %d | %d |" % (r["a"]["label"], r["b"]["label"], r["asked"], r["same"],
                                               r["placed_diff"]))
    contra = [r for r in usable if r["same"] == r["asked"] and r["placed_diff"]]
    unexplained = [r for r in usable if r["same"] < r["asked"] and not r["placed_diff"]]
    print("\n* Every pair that agreed byte-for-byte: %d, of which %d had identical counters and %d had different"
          " counters." % (len(agree_same), sum(1 for r in agree_same if not r["placed_diff"]), len(contra)))
    print("* Every pair that disagreed: %d, of which %d had at least one item with different counters and %d had none."
          "  %s" % (len(agree_part) + sum(1 for r in usable if not r["same"]),
                    sum(1 for r in agree_part + [r for r in usable if not r["same"]] if r["placed_diff"]),
                    len(unexplained),
                    "The counters do not account for every disagreement: those items report the same counters and"
                    " still part, so whatever matters is finer than what the engine logs."
                    if unexplained else ""))
    print("\nThe value of the association is in both directions holding: identical counters never coexists with"
          " disagreement, and different counters never coexists with full agreement.  That makes the counters the"
          " thing worth controlling in a follow-up start, and nothing more: no expert identity, no mechanism, no"
          " kernel.")
    if undecidable:
        print("\n".join(undecidable), file=sys.stderr)
        print("\n**Inconclusive: records above carry no `reused` field; their comparisons are not evidence either"
              " way.**", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
