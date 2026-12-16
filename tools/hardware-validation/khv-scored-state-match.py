#!/usr/bin/env python3
"""How much of "the engine is not reproducible" is the load state, and does that state move correctness?

    ./khv-scored-state-match.py --corpus bench-corpus \
        --runs turbo=runs/abba/turbo1,turbo=runs/abba/turbo4,nonturbo=runs/abba/nonturbo2,nonturbo=runs/abba/nonturbo3

Two things get confused whenever two starts of one setting disagree.  One is *which* trajectory the process landed
in, which the engine records at load: warming the expert tiers off a cold page cache runs at roughly half the rate of
a warm one (`tiers warm: … in 58 s (1538.6 MB/s …)`).  The other is whether the model answered differently because
of the setting under test.  This tool puts the tier rate next to each start's score, then pairs the starts on state
before it reports an arm difference, so a cold-versus-warm pair is visible as what it is.

Verdicts come from the frozen scorer (`khv-scored-score.py`) through `khv-scored-report.py`'s loader: the same corpus
manifest check, the same rules version, nothing re-run.  McNemar is the exact two-sided binomial on the discordant
pairs, never a chi-square.

Mixed-state pairs are flagged: their difference is a mixture of the setting and the state and no arithmetic
separates them.

**A class is not a state.**  Two Quality-subset starts warmed at 2327 and 1440 MB/s, so both are "cold" under the
rule below, and they still differ on 18 of 40 answers.  The tier rate sorts *page-cache pressure*; what tracks the
answers is expert placement — `khv-state-audit.py` compares the load-time helper partition and the per-request
staged/resident/cpu counts, and over the pairs on disk it separates reproducing from diverging in both directions.
Use this tool to see whether an arm comparison is confounded by load state; use the audit to ask whether two starts
were in the same state at all.
"""

import argparse
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TIER = re.compile(r"tiers warm: .*?in (\d+) s \(([\d.]+) MB/s")


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tier_state(log_path):
    """(seconds, MB/s) the engine reported warming its expert tiers, or None if the log is not there."""
    try:
        text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    found = TIER.findall(text)
    if not found:
        return None
    secs, rate = found[-1]
    return int(secs), float(rate)


def mcnemar(x, y):
    """Exact two-sided McNemar on two {item: verdict} maps: (arm-x only passes, arm-y only passes, p)."""
    b = sum(1 for i in x if x[i] == "pass" and y[i] != "pass")
    c = sum(1 for i in x if x[i] != "pass" and y[i] == "pass")
    n = b + c
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / (2 ** n)) if n else 1.0
    return b, c, p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--runs", required=True, help="arm=dir entries, e.g. turbo=A,turbo=B,nonturbo=C,nonturbo=D")
    ap.add_argument("--cold-mbps", type=float, default=2400.0,
                    help="a tier warm-up slower than this counts as a cold page cache (warm runs land near 2950)")
    args = ap.parse_args()

    rep = module("khv_scored_report_for_state", "khv-scored-report.py")
    scorer = module("khv_scored_score_for_state", "khv-scored-score.py")
    _items, answers, manifest = rep.check_corpus(args.corpus)
    corpus = Path(args.corpus)
    items = {}
    for row in (json.loads(l) for l in (corpus / manifest["items_file"]).read_text(encoding="utf-8").splitlines()
                if l.strip()):
        items[row["id"]] = row
    for item_id, row in items.items():
        row["_answer"] = answers[item_id]
    runs = rep.load_runs(args.runs, items, scorer)

    starts = []
    for arm in sorted(runs):
        for index in sorted(runs[arm]):
            verdicts, summary, run_dir = runs[arm][index]
            state = tier_state(Path(run_dir) / "engine.log")
            v = {i: r["verdict"] for i, r in verdicts.items()}
            passed = sum(1 for x in v.values() if x == "pass")
            starts.append({"arm": arm, "index": index, "dir": str(run_dir), "verdicts": v, "pass": passed,
                           "n": len(v), "secs": state[0] if state else None, "mbps": state[1] if state else None,
                           "state": (None if state is None else ("cold" if state[1] < args.cold_mbps else "warm"))})
    missing = [s["dir"] for s in starts if s["state"] is None]
    if missing:
        raise SystemExit("no `tiers warm` line in these engine logs, so state cannot be established: %s"
                         % ", ".join(missing))

    print("# Load state versus correctness\n")
    print("corpus manifest `%s…`, %d items, scored by the frozen scorer; nothing re-run.\n"
          % (manifest["manifest_sha256"][:16], starts[0]["n"]))
    print("| start | state | tier warm-up | accuracy |")
    print("| --- | --- | --- | --- |")
    for s in sorted(starts, key=lambda s: (s["arm"], s["index"])):
        print("| %s%d `%s` | %s | %d s, %.0f MB/s | %d/%d = %.1f %% |"
              % (s["arm"], s["index"], Path(s["dir"]).name, s["state"], s["secs"], s["mbps"], s["pass"], s["n"],
                 100.0 * s["pass"] / s["n"]))
    print("\nPairings are on the item: `b` passes only in the first start, `c` only in the second; exact two-sided"
          " binomial on b+c.\n")
    print("| pair | states | b | c | p | reading |")
    print("| --- | --- | --- | --- | --- | --- |")
    for i in range(len(starts)):
        for j in range(i + 1, len(starts)):
            a, b_ = starts[i], starts[j]
            b, c, p = mcnemar(a["verdicts"], b_["verdicts"])
            same = a["state"] == b_["state"]
            if a["arm"] == b_["arm"]:
                what = "%s versus itself: reproducibility" % a["arm"]
            elif same:
                what = ("same class at %d vs %d MB/s — check placement with khv-state-audit.py before calling it the"
                        " same state" % (a["mbps"], b_["mbps"]))
            else:
                what = "setting and class mixed: not separable here"
            print("| %s%d vs %s%d | %s/%s | %d | %d | %.4f | %s |"
                  % (a["arm"], a["index"], b_["arm"], b_["index"], a["state"], b_["state"], b, c, p, what))
    matched = [(a, b_) for i, a in enumerate(starts) for b_ in starts[i + 1:]
               if a["arm"] != b_["arm"] and a["state"] == b_["state"]]
    if not matched:
        print("\n**No state-matched arm pair exists in these runs**: every Turbo/non-Turbo comparison here also"
              " changes the load state, so its difference cannot be read as a setting effect.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
