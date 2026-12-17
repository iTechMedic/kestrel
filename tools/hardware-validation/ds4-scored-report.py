#!/usr/bin/env python3
"""Compare two 1214 routes over the frozen corpus: named arms, three primary starts each, everything else separate.

`khv-scored-report.py` answers a different question: it insists the arms are named `turbo` and `nonturbo` and that
there are exactly two starts of each (`khv-scored-report.py:461-465`), because that experiment varied one environment
setting of one model.  This comparison's arms are *packs* of one model - the Maya-XS GGUF against the EXL3 2.9 bpw -
each route run three times to see whether a route repeats at all, with any fourth start a diagnostic rather than a
fourth vote.  The GLM report is not edited to allow that: its digest is pinned in `bench-corpus/manifest.json`, and
`--runs gguf-xs=…` on it still stops with its own message, which the regression test in `test-ds4-scored.py` keeps true.

    python3 ds4-scored-report.py --corpus bench-subset-40 \
        --runs gguf-xs=p1/gguf-xs-1,gguf-xs=p1/gguf-xs-2,gguf-xs=p1/gguf-xs-3,\
exl3-29=p1/exl3-29-1,exl3-29=p1/exl3-29-2,exl3-29=p1/exl3-29-3 \
        --out comparison.md

Every verdict here is recomputed from the frozen scorer over the answers as collected (`--no-sandbox` grades the
coding items by exec, for a CPU box; on the rig the sandbox is used, and the report says which).  The statistics -
Wilson intervals, exact McNemar, the bootstrap interval on the risk difference, the merge that calls an item unstable
when its own arm disagrees with itself - are imported from the frozen report module, so both experiments score one way.

This is a **route-level** comparison.  The two arms differ in things a per-token comparison would need held constant,
and the report prints those differences from the record instead of pretending: each pack renders the prompt through
its own chat template and tokenizer, `--pack` differs, the expert placement and the late reserve are decided per pack,
and the decode paths are different code (EXL3 kernels reading mmap'd experts against the GGUF layout).  What is
compared is what a user of the route gets: whether the answer passes the item's checker, and what answering cost.
"""

import argparse
import hashlib
import importlib.util
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN_REPORT = HERE / "khv-scored-report.py"
FROZEN_SCORER = HERE / "khv-scored-score.py"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# the frozen report module supplies the statistics and the merge rule; this file supplies the named arms, the memory
# and latency tables, and the route-level reading.  Importing it is not editing it: its digest stays as frozen.
cmp_module = load_module("khv_scored_report", FROZEN_REPORT)


def unsandboxed_runner():
    """Grade coding answers by exec, in this process: `--no-sandbox`, for a machine that cannot build the sandbox.

    On the rig this is not used, and the report records which grader produced its numbers, because exec and the
    sandbox can disagree about an answer that touches the filesystem or the clock.
    """
    import contextlib
    import io

    def run(program, timeout_s=30):
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(program, "<answer>", "exec"), {})                      # noqa: S102 - see the docstring
            return {"returncode": 0, "stdout": buf.getvalue(), "stderr": "", "timed_out": False}
        except BaseException as e:
            return {"returncode": 1, "stdout": buf.getvalue(), "stderr": "%s: %s" % (type(e).__name__, e),
                    "timed_out": False}

    return run


# ------------------------------------------------------------------ the evidence
def load_corpus(corpus_dir):
    """The frozen corpus (through the subset-aware loader), as {id: item} with its answer folded in.

    The loader prints what it proved about the corpus's lineage; those notes are returned and carried into the
    report, so a reader can see what the digest chain did and did not cover.
    """
    tool = load_module("ds4_scored_corpus", HERE / "ds4-scored-corpus.py")
    items, answers, manifest, notes = tool.load_corpus(corpus_dir)
    by_id = {}
    for row in items:
        by_id[row["id"]] = {**row, "_answer": answers[row["id"]]}
    return by_id, manifest, notes


def load_runs(spec, items, scorer, run=None, expect_starts=3, rules_version=None):
    """runs[arm][start_index] = (per-item verdicts, start summary, directory), with primaries and diagnostics split.

    Refused: a directory with answers but no start-summary (nothing says which engine answered), a start_index given
    twice, an answer id outside the frozen corpus, a `--runs` arm label that disagrees with what the start recorded
    about itself, and two corpora in one comparison.  Graded here, from the answer text: what is stored is evidence,
    what is reported is a verdict.
    """
    runs = {}
    for chunk in spec.split(","):
        arm, _, directory = chunk.partition("=")
        if not directory:
            raise SystemExit("--runs wants arm=directory entries, got %r" % chunk)
        if arm != arm.strip() or not arm:
            raise SystemExit("arm name %r is not usable" % arm)
        path = Path(directory).expanduser()
        answers_path = path / "answers.jsonl"
        summary_path = path / "start-summary.json"
        if not answers_path.exists():
            raise SystemExit("%s has no answers.jsonl" % path)
        if not summary_path.exists():
            raise SystemExit("%s has answers.jsonl but no start-summary.json: nothing here says which engine answered"
                             % path)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        index = summary.get("start_index")
        if index is None:
            raise SystemExit("%s's start-summary.json records no start_index" % path)
        if summary.get("arm") != arm:
            raise SystemExit("%s recorded itself as arm %r, --runs files it under %r"
                             % (path, summary.get("arm"), arm))
        slot = runs.setdefault(arm, {})
        if index in slot:
            raise SystemExit("start %s/%s is given twice (%s and %s): the second would quietly replace the first"
                             % (arm, index, slot[index][2], path))
        per_item = {}
        for rec in (json.loads(l) for l in answers_path.read_text(encoding="utf-8").splitlines() if l.strip()):
            item = items.get(rec["id"])
            if item is None:
                raise SystemExit("%s answered %s, which is not in the frozen corpus" % (path, rec["id"]))
            verdict = scorer.score(item, rec["answer"], run=run, rules_version=rules_version or scorer.RULES_VERSION)
            per_item[rec["id"]] = {**verdict, "answer": rec["answer"], "speed": rec, "dir": str(path)}
        slot[index] = (per_item, summary, path)
    corpora = sorted({s.get("corpus_manifest") or "unrecorded" for slot in runs.values() for _, s, _ in slot.values()})
    if len(corpora) > 1:
        raise SystemExit("these starts answered against different corpora (%s): the pairs would not be pairs"
                         % ", ".join(c[:16] for c in corpora))
    primary, diagnostic = {}, {}
    for arm, slot in runs.items():
        ordered = sorted(slot)
        primary[arm] = {k: slot[k] for k in ordered[:expect_starts]}
        diagnostic[arm] = {k: slot[k] for k in ordered[expect_starts:]}
    return runs, primary, diagnostic


# ------------------------------------------------------------------ the numbers
def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def smoke_check(expect, row):
    """(passed, why) for one functional prompt against its recorded answer.

    The pass mark is the sidecar's, copied beside the evidence by the runner, so the standard is re-openable after the
    fact and was not set by whichever tool prints the table.  A missing expectation is not a pass: it is `None`, which
    renders as `?`, because "nobody recorded what this had to show" is not the same as "it showed it".
    """
    if not row.get("ok", True):
        return False, str(row.get("error") or "the request did not complete")
    if expect is None:
        return None, "no sidecar beside this start: nothing was asked to be shown"
    answer = row.get("answer") or ""
    for rule in expect:
        kind = rule.get("kind")
        if kind == "tool_calls":
            if int(row.get("tool_calls") or 0) < int(rule["min"]):
                return False, "%d tool call(s), wanted %s" % (int(row.get("tool_calls") or 0), rule["min"])
        elif kind == "contains_any":
            if not any(needle.lower() in answer.lower() for needle in rule["any"]):
                return False, "no %s in the answer" % "/".join(rule["any"])
        elif kind == "min_chars":
            if len(answer.strip()) < int(rule["min"]):
                return False, "%d characters, wanted %s" % (len(answer.strip()), rule["min"])
        elif kind == "reasoning":
            if not int(row.get("reasoning_chars") or 0):
                return False, "no reasoning block: thinking did not turn on"
        else:
            return False, "unknown expectation %r" % kind
    return True, "cut at its token cap" if row.get("truncated") else "shown"


def smoke_of(slot):
    """This arm's functional prompts, start by start, with the sidecar identity that graded them.

    Every primary start is read, not one: a capability that answers in two starts of three is the finding, and
    averaging it away would be a kindness to nobody.
    """
    checks, sidecars, version = {}, set(), None
    for index, (_per_item, _summary, path) in sorted(slot.items()):
        directory = Path(path)
        rows_path = directory / "smoke.jsonl"
        if not rows_path.exists():
            continue
        sidecar_path = directory / "smoke-sidecar.json"
        if sidecar_path.exists():
            sidecars.add(hashlib.sha256(sidecar_path.read_bytes()).hexdigest())
            spec = json.loads(sidecar_path.read_text(encoding="utf-8"))
            version = version or spec.get("version")
            expect = {row["name"]: row.get("expect") for row in spec.get("prompts", [])}
            asks = {row["name"]: row.get("asks", "") for row in spec.get("prompts", [])}
        else:
            expect, asks = {}, {}
        for row in read_jsonl(rows_path):
            name = row.get("name") or "?"
            passed, why = smoke_check(expect.get(name), row)
            checks.setdefault(name, []).append({"start": index, "passed": passed, "why": why,
                                                "tool_calls": int(row.get("tool_calls") or 0),
                                                "produced": int(row.get("produced") or 0), "asks": asks.get(name, "")})
    return {"checks": checks, "sidecars": sorted(sidecars), "version": version}


def median(values, digits=2):
    return round(statistics.median(values), digits) if values else None


def per_start_verdicts(slot):
    """{start_index: {item_id: verdict}} - the raw material for the restart-consistency table."""
    return {index: {item_id: rec["verdict"] for item_id, rec in per_item.items()}
            for index, (per_item, _summary, _path) in sorted(slot.items())}


def agreement(per_start):
    """How many items every start of this arm answered the same way, and which ones it could not repeat."""
    all_ids = sorted({i for verdicts in per_start.values() for i in verdicts})
    same, differs = 0, []
    for item_id in all_ids:
        verdicts = [per_start[s].get(item_id) for s in sorted(per_start)]
        if len(set(verdicts)) == 1:
            same += 1
        else:
            differs.append((item_id, verdicts))
    return {"items": len(all_ids), "agreed": same, "differs": differs,
            "answer_agreement": (same / len(all_ids)) if all_ids else None}


def speed(slot):
    """Route performance from the engine's own per-request figures, plus the client's time-to-first-token.

    Prefill is counted on the tokens actually read (`prompt_n`, which excludes what the conversation cache held): a
    fresh conversation per item means that is nearly all of them.  A figure no arm reported is printed as `n/a`,
    never as 0 - a front end that does not stream has no first-token timestamp, and that is a fact about the
    instrument, not a latency of zero.
    """
    decode, prefill, ttft, wall, tokens, truncated, caps = [], [], [], [], 0, 0, 0
    finish = {}
    drafts_on = drafts_acc = 0
    streams = asked = 0
    for _index, (per_item, _summary, _path) in sorted(slot.items()):
        for rec in per_item.values():
            s = rec["speed"]
            asked += 1
            streams += 1 if s.get("ttft_s") is not None else 0
            timings = s.get("timings") or {}
            if timings.get("predicted_per_second") is not None:
                decode.append(float(timings["predicted_per_second"]))
            elif s.get("decode_ms"):
                decode.append(s["produced"] / float(s["decode_ms"]) * 1000.0)
            if timings.get("prompt_per_second") is not None:
                prefill.append(float(timings["prompt_per_second"]))
            elif s.get("prompt_ms") and s.get("prompt_tokens"):
                prefill.append(s["prompt_tokens"] / float(s["prompt_ms"]) * 1000.0)
            if s.get("ttft_s") is not None:
                ttft.append(float(s["ttft_s"]))
            wall.append(float(s.get("wall_s") or 0.0))
            tokens += int(s.get("produced") or 0)
            truncated += 1 if s.get("truncated") else 0
            caps += int(s.get("max_tokens") or 0)
            finish[s.get("finish") or "-"] = finish.get(s.get("finish") or "-", 0) + 1
            drafts_on += int(timings.get("draft_n") or 0)
            drafts_acc += int(timings.get("draft_n_accepted") or 0)
    ordered = [start for _index, start in sorted(slot.items())]
    peaks = [summary.get("peaks") or {} for _per_item, summary, _path in ordered]
    loads = [summary.get("load_s") if summary.get("load_s") is not None else summary.get("ready_s")
             for _per_item, summary, _path in ordered]
    gtt = [v for p in peaks for k, v in p.items() if k.endswith("gtt_gib") and isinstance(v, (int, float))]

    def worst(key, mode):
        values = [p[key] for p in peaks if isinstance(p.get(key), (int, float))]
        return (min(values) if mode == "min" else max(values)) if values else None

    return {"asked": asked, "streamed": streams, "decode_tps": median(decode), "prefill_tps": median(prefill, 1),
            "ttft_med": median(ttft, 3), "ttft_max": round(max(ttft), 3) if ttft else None,
            "median_item_s": median(wall), "sum_item_s": round(sum(wall), 1), "tokens": tokens, "token_cap": caps,
            "truncated": truncated, "finish": finish,
            "draft_accept": (drafts_acc / drafts_on) if drafts_on else None,
            "load_s": loads, "engine_rss_gib": worst("engine_rss_gib", "max"),
            "memavailable_floor_gib": worst("memavailable_gib", "min"), "gtt_peak_gib": max(gtt) if gtt else None,
            "gpureclaim_peak_gib": worst("gpureclaim_gib", "max"),
            "vram_free_floor_mib": {k: worst(k, "min") for k in sorted({k for p in peaks for k in p
                                                                        if k.endswith("vram_free_mib")})}}


def arg_diff(summaries):
    """Every engine argument in which the arms differ, read off what actually ran.  The honest form of "matched
    configuration": not a claim that the two command lines are the same, and a list of the places where they are not."""
    flags = {}
    for arm, summary in summaries.items():
        args = list(summary.get("engine_args") or [])
        i = 0
        while i < len(args):
            if args[i].startswith("--"):
                value = args[i + 1] if i + 1 < len(args) and not args[i + 1].startswith("--") else True
                flags.setdefault(args[i], {})[arm] = value
                i += 2 if value is not True else 1
            else:
                i += 1
    return {flag: values for flag, values in sorted(flags.items()) if len({str(v) for v in values.values()}) > 1}


def env_diff(summaries):
    declared = {}
    for arm, summary in summaries.items():
        for key, value in (summary.get("declared_env") or {}).items():
            declared.setdefault(key, {})[arm] = value
    return {k: v for k, v in sorted(declared.items()) if len({str(x) for x in v.values()}) > 1}


# ------------------------------------------------------------------ the report
def fmt(value, pattern="%.2f", dash="n/a"):
    return (pattern % value) if isinstance(value, (int, float)) else dash


def render(items, manifest, cmp_, acc, mix, spd, agree, primary, diagnostic, notes, grading, args):
    a, b = cmp_["arms"]
    summaries = {arm: primary[arm][sorted(primary[arm])[0]][1] for arm in (a, b)}
    answers = {item_id: row["_answer"] for item_id, row in items.items()}
    cards = sorted({card for arm in (a, b) for card in spd[arm]["vram_free_floor_mib"]})
    out = []
    out.append("# The 1214 routes, scored: %s against %s\n" % (a, b))
    out.append("Corpus `%s` (%s, `%s…`, %d items), graded by `khv-scored-score.py` rules v%s over the answers as "
               "collected, using %s.  Primary comparison: %s start(s) per arm; the merge calls an item pass only when "
               "every primary start of that arm passed it.\n"
               % (Path(args.corpus).name, manifest["version"], manifest["manifest_sha256"][:16], manifest["items"],
                  grading[1], grading[0], args.expect_starts))
    for note in notes:
        out.append("> %s\n" % note)
    if grading[2]:
        out.append("> **Coding answers were graded by exec, not in the sandbox.** On a rig, grade in the sandbox: an "
                   "answer that writes a file or reads the clock can pass here and fail there.\n")

    out.append("## Accuracy (per item, merged over the arm's own primary starts)\n")
    out.append("| scope | %s | %s |" % (a, b))
    out.append("| --- | --- | --- |")
    order = sorted({row["category"] for row in items.values()})
    for cat in order + ["overall"]:
        ra, rb = acc[a].get(cat, {"asked": 0, "passed": 0, "p": 0, "lo": 0, "hi": 0}), \
            acc[b].get(cat, {"asked": 0, "passed": 0, "p": 0, "lo": 0, "hi": 0})
        if ra["asked"] == 0 and rb["asked"] == 0:
            continue
        out.append("| %s | %d/%d = %.1f %% [%.1f, %.1f] | %d/%d = %.1f %% [%.1f, %.1f] |"
                   % (cat, ra["passed"], ra["asked"], 100 * ra["p"], 100 * ra["lo"], 100 * ra["hi"],
                      rb["passed"], rb["asked"], 100 * rb["p"], 100 * rb["lo"], 100 * rb["hi"]))
    out.append("\nCoding pass@1 (every hidden test passing, all-or-nothing): %s %s, %s %s.\n"
               % (a, cmp_module.pass_at_1(cmp_, a, items, answers),
                  b, cmp_module.pass_at_1(cmp_, b, items, answers)))

    out.append("## Paired comparison (the item is the unit, primary starts only)\n")
    out.append("```")
    out.append("n (items scored in both arms)      %d" % cmp_["n"])
    out.append("b  %s passes, %s fails   %d" % (a, b, len(cmp_["a_only"])))
    out.append("c  %s passes, %s fails   %d" % (b, a, len(cmp_["b_only"])))
    out.append("McNemar exact two-sided p = %.4f" % cmp_["p"])
    out.append("odds ratio (b+0.5)/(c+0.5) = %.2f  [%.2f, %.2f]"
               % ((len(cmp_["a_only"]) + 0.5) / (len(cmp_["b_only"]) + 0.5), *cmp_["or_ci"]))
    out.append("risk difference (b-c)/n     = %+.4f  [%.4f, %.4f]  (%d bootstrap resamples, seed %d)"
               % (cmp_["rd"], cmp_["rd_ci"][0], cmp_["rd_ci"][1], cmp_module.BOOTSTRAP, cmp_module.SEED))
    out.append("```")
    out.append("\n%s\n" % cmp_module.verdict_sentence(cmp_))

    out.append("## Route-level performance (the engine's own figures; never mixed into accuracy)\n")
    out.append("| arm | load s | TTFT med s | TTFT max s | prefill tok/s | decode tok/s | median item s | "
               "sum item s | tokens / cap | truncated | draft acceptance |")
    out.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for arm in (a, b):
        s = spd[arm]
        loads = [v for v in s["load_s"] if v is not None]
        out.append("| %s | %s | %s | %s | %s | %s | %s | %s | %d / %d | %d | %s |"
                   % (arm, fmt(median(loads, 1), "%.1f"), fmt(s["ttft_med"], "%.3f"), fmt(s["ttft_max"], "%.3f"),
                      fmt(s["prefill_tps"], "%.1f"), fmt(s["decode_tps"], "%.2f"), fmt(s["median_item_s"]),
                      fmt(s["sum_item_s"], "%.0f"), s["tokens"], s["token_cap"], s["truncated"],
                      ("%.3f" % s["draft_accept"]) if s["draft_accept"] is not None else "n/a"))
    streamed = ", ".join("%s %d/%d" % (arm, spd[arm]["streamed"], spd[arm]["asked"]) for arm in (a, b))
    out.append("\nFirst-token timestamps came from streamed responses on %s item(s). Finish reasons: %s.\n"
               % (streamed, "; ".join("%s %s" % (arm, dict(sorted(spd[arm]["finish"].items()))) for arm in (a, b))))
    if any(spd[arm]["truncated"] for arm in (a, b)):
        out.append("Truncated answers (generation hit the item's token cap) are counted, not silently scored: %s.\n"
                   % "; ".join("%s %d" % (arm, spd[arm]["truncated"]) for arm in (a, b)))

    out.append("## Memory, per start (from this start's own sampler; the reserve is a floor, not a peak)\n")
    out.append("| arm | start | engine RSS max GiB | MemAvailable floor GiB | GTT peak GiB | GPUReclaim peak GiB |%s |"
               % "".join(" least free VRAM MiB (%s) |" % card for card in cards))
    out.append("| --- | --- | --- | --- | --- | --- |%s" % "".join(" --- |" for _c in cards))
    for arm in (a, b):
        for index, (_per_item, summary, _path) in sorted(primary[arm].items()):
            peaks = summary.get("peaks") or {}
            gtt = [v for k, v in peaks.items() if k.endswith("gtt_gib") and isinstance(v, (int, float))]
            out.append("| %s | %s | %s | %s | %s | %s |%s"
                       % (arm, index, fmt(peaks.get("engine_rss_gib")), fmt(peaks.get("memavailable_gib")),
                          fmt(max(gtt) if gtt else None), fmt(peaks.get("gpureclaim_gib")),
                          "".join(" %s |" % fmt(peaks.get(c)) for c in cards)))

    smokes = {arm: smoke_of(primary[arm]) for arm in (a, b)}
    if any(smoke["checks"] for smoke in smokes.values()):
        asks = {name: rows[0]["asks"] for name, rows in sorted(smokes[a]["checks"].items()) if rows and rows[0]["asks"]}
        asks.update({name: rows[0]["asks"] for name, rows in sorted(smokes[b]["checks"].items())
                     if rows and rows[0]["asks"]})
        sidecars = sorted(set(smokes[a]["sidecars"]) | set(smokes[b]["sidecars"]))
        version = next((smoke["version"] for smoke in (smokes[a], smokes[b]) if smoke["version"]), "unversioned")
        named = "`%s` (`%s…`)" % (version, sidecars[0][:16]) if sidecars else "no sidecar was recorded beside them"
        out.append("## Functional checks (not graded): the seven Phase 2 prompts, after each arm's items\n")
        out.append("Asked in every primary start of both arms through the same request path as the scored items, and "
                   "kept out of the accuracy figures above. The pass mark is each start's own copy of sidecar %s, so "
                   "it can be re-opened beside the answer it judged.\n" % named)
        if len(sidecars) > 1:
            out.append("> **The starts were graded against sidecars that differ.** The pass marks below are not the "
                       "same test; find which start carried which copy before reading this table.\n")
        out.append("| check | what it has to show | %s | %s |" % (a, b))
        out.append("| --- | --- | --- | --- |")
        for name in sorted(set(smokes[a]["checks"]) | set(smokes[b]["checks"])):
            cells = []
            for arm in (a, b):
                rows = smokes[arm]["checks"].get(name)
                if not rows:
                    cells.append("not asked")
                    continue
                passed = [row for row in rows if row["passed"] is True]
                unknown = [row for row in rows if row["passed"] is None]
                mark = "✓" if len(passed) == len(rows) else ("?" if unknown and not passed else "✗")
                cells.append("%s %d/%d" % (mark, len(passed), len(rows)))
                failures = [row for row in rows if row["passed"] is not True]
                if failures:
                    cells[-1] += " (%s)" % "; ".join("start %s: %s" % (row["start"], row["why"])
                                                     for row in failures[:2])
            out.append("| `%s` | %s | %s | %s |" % (name, asks.get(name, "-"), cells[0], cells[1]))
        out.append("")
        notes = []
        for arm in (a, b):
            for name, rows in sorted(smokes[arm]["checks"].items()):
                for row in rows:
                    if row["passed"] is not True:
                        notes.append("- **%s start %s, `%s`**: %s (answer %d tokens, %d tool call(s))"
                                     % (arm, row["start"], name, row["why"], row["produced"], row["tool_calls"]))
        if notes:
            out.append("What came back where a check did not pass:\n")
            out.extend(notes[:24])
            out.append("")

    out.append("## Does the route repeat itself? (primary starts, item by item)\n")
    out.append("| arm | items | answered the same way | items it could not repeat |")
    out.append("| --- | --- | --- | --- |")
    for arm in (a, b):
        g = agree[arm]
        out.append("| %s | %d | %d (%.0f %%) | %s |"
                   % (arm, g["items"], g["agreed"], 100 * (g["answer_agreement"] or 0),
                      ", ".join("%s %s" % (i, v) for i, v in g["differs"][:8]) if g["differs"] else "none"))
    out.append("\nAn item whose own arm disagreed with itself is counted as a failure for both the merged accuracy "
               "and this table: that is the same rule `khv-scored-report.py` applies, and here it is the number the "
               "EXL3 route has to answer for.\n")

    out.append("## Verdict mix, all evaluations (a dead engine is not a wrong answer)\n")
    out.append("| arm | pass | fail | malformed | timeout | infra |")
    out.append("| --- | --- | --- | --- | --- | --- |")
    for arm in (a, b):
        m = mix[arm]
        out.append("| %s | %d | %d | %d | %d | %d |" % (arm, m["pass"], m["fail"], m["malformed"], m["timeout"],
                                                        m["infra"]))

    out.append("## What differs between the arms, read off what ran\n")
    out.append("| engine argument | %s | %s |" % (a, b))
    out.append("| --- | --- | --- |")
    for flag, values in sorted(arg_diff(summaries).items()):
        out.append("| `%s` | %s | %s |" % (flag, values.get(a, "unset"), values.get(b, "unset")))
    moved = env_diff(summaries)
    out.append("\nSettings the two arms were told differently: %s.  Each arm's prompt was rendered by its own pack's "
               "chat template and tokenizer, and its expert placement, late reserve and lane choice are decided per "
               "pack at load, so these two routes differ in their execution path by construction: the honest reading "
               "is route-level, and no per-token identity between the arms is expected or claimed.\n"
               % (", ".join("`%s` %s" % (k, dict(v)) for k, v in moved.items()) or "none"))
    for arm in (a, b):
        for index, (_per_item, summary, path) in sorted(primary[arm].items()):
            ident = summary.get("identity") or {}
            out.append("- **%s start %s** (`%s`): engine `%s` `%s`, ready %s s, total %s s, corpus `%s…`, %s, "
                       "%d answers%s"
                       % (arm, index, Path(path).name, ident.get("exe", "unidentified"),
                          str(ident.get("sha256", ""))[:16], summary.get("ready_s", summary.get("load_s")),
                          summary.get("total_s"), str(summary.get("corpus_manifest"))[:16],
                          summary.get("role", "unrecorded"), summary.get("answered", 0),
                          " - **stopped early: %s**" % summary["stop_reason"] if summary.get("stop_reason") else ""))
            if summary.get("pack_modified"):
                out.append("  - **the installed pack changed during this start** (%s): this start's answers are not "
                           "usable as evidence about a fixed pack." % ", ".join(
                               sorted(set(summary.get("pack_changed") or {}) |
                                      set(summary.get("pack_added") or {}) |
                                      set(summary.get("pack_removed") or {}))[:6]))
            mutable = summary.get("mutable_state") or {}
            if mutable:
                out.append("  - mutable state: %s" % "; ".join("%s %s%s" % (name, entry.get("mode"),
                                                                            " (in pack)" if entry.get("in_pack")
                                                                            else " (absent)")
                                                                for name, entry in sorted(mutable.items())))
            out.append("")

    out.append("## Where the arms disagree\n")
    if not (cmp_["a_only"] or cmp_["b_only"]):
        out.append("No item was passed by one arm and failed by the other.\n")
    for label, ids in (("%s only" % a, cmp_["a_only"]), ("%s only" % b, cmp_["b_only"])):
        for item_id in ids:
            item = items[item_id]
            out.append("### %s - %s (%s)\n" % (item_id, label, item["category"]))
            out.append("> %s\n" % item["prompt"].replace("\n", " ")[:400])
            for arm in (a, b):
                recs = [primary[arm][k][0].get(item_id) for k in sorted(primary[arm])]
                first = next((r for r in recs if r), {})
                merged = cmp_["per_setting"][arm]["merged"].get(item_id, {})
                reason = first.get("reason") or merged.get("reason")
                vector = ",".join((r or {}).get("verdict", "missing") for r in recs)
                out.append("- **%s** [%s]: %s%s\n%s\n" % (arm, vector, first.get("verdict", merged.get("verdict")),
                                                          " (%s)" % reason if reason else "",
                                                          cmp_module.fence(first.get("answer", ""))))

    diag_count = sum(len(slot) for slot in diagnostic.values())
    out.append("## Diagnostic starts (kept out of the paired test)\n")
    if not diag_count:
        out.append("None: every start of both arms is in the primary set.\n")
    else:
        out.append("These starts are reported so a trend can be looked at, and excluded from the accuracy figures and "
                   "the paired test above, which is built on the first %d start(s) of each arm.\n"
                   % args.expect_starts)
        out.append("| arm | start | answers | pass | fail | malformed | timeout | infra | truncated | decode tok/s | "
                   "TTFT med s | total s |")
        out.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for arm in sorted(diagnostic):
            for index, (_per_item, summary, path) in sorted(diagnostic[arm].items()):
                one = speed({index: (_per_item, summary, path)})
                verdicts = [r["verdict"] for r in _per_item.values()]
                out.append("| %s | %s | %d | %d | %d | %d | %d | %d | %d | %s | %s | %s |"
                           % (arm, index, len(_per_item), verdicts.count("pass"), verdicts.count("fail"),
                              verdicts.count("malformed"), verdicts.count("timeout"), verdicts.count("infra"),
                              one["truncated"], fmt(one["decode_tps"]), fmt(one["ttft_med"], "%.3f"),
                              summary.get("total_s")))
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, help="the frozen corpus directory")
    ap.add_argument("--runs", required=True, help="arm=directory entries, any arm name, any number of starts "
                                                  "(gguf-xs=out1,gguf-xs=out2,…,exl3-29=out4)")
    ap.add_argument("--out", default="", help="write the markdown here as well as printing it")
    ap.add_argument("--expect-starts", type=int, default=3, help="starts per arm in the primary set")
    ap.add_argument("--rules-version", type=int, default=None, help="scoring amendment (default: the scorer's own)")
    ap.add_argument("--no-sandbox", action="store_true", help="grade coding answers by exec, in this process")
    args = ap.parse_args(argv)

    scorer = load_module("khv_scored_score", FROZEN_SCORER)
    items, manifest, notes = load_corpus(args.corpus)
    run = unsandboxed_runner() if args.no_sandbox else None      # None: the frozen scorer's own sandbox path
    runs, primary, diagnostic = load_runs(args.runs, items, scorer, run=run, expect_starts=args.expect_starts,
                                          rules_version=args.rules_version)
    arms = sorted(runs)
    if len(arms) != 2:
        raise SystemExit("a route comparison compares two routes: --runs named %s" % ", ".join(arms))
    for arm in arms:
        if not primary[arm]:
            raise SystemExit("arm %s has no primary start (the first %d are primary)" % (arm, args.expect_starts))
    grading = ("sandbox (khv-scored-sandbox.py)" if not args.no_sandbox else "exec, NOT the sandbox",
               scorer.RULES_VERSION, bool(args.no_sandbox))
    ids_by_category = {}
    for item_id, row in items.items():
        ids_by_category.setdefault(row["category"], []).append(item_id)
    cmp_ = cmp_module.compare(primary, ids_by_category, scorer)
    cmp_["raw"] = {arm: {k: primary[arm][k][0] for k in sorted(primary[arm])} for arm in arms}
    acc = cmp_module.accuracy({arm: cmp_["per_setting"][arm]["merged"] for arm in cmp_["arms"]}, ids_by_category)
    mix = cmp_module.verdict_mix(primary)
    spd = {arm: speed(primary[arm]) for arm in cmp_["arms"]}
    agree = {arm: agreement(per_start_verdicts(primary[arm])) for arm in cmp_["arms"]}
    text = render(items, manifest, cmp_, acc, mix, spd, agree, primary, diagnostic, notes, grading, args)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
