#!/usr/bin/env python3
"""Phase 9D: arm A (DSpark's default window) against arm B (DS4_DRAFT_COST=1), side by side, in Markdown.

Reads the two starts' evidence as written - `start-summary.json`, `probes.jsonl`, the engine's own window logs and
the answer files - and quotes each figure with the way it was obtained: a rate over one slot's own decode time, the
sum of two such rates, the tokens over the shared wall clock, and the silence one slot sat in while the other's prompt
was being read.  The window logs are re-read for the draft counters because the per-request clock has no engine lines
of its own; the answer files are compared byte for byte, which is the one check that can say the setting changed the
speed and nothing else.

    python3 phase9d-compare.py <arm-A-dir> <arm-B-dir> [--pct]
"""
import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


nine = None      # phase 9B's measuring code, for its draft-counter patterns and nothing else


def pct(new, old, digits=1):
    if new is None or old in (None, 0):
        return "—"
    return "%+.*f %%" % (digits, 100.0 * (new - old) / abs(old))


def f(v, unit="", digits=2):
    if v is None:
        return "—"
    return ("%.*f" % (digits, v)) + unit


LINE = re.compile(r"request (?P<rid>\d+):.*?(?P<gen>\d+) generated in (?P<decode_ms>\d+) ms "
                  r"\((?P<tok_s>[\d.]+) tok/s, (?P<others>\d+) conversations running")
DRAFT = re.compile(r"drafts (?P<kept>\d+) of (?P<offered>\d+) kept")
DSPARK = re.compile(r"DSpark (?P<kept>\d+) of (?P<offered>\d+)")
LOOKUP = re.compile(r"prompt lookup: (?P<rounds>\d+) rounds")


def drafts_of(dirs, name):
    """The engine's own per-request report for one window log: what it generated, how fast, with how many other
    conversations stepping, and what the drafter offered and kept.  One line per request, read line by line: the
    draft clause is not there for a request that never drafted, and a single rigid pattern would drop those."""
    path = dirs / name
    rows = []
    for ln in (path.read_text(errors="replace").splitlines() if path.exists() else []):
        m = LINE.search(ln)
        if not m:
            continue
        d, s = DRAFT.search(ln), DSPARK.search(ln)
        rows.append({"rid": m.group("rid"), "gen": int(m.group("gen")), "tok_s": float(m.group("tok_s")),
                     "others_running": int(m.group("others")),
                     "kept": int(d.group("kept")) if d else None,
                     "offered": int(d.group("offered")) if d else None,
                     "accept_pct": (round(100.0 * int(d.group("kept")) / int(d.group("offered")), 1)
                                    if d and int(d.group("offered")) else None),
                     "dspark": (round(100.0 * int(s.group("kept")) / int(s.group("offered")), 1)
                                if s and int(s.group("offered")) else None),
                     "lookup_rounds": int(LOOKUP.search(ln).group("rounds")) if LOOKUP.search(ln) else None})
    return rows


def probes(path):
    return {r["tag"]: r for r in (json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip())}


def load_arm(d):
    d = Path(d)
    s = json.loads((d / "start-summary.json").read_text(encoding="utf-8"))
    return {"dir": d, "s": s, "probes": probes(d / "probes.jsonl"),
            "answers": {p.name: p.read_bytes() for p in (d / "answers").glob("*.txt")}}


def first_diff(a, b):
    if a == b:
        return None
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("arm_a")
    ap.add_argument("arm_b")
    ap.add_argument("--answers", action="store_true", help="quote the answers that differ, around where they diverge")
    args = ap.parse_args(argv)

    global nine
    nine = load(TOOLS / "phase9b-spec256k.py", "phase9b")

    A, B = load_arm(args.arm_a), load_arm(args.arm_b)
    out = []

    # ---- the two starts, as the engine described itself
    out.append("## The two starts\n")
    rows = []
    for label, k in (("A", A), ("B", B)):
        s = k["s"]
        rows.append([label, s.get("engine_seconds"), s.get("ready_s"), s.get("identity", {}).get("sha256", "")[:16],
                     s.get("engine_conversations"), s.get("engine_env_draft_cost"),
                     "yes" if s.get("draft_cost_load_line") else "no",
                     "%s / %s" % (s.get("placement_gate", {}).get("in_vram"), s.get("placement_gate", {}).get("in_helper")),
                     min(list((s.get("vram_free_at_load_mib") or {}).values() or [0])) or "—",
                     s.get("memavailable_after_load_gib") or s.get("gates", {}).get("memavailable_gib"),
                     s.get("watch_floor", {}).get("memavailable_gib"),
                     s.get("log_counts", {}).get("oom"), s.get("pack_modified")])
    out.append(table(["arm", "engine s", "ready s", "engine sha", "conversations", "DS4_DRAFT_COST in its environ",
                      "cost-aware line in its log", "experts VRAM/helper", "free MiB at load",
                      "MemAvailable at the gate", "MemAvailable floor GiB", "oom lines", "pack changed"], rows) + "\n")
    for label, k in (("A", A), ("B", B)):
        line = (k["s"].get("draft_cost_load_line") or [None])[0]
        if line:
            out.append("arm %s, engine's own line: `%s`" % (label, line))
        for ln in (k["s"].get("draft_cost_lines") or [])[:2]:
            out.append("arm %s, as it shut down: `%s`" % (label, ln))
    out.append("")

    # ---- solo: one conversation alone
    out.append("## One conversation alone (the warm-up's successor, %s tokens)\n" % A["s"].get("solo_gen"))
    rows = []
    for tag in ("solo",):
        a, b = A["probes"].get(tag, {}), B["probes"].get(tag, {})
        for what, key, fmt in (("decode tok/s", "decode_tok_s", 2), ("TTFT s", "ttft_s", 3),
                               ("itl p50 ms", "itl_p50_ms", 1), ("itl p95 ms", "itl_p95_ms", 1),
                               ("itl max ms", "itl_max_ms", 1), ("tokens", "completion_tokens", 0)):
            def val(x, key=key):
                return x.get(key) if not key.startswith("itl_") else (x.get("itl") or {}).get(key)
            va, vb = val(a), val(b)
            rows.append([what, f(va, digits=fmt), f(vb, digits=fmt), pct(vb, va)])
    rows.append(["answer identical", "", "", "yes" if A["answers"].get("solo.txt") == B["answers"].get("solo.txt")
                 else "no: first difference at byte %s" % first_diff(A["answers"].get("solo.txt", b""),
                                                                     B["answers"].get("solo.txt", b""))])
    out.append(table(["measure", "arm A", "arm B", "B vs A"], rows) + "\n")

    # ---- conc: the matched pair, repeat by repeat
    out.append("## Two conversations released together (%s tokens each)\n" % A["s"].get("gen_short"))
    # the draft counters are not in these records (a concurrent request has no engine log window of its own, so the
    # engine's own report of them is read from the window log below, where both slots' lines are interleaved)
    header = ["repeat", "slot", "decode tok/s A", "decode tok/s B", "B vs A", "itl p50 ms A/B", "p95 ms A/B",
              "max gap ms A/B", "TTFT s A/B", "prompt tokens A/B"]
    rows = []
    for ra, rb in zip(A["s"]["conc"], B["s"]["conc"]):
        for i in (0, 1):
            pa, pb = ra["per_slot"][i], rb["per_slot"][i]
            tag = pa["tag"]
            da = (A["probes"].get(tag) or {}).get("itl") or {}
            db = (B["probes"].get(tag) or {}).get("itl") or {}
            rows.append([ra["repeat"], tag[-1], f(pa.get("decode_tok_s")), f(pb.get("decode_tok_s")),
                         pct(pb.get("decode_tok_s"), pa.get("decode_tok_s")),
                         "%s / %s" % (f(da.get("itl_p50_ms"), digits=1), f(db.get("itl_p50_ms"), digits=1)),
                         "%s / %s" % (f(da.get("itl_p95_ms"), digits=1), f(db.get("itl_p95_ms"), digits=1)),
                         "%s / %s" % (f(da.get("itl_max_ms"), digits=1), f(db.get("itl_max_ms"), digits=1)),
                         "%s / %s" % (f(pa.get("ttft_s"), digits=3), f(pb.get("ttft_s"), digits=3)),
                         "%s / %s" % (pa.get("prompt_tokens"), (pb.get("prompt_tokens"))),
                         ])
    out.append(table(header, rows) + "\n")

    out.append("### The same runs, counted the four ways\n")
    rows = []
    for ra, rb in zip(A["s"]["conc"], B["s"]["conc"]):
        rows.append([ra["repeat"],
                     f(ra["summed_slot_rates_tok_s"]), f(rb["summed_slot_rates_tok_s"]),
                     pct(rb["summed_slot_rates_tok_s"], ra["summed_slot_rates_tok_s"]),
                     f(ra["aggregate_over_request_wall_tok_s"]), f(rb["aggregate_over_request_wall_tok_s"]),
                     pct(rb["aggregate_over_request_wall_tok_s"], ra["aggregate_over_request_wall_tok_s"]),
                     f(ra["per_slot_pooled_rate_tok_s"]), f(rb["per_slot_pooled_rate_tok_s"]),
                     f(ra["aggregate_over_decode_window_tok_s"]), f(rb["aggregate_over_decode_window_tok_s"]),
                     f(ra["request_wall_s"], " s", 1), f(rb["request_wall_s"], " s", 1),
                     f((ra["overlap"] or {}).get("decode_overlap_s"), " s", 1),
                     f((rb["overlap"] or {}).get("decode_overlap_s"), " s", 1),
                     f(ra["free_vram_min_mib"], "", 0), f(rb["free_vram_min_mib"], "", 0)])
    out.append(table(["repeat", "sum of the two slot rates A", "B", "B vs A", "tokens ÷ shared wall A", "B", "B vs A",
                      "pooled per-slot rate A", "B", "tokens ÷ decode window A", "B", "wall A", "wall B",
                      "decode overlap A", "B", "free VRAM min A", "B"], rows) + "\n")
    out.append("`sum of the two slot rates` adds two rates measured over each slot's own decode time: it is what the "
               "two conversations get between them while both are stepping, and it is not a measurement of the box. "
               "`tokens ÷ shared wall` is measured - every token the pair produced over the clock from the first "
               "request sent to the last answer finished. `pooled per-slot rate` divides the same tokens by the sum of "
               "the slots' decode times, and `tokens ÷ decode window` charges the lone-slot tail to the shared window "
               "as well.\n")

    # ---- the draft counters as the engine reported them, per window
    out.append("### What the engine said it drafted, per window\n")
    rows = []
    for kind, fname in (("conc", "engine-window-conc-r%d.log"), ("asym", "engine-window-asym-r%d.log")):
        for rep in range(1, A["s"].get("repeats", 3) + 1):
            for label, k in (("A", A), ("B", B)):
                for g in drafts_of(k["dir"], fname % rep):
                    rows.append([kind, rep, label, g["rid"], g["gen"], f(g["tok_s"]), g["others_running"],
                                 "%s of %s" % (g["kept"], g["offered"]), f(g["accept_pct"], " %"),
                                 f(g["dspark"], " %"), f(g["lookup_rounds"], "", 0)])
    out.append(table(["workload", "repeat", "arm", "engine request", "generated", "tok/s", "other slots decoding",
                      "drafts kept of offered", "acceptance", "of which DSpark", "lookup rounds"], rows) + "\n")

    # ---- asym: one slot decoding while another reads a long prompt
    out.append("## One slot decoding while another arrives with a ~24K-token prompt\n")
    rows = []
    for ra, rb in zip(A["s"]["asym"], B["s"]["asym"]):
        tdec = "asym-r%d.decode" % ra["repeat"]
        ta = "asym-r%d.arrive" % ra["repeat"]
        ia, ib = (A["probes"].get(tdec) or {}).get("itl") or {}, (B["probes"].get(tdec) or {}).get("itl") or {}
        rows.append([ra["repeat"],
                     f(ra["prompt_tokens_arriving"], "", 0), f(rb["prompt_tokens_arriving"], "", 0),
                     f(ra["arriving_ttft_s"], " s", 2), f(rb["arriving_ttft_s"], " s", 2),
                     pct(rb["arriving_ttft_s"], ra["arriving_ttft_s"]),
                     f(ra["arriving_prefill_tok_s"], "", 1), f(rb["arriving_prefill_tok_s"], "", 1),
                     "hit" if ra["arriving_needle_hit"] else "MISS", "hit" if rb["arriving_needle_hit"] else "MISS",
                     f(ra["decoding_decode_tok_s"]), f(rb["decoding_decode_tok_s"]),
                     pct(rb["decoding_decode_tok_s"], ra["decoding_decode_tok_s"]),
                     f(ia.get("itl_max_ms"), "", 1), f(ib.get("itl_max_ms"), "", 1),
                     f((ra.get("decoding_during_prefill") or {}).get("window_s"), " s", 2),
                     f((rb.get("decoding_during_prefill") or {}).get("window_s"), " s", 2),
                     (ra.get("decoding_during_prefill") or {}).get("tokens_in_window"),
                     (rb.get("decoding_during_prefill") or {}).get("tokens_in_window")])
    out.append(table(["repeat", "prompt tokens A", "B", "arriving TTFT A", "B", "B vs A", "prefill tok/s A", "B",
                      "needle A", "B", "decoding slot tok/s A", "B", "B vs A",
                      "its longest silence ms A", "B", "prefill window A", "B", "tokens in window A", "B"], rows) + "\n")

    # ---- the answers: the same tokens or not
    out.append("## The answers, byte for byte\n")
    names = sorted(set(A["answers"]) & set(B["answers"]))
    rows, diffs = [], []
    for n in names:
        a, b = A["answers"][n], B["answers"][n]
        at = first_diff(a, b)
        rows.append([n, len(a), len(b), "identical" if at is None else "byte %d" % at])
        if at is not None:
            lo = max(0, at - 120)
            diffs.append((n, a[lo:at + 160].decode("utf-8", "replace"), b[lo:at + 160].decode("utf-8", "replace")))
    half = (len(rows) + 1) // 2
    out.append(table(["answer", "bytes A", "bytes B", "A vs B"], rows[:half]) + "\n")
    out.append(table(["answer", "bytes A", "bytes B", "A vs B"], rows[half:]) + "\n")
    if diffs and args.answers:
        for n, a, b in diffs:
            out.append("**%s**\n\narm A: …%s…\n\narm B: …%s…\n" % (n, a, b))

    # ---- what each arm concluded about itself
    out.append("## Each arm's own verdict line\n")
    for label, k in (("A", A), ("B", B)):
        s = k["s"]
        out.append("- arm %s: rc-style stop_reason `%s`; failures %s; guard `%s`; liveness breach `%s`; "
                   "engine %s s; prompt-lookup rounds %s"
                   % (label, s.get("stop_reason"), json.dumps(s.get("failure"))[:260], s.get("guard_fired"),
                      (s.get("liveness") or {}), s.get("engine_seconds"),
                      json.dumps([d.get("engine_lookup_rounds") for d in s.get("probes", [])][:3])))
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
