#!/usr/bin/env python3
"""Two evidence directories from `khv-prod-stability.sh`, side by side: what ran, where it placed, how fast it was,
and where its answers stop agreeing.

This exists because a repeatability run and a reference run answer different questions, and only the second one compares
*settings*: `turbo run vs non-turbo run` is not a repeatability check (the gate would refuse it for the declared
difference in the configuration), so nothing in the harness produces this table.  Three things go in one place because
they have to be read together to mean anything - the tokens, the placement that produced them, and the setting that
differs.  Read together they say either "the approximation changed the answer" or "the two starts placed differently
and the approximation is not implicated".

    python3 cmp-run-tokens.py ~/khval/prod-stab-1215-154243 ~/khval/prod-nonturbo-1215-171500 \
        --label-a turbo --label-b non-turbo

Exit codes: 0 both sides read and their answers agree, 1 they differ, 2 one side cannot be read (no tokens, no
manifest) - a comparison of nothing is not an agreement.  Nothing here judges which answer is better: token ids are
compared, quality is not, and a difference in tokens alone establishes only that the two runs computed differently.
"""
import argparse
import json
import pathlib
import re
import sys

# the numbers each start's own stage log states, in the words the production bench writes.  Absent stays None: a fact
# from another build's wording is not this build's fact.
SPEED = {
    "decode_med": r"decode \(writing the answer\): median ([\d.]+)",
    "decode_min": r"decode \(writing the answer\): median [\d.]+ \(([\d.]+)-",
    "decode_max": r"decode \(writing the answer\): median [\d.]+ \([\d.]+-([\d.]+)\)",
    "prompt_2k": r"prompt reading: 2K tokens, median (\d+)",
    "prompt_8k": r"prompt reading: 8K tokens, median (\d+)",
    "accept_pct": r"drafting: \w+,? +(\d+)% of drafts accepted",
    "load_s": r"load (\d+) s",
    "total_s": r"total (\d+) s",
    "cpu_lane": r"lane: CUDA0 (\d+) threads, takes ([0-9 ]+)",
    "vram_free_mib": r"VRAM free MiB: CUDA0 (\d+)",
}
FACTS = ("vram_slots", "ram_slots", "expert_slots", "expert_pool_gb", "slots_per_layer", "warmed_experts",
         "helper_experts", "helper_routes", "prefill_staged", "kv", "context", "layers", "mtp")
# the settings whose value can change an answer, in either side's record of them
ACCURACY = ("RESIDENT_TOPK", "RESIDENT_SKIP_W", "ROUTE_AFFINITY", "KV_INT8", "CPU_LANE", "EXPERT_HELPER",
            "MTP_DECODE", "P2P")


def settings_from_log(d, stage):
    """What the engine itself reported reading, for a run made before the driver recorded `/proc/<pid>/environ`.

    Weaker than the process env by one step - the line is written by the engine, so it cannot catch an engine that
    misreports - which is why the display says where each side's settings came from.  A run with neither is a run whose
    settings are unknown, and the comparison says so rather than assuming either side's default.
    """
    log = d / "engine-logs" / ("%s.log" % stage)
    if not log.exists():
        return {}
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("glm settings from the environment:"):
            got = {}
            for part in line.split(":", 1)[1].split(","):
                name, _, value = part.partition("=")
                if name.strip().startswith("MAYA_"):
                    got[name.strip()] = value.strip()
            return got
    return {}


def load_side(d, stage, label):
    d = pathlib.Path(d).expanduser()
    out = {"label": label, "dir": str(d), "stage": stage}
    man = d / "prod-manifest.json"
    if not man.exists():
        out["error"] = "no prod-manifest.json in %s" % d
        return out
    doc = json.loads(man.read_text(errors="replace"))
    rec = next((s for s in doc.get("stages") or [] if s.get("stage") == stage), None)
    if rec is None:
        out["error"] = "no %r stage in the manifest (stages: %s)" % (stage, [s.get("stage") for s in doc.get("stages") or []])
        return out
    out["verdict"] = doc.get("verdict", {})
    out["exe_sha"] = (rec.get("sha256") or "")[:16]
    out["config_sha"] = (rec.get("config_sha256") or "")[:16]
    out["engine_settings"] = rec.get("engine_settings", "")
    ident = rec.get("engine_identity") or {}
    out["proc_env_status"] = ident.get("proc_env_status", "")
    out["proc_env"] = (ident.get("proc_env") or {}).get("actual", {})
    out["env_source"] = "read from /proc of the live engine, and matched against the settings declared for the run"
    if not out["proc_env"]:
        out["proc_env"] = settings_from_log(d, stage)
        if out["proc_env"]:
            out["env_source"] = ("read from the engine's own settings line: this run predates the /proc record, so it "
                                 "shows what the engine said, not what its process held")
        else:
            out["env_source"] = "UNKNOWN - neither the process env nor an engine settings line was recorded"
    out["facts"] = {k: (rec.get("placement_facts") or {}).get(k) for k in FACTS}
    out["speed"] = {}
    log = d / ("stage-%s.log" % stage)
    if log.exists():
        txt = log.read_text(errors="replace")
        for key, rx in SPEED.items():
            m = re.search(rx, txt)
            if m:
                out["speed"][key] = m.group(1) if m.lastindex == 1 else " %s threads (%s)" % (m.group(1), m.group(2).strip())
    tok = rec.get("tokens")
    out["answers"] = {}
    if tok and pathlib.Path(tok).exists():
        tdoc = json.loads(pathlib.Path(tok).read_text(errors="replace"))
        rounds = tdoc.get("runs", {}).get("this") or [{}]
        for name, ids in rounds[0].items():
            out["answers"][name] = [int(i) for i in ids]
        out["tokens_file"] = tok
    else:
        out["error"] = "no token artifact for stage %r (manifest says %r)" % (stage, tok)
    return out


def compare(a, b):
    names = sorted(set(a["answers"]) | set(b["answers"]))
    rows, first = [], None
    for n in names:
        x, y = a["answers"].get(n), b["answers"].get(n)
        if x is None or y is None:
            rows.append((n, "-", "-", "only one side answered it"))
            continue
        off = 0
        while off < min(len(x), len(y)) and x[off] == y[off]:
            off += 1
        if off >= len(x) and off >= len(y):
            rows.append((n, len(x), len(y), "identical"))
            continue
        rows.append((n, len(x), len(y), "differs from token %d (%s vs %s)"
                     % (off, x[off] if off < len(x) else "end", y[off] if off < len(y) else "end")))
        if first is None or off < first[1]:
            first = (n, off)
    return names, rows, first


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dir_a")
    ap.add_argument("dir_b")
    ap.add_argument("--stage", default="capture", help="which stage of each run to read (default capture)")
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    args = ap.parse_args(argv)
    a = load_side(args.dir_a, args.stage, args.label_a)
    b = load_side(args.dir_b, args.stage, args.label_b)
    bad = [s for s in (a, b) if s.get("error")]
    for s in (a, b):
        print("== %s  %s  (stage %s)" % (s["label"], s["dir"], s["stage"]))
        if s.get("error"):
            print("   CANNOT READ: %s" % s["error"])
            continue
        print("   binary %s  config %s  driver's check of the engine's settings: %s"
              % (s["exe_sha"], s["config_sha"], s["engine_settings"] or "(not recorded)"))
        env = {k: v for k, v in s["proc_env"].items() if k.endswith(ACCURACY)}
        print("   %s" % ("  ".join("%s=%s" % kv for kv in sorted(env.items())) or "(no accuracy settings recorded)"))
        print("   settings %s" % s["env_source"])
        print("   placement: %s" % " ".join("%s=%s" % kv for kv in sorted(s["facts"].items()) if kv[1] is not None))
        print("   speed:     %s" % " ".join("%s=%s" % kv for kv in sorted(s["speed"].items())))
        print("   answers:   %d request(s)" % len(s["answers"]))
    if bad:
        print("\n@cmp-run REFUSED: at least one side could not be read, which is not agreement")
        return 2
    names, rows, first = compare(a, b)
    print("\n== answers: %s vs %s, request by request" % (a["label"], b["label"]))
    print("   %-14s %-6s %-6s %s" % ("request", "n_" + a["label"], "n_" + b["label"], "finding"))
    for n, la, lb, finding in rows:
        print("   %-14s %-6s %-6s %s" % (n, la, lb, finding))
    both = [r for r in rows if r[3] != "only one side answered it"]
    diff = [r for r in both if r[3] != "identical"]
    only = [r for r in rows if r[3] == "only one side answered it"]
    print("\n@cmp-run %s of %d comparable request(s) differ; %s%s"
          % (len(diff), len(both),
             ("earliest divergence: %r at token %d" % first) if first else "nothing differs",
             ("; %d request(s) answered by one side only" % len(only)) if only else ""))
    print("@cmp-run this says the two runs computed differently.  It does not say which answer is better; that needs a"
          " scored task set, not a token diff.")
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main())
