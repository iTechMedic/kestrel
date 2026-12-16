#!/usr/bin/env python3
"""Restart reproducibility probe: one frozen dozen items, asked twice per engine start, over independent starts.

    python3 khv-restart-probe.py --tree ~/kestrel --config ~/kestrel/maya-maya-s24-hip.json \
        --probe bench-probe-12.json --corpus bench-corpus --out runs-restart --start-index 1 \
        --expect-sha <sha256 of build-hip/maya>

The question it answers: when greedy output from the same binary and the same production Quality configuration
differs between two engine processes, is the difference a property of the *process* (both repeats of an item agree
inside a start and the starts disagree), of the *request* (the two repeats of an item disagree inside one start),
or of the *position* in the session (later requests disagree more)?  Nothing here changes the engine, the
configuration, or the generation parameters: it asks and records.

Per request it records the frozen prompt's rendered token ids (hashed — input identity is asserted, not assumed),
the output token ids and their hash, the first token at which two observations part company is left to the analyzer,
plus the engine's own counters for that request: prompt tokens, prompt_ms, decode_ms, produced, finish reason,
draft tokens accepted/offered, and prompt-cache tokens reused.

Per start it records the process the kernel actually ran (`/proc/<pid>/exe` hashed), its real environment, the
placement lines from its log, the routing/tier counters it printed, and memory as seen before the load, after
READY and after the last request (`MemAvailable` plus each GPU's used VRAM and busy per cent).

It refuses to start unless the engine's *effective* process environment pins the whole Quality route family —
`MAYA_GLM_RESIDENT_TOPK=0` read through its alias names, every other route approximation off across config,
installer snapshot and process environment, and P2P off — under the same semantics
`tools/kestrel-route-profile.py check --profile quality` applies to a config file (Package 1).  The engine's
`/proc/<pid>/environ` is the authority: a skip that only the config hides, or a profile key the process carries
under a stale `KESTREL_`/`STRATA_` name, is still a skip the answers will carry.  It also refuses unless the
process table (read fail-closed by `khv-exe-verify.py --foreign`) shows no other engine, and unless the binary
matches `--expect-sha` — so a probe can never run on something other than the installed production Quality setup,
and never beside an engine this run does not own.
"""

import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
COUNTER_PATTERNS = [r"glm settings from the environment: .*",
                    r"glm fast: CUDA\d+ layers .*",
                    r"glm fast: CUDA\d+ RAM tier .*",
                    r"glm fast: CUDA\d+ tiers warm: .*",
                    r"glm fast: the expert profile .*",
                    r"glm slots: .*",
                    r"layer split across GPUs .*",
                    r"glm helper: CUDA\d+ computed .*"]


def load_runner():
    spec = importlib.util.spec_from_file_location("khv_restart_run", HERE / "khv-scored-run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def load_route_profile():
    """Package 1's profile semantics live one directory up; import them, never restate them."""
    spec = importlib.util.spec_from_file_location("khv_restart_route_profile", HERE.parent / "kestrel-route-profile.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def quality_gate(route, cfg, procs):
    """Why this engine start is not the certified Quality profile — [] when it is.

    The same family `tools/kestrel-route-profile.py` certifies a config by: the profile key resolved through the
    alias set `tools/maya_names.py` exports, the remaining approximations resolved across the config's env, the
    installer snapshot and the process environment, and alias conflicts named instead of averaged.  What differs
    is the authority: `check` speaks for a file, this gate speaks for the process that answers, so an unset profile
    key in the effective environment is a refusal even when a file somewhere says 0 — an engine that started with
    no pin in its environment started on its defaults.
    """
    problems = []
    env = {"env": procs or {}}
    value = (procs or {}).get(route.ENV_KEY)
    conflicts = route.alias_conflicts(env)
    if conflicts:
        problems.append("the engine was exec'd with the profile key under more than one name and they disagree: %s"
                        % ", ".join("%s=%s" % (k, v) for k, v in sorted(conflicts.items())))
    if route.profile_of(value) != "quality":
        # the engine's own readout (`glm_fast.cu:8291-8295`) takes MAYA_GLM_RESIDENT_TOPK; a stale-name alias the
        # engine does not read is not a pin, and an unset key is the engine's default, which is not a certification.
        alias_hit = next((n for n in route.ENV_ALIASES if procs and n in procs), None)
        problems.append("MAYA_GLM_RESIDENT_TOPK=%s in the engine's own environment%s: Quality is the pinned 0 read "
                        "under that very name; unset, defaulted or alias-only certifies nothing"
                        % (value, ", carried only as %s=%s the engine does not read" % (alias_hit, procs[alias_hit])
                           if alias_hit else ""))
    approx, notes = route.approximations(cfg or {}, process_env=procs or {})
    problems += approx
    p2p = next((procs[n] for n in route.key_names("MAYA_GLM_P2P") if procs and n in procs), None)
    if p2p not in (None, "0"):
        problems.append("MAYA_GLM_P2P=%s: the peer path is not part of the production Quality setup" % p2p)
    return problems, notes


def digest_text(value):
    return hashlib.sha256((value or "").encode("utf-8")).hexdigest()


def digest_ids(ids):
    return hashlib.sha256(",".join(map(str, ids)).encode("utf-8")).hexdigest()


def shell(argv):
    try:
        return subprocess.run(argv, capture_output=True, text=True).stdout or ""
    except OSError as e:                        # a missing tool is a hole in the record, not a reason to lose the run
        return "unavailable: %s" % e


def rocm_smi():
    """ROCm's own tool, wherever this machine keeps it: it is not on a non-login shell's PATH."""
    found = shutil.which("rocm-smi")
    if found:
        return found
    for candidate in sorted(Path("/opt").glob("rocm*/bin/rocm-smi")):
        if candidate.exists():
            return str(candidate)
    return None


def memory_snapshot():
    """What the machine can give a new engine right now, and what the GPUs are holding."""
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, rest = line.partition(":")
        if key in ("MemTotal", "MemAvailable", "SwapFree"):
            mem[key] = int(rest.split()[0]) // 1024
    out = {"ram_mb": mem}
    tool = rocm_smi()
    if tool is None:
        # this ROCm ships amd-smi rather than rocm-smi: it reports utilization, not a VRAM total, so the engine's own
        # tier lines in the log stay the memory evidence and this only says whether the GPU was already busy.
        amd = shutil.which("amd-smi") or next((str(p) for p in sorted(Path("/opt").glob("rocm*/bin/amd-smi"))), None)
        out["vram"] = "rocm-smi absent; amd-smi utilization only" if amd else "no GPU telemetry tool found"
        if amd:
            try:
                data = json.loads(subprocess.run([amd, "metric", "--usage", "--json"], capture_output=True,
                                                  text=True, timeout=60).stdout)
                out["gpu_busy_pct"] = {str(g["gpu"]): g["usage"]["gfx_activity"]["value"] for g in data["gpu_data"]}
                out["gpu_name"] = {str(g["gpu"]): g.get("asic", {}).get("market_name", "?")
                                   for g in data["gpu_data"]}
            except Exception as e:                            # telemetry must never cost the run it is describing
                out["gpu_busy_pct"] = "amd-smi did not answer: %s" % e
        return out
    text = shell([tool, "--showmeminfo", "vram"]) + shell([tool, "--showuse"])
    units = {"": 1.0 / (1024 * 1024), "B": 1.0 / (1024 * 1024), "KB": 1.0 / 1024, "MB": 1.0, "GB": 1024.0}
    for gpu, used, unit in re.findall(r"GPU\[(\d+)\][^\n]*?VRAM Total used memory[^:]*:\s*([\d.]+)\s*([KMGT]?B)?",
                                      text, re.IGNORECASE):
        out.setdefault("vram_used_mb", {})[gpu] = round(float(used) * units.get((unit or "").upper(), 1.0), 1)
    for gpu, busy in re.findall(r"GPU\[(\d+)\][^\n]*?GPU use \(%\):\s*([\d.]+)", text):
        out.setdefault("gpu_busy_pct", {})[gpu] = float(busy)
    if "vram_used_mb" not in out:
        out["vram"] = "rocm-smi answered, but not in a recognised format"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--probe", required=True, help="bench-probe-12.json: the frozen item ids and their order")
    ap.add_argument("--corpus", required=True, help="the frozen corpus the ids come from (prompts and budgets)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--start-index", type=int, required=True)
    ap.add_argument("--expect-sha", required=True)
    ap.add_argument("--reps", type=int, default=2)
    args = ap.parse_args()

    R = load_runner()
    tree, config = Path(args.tree).expanduser().resolve(), Path(args.config).expanduser().resolve()
    try:                                    # the tree's own interpreter renders prompts and reads serve.server
        import jinja2  # noqa: F401
    except ImportError:
        raise SystemExit("run this with the model tree's interpreter (%s/python3): the prompt renderer needs jinja2, "
                         "which the system python does not have" % str(Path(args.tree).expanduser() / ".venv"))
    probe = json.loads(Path(args.probe).read_text(encoding="utf-8"))
    items, manifest = R.check_corpus(args.corpus)
    by_id = {item["id"]: item for item in items}
    missing = [i for i in probe["ids"] if i not in by_id]
    if missing:
        raise SystemExit("the probe names items the corpus does not have: %s" % ", ".join(missing))
    picked = [by_id[i] for i in probe["ids"]]

    out = Path(args.out).expanduser()
    if (out / "probe.jsonl").exists():
        raise SystemExit("%s already has probe.jsonl: a start is never rewritten in place" % out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.probe, out / "probe-spec.json")

    cmd, env, _ = R.start_command(tree, config)      # the production config's own env, untouched
    pack = R.glm_pack_of(cmd)
    # A second engine on the card fights this one for the model, so the table is read before the fork - and read
    # fail-closed.  This is the shared gate (khv-exe-verify --foreign), broader than the old scan by the same binary:
    # an engine of a different build or path holds the model just the same, and a process table that cannot be read
    # cannot promise there is no engine at all.  Detection only; nothing here signals a process this run did not
    # start.  (The gate matches serve starts on argv and exe name, so it cannot confuse this probe's own command,
    # which only names the binary as a flag - the mistake the first hand-rolled scan made.)
    R.guard_no_live_engine()
    render = R.prompt_renderer(tree, pack)

    started = time.time()
    before = memory_snapshot()
    engine = R.Engine(cmd, env, tree, out / "engine.log")
    ident = engine.identity()
    if ident.get("sha256") != args.expect_sha:
        engine.close()
        raise SystemExit("the running binary is %s, expected %s" % (ident.get("sha256"), args.expect_sha))
    procs = engine.process_env() or {}
    route = load_route_profile()
    try:
        _, cfg = route.read_config(args.config)
    except route.ConfigError as e:                   # a config the profile tool cannot read is not a certified file
        engine.close()
        raise SystemExit("the config cannot be read as a Kestrel config, so its profile cannot be certified: %s" % e)
    gate_problems, gate_notes = quality_gate(route, cfg, procs)
    if gate_problems:
        engine.close()
        raise SystemExit("this probe only measures the production Quality setup: %s" % "; ".join(gate_problems))
    topk, _topk_name = procs.get(route.ENV_KEY), route.ENV_KEY
    p2p = procs.get("MAYA_GLM_P2P")
    at_ready = memory_snapshot()
    print("engine pid %s %s, READY in %.0f s, Quality family pinned: RESIDENT_TOPK=%s P2P=%s%s"
          % (ident.get("pid"), str(ident.get("sha256"))[:16], time.time() - started, topk, p2p or "unset",
             ("  notes: " + "; ".join(gate_notes)) if gate_notes else ""), flush=True)

    records, failures = [], []
    try:
        with (out / "probe.jsonl").open("a", encoding="utf-8") as sink:
            for position, item in enumerate(picked):
                ids = render(item["prompt"])
                input_sha = digest_ids(ids)
                for rep in range(1, args.reps + 1):
                    t0 = time.time()
                    try:
                        fields, toks = engine.gen(ids, int(item["max_tokens"]))
                    except (TimeoutError, RuntimeError) as e:
                        failures.append({"id": item["id"], "rep": rep, "error": "%s: %s" % (type(e).__name__, e)})
                        print("  %s rep %d: %s" % (item["id"], rep, failures[-1]["error"]), flush=True)
                        continue
                    wall = time.time() - t0
                    text = R.decode(tree, pack, toks)
                    rec = {"id": item["id"], "category": item["category"], "position": position, "rep": rep,
                           "start_index": args.start_index, "input_ids_sha256": input_sha,
                           "input_tokens": len(ids), "output_ids_sha256": digest_ids(toks), "output_ids": toks,
                           "answer": text, "answer_sha256": digest_text(text),
                           "prompt_tokens": fields["prompt"], "reused": fields["reused"],
                           "prompt_ms": fields["prompt_ms"], "decode_ms": fields["decode_ms"],
                           "produced": fields["produced"], "finish": fields["finish"],
                           "draft_accepted": fields["d_acc"], "draft_offered": fields["d_off"],
                           "wall_s": round(wall, 2),
                           "truncated": fields["produced"] >= int(item["max_tokens"])
                                        and fields["finish"] not in ("eos", "stop", "end")}
                    records.append(rec)
                    sink.write(json.dumps(rec, ensure_ascii=True) + "\n")
                    sink.flush()
                print("  %2d/%d %s: rep1 %d tok %s | rep2 %d tok %s"
                      % (position + 1, len(picked), item["id"], records[-2]["produced"], records[-2]["finish"] or "-",
                         records[-1]["produced"], records[-1]["finish"] or "-"), flush=True)
    finally:
        engine.close()
        after = memory_snapshot()
        text = (out / "engine.log").read_text(encoding="utf-8", errors="replace")
        summary = {
            "start_index": args.start_index, "tree": str(tree), "config": str(config), "cmd": cmd,
            "corpus_manifest": manifest["manifest_sha256"],
            "probe": {"file": str(args.probe), "ids_sha256": probe["ids_sha256"], "items": len(picked),
                      "reps": args.reps},
            "identity": ident, "load_s": round(at_ready and time.time() - started, 1),
            "engine_ready": engine.ready_at,
            "engine_settings": {k: R.digest_of(v) for k, v in sorted(procs.items())
                                if k.startswith(("MAYA_", "HIP", "ROCR", "GLOO"))},
            "route_setting": topk, "p2p": p2p or "unset",
            # the whole family, certified at the effective environment before any question was asked; the analyzer's
            # route_setting/p2p rows above stay the reading surface for historical summaries
            "quality_profile": {"certified": True, "profile_key": topk, "profile_key_name": _topk_name,
                                "approximation_notes": gate_notes,
                                "semantics": "kestrel-route-profile approximation family, resolved against "
                                             "/proc/<pid>/environ"},
            "placement": sorted({line.strip() for pat in COUNTER_PATTERNS for line in re.findall(pat, text)})[:60],
            "memory": {"before_load": before, "at_ready": at_ready, "after_run": after},
            "draft_totals": {"accepted": sum(r["draft_accepted"] for r in records),
                             "offered": sum(r["draft_offered"] for r in records)},
            "requests": len(records), "failures": failures,
            "ended": time.strftime("%Y-%m-%d %H:%M:%S"), "total_s": round(time.time() - started, 1),
        }
        (out / "start-summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n",
                                                encoding="utf-8")
    print("start %s: %d requests, %.0f s, draft accepted %d/%d"
          % (args.start_index, len(records), summary["total_s"],
             summary["draft_totals"]["accepted"], summary["draft_totals"]["offered"]))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
