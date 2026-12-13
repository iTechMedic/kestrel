#!/usr/bin/env python3
"""Compare request hashes across run-*.json arms, and memory/teardown behaviour across stages.

    khv-parity.py <logs-dir> compare run-mix0 run-mix0r run-mix1 run-mixA run-mixA1
    khv-parity.py <logs-dir> gate    run-mix0 run-mix0r            # the layout the two arms actually ran
    khv-parity.py <logs-dir> memory  sysfs-mix1p.csv sysfs-stress.csv cycles-mix.json

`compare` says which arms agree on the answer hashes; `gate` says whether two arms may be compared at all.  The
engine sizes its expert pool from the VRAM it finds free at load (docs/upstream-drafts/H4-start-to-start-greedy-
divergence.md): a different number of slots is a different set of experts in VRAM, and a greedy token follows that.
Two arms whose layout lines differ can disagree for that reason alone, whatever the code does, so `compare` runs the
same gate over its arms first and says so when it cannot hold.
"""
import json
import re
import sys
from pathlib import Path

def rows(tag: str, logs: Path):
    d = json.loads((logs / f"{tag}.json").read_text())
    return d, d["requests"]

# what the engine writes once a start, straight out of its own log (khv.py points cfg["log"] at engine-<tag>.log):
# the environment it was handed, each GPU's layer range and expert pool, and the slots it planned from the memory free
LAYOUT_PATTERNS = (
    ("env", re.compile(r"glm settings from the environment: (.*)")),
    ("pool", re.compile(r"CUDA(\d+) layers \[(\d+),(\d+)\] expert pool ([\d.]+) GB, (\d+)-(\d+) slots/layer")),
    ("plan", re.compile(r"expert_slots=(\d+).*?expert_cache_mib=(\d+).*?experts=(\d+) vram_slots=(\d+) "
                        r"vram_gb=[\d.]+ ram_slots=(\d+)")),)
PLAN_KEYS = ("expert_slots", "expert_cache_mib", "experts", "vram_slots", "ram_slots")


def layout(logs: Path, tag: str) -> dict | None:
    """The layout lines of one arm, or None when its engine log is not there (an arm that never started)."""
    base = tag.replace("run-", "")
    p = next((c for c in (logs / f"engine-{base}.log", logs / f"engine-{tag}.log", logs / f"{base}.log",
                          logs / f"{tag}.log") if c.exists()), None)
    if p is None:
        return None
    facts = {}
    for line in p.read_text(errors="replace").splitlines():
        for name, pat in LAYOUT_PATTERNS:
            m = pat.search(line)
            if not m:
                continue
            if name == "env":
                # where a tree is installed is not a setting: compare the values of the switches, not the folders
                # their files live in (the calibration file and the tuning tables ride with the checkout)
                facts["env"] = ", ".join(sorted(re.sub(r"/[^\s=,]*/", "", v) for v in m.group(1).split(", ")))
            elif name == "pool":
                facts.setdefault("pool", []).append(f"CUDA{m.group(1)} [{m.group(2)},{m.group(3)}) "
                                                    f"slots/layer {m.group(4)}-{m.group(5)}")
            else:
                facts["plan"] = dict(zip(PLAN_KEYS, m.groups()))
    return facts


def gate(logs: Path, tags: list) -> int:
    """0 when every arm ran the same layout - the only case where their answers say something about the code."""
    facts = {t: layout(logs, t) for t in tags}
    for t, f in facts.items():
        print(f"{t:<18} " + ("no engine log (engine-" + t.replace("run-", "") + ".log): the layout is unknown"
                             if f is None else "plan " + " ".join(f"{k}={f['plan'][k]}" for k in PLAN_KEYS)
                             if "plan" in f else "no plan line"))
    named = [t for t, f in facts.items() if f]
    bad = []
    for key in ("plan", "pool", "env"):
        seen = {t: facts[t].get(key) for t in named if facts[t].get(key) is not None}
        if len(set(map(str, seen.values()))) > 1:
            bad.append(key)
            print(f"\n{key} differs between the arms:")
            for t, v in seen.items():
                print(f"  {t:<18} {v if not isinstance(v, list) else ' / '.join(v)}")
    if len(named) < 2:
        print("\nGATE: NOT ESTABLISHED - fewer than two arms have a layout to compare")
        return 2
    if bad:
        print(f"\nGATE: FAIL ({', '.join(bad)}) - these arms ran different layouts, so a difference in their answers "
              "is not evidence about the code.  Run them back to back on the same card, or pin the pool with "
              "MAYA_GLM_VRAM_GB=<GiB> on both (it must leave more than the pool wants, or the load stops).")
        return 1
    print("\nGATE: PASS - the arms planned the same expert layout, their answer hashes are comparable")
    return 0


def compare(logs: Path, tags: list) -> int:
    if gate(logs, tags) == 1:
        print("(the hash table below is printed anyway; read it with the gate's caveat)\n")
    arms = {}
    for t in tags:
        d, rq = rows(t, logs)
        arms[t] = [(r.get("kind"), r.get("prompt_chars"), r.get("sha256"), r.get("completion_tokens"),
                    r.get("error")) for r in rq]
    n = max(len(v) for v in arms.values())
    print(f"{'i':>2} {'kind':<6} {'chars':>6} " + " ".join(f"{t.replace('run-', ''):<13}" for t in tags))
    agree = {t: 0 for t in tags}
    for i in range(n):
        cells = []
        base = arms[tags[0]][i][2] if i < len(arms[tags[0]]) else None
        for t in tags:
            r = arms[t][i] if i < len(arms[t]) else (None, None, None, None, "missing")
            mark = "" if r[2] == base else "*"
            cells.append(f"{(r[2] or '-')[:10 + len(mark)] + mark:<13}")
            if r[2] == base and r[2]:
                agree[t] += 1
        k = arms[tags[0]][i] if i < len(arms[tags[0]]) else ("?", "?")
        print(f"{i:>2} {str(k[0]):<6} {str(k[1]):>6} " + " ".join(cells))
    print("\nhash agreement against the first arm:")
    for t in tags:
        print(f"  {t:<16} {agree[t]}/{n} identical")
    errs = {t: sum(1 for r in arms[t] if r[4]) for t in tags}
    print("requests that returned an error:", errs)
    return 0

def memory(logs: Path, files: list) -> int:
    import csv
    for f in files:
        p = logs / f
        if not p.exists():
            print(f"{f}: missing"); continue
        if p.suffix == ".csv":
            with p.open() as fh:
                rd = list(csv.DictReader(fh))
            if not rd:
                print(f"{f}: empty"); continue
            keys = [k for k in rd[0] if "vram" in k or "gtt" in k or "avail" in k]
            first, last = rd[0], rd[-1]
            print(f"{f}: {len(rd)} samples over {float(rd[-1]['t']) - float(rd[0]['t']):.0f} s")
            for k in keys:
                a, b = float(first[k]), float(last[k])
                mx = max(float(r[k]) for r in rd)
                print(f"   {k:<18} start {a/2**30:8.2f} GiB  end {b/2**30:8.2f} GiB  peak {mx/2**30:8.2f} GiB"
                      if a > 2**20 else f"   {k:<18} start {a:10.0f}  end {b:10.0f}  peak {mx:10.0f}")
        else:
            d = json.loads(p.read_text())
            print(f"{f}:")
            idle = d.get("idle0", {})
            for c in d.get("cycles", []):
                s = c.get("sysfs_after_stop", {})
                print(f"   cycle {c['cycle']}: ready={c['ready']} rc={c['exit_code']} stop={c['stop_s']:.1f}s "
                      + " ".join(f"{k}={s.get(k, 0)/2**30:.2f}GiB(idle {idle.get(k, 0)/2**30:.2f})"
                                 for k in ("vram_used", "gtt_used") if k in s))
    return 0

def main() -> int:
    logs = Path(sys.argv[1])
    mode = sys.argv[2]
    rest = sys.argv[3:]
    if mode == "compare":
        return compare(logs, rest)
    if mode == "gate":
        return gate(logs, rest)
    return memory(logs, rest)

if __name__ == "__main__":
    sys.exit(main())
