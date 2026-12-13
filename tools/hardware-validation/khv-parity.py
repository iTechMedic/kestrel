#!/usr/bin/env python3
"""Compare request hashes across run-*.json arms, and memory/teardown behaviour across stages.

    khv-parity.py <logs-dir> compare run-mix0 run-mix0r run-mix1 run-mixA run-mixA1
    khv-parity.py <logs-dir> memory            sysfs-mix1p.csv sysfs-stress.csv cycles-mix1.json
"""
import json
import sys
from pathlib import Path

def rows(tag: str, logs: Path):
    d = json.loads((logs / f"{tag}.json").read_text())
    return d, d["requests"]

def compare(logs: Path, tags: list) -> int:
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
    return compare(logs, rest) if mode == "compare" else memory(logs, rest)

if __name__ == "__main__":
    sys.exit(main())
