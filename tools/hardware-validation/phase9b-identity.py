#!/usr/bin/env python3
"""Phase 9B identity record: what was started, from which bytes, on which branch, with how much memory.

Written before the first fork, so the report can name the binary, the pack and the rig state the numbers were
taken on without re-reading anything after the fact.
"""
import datetime
import glob
import hashlib
import json
import os
import subprocess
import sys

home = os.path.expanduser("~")
TREE = home + "/phase8a/kestrel"          # Phase 8A arm tree, used read-only
PACK = home + "/phase8a/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS/maya-ds4"


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run(cmd, env=None):
    return subprocess.run(cmd, capture_output=True, text=True, env=env).stdout.strip()


a = json.load(open(home + "/phase9b/cfg-9b-specA.json"))
b = json.load(open(home + "/phase9b/cfg-9b-specB.json"))
diff = {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}

lines = ["Phase 9B staging %s" % datetime.datetime.now().isoformat(timespec="seconds"),
         "private integration branch integrate/phase8b-context-guidance @ "
         "4651373214cfa68708aeaac1a9bbac1edf842391 (worktree clean but for the uncommitted 9A report)",
         "published development tip 22a8ed6b = the published twin of that 46513732; 8A ran 7b2cad76 / 63ec1604",
         "arm A vs arm B differ in: %s" % json.dumps(diff, sort_keys=True)]
lines.append("engine %s sha256 %s" % (TREE + "/build-hip/maya-ds4", sha(TREE + "/build-hip/maya-ds4")))
lines.append("engine --version: " + run([TREE + "/build-hip/maya-ds4", "--version"],
                                        env={"LD_LIBRARY_PATH": "/opt/rocm-10.1/lib", "PATH": "/usr/bin:/bin"}))
lines.append("MAYA-BUILD.json: " + open(TREE + "/build-hip/MAYA-BUILD.json").read().strip())
for name in ("tensors.txt", "engram.bin", "expert-profile.bin", "sources.json"):
    lines.append("pack %-20s sha256 %s" % (name, sha(os.path.join(PACK, name))[:16]))
for shard in sorted(glob.glob(os.path.dirname(PACK) + "/*.gguf")):
    st = os.stat(shard)
    lines.append("shard %s inode=%d links=%d size=%d" % (os.path.basename(shard), st.st_ino, st.st_nlink, st.st_size))
names = ["phase9b-spec256k.py", "phase9b-campaign.sh", "phase9b-256k.sh", "phase9b-compare.py",
         "cfg-9b-specA.json", "cfg-9b-specB.json"]
names += sorted(os.path.basename(p) for p in glob.glob(home + "/phase9b/cfg-9b-256k*.json"))
for name in names:
    if os.path.exists(home + "/phase9b/" + name):
        lines.append("%-24s sha256 %s" % (name, sha(home + "/phase9b/" + name)[:16]))
info = run([TREE + "/build-hip/maya-ds4", "--pack", PACK, "--pack-info"],
           env={"LD_LIBRARY_PATH": "/opt/rocm-10.1/lib", "PATH": "/usr/bin:/bin"}).splitlines()
lines.append("pack-info: " + next((ln.strip() for ln in info if "DSpark" in ln), info[1]))
lines.append("arm tree %s - Phase 8A tree, read only here (8A hash-verified its 2771 tracked files against the "
             "published clone)" % TREE)
lines.append("venv %s -> %s; pip-freeze sha256 %s"
             % (TREE + "/.venv/bin/python3", run([TREE + "/.venv/bin/python3", "-V"]),
                hashlib.sha256(run([TREE + "/.venv/bin/python3", "-m", "pip", "freeze"]).encode()).hexdigest()[:16]))
mi = dict((l.split(":", 1)[0], l.split(":", 1)[1].strip()) for l in open("/proc/meminfo").read().splitlines() if ":" in l)
gpu = [l.split()[1] for l in open("/proc/vmstat") if l.startswith("nr_gpu_reclaim")][0]
active = [l.split()[1] for l in open("/proc/vmstat") if l.startswith("nr_gpu_active")][0]
lines.append("at staging: MemAvailable %s, MemFree %s, /proc/meminfo GPUReclaim %s, GPUActive %s, "
             "vmstat nr_gpu_reclaim %s (this kernel counts it in KiB: /proc/meminfo multiplies it once more), "
             "nr_gpu_active %s"
             % (mi["MemAvailable"], mi["MemFree"], mi.get("GPUReclaim", "?"), mi.get("GPUActive", "?"), gpu, active))
lines.append("learned state in the pack at staging: %s"
             % sorted(os.path.basename(p) for p in glob.glob(PACK + "/*")
                      if os.path.basename(p) not in ("ds4.txt", "engram.bin", "expert-profile.bin", "sources.json",
                                                     "tensors.txt", "tokenizer")))
# pgrep -f matches the shell that asks the question, so the process table is read here instead of pattern-matched
alive = [ln for ln in run(["ps", "-eo", "pid,rss,args"]).splitlines()
         if ("build-hip/maya" in ln or "serve/server.py" in ln) and "ps -eo" not in ln]
lines.append("engines and front ends alive at staging: %s" % (alive or "none"))
out = home + "/phase9b/evidence/raw/" + (sys.argv[1] if len(sys.argv) > 1 else "00-identity.txt")
open(out, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
