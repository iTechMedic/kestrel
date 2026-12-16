#!/usr/bin/env python3
"""Which engine answered: the one the config names, the one the tree's build symlink points at, and the one the kernel
says was executing - and whether that last one is the binary this arm was supposed to run.

Why this exists.  `khv-golden-pinned.sh` used to record the executable a *config* named, which is a claim about a
config file: the bench does not exec it.  `maya.py` builds its engine command from its own tree
(`maya.py:1327 BUILD = ROOT / "build-hip"`), so what answers is `<tree>/build-hip/maya` - a symlink, on a rig where the
same build lives at three paths and stale trees sit beside the live ones.  Measured 2026-12-14 with the process table:

    pid 225057  exe=~/khval/r101-A/maya  argv0=~/khval/A/build-hip/maya
    config said exe=~/khval/probe-bin/maya-dispatch3   (and the manifest attested *that* digest)

Every diagnostic built on that pattern ran the baseline while its manifest named the diagnostic, so an arm meant to
test an instrumented engine tested the release build instead.  A release gate that cannot say which bytes produced an
answer is not a gate, so this module reads the identity off the kernel (`/proc/<pid>/exe`) while the stage is running
and fails the stage when it is not the declared binary.

With `--expect-env NAME=value ...` it answers the second question a stage has to be able to ask: not which bytes ran,
but what they were told to do.  A launcher that prints "Turbo is in force" has only said what it meant; the process
either carries `MAYA_GLM_RESIDENT_TOPK` or it does not, and a reference run built by turning a setting off has to be
able to say it turned it off in the thing that answered.

Exit codes: 0 the engine that ran is the declared binary and carries the declared settings, 1 a different binary ran
or the settings do not match, 2 it cannot be said (unverified).  The driver treats anything but 0 as a stopped run - an
unverified arm is not a passing arm.

`--proc` relocates the process table, which is what lets the CPU-only regressions drive a fake one.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import sys
import time

BENCH = "build-hip/maya"          # what maya.py execs, relative to the tree it was started in (maya.py:1327)
SECRET = re.compile(r"key|token|secret|passw|credential", re.I)


def sha256(path):
    """The digest of a file, "" for one that cannot be read: absence stays visible as ""."""
    try:
        return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
    except OSError:
        return ""


def readlink(proc_path):
    try:
        return str(pathlib.Path(proc_path).readlink())
    except OSError:
        return ""


def cmdline(pid_dir):
    """A process's argv, [] when the directory has gone (a process can exit mid-scan, which is not an error)."""
    try:
        raw = (pid_dir / "cmdline").read_bytes()
    except OSError:
        return []
    return [a.decode("utf-8", "replace") for a in raw.split(b"\0") if a]


def proc_environ(pid_dir):
    """What the kernel says the process was exec'd with - the only answer to "what did this engine run with", because
    a launcher's line about the settings it meant to pass is a claim about the launcher, not about the process.  {}
    when the file is not there or cannot be read (a process owned by somebody else, a table built without it): the
    caller treats that as "cannot be said", never as "agrees".  `--env`-style settings that the engine re-exports to
    itself (`MAYA_GLM_KV_INT8`, src/program/generate.cpp:5169) are not in here, only what it was exec'd with."""
    try:
        raw = (pid_dir / "environ").read_bytes()
    except OSError:
        return {}
    out = {}
    for item in raw.split(b"\0"):
        k, sep, v = item.partition(b"=")
        if sep:
            out[k.decode("utf-8", "replace")] = v.decode("utf-8", "replace")
    return out


def mask(name, value):
    """A setting named like a credential is recorded as having been checked, never as itself."""
    return "#credential" if SECRET.search(name) else value


def ppid(pid_dir):
    """A process's parent, None when the table does not say.  Linux names it in `stat` field 4; a relocated test
    table may state it in a one-line `ppid` file."""
    one = pid_dir / "ppid"
    if one.is_file():
        try:
            return int(one.read_text().strip())
        except ValueError:
            return None
    try:
        fields = (pid_dir / "stat").read_text(errors="replace").rsplit(") ", 1)[1].split()
        return int(fields[1])
    except (OSError, IndexError, ValueError):
        return None


def ancestors(pid, proc):
    """The chain from a process to the top, as far as the table tells.  A broken chain stops where it stops."""
    seen, cur = [], pid
    for _ in range(64):
        d = pathlib.Path(proc) / str(cur)
        if not d.is_dir():
            return seen
        seen.append(cur)
        parent = ppid(d)
        if parent is None or parent in seen or parent <= 0:
            return seen
        cur = parent
    return seen


def is_engine(argv, exe):
    """A GLM engine process: the name the loader runs, or the argv that only a serve start carries."""
    names = [os.path.basename(a) for a in (argv[:1] or [])]
    if exe:
        names.append(os.path.basename(exe))
    if "maya" not in names:
        return False
    return "--serve" in argv or "--glm-pack" in argv or "--bench" in argv


def processes(proc="/proc", root_pid=None):
    """Every process in the table whose parentage is known to lead through `root_pid`, or all of them.  A table that
    is not there (no /proc off Linux, a test that did not make one) is an empty table: nothing was seen."""
    out = []
    try:
        entries = sorted(pathlib.Path(proc).iterdir())
    except OSError:
        return out
    for d in entries:
        if not (d.name.isdigit() and (d / "cmdline").exists()):
            continue
        pid = int(d.name)
        if root_pid is not None:
            if pid != root_pid and root_pid not in ancestors(pid, proc):
                continue
        exe = readlink(d / "exe")            # the kernel's answer, not argv[0]
        out.append({"pid": pid, "exe": exe, "real": str(pathlib.Path(exe).resolve()) if exe else "",
                    "argv": cmdline(d)})
    return out


def live_engines(proc="/proc", root_pid=None):
    return [p for p in processes(proc, root_pid) if is_engine(p["argv"], p["exe"])]


def declared_engine(config, tree):
    """The two paths a stage could be said to run: the one the config names, and the one the tree's build symlink
    points at.  They agree only because the rig keeps them so; nothing enforces it, so both are recorded."""
    cfg_exe = ""
    try:
        cfg_exe = json.loads(pathlib.Path(config).read_text()).get("exe") or ""
    except (OSError, ValueError):
        pass
    bench = pathlib.Path(tree) / BENCH
    resolved = str(bench.resolve()) if bench.exists() else ""
    return {"configured": cfg_exe, "configured_sha256": sha256(cfg_exe) if cfg_exe else "",
            "bench": str(bench), "bench_sha256": sha256(bench), "resolved": resolved,
            "resolved_sha256": sha256(resolved) if resolved else ""}


def find_running(proc, expect_path, root_pid=None, tries=20, delay=0.5):
    """The engine processes of this stage, waiting briefly for the engine to appear: the bench starts it a few seconds
    after the golden tool does, so the first look is usually before it exists.  Also waits out a table whose parentage
    has not caught up (a child forked but not yet visible under its parent)."""
    want = str(pathlib.Path(expect_path).resolve()) if expect_path else ""
    for i in range(tries):
        found = [p for p in live_engines(proc, root_pid)
                 if p["real"] == want or (p["argv"] and str(pathlib.Path(p["argv"][0]).resolve()) == want)]
        if found:
            for p in found:      # the environment is fixed at exec, so reading it once here is reading it always
                p["env"] = proc_environ(pathlib.Path(proc) / str(p["pid"]))
            return found
        if i == tries - 1:
            break
        time.sleep(delay)
    return []


def verdict(declared, running, expected_sha, override_sha="", override_reason=""):
    """Compare the bytes that ran with the bytes that were declared.  Everything that is not a confirmed match is a
    stopped stage: a missing process table, an engine that was never seen, a file that cannot be hashed."""
    facts = dict(declared)
    facts["running"] = [{"pid": p["pid"], "exe": p["exe"], "resolved": p["real"],
                         "sha256": sha256(p["exe"]) if p["exe"] else ""} for p in running]
    facts["expected_sha256"] = expected_sha or ""
    facts["override_sha256"] = override_sha or ""
    facts["override_reason"] = override_reason or ""
    want = override_sha or expected_sha
    facts["declared_from"] = "diagnostic override" if override_sha else ("expected sha" if expected_sha else "nothing")
    if not facts["running"]:
        facts["verdict"], facts["why"] = "UNVERIFIED", ("no engine process of this stage was seen in the table "
                                                        "(it exited before it was read, or the table is not there)")
        return facts
    shas = sorted({r["sha256"] for r in facts["running"]})
    if any(not s for s in shas):
        facts["verdict"], facts["why"] = "UNVERIFIED", "an engine process of this stage has no readable image"
        return facts
    if not want:
        facts["verdict"] = "UNVERIFIED"
        facts["why"] = ("nothing was declared to match: state EXPECT_%s_SHA (or an override with a reason), "
                        "an unnamed digest proves nothing")
        return facts
    facts["verdict"] = "MATCH" if shas == [want] else "MISMATCH"
    facts["why"] = ("the engine that ran is the declared binary" if shas == [want] else
                    "the engine that ran is %s, declared %s" % (",".join(s[:16] for s in shas), want[:16]))
    return facts


def env_findings(running, expect="", record=""):
    """Whether the engine process carries the settings this run was built to measure.

    `expect` is `NAME=value` pairs, with `NAME=(unset)` for a name that must not be in the environment at all.  Every
    engine process of the stage has to agree with the expectation and with the others: two of one stage holding
    different settings means the stage answered from two configurations.  `record` names settings to write down
    whether or not they were expected, so a reference run's manifest says what the approximation state was.
    Returns (status, facts), status one of off / OK / MISMATCH / UNVERIFIED."""
    want = [tuple(p.split("=", 1)) for p in expect.split() if "=" in p]
    names = [n for n in record.split(",") if n]
    exp = dict(want)
    if not want and not names:
        return "off", {"expected": {}, "actual": {}, "why": "nothing was declared to check"}
    if not running:
        return "UNVERIFIED", {"expected": exp, "actual": {},
                              "why": "no engine process of this stage was seen, so no environment was read"}
    envs = [p.get("env") or {} for p in running]
    if not any(envs):
        return "UNVERIFIED", {"expected": exp, "actual": {},
                              "why": ("/proc/<pid>/environ was unreadable for every engine process of this stage"
                                      " (a table built without it, or a process owned by somebody else)")}

    def got(name):
        vals = sorted({e[name] for e in envs if name in e})
        return vals[0] if len(vals) == 1 else ("(unset)" if not vals else "!=".join(vals))

    facts = {"expected": exp, "actual": {n: mask(n, got(n)) for n in sorted(set(exp) | set(names))}}
    bad = []
    for name, val in want:
        have = got(name)
        if val == "(unset)":
            if have != "(unset)":
                bad.append("%s=%s, expected unset" % (name, mask(name, have)))
        elif have != val:
            bad.append("%s=%s, expected %s" % (name, mask(name, have), val))
    facts["why"] = ("every engine process of this stage carries what the run was declared with" if not bad else
                    "the engine process does not carry what the run declared: " + "; ".join(bad))
    return ("MISMATCH" if bad else "OK"), facts


def main(argv=None):
    ap = argparse.ArgumentParser(description="Name and verify the engine a golden stage actually ran.")
    ap.add_argument("--proc", default=os.environ.get("PROC", "/proc"), help="the process table (default /proc)")
    ap.add_argument("--arm", default="", help="the arm this stage belongs to, for the message")
    ap.add_argument("--config", default="", help="the config the stage was started with")
    ap.add_argument("--tree", default="", help="the tree the stage was started in")
    ap.add_argument("--stage-pid", type=int, default=None, help="the stage's process, to restrict the search to it")
    ap.add_argument("--expected-sha", default="", help="the digest this arm has to run, or empty for none")
    ap.add_argument("--override-sha", default="", help="a declared deliberate replacement (a diagnostic build)")
    ap.add_argument("--override-reason", default="", help="why the replacement is deliberate")
    ap.add_argument("--expect-env", default="", help="`NAME=value` pairs the engine process has to carry"
                                                    " (`NAME=(unset)` for one that must be absent)")
    ap.add_argument("--env-record", default="", help="comma-separated setting names to record from the process")
    ap.add_argument("--tries", type=int, default=20, help="how long to wait for the engine to appear")
    ap.add_argument("--delay", type=float, default=0.5)
    ap.add_argument("--out", default="", help="write the facts here as JSON as well")
    ap.add_argument("--foreign", action="store_true", help="instead, list engine processes outside this process tree")
    ap.add_argument("--self-pid", type=int, default=None, help="the process whose tree is not foreign")
    args = ap.parse_args(argv)

    if args.foreign:
        if not pathlib.Path(args.proc).is_dir():
            print("@@foreign-engine no process table at %s: nothing was detected, which is not the same as nothing"
                  " being there" % args.proc)
            return 2        # the identity gate below is the fail-closed one; a missing table cannot clear this either
        mine = set(ancestors(args.self_pid or os.getpid(), args.proc)) | {args.self_pid or os.getpid()}
        # a process is this run's if its own tree leads through the driver; anything else holding an engine is not
        others = [p for p in live_engines(args.proc)
                  if not (mine & set(ancestors(p["pid"], args.proc)))]
        for p in others:
            print("@@foreign-engine pid=%s exe=%s %s" % (p["pid"], p["real"] or p["exe"], sha256(p["exe"])[:16]))
        if others:
            print("@@foreign-engine %d engine process(es) belong to nobody in this run" % len(others))
        return 1 if others else 0

    running = find_running(args.proc, pathlib.Path(args.tree) / BENCH if args.tree else "",
                           args.stage_pid, args.tries, args.delay)
    facts = verdict(declared_engine(args.config, args.tree), running,
                    args.expected_sha, args.override_sha, args.override_reason)
    facts["arm"] = args.arm
    facts["why"] = facts.get("why", "").replace("EXPECT_%s_SHA", "EXPECT_%s_SHA" % (args.arm or "ARM"))
    estatus, efacts = env_findings(running, args.expect_env, args.env_record)
    facts["proc_env"], facts["proc_env_status"] = efacts, estatus
    # an engine that is the declared binary but does not carry the declared settings measured something else, and a
    # run that cannot read the environment cannot say either way: both stop the stage, exactly as a wrong binary does
    if facts["verdict"] == "MATCH" and estatus not in ("OK", "off"):
        facts["verdict"] = "ENV MISMATCH" if estatus == "MISMATCH" else "ENV UNVERIFIED"
        facts["why"] = "the binary is the declared one, but " + efacts["why"]
    if args.out:
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.out).write_text(json.dumps(facts, indent=1))
    runs = ",".join(str(r["pid"]) for r in facts["running"]) or "none"
    print("@@engine-exe %s configured=%s(%s) bench=%s(%s) ran=%s pid=%s(%s) declared=%s -> %s: %s"
          % (args.arm or "?", facts["configured"] or "?", facts["configured_sha256"][:12],
             facts["bench"] or "?", facts["bench_sha256"][:12],
             facts["running"][0]["resolved"] if facts["running"] else "?", runs,
             (facts["running"][0]["sha256"][:12] if facts["running"] else "?"), facts["declared_from"],
             facts["verdict"], facts["why"]))
    if estatus != "off":
        print("@@engine-env %s %s -> %s: %s"
              % (args.arm or "?", " ".join("%s=%s" % (k, v) for k, v in sorted(efacts["actual"].items())) or "(none)",
                 estatus, efacts["why"]))
    return {"MATCH": 0, "MISMATCH": 1, "ENV MISMATCH": 1}.get(facts["verdict"], 2)


if __name__ == "__main__":
    sys.exit(main())
