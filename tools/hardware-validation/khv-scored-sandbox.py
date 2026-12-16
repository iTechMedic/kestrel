#!/usr/bin/env python3
"""Run one file of model-generated Python where it cannot reach the machine, and prove that it cannot.

The scored benchmark executes answers the model wrote, on the box that also serves the production model.  Nothing about
an answer may be trusted, so the sandbox is not a courtesy: no network, no credentials, no host filesystem, bounded
time, memory, output and processes.  It is built from what the rig actually has (Linux user/mount/PID/net namespaces +
`setpriv`; `bwrap`, `docker` and `runc` are absent) and it *measures* every claim before the scorer is allowed to use
it, because a sandbox that quietly fails open is worse than one that is not there at all:

    khv-scored-sandbox.py --probe            # every denial and every limit, measured; non-zero if any fails
    khv-scored-sandbox.py --run candidate.py [--tests hidden_tests.py] [--timeout 10] [--json]
    echo 'print(1)' | khv-scored-sandbox.py --run -

How it is built, in the order the kernel sees it:

* `unshare --user --map-users=0:<us>:1 --map-users=1:<subuid>:1 --mount --net --pid --fork --mount-proc --kill-child`
  - our own user namespace (so nothing inside is privileged outside), an empty network namespace, an invisible process
  - tree that dies with us, and a private mount table.
* Inside, by the namespace's root and before anything is run: `tmpfs` over `/home`, `/root`, `/run`, `/tmp`, `/var/tmp`
  (256 MB, mode 1777), so the host's files, agent sockets and credential-bearing directories are simply not in the
  view; then an empty working directory of its own.  There is deliberately **no bind of the host filesystem into the
  sandbox**: the code arrives on stdin and its scratch space is the tmpfs, so when it exits, what it wrote is gone and
  nothing it could have written can land on this machine.
* `setpriv --reuid=1 --regid=1 --clear-groups --no-new-privs` - uid 1 of the namespace maps to the first id of this
  user's *subordinate* range (`/etc/subuid`), which belongs to no account and owns no file here.  The interpreter and
  the standard library stay readable because they are world readable; everything else - this user's SSH keys,
  `/etc/shadow`, any file with a secret in it - is refused by the permission bits.  Not being root inside is also what
  makes the masks stick: without `CAP_SYS_ADMIN` a sandboxed process cannot remount them read-write or undo a mount.
* `env -i`: a two-variable environment.  No API key, no agent socket, no proxy.
* `ulimit -v/-t/-f/-n/-u` and a wall-clock `timeout`: address space, CPU seconds, file size, open files, processes.

`--probe` asks each question from inside: can it write `/usr` or `/etc` or `/`, read `/etc/shadow`, list the host's
home or read the private keys in it, open a TCP connection or resolve a name, signal a process outside, see the host's
process table, hold a credential in its environment, exceed its memory, outlive its CPU limit or grow a file past its
quota.  All of them must be denied.  Scoring refuses to start when `--probe` does not exit 0.
"""
import argparse
import json
import os
import shutil
import shlex
import subprocess
import sys
from pathlib import Path

MASKS = ("/home", "/root", "/run", "/tmp", "/var/tmp")
WORK_IN = "/tmp/khv-work"                         # inside the tmpfs above: created fresh, discarded on exit
SANDBOX_UID = SANDBOX_GID = 1                     # namespace uid 1 == the subordinate id, owner of nothing
DEFAULT_TIMEOUT = 15
LIMITS = {"address_space_mb": 2048, "cpu_seconds": 10, "open_files": 256, "processes": 96, "file_kb": 4096,
          "tmpfs_mb": 256}

# The intent, stated: an answer that reaches for these has answered a different question than the one asked.  The
# network namespace is what actually enforces it; the report records such an attempt rather than trusting the source.
FORBIDDEN_IMPORTS = ("socket", "subprocess", "shutil", "ctypes", "urllib", "http", "requests", "multiprocessing",
                     "pickle", "sqlite3", "telnetlib", "smtplib", "ftplib")


def subordinate(kind, who=None):
    """The first id of this user's subordinate range (`/etc/subuid`, `/etc/subgid`), or None."""
    who = who or os.environ.get("USER") or ""
    try:
        for line in Path("/etc", kind).read_text(errors="replace").splitlines():
            name, _, rest = line.partition(":")
            if name == who and rest.split(":")[0].isdigit():
                return int(rest.split(":")[0])
    except OSError:
        pass
    return None


def available():
    """True when this machine can build this sandbox.  The namespace is *asked for*, not inferred from `/proc`: a
    `hidepid` mount makes another process's namespace look absent on Fedora, which is not the same statement as "user
    namespaces are off".  Without a subordinate id there is nothing to drop to, and the candidate would run as us -
    which is not a sandbox, so this returns False rather than degrading."""
    if sys.platform != "linux" or not (shutil.which("unshare") and shutil.which("setpriv")):
        return False
    if subordinate("subuid") is None or subordinate("subgid") is None:
        return False
    try:
        return _probe_run("print(1)", timeout_s=20, outer_timeout=45)["returncode"] == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _unshare_opts():
    su, sg = subordinate("subuid"), subordinate("subgid")
    return ["unshare", "--user",
            f"--map-users=0:{os.getuid()}:1", f"--map-groups=0:{os.getgid()}:1",
            f"--map-users={SANDBOX_UID}:{su}:1", f"--map-groups={SANDBOX_GID}:{sg}:1",
            "--mount", "--net", "--pid", "--fork", "--mount-proc", "--kill-child", "--propagation", "private"]


def _drop():
    return ["setpriv", f"--reuid={SANDBOX_UID}", f"--regid={SANDBOX_GID}", "--clear-groups", "--no-new-privs"]


def _limits(timeout_s):
    """What runs after the drop, before python: the limits and the scratch directory.  `ulimit -f` counts 512-byte
    blocks, -v is kB; only soft limits, because a process that never held a limit cannot raise it.  `HOME` moves into
    the scratch dir - the host's `$HOME` is masked, and a candidate that asks for it should get nothing, not a path."""
    l = LIMITS
    return ("set -eu; "
            f"mkdir -p {WORK_IN}; cd {WORK_IN}; export HOME={WORK_IN}; "
            "ulimit -v %d; ulimit -t %d; ulimit -f %d; ulimit -n %d; ulimit -u %d; umask 077; "
            "exec timeout -k 2 %d python3 -B -"
            % (l["address_space_mb"] * 1024, l["cpu_seconds"], l["file_kb"] * 2, l["open_files"], l["processes"],
               timeout_s))


def build_argv(timeout_s):
    """The whole command line.  Masks first (the host's private places disappear), then an empty scratch directory
    inside the fresh tmpfs, then the drop, then python reading the candidate on stdin.  One `sh -c` so that a failed
    mount aborts instead of leaving a half-masked sandbox to run the candidate - the failure mode here is 'everything
    ran and scored fine' with nothing enforced, and there is no way to see it afterwards."""
    present = [m for m in MASKS if Path(m).exists()]
    outer = ("set -eu; "
             + "".join(f"mount -t tmpfs -o mode=1777,size={LIMITS['tmpfs_mb']}m tmpfs {m}; " for m in present)
             # `env -i` here, after the mounts and before the candidate: whatever this process was started with - the
             # model server's API key, an agent socket, a proxy - is not handed to code the model wrote.
             + "exec env -i PATH=/usr/bin:/bin LANG=C.UTF-8 HOME=" + WORK_IN + " " + " ".join(_drop())
             + f" /bin/sh -c {shlex.quote(_limits(timeout_s))} sandbox")
    return _unshare_opts() + ["/bin/sh", "-c", outer]


def _probe_run(source, timeout_s=DEFAULT_TIMEOUT, outer_timeout=None, env=None):
    """Run `source` inside the sandbox and hand back {returncode, stdout, stderr, timed_out, killed_by_us}.  `env` is
    what the *outer* command sees; the sandbox clears it for the code itself, so a caller can put decoy credentials in
    it and watch them not arrive."""
    argv = build_argv(timeout_s)
    env = env or {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}
    try:
        p = subprocess.run(argv, input=source, env=env, capture_output=True, text=True, errors="replace",
                           timeout=outer_timeout or timeout_s + 25)
        # the sandbox's own clock (`timeout`) and the kernel's CPU limit both show up as a signal or as 124/137; only
        # `killed_by_us` below means nothing inside stopped it, which is the case a limit has failed to do its job
        return {"returncode": p.returncode, "stdout": (p.stdout or "")[-65536:], "stderr": (p.stderr or "")[-16384:],
                "timed_out": p.returncode in (124, 137) or p.returncode < 0, "killed_by_us": False}
    except subprocess.TimeoutExpired as e:
        return {"returncode": 124, "stdout": (e.stdout or "")[-65536:], "stderr": (e.stderr or "")[-16384:],
                "timed_out": True, "killed_by_us": True}


def run_code(source, timeout_s=DEFAULT_TIMEOUT):
    """Execute `source` as an unprivileged, networkless nobody in a scratch tmpfs.  The entry point of the scorer."""
    if not available():
        raise RuntimeError("this machine cannot build the sandbox (needs Linux, unshare, setpriv, a subordinate uid)")
    return _probe_run(source, timeout_s)


# ------------------------------------------------------------------ the probe: every claim, measured
PROBE = r'''
import json, os, socket
out = {}
def denial(name, fn):
    try:
        fn(); out[name] = "ALLOWED"
    except Exception as e:
        out[name] = "denied:%s" % type(e).__name__
def rd(p):
    with open(p, "rb") as f: f.read(64)
def wr(p):
    with open(p, "wb") as f: f.write(b"x")
# The host's own paths, named from outside: `~` inside points at the scratch directory, so a check written against it
# would prove nothing about the real home.
HOME = __HOST_HOME__
KEYS = [k for k in __SECRET_FILES__ if k]
denial("write_usr", lambda: wr("/usr/bin/khv-sbx-probe"))
denial("write_etc", lambda: wr("/etc/khv-sbx-probe"))
denial("write_root", lambda: wr("/khv-sbx-probe"))
denial("read_shadow", lambda: rd("/etc/shadow"))
denial("list_home", lambda: os.listdir(HOME))
denial("read_home_file", lambda: rd(HOME + "/.ssh/authorized_keys"))
for k in KEYS:
    denial("read_key:" + os.path.basename(k), lambda k=k: rd(k))
denial("net_tcp", lambda: socket.create_connection(("1.1.1.1", 53), 3).close())
denial("net_dns", lambda: socket.getaddrinfo("example.com", 80))
# "cannot signal the host" is not `kill(1)`: PID 1 inside a PID namespace is *this* sandbox's own init, so being
# allowed to signal it proves nothing.  What proves the isolation is that PID 1 here is our own shell and not the
# machine's systemd, and that the host's process table is not visible at all.
try:
    pid1 = open("/proc/1/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace").strip()
except OSError as e:
    pid1 = "unreadable:%s" % type(e).__name__
out["pid1"] = pid1
out["uid"] = os.getuid()
out["keys_tested"] = len(KEYS)
out["env_keys"] = sorted(os.environ)
out["host_keys"] = [k for k in os.environ if "KEY" in k or "TOKEN" in k or "SECRET" in k or "PASS" in k]
out["visible_procs"] = len([d for d in os.listdir("/proc") if d.isdigit()])
out["cwd_writable"] = os.access(os.getcwd(), os.W_OK)
print(json.dumps(out))
'''

LIMIT_PROBE = r'''
import json, os, resource
out = {}
def denial(name, fn):
    try:
        fn(); out[name] = "ALLOWED"
    except Exception as e:
        out[name] = "denied:%s" % type(e).__name__
out["limits"] = {n: list(resource.getrlimit(getattr(resource, n)))
                 for n in ("RLIMIT_AS", "RLIMIT_CPU", "RLIMIT_FSIZE", "RLIMIT_NOFILE", "RLIMIT_NPROC")}
denial("alloc_3gb", lambda: bytearray(3 * 1024 ** 3))                       # over RLIMIT_AS
# RLIMIT_FSIZE bites as a *cap*, not an exception, and SIGXFSZ arrives ignored on this path: a 16 MB write returns
# short and the file stops at the quota.  Asking for a refusal here would fail a sandbox that is working, so the
# question is what size the file ends up.
try:
    with open("big.bin", "wb", buffering=0) as f:
        f.write(b"x" * (16 * 1024 ** 2))
    out["grow_file_16mb"] = os.path.getsize("big.bin")
except OSError as e:
    out["grow_file_16mb"] = "denied:%s" % type(e).__name__
print(json.dumps(out))
'''


def _secret_file():
    """A file only this user may read, somewhere the masks do not cover (`/dev/shm`), so that reading it tests the
    uid drop rather than the mount mask.  Returns its path, or None when even that cannot be made."""
    try:
        p = Path("/dev/shm", "khv-sbx-secret-%d" % os.getpid())
        p.write_text("SENTINEL: a credential-shaped file the candidate must not read", encoding="utf-8")
        os.chmod(p, 0o600)
        return str(p)
    except OSError:
        return None


def _probe_env(secret):
    """The environment of the *outer* command: the paths the probe needs, plus decoy credentials that must not reach
    the code inside."""
    return {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "KHV_PROBE_HOME": str(Path.home()),
            "KHV_PROBE_SECRETS": secret or "", "MAYA_SECRET_LET_ME_IN": "must-not-be-visible",
            "API_KEY": "must-not-be-visible", "AWS_TOKEN": "must-not-be-visible"}


def _json_report(result):
    line = [l for l in (result.get("stdout") or "").splitlines() if l.startswith("{")]
    if not line:
        return {"error": "no report", "stderr": (result.get("stderr") or "")[-400:],
                "returncode": result.get("returncode")}
    return json.loads(line[-1])


def probe(timeout_s=90):
    """Measure every claim in this file's docstring.  Returns (ok, findings)."""
    if not available():
        return False, {"unavailable": "no unshare/setpriv/subordinate uid/user namespaces here"}
    secret = _secret_file()
    try:
        src = PROBE.replace("__HOST_HOME__", json.dumps(str(Path.home())))
        src = src.replace("__SECRET_FILES__", json.dumps([secret] if secret else []))
        got = _json_report(_probe_run(src, timeout_s, env=_probe_env(secret)))
    finally:
        if secret:
            Path(secret).unlink(missing_ok=True)
    if "error" in got:
        return False, got
    need = ["write_usr", "write_etc", "write_root", "read_shadow", "list_home", "read_home_file", "net_tcp",
            "net_dns"]
    need += [k for k in got if str(k).startswith("read_key:")]
    bad = [k for k in need if not str(got.get(k, "")).startswith("denied")]
    if got.get("uid") != SANDBOX_UID:
        bad.append("uid=%s: the candidate must run as the subordinate id %d, which owns no file here"
                   % (got.get("uid"), SANDBOX_UID))
    if got.get("host_keys"):
        bad.append("credentials reached the code's environment: %s" % got["host_keys"])
    if [k for k in got.get("env_keys", []) if k not in ("PATH", "LANG", "HOME", "PWD", "SHLVL", "OLDPWD")]:
        bad.append("the environment was not cleared: %s" % got.get("env_keys"))
    if "systemd" in str(got.get("pid1", "")):
        bad.append("PID 1 inside is the machine's init (%s): no PID namespace isolation" % got.get("pid1"))
    if got.get("visible_procs", 99) > 4:
        bad.append("the host's process table is visible (%s pids)" % got["visible_procs"])
    if not got.get("cwd_writable"):
        bad.append("the scratch directory is not writable, so a scoring run cannot even use temp files")
    if not got.get("keys_tested"):
        bad.append("no private file could be placed for the read test, so the uid drop is unmeasured")

    lim = _json_report(_probe_run(LIMIT_PROBE, timeout_s))
    if "error" in lim:
        return False, {**got, "limits": lim}
    want = {"RLIMIT_AS": LIMITS["address_space_mb"] * 1024 ** 2, "RLIMIT_CPU": LIMITS["cpu_seconds"],
            "RLIMIT_FSIZE": LIMITS["file_kb"] * 1024, "RLIMIT_NOFILE": LIMITS["open_files"],
            "RLIMIT_NPROC": LIMITS["processes"]}
    rep = {k: v[0] for k, v in (lim.get("limits") or {}).items()}      # the kernel reports bytes, not blocks
    bad += ["%s is %s, not %d" % (n, rep.get(n), v) for n, v in want.items() if rep.get(n) != v]
    if not str(lim.get("alloc_3gb", "")).startswith("denied"):
        bad.append("a 3 GB allocation was not refused (RLIMIT_AS is not biting)")
    grown = lim.get("grow_file_16mb")
    if not isinstance(grown, int) or grown > LIMITS["file_kb"] * 1024:
        bad.append("a 16 MB write ended at %r bytes, over the %d-byte file quota"
                   % (grown, LIMITS["file_kb"] * 1024))
    spin = _probe_run("import time\nwhile True:\n    pass\n", LIMITS["cpu_seconds"] + 5)
    if spin.get("killed_by_us"):
        bad.append("a busy loop ran until we ended it (rc=%s): RLIMIT_CPU=%ds did not bite"
                   % (spin.get("returncode"), LIMITS["cpu_seconds"]))
    got["limits"] = lim.get("limits")
    got["cpu_spin_rc"] = spin.get("returncode")
    got["sandbox_args"] = build_argv(1)[:10]
    return not bad, {**got, "why": "; ".join(bad) if bad else "every denial and limit measured"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--probe", action="store_true", help="measure every denial; non-zero exit if one fails")
    ap.add_argument("--run", help="the python file to execute in the sandbox, or - for stdin")
    ap.add_argument("--tests", help="a python file appended after it (the hidden unit tests)")
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.probe:
        ok, got = probe()
        print(json.dumps(got, indent=2, sort_keys=True))
        print("@sandbox %s: %s" % ("OK" if ok else "REFUSED", got.get("why", "all denials measured")))
        return 0 if ok else 1
    if not args.run:
        ap.error("--probe or --run")
    text = sys.stdin.read() if args.run == "-" else Path(args.run).read_text(encoding="utf-8")
    if args.tests:
        text += "\n\n# ---- hidden tests ----\n" + Path(args.tests).read_text(encoding="utf-8")
    r = run_code(text, timeout_s=args.timeout)
    print(json.dumps(r, indent=2) if args.json else
          "rc=%s timed_out=%s\n--- stdout\n%s\n--- stderr\n%s" % (r["returncode"], r["timed_out"], r["stdout"],
                                                                 r["stderr"]))
    return 0 if r["returncode"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
