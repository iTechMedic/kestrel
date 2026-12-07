"""The dashboard's About > Updates: is a newer Kestrel release out, and updating this folder to it.

The check asks GitHub for the latest release of Kestrel's repository (KESTREL_REPO; a fork of Kestrel cloned from
GitHub checks its own origin instead, but never upstream's: a folder whose origin is still upstream's, as an install
updated by hand from both, checks Kestrel's) - only when the dashboard asks, at most every six hours
(MAYA_UPDATE_CHECK=0 turns it off).  Kestrel's releases are tagged kestrel-vX.Y.Z and its own version is the
KESTREL_VERSION file (VERSION stays upstream's release, shown as the build).
Updating fetches that one tag from the same repository, fast-forwards the git checkout to it, then the server ends
with UPDATE_EXIT: maya.sh /
START-MAYA.bat (maya.py) start Maya again, which compiles what changed in the engine and loads the model.  A folder
that can't do that (no git, local changes, a server started some other way) gets the reason and the steps by hand."""
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KESTREL_REPO = "iTechMedic/kestrel"        # Kestrel's GitHub repository: its releases (change it here when it moves)
UPSTREAM_REPOS = {"mw00/project-maya"}     # the project Kestrel forked: never asked for Kestrel's releases
OLD_REPOS = {"itechmedic/project-maya"}    # where Kestrel lived before (lowercase): a folder cloned from it checks KESTREL_REPO
REPO = KESTREL_REPO
ISSUES = f"github.com/{KESTREL_REPO}/issues"
UPDATE_EXIT = 75                    # the server's exit code that tells maya.py: updated, start again (EX_TEMPFAIL)
RESTART_EXIT = 76                   # ... the dashboard saved a new port: start again with the saved config
SUPERVISED = "MAYA_RESTART_ON_UPDATE"   # set by maya.py for the server it starts: it starts it again after an update
CHECK_EVERY = 6 * 3600
RETRY_AFTER = 10 * 60               # GitHub not reached: ask again after this
TAG = re.compile(r"^(?:kestrel-)?v?(\d+)\.(\d+)\.(\d+)$")   # (kestrel-v0.1.0; v0.1.0 and 0.1.0 read too)


def vtuple(v):
    m = TAG.match(str(v or "").strip())
    return tuple(int(x) for x in m.groups()) if m else None


def git(root, *args, timeout=60):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=timeout,
                          stdin=subprocess.DEVNULL)


def last_line(text: str) -> str:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    return lines[-1] if lines else "no output"


def origin_repo(root=ROOT) -> str:
    """owner/name of the GitHub repository this folder was cloned from (a fork checks its own releases)."""
    try:
        r = git(root, "remote", "get-url", "origin", timeout=10)
    except (OSError, subprocess.SubprocessError):
        return REPO
    m = re.search(r"github\.com[:/]([\w.-]+/[\w.-]+?)(?:\.git)?/?$", r.stdout.strip())
    return m.group(1) if r.returncode == 0 and m else REPO


def release_repo(root=ROOT) -> str:
    """Where this folder's releases come from: its origin on GitHub, unless that is upstream's or Kestrel's old
    repository (then Kestrel's)."""
    repo = origin_repo(root) if (Path(root) / ".git").exists() else REPO
    return REPO if repo.lower() in UPSTREAM_REPOS | OLD_REPOS else repo


def summary(notes: str) -> str:
    """A release's first sentence (the notes open with one bold summary sentence)."""
    for ln in (notes or "").splitlines():
        ln = ln.strip()
        if ln and not ln.startswith("#"):
            return re.sub(r"[*_`]", "", ln)[:300]
    return ""


class Updater:
    def __init__(self, current: str | None, root: Path = ROOT):
        self.current = current
        self.root = Path(root)
        self.lock = threading.Lock()       # one check or one update at a time
        self.latest = None                 # {"version", "url", "summary", "published"}
        self.checked = 0.0
        self.next_check = 0.0
        self.error = None
        self.state = None                  # {"state": "updating" | "failed", "to", "started", "error"}
        self.thread = None
        self.held = {}                     # tag -> this checkout already holds that release (asked of git once)

    # ---------------------------------------------------------------- is there a newer release
    def enabled(self) -> bool:
        return os.environ.get("MAYA_UPDATE_CHECK", "1") != "0"

    def check(self, force: bool = False) -> dict:
        if self.enabled() and (force or time.time() >= self.next_check):
            with self.lock:
                if force or time.time() >= self.next_check:
                    self._fetch_latest()
        return self.info()

    def _fetch_latest(self):
        repo = release_repo(self.root)
        req = urllib.request.Request(f"https://api.github.com/repos/{repo}/releases/latest",
                                     headers={"Accept": "application/vnd.github+json",
                                              "User-Agent": f"kestrel/{self.current or '?'}"})
        try:
            with urllib.request.urlopen(req, timeout=8) as r:
                rel = json.loads(r.read().decode("utf-8"))
            tag = str(rel.get("tag_name") or "")
            if not vtuple(tag):
                raise ValueError(f"the latest release's tag is not a version ({tag[:40]!r})")
            self.latest = {"version": ".".join(map(str, vtuple(tag))), "tag": tag, "url": rel.get("html_url"),
                           "summary": summary(rel.get("body") or ""), "published": rel.get("published_at"),
                           "repo": repo, "fetch": f"https://github.com/{repo}.git"}
            self.error = None
            self.checked = time.time()
            self.next_check = self.checked + CHECK_EVERY
        except urllib.error.HTTPError as e:
            if e.code != 404:
                self.error = f"GitHub could not be reached ({e.reason or e})"
                self.next_check = time.time() + RETRY_AFTER
                return
            # (404: the repository has no release yet - nothing newer, nothing wrong; ask again at the usual pace)
            self.latest, self.error = None, None
            self.checked = time.time()
            self.next_check = self.checked + CHECK_EVERY
        except (OSError, ValueError) as e:              # offline, GitHub's rate limit, a proxy: say so, ask later
            self.error = f"GitHub could not be reached ({getattr(e, 'reason', None) or e})"
            self.next_check = time.time() + RETRY_AFTER

    def holds(self, tag: str) -> bool:
        """This checkout is already at the release `tag` or past it (the tag's commit is in HEAD's history).  A release
        whose VERSION file was left at the one before (v1.1.86's) would else be offered again after every update, each
        one a model reload.  No git, no such tag here yet, a shallow clone without it: False, and VERSION decides."""
        if tag not in self.held:
            try:
                ok = ((self.root / ".git").exists() and bool(vtuple(tag))
                      and git(self.root, "merge-base", "--is-ancestor", f"refs/tags/{tag}", "HEAD",
                              timeout=20).returncode == 0)
            except (OSError, subprocess.SubprocessError):
                ok = False
            self.held[tag] = ok
        return self.held[tag]

    def newer(self) -> bool:
        cur, new = vtuple(self.current), vtuple(self.latest and self.latest["version"])
        return bool(cur and new and new > cur) and not self.holds(self.latest.get("tag") or "")

    # ---------------------------------------------------------------- can this folder update itself
    def blocker(self) -> str | None:
        """Why this install can't update itself from the page (None: it can)."""
        if not os.environ.get(SUPERVISED):
            return "this server was not started by ./kestrel.sh or START-KESTREL.bat, which start it again after an update"
        if not (self.root / ".git").exists():
            return "this folder is not a git checkout (it was downloaded as an archive)"
        try:
            r = git(self.root, "status", "--porcelain", "--untracked-files=no", timeout=20)
        except (OSError, subprocess.SubprocessError):
            return "git is not installed"
        if r.returncode != 0:
            return f"git can't read this folder ({last_line(r.stderr)})"
        if r.stdout.strip():
            return "files in this folder were changed by hand (git status lists them)"
        return None

    def info(self) -> dict:
        newer = self.newer()
        why = self.blocker() if newer else None
        state = dict(self.state) if self.state else None
        return {"current": self.current, "enabled": self.enabled(), "latest": self.latest, "newer": newer,
                "checked": self.checked or None, "error": self.error, "can_update": newer and why is None,
                "blocker": why, "state": state,
                "by_hand": ("git pull, then start Kestrel again (./kestrel.sh or START-KESTREL.bat)" if (self.root / ".git").exists()
                            else "download the new release from GitHub into a new folder")}

    def busy(self) -> bool:
        return bool(self.state) and self.state.get("state") == "updating"

    # ---------------------------------------------------------------- the update itself
    def start(self, svc) -> dict:
        """Update to the latest release on a thread (after the request in flight; new requests get a 503 meanwhile)."""
        with self.lock:                                 # two clicks: one update
            if not self.newer():
                raise ValueError("this is the latest version")
            why = self.blocker()
            if why:
                raise ValueError(f"Kestrel can't update itself here: {why}")
            if self.busy():
                raise ValueError("an update is already running")
            self.state = {"state": "updating", "to": self.latest["version"], "started": time.time(), "error": None}
            self.thread = threading.Thread(target=self._update, args=(svc, self.latest["tag"],
                                                                     self.latest.get("fetch") or "origin"), daemon=True)
            self.thread.start()
            return dict(self.state)

    def _update(self, svc, tag: str, src: str = "origin"):
        """Fetch the release's tag alone from `src` (the repository the check asked: Kestrel's, whatever this folder's
        origin is - so upstream's tags never come along), then fast-forward to it."""
        with svc.fifo:                                  # the request in flight finishes first
            print(f"[maya] updating to {tag} ...", flush=True)
            before = None
            try:
                before = git(self.root, "rev-parse", "HEAD", timeout=20).stdout.strip()
                r = git(self.root, "fetch", "--no-tags", src, f"+refs/tags/{tag}:refs/tags/{tag}", timeout=600)
                if r.returncode:
                    raise RuntimeError(f"git fetch failed: {last_line(r.stderr)}")
                r = git(self.root, "merge", "--ff-only", f"refs/tags/{tag}", timeout=120)
                if r.returncode:
                    raise RuntimeError(f"this folder can't move straight to {tag} ({last_line(r.stderr)}); "
                                       "update it by hand: git pull")
            except (OSError, subprocess.SubprocessError, RuntimeError) as e:
                err = str(e)
                print(f"[maya] the update did not happen: {err}", flush=True)
                self.state.update(state="failed", error=err, ended=time.time())
                return
            print(f"[maya] updated the files {before[:9] if before else ''} -> {tag}; Kestrel starts again (maya.py "
                  "compiles what changed in the engine, then loads the model) ...", flush=True)
            svc.close_for_restart()
            os._exit(UPDATE_EXIT)
