"""The setup's side of its screen (tools/setup_tui.py): setup.UI while the screen runs.  setup.py's output functions
hand a Bridge what they would print, ask and run; it queues all of it for the screen in order, runs the commands with
their output on the screen as it comes, and keeps what the terminal gets when the screen closes (summary) and
maya-setup.log.  Nothing here draws: the screen reads `events`, and answers questions through their Future.
LoadWatch reads how far Maya's start is from its engine log, for the dashboard's loading box (setup_dash.py).
"""
from __future__ import annotations

import os
import queue
import re
import signal
import subprocess
import threading
import time
from concurrent.futures import Future
from pathlib import Path

TAIL = 40                                               # the output lines a summary keeps of a step that stopped
SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"                       # the screen's spinner (setup_tui's card, setup_dash's loading box)
# the GLM engine's start, in its log: each GPU's expert tiers warmed up in turn - "glm fast: CUDA2 warming the expert
# tiers 40% (5.4 of 13.4 GB, 11 s)", then "glm fast: CUDA2 tiers warm: 1152 experts (13.4 GB) in 29 s"; (Kestrel)
# maya-hy4 says its routed experts' load in the same words ("maya-hy4: CUDA0 warming the expert tiers ...")
WARMING = re.compile(r"(?:glm fast|maya-hy4): (\S+?)(\d+) warming the expert tiers \d+% \(([\d.]+) of ([\d.]+) GB")
WARMED = re.compile(r"(?:glm fast|maya-hy4): (\S+?)(\d+) tiers warm: \d+ experts \(([\d.]+) GB\)")
MEASURE_LEFT = re.compile(r"measuring this PC: \d+ of \d+ choices done in \d+ s - about (\d+) s more")
# (Kestrel) maya-hy4's first start's drafting trials (each a load of its own, its GPU lines too) say how each
# choice did - "drafting trial: the MTP block 21.50 tokens/s (192 tokens; load 11 s; 1886 of 20992 routed experts in
# VRAM, ...)" or "drafting trial: the DFly2 drafter does not load beside this start (...)" - and how many are done
CHOICES = re.compile(r"measuring this PC: (\d+) of (\d+) choices done")
TRIAL = re.compile(r"drafting trial: (.+?) ([\d.]+) tokens/s \(\d+ tokens; load \d+ s; (\d+) of (\d+) routed experts")
TRIAL_NO = re.compile(r"drafting trial: (.+?) does not load beside this start")
# The stages of a start, as the engines themselves say them: the loading box shows the last one it has seen, which
# is what an engine without per-GPU warm-up lines (NemoChonk, MiniMax, Inkling, Ling, Qwen4 MoE) still tells the
# user where the start is.  Anchors are the engines' own words, not a guess: a line that says nothing of the start
# sets nothing.  (maya-ds4, GLM and maya-hy4 measure each GPU's share instead - the WARMING lines above.)
STAGES = (
    (re.compile(r"PLE on|expert arena:"), "loading the experts into RAM and locking part of them for the GPU"),
    (re.compile(r"\bloading \d+ experts"), "reading the experts into RAM and VRAM"),        # (maya-ds4's own words)
    (re.compile(r"helper CUDA\d+ holds \d+ experts"), "filling the helper GPU's expert pool"),   # (maya-ds4, rig)
    (re.compile(r"helper CUDA\d+: \d+ experts in \("), "the experts are loaded"),                # (the pool is full)
    (re.compile(r"expert cache \d+ slots"), "filling the GPU's expert cache"),
    (re.compile(r"rhelper connected"), "connecting the helper GPU"),                        # (maya-nemochonk)
    (re.compile(r"loaded in [\d.]+ s, \d+ of \d+ experts in VRAM"),                          # (maya-mm3)
     "the experts are loaded: the engine's last checks"),
    (re.compile(r"session is up|backend .*: .*; ready in [\d.]+ s"), "the engine's last checks - almost ready"),
)


def measure_said(line: str) -> str:
    """maya-hy4's "measuring this PC once" line in plain words, with roughly how long it takes on this kind of PC
    (serve/server.py's narrate_start says the same): the drafting trial - each choice loaded and timed on a few short
    answers - or the CPU lane's 4-bit copies and the prompt route."""
    if "before the first answer: drafting" in line:
        m = re.search(r"drafting \(([^:()]*):", line)
        n = len(m.group(1).split(", ")) if m else 3
        return (f"which drafting answers fastest: {n} choices, each loaded and timed on a few short answers - "
                f"roughly {HY4_TRIAL_TIME.get(n, HY4_TRIAL_TIME[3])}")
    return "the CPU lane's 4-bit copies and the prompt route - roughly " + HY4_LANE_TIME


# (roughly how long maya-hy4's first-start measurements take - measured on a GPU holding the whole model and on GPUs
#  with the CPU lane; serve/server.py's HY4_TRIAL_TIME / HY4_LANE_TIME are the same)
HY4_TRIAL_TIME = {2: "about a minute", 3: "one to two minutes"}
HY4_LANE_TIME = "one minute"


def output_text(line: bytes) -> str:
    """Decode command output bytes to text.  Tries UTF-8 first.  On Windows, falls back to the console's OEM code page
    (e.g., CP932/Shift-JIS for MSVC cl.exe output) to prevent garbled text."""
    try:
        return line.decode("utf-8")
    except UnicodeDecodeError:
        return line.decode("oem" if os.name == "nt" else "utf-8", "replace")


def curl_meter(line: str):
    """(share done, what to show) from a line of curl's progress meter, or None.  Its columns: % Total, Total,
    % Received, Received, % Xferd, Xferd, Dload, Upload, Time Total, Spent, Left, Current - e.g.
    ' 12 31.2G   12 3900M    0     0  85.1M      0  0:06:15  0:00:45  0:05:30 88.2M'."""
    f = line.split()
    if len(f) != 12 or not (f[0].isdigit() and f[2].isdigit()):
        return None
    return int(f[0]) / 100, f"{f[3]}B of {f[1]}B, {f[11]}B/s, {f[10]} left"


def describe(cmd: list) -> str:
    """What a command does, for the card."""
    name = Path(cmd[0]).stem.lower()
    if name == "curl" and "-o" in cmd[:-1]:
        return f"Downloading {Path(cmd[cmd.index('-o') + 1]).name}"
    if name == "cmake":
        return "Compiling" if "--build" in cmd else "Configuring the build"
    if name.startswith("python") and cmd[1:3] == ["-m", "pip"]:
        return "Installing Python packages"
    return f"Running {Path(cmd[1]).name if name.startswith('python') and len(cmd) > 1 else Path(cmd[0]).name}"


class LoadWatch:
    """How far the model's start is, from the engine log (read from where it stood when the start began): the warm-up
    of each GPU's expert tiers - the bulk of a start, one GPU after the other - in GB.  `gpus`: the start's, in the
    order the engine numbers its parts (its CUDA0 is the first); `vram`: each one's GB of VRAM, by its number."""

    def __init__(self, path, gpus, vram=None):
        self.path, self.gpus, self.vram = path, list(gpus) or [0], dict(vram or {})
        try:
            self.pos = os.path.getsize(path) if path else 0
        except OSError:
            self.pos = 0
        self.reset()

    def reset(self) -> None:
        """A start (or a reload) begins: nothing warm yet, nothing confirmed, the spinner at its first frame."""
        self.parts, self.t0 = {}, time.monotonic()      # the part's number -> [GB warm, GB in all]
        self.stage = None                               # the last start stage the log confirmed (plain words)
        self.measured = False                           # a WARMING/WARMED line was seen: the share is measured
        self.tick = 0                                   # the loading box's spinner frame (one read = one second)
        self.measuring = False                          # (maya-hy4's first start on a PC: its choices measured once -
        self.measure_left = None                        #  what, in plain words; the seconds left, at this PC's pace)
        self.hy4 = False                                # (Kestrel) maya-hy4's log: its drafting trials beside the GPUs
        self.choices = None                             # its drafting choices measured: (done, of)
        self.trials = []                                # each one's (name, tokens/s or None: did not load, experts
                                                        #  on the GPU, routed experts in all)

    def read(self) -> None:
        """The log's new lines (on the screen's thread, once a second: a few KB)."""
        try:
            with open(self.path, "rb") as f:
                f.seek(self.pos)
                chunk = f.read()
        except (OSError, TypeError):
            return
        cut = chunk.rfind(b"\n") + 1
        self.pos += cut
        self.tick += 1                                  # (the box draws on every read: the spinner moves with it)
        for line in chunk[:cut].decode("utf-8", "replace").splitlines():
            if line.startswith("maya-hy4"):
                self.hy4 = True
            for pat, said in STAGES:                    # (the latest stage the log confirms; none it does not)
                if pat.search(line):
                    self.stage = said
                    break
            if m := TRIAL.search(line):
                self.trials.append((m.group(1), float(m.group(2)), int(m.group(3)), int(m.group(4))))
                self.parts = {}                         # (the trial's load is over: the next load's GPU rows anew)
            elif m := TRIAL_NO.search(line):
                self.trials.append((m.group(1), None, 0, 0))
                self.parts = {}
            if m := CHOICES.search(line):
                self.choices = (int(m.group(1)), int(m.group(2)))
            if m := WARMING.search(line):
                self.parts[int(m.group(2))] = [float(m.group(3)), float(m.group(4))]
                self.measured = True
            elif m := WARMED.search(line):
                self.parts[int(m.group(2))] = [float(m.group(3))] * 2
                self.measured = True
            elif "measuring this PC once, before the first answer" in line:
                self.measuring, self.measure_left, self.choices = measure_said(line), None, None
            elif m := MEASURE_LEFT.search(line):
                self.measure_left = int(m.group(1))
            elif "measured this PC once in" in line:   # (the trials done: the start's own load comes next)
                self.measuring, self.measure_left, self.choices, self.parts = False, None, None, {}

    def total(self) -> tuple:
        """(the GB the start warms in all, whether it is known): each part's as the engine said; one not started yet
        as the parts so far per GB of their VRAM, times its own (a 16 GB card after the 3090: 2/3 of its part, not
        all of it) - without the VRAMs, as their mean."""
        known = {k: whole for k, (_, whole) in self.parts.items()}
        waiting = [k for k in range(len(self.gpus)) if k not in known]
        vram = [self.vram.get(self.gpus[k]) if k < len(self.gpus) else None for k in [*known, *waiting]]
        if not waiting or not known:
            return sum(known.values()), not waiting
        if all(vram):
            per = sum(known.values()) / sum(vram[:len(known)])
            return sum(known.values()) + per * sum(vram[len(known):]), False
        return sum(known.values()) * (1 + len(waiting) / len(known)), False

    def fraction(self):
        """The share of the start done (None: no engine log to tell)."""
        if not self.path:
            return None
        if not self.parts:
            return 0.0
        return min(1.0, sum(done for done, _ in self.parts.values()) / max(self.total()[0], 1e-9))


class LoadGpus:
    """The GPUs' memory while the model loads, from the same collectors the dashboard's sampler uses
    (serve/telemetry.py: the AMD cards' amdgpu sysfs files, the NVIDIA cards' NVML reader process, an Intel card
    read as an AMD one) - but read in the process that draws the screen.  It has to be: the server binds its
    socket only after the engine is ready (serve/server.py, main: serve() comes after the start), so /metrics
    answers nothing of the loading - the loading box would sit on its spinner with no reading at all.
    One background thread reads once a second and the screen only copies the last readings, so drawing never
    waits on hardware.  `gpus`: the start's, in the order the engine numbers them (its CUDA0 is the first -
    telemetry maps a HIP number to its card by the KFD topology, never by a DRM card number); `backend`: the
    config's ("hip", "cuda", "intel") - without one only the AMD sysfs is tried, which needs no subprocess.
    A reader that fails FAILS times in a row is dropped; stop() ends the thread and the NVML child."""

    FAILS = 5                                    # failures in a row that retire one card's reader

    def __init__(self, gpus, backend=None, tel=None, interval: float = 1.0):
        self.gpus = [int(g) for g in (gpus or [0])]
        self.backend = (backend or "").lower() or None
        self._tel, self.interval = tel, interval
        self._names: dict = {}                   # index -> the card's own name (read once: it does not change)
        self._snap: dict = {}                    # index -> (bytes used, bytes in all): the last reading
        self._readers: dict = {}
        self._nvml = None                        # the NVML reader process, when one was asked for
        self._thread, self._stop = None, threading.Event()

    def _open(self) -> None:
        """One reader per GPU, once (the cards do not change while the model loads)."""
        tel = self._tel
        if tel is None:
            try:
                from serve import telemetry as tel_mod
            except ImportError:
                return
            self._tel = tel = tel_mod
        for i in self.gpus:
            card = None
            if self.backend in (None, "hip"):
                card = tel.amd_card(i) if hasattr(tel, "amd_card") else None
                if card is not None and not card.ok():
                    card = None
            if card is None and self.backend == "intel" and hasattr(tel, "intel_card"):
                card = tel.intel_card(i)
                card = card if card is not None and card.ok() else None
            if card is None and self.backend == "cuda":     # (the NVML reader: a child process of its own, asked
                card = tel.gpu_reader(i)                    #  for once here and ended by stop(), not per reading)
                self._nvml = tel._reader()
            if card is not None and card.ok():
                self._readers[i] = card
                try:
                    self._names[i] = card.name()
                except Exception:  # noqa: BLE001 - an unnamed card still shows its memory
                    pass

    def start(self) -> None:
        """Reading now (the loading box asks on every draw; only the first starts the thread).  Nothing readable:
        no thread at all - the box falls back to the stage, the spinner and the time."""
        if self._thread is not None or self._stop.is_set():
            return
        self._open()
        if not self._readers:
            self._stop.set()
            return
        self._thread = threading.Thread(target=self._loop, name="load-gpus", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        fails: dict = {}
        while not self._stop.wait(self.interval):
            for i, card in list(self._readers.items()):
                try:
                    r = card.read() or {}
                    if r.get("mem_used") is None and r.get("mem_total") is None:
                        raise OSError("the card gave no memory reading")
                    self._snap[i] = (r.get("mem_used"), r.get("mem_total"))
                    fails[i] = 0
                except Exception:  # noqa: BLE001 - one card's reading must not end the others, or the thread
                    fails[i] = fails.get(i, 0) + 1
                    if fails[i] >= self.FAILS:
                        self._readers.pop(i, None)
                        self._snap.pop(i, None)         # (its last reading must not sit there as if it were current)
            if not self._readers:
                return                                    # (every card gave up: nothing left to read)

    def readings(self) -> dict:
        """{index: (name or None, bytes used, bytes in all)} - the last reading of each card ({}: nothing read).
        The values are the cards' own, current: an integrated card's are its shared pool once (its VRAM and GTT
        summed by the collector, serve/telemetry.py's _Amd), never the same RAM counted beside it."""
        return {i: (self._names.get(i), u, t) for i, (u, t) in self._snap.items()}

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def stop(self) -> None:
        """The dashboard's own numbers are on screen (or the screen closed): the loading readings end here -
        the NVML child with them.  A later reload needs none of this: the server answers /metrics by then."""
        self._stop.set()
        t, self._thread = self._thread, None
        if t is not None and t.is_alive():
            t.join(self.interval + 0.5)
        if self._nvml is not None:
            try:
                self._nvml._stop()
            except Exception:  # noqa: BLE001 - a child that will not end dies with the process
                pass
            self._nvml = None


class Bridge:
    """setup.UI while the screen runs: what the setup's thread prints, asks and runs, queued for the screen in order.
    Each method returns something false when it does not take it - the screen has closed and the caller is not the
    setup's thread - and the caller prints it as without the screen.  After a stop the setup's thread ends at its
    next line (KeyboardInterrupt)."""

    def __init__(self, log_path: Path | None):
        self.events: queue.SimpleQueue = queue.SimpleQueue()
        self.entries: list = []                         # (step, kind, text): what a summary is made of
        self.step_no = 0
        self.failure = None                             # fail()'s (message, hint)
        self.log = open(log_path or os.devnull, "w", encoding="utf-8", buffering=1)   # (None: a start, no setup log)
        self.thread: threading.Thread | None = None     # the setup's
        self.proc: subprocess.Popen | None = None       # the command running now: a stop ends it
        self.interrupted: subprocess.Popen | None = None   # the one a stop interrupted
        self.stopped = threading.Event()
        self.closed = False

    def _here(self) -> bool:
        if threading.current_thread() is self.thread:
            if self.stopped.is_set():
                raise KeyboardInterrupt
            return True
        return not self.closed

    def _note(self, kind: str, text: str) -> None:
        self.entries.append((self.step_no, kind, text))
        self.log.write(("\n" if kind == "step" else "") + text + "\n")

    def _wait(self, *event):
        fut = Future()
        self.events.put((*event, fut))
        return fut.result()                             # the screen's answer; a stop raises KeyboardInterrupt here

    def _emit(self, event: tuple, text: str | None = None) -> bool:
        """`event` for the screen, `text` (the line printed without it) for the log and the summary."""
        if not self._here():
            return False
        if text is not None:
            self._note(event[0], text)
        self.events.put(event)
        return True

    def say(self, msg=""):
        return self._emit(("say", str(msg)), str(msg))

    def step(self, n, title):
        if self._here():
            self.step_no = n
        return self._emit(("step", n, title), f"=== Step {n}: {title} ===")

    def model(self, name):
        """The model this setup or start is for, once it is known: the line under the logo names it (no log line)."""
        return self._emit(("model", str(name)))

    def ok(self, msg):
        return self._emit(("ok", str(msg)), f"  [ok] {msg}")

    def warn(self, msg):
        return self._emit(("warn", str(msg)), f"  [!]  {msg}")

    def progress(self, msg=None, frac=None):
        return self._emit(("progress", msg, frac))

    def fail(self, msg, hint=None):
        """Shown until it is read; then the setup ends (SystemExit), and run() prints it once the screen is gone."""
        if not self._here():
            return False
        self.failure = (msg, hint)
        self.log.write(f"\n  [X]  {msg}\n" + (f"       {hint}\n" if hint else ""))
        self._wait("fail", str(msg), hint)
        raise SystemExit(1)

    def ask(self, question, choices, default):
        if not self._here():
            return None
        question = question.strip()
        answer = self._wait("ask", question, list(choices), default)
        self._note("answer", f"  {question} {answer}")
        return answer

    def choose(self, question, intro, options, default, outro=()):
        if not self._here():
            return None
        pick = self._wait("choose", question, list(intro), list(options), default, list(outro))
        self._note("answer", f"  {question} {pick + 1}) {options[pick][0]}")
        return pick

    def run(self, cmd, cwd=None, env=None, keep=True, parent_pipe=False, sink=None):
        """The command with its output on the screen as it comes (stdin closed: nothing can wait for a key).  keep:
        its output also into the log and the summary (not the server's: it runs for days - "live" on the screen).
        parent_pipe: Maya's server - its stdin a pipe from here instead (--parent-pipe: it stops when this process
        ends, however it ends), and on Windows in a job object that ends it with this process (setup.end_with_me).
        sink: a compile step - each line goes to it (setup.BuildLog: a log file and one progress line), not to the
        screen."""
        if not self._here():
            return None
        self.events.put(("run", cmd))
        own = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        if parent_pipe:
            cmd = list(cmd) + ["--parent-pipe"]
        with subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.PIPE if parent_pipe else subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0, **own) as p:
            if parent_pipe:
                import setup
                setup.end_with_me(p)
            self.proc = p
            rest = b""
            while chunk := p.stdout.read(1 << 16):
                rest += chunk
                # a line ends at \n (or \r\n); a lone \r rewrites it (curl's meter); a last \r may be half of a \r\n
                cut = len(rest) - rest.endswith(b"\r")
                parts = re.split(rb"(\r\n|\n|\r)", rest[:cut])
                rest = parts.pop() + rest[cut:]
                for text, end in zip(parts[::2], parts[1::2]):
                    if sink is not None:
                        sink(output_text(text))
                    else:
                        self._output(output_text(text), end == b"\r", keep)
            if rest.strip(b"\r\n"):
                if sink is not None:
                    sink(output_text(rest).rstrip("\r\n"))
                else:
                    self._output(output_text(rest).rstrip("\r\n"), False, keep)
        self.proc = None
        self.events.put(("ran", p.returncode))
        if self.stopped.is_set():
            raise KeyboardInterrupt
        return subprocess.CompletedProcess(cmd, p.returncode)

    def _output(self, line: str, rewrite: bool, keep: bool = True) -> None:
        if rewrite:
            self.events.put(("status", line))
            return
        if keep:
            self._note("out", line)
        self.events.put(("out" if keep else "live", line))

    def serve(self, cmd, env, info: dict):
        """Maya's server, after the setup, on the same screen until it ends: its exit code.  `info`: what the screen
        shows of it (maya.py, server_command)."""
        if not self._here():
            return None
        self.events.put(("serve", info))
        return self.run(cmd, env=env, keep=False, parent_pipe=True).returncode

    def stop(self) -> None:
        """Stopped on the screen: the command running now gets Ctrl+C's SIGINT, with its children (the server closes
        the engine; finish() ends what is left), anything else this process started ends (the engine the tuning loads:
        without the screen Ctrl+C reached it too), and the setup's thread ends at its next line."""
        self.stopped.set()
        p = self.interrupted = self.proc
        if p is not None and p.poll() is None:
            try:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
                else:
                    os.killpg(p.pid, signal.SIGINT)
            except OSError:
                pass
        try:
            import psutil                               # (step 3 installs it; the tuning's engine starts after that)
        except ImportError:
            return
        try:
            mine = {p.pid, *(c.pid for c in psutil.Process(p.pid).children(recursive=True))} if p is not None else set()
        except psutil.Error:
            mine = set()
        for child in psutil.Process().children(recursive=True):
            try:
                if child.pid not in mine:
                    child.terminate()
            except psutil.Error:
                pass

    def finish(self, timeout: float = 20) -> None:
        """After a stop, with the screen gone: the command it interrupted gets `timeout` seconds to end, then it ends
        by force (with its children)."""
        p = self.interrupted
        if p is None or os.name == "nt":                # (taskkill /F ended it already)
            return
        try:
            p.wait(timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                pass

    def summary(self, whole: bool) -> list:
        """The steps with their results and answers; `whole`: also the last step's messages and the end of its
        output (the setup ended there)."""
        out = [i for i, (n, kind, _) in enumerate(self.entries) if n == self.step_no and kind == "out"]
        keep = set(out[-TAIL:])
        lines = []
        for i, (n, kind, text) in enumerate(self.entries):
            if kind == "step":
                lines += ["", text]
            elif kind in ("ok", "warn", "answer") or whole and n == self.step_no and (kind == "say" or i in keep):
                lines.append(text)
        return lines
