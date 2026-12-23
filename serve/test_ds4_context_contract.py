"""serve/test_ds4_context_contract.py - the over-context contract of a real `maya-ds4 --serve` engine
(upstream PR #2088, hand-applied for Kestrel).

An over-context GEN must be refused *before* the engine touches any conversation state, answered with ERR
*and* exactly one `DONE ... cancel ...` (a bare ERR leaves a strict DONE waiter hanging and the serve
reader waiting out its ERR_DONE_S window), and a huge max_new must not wrap past the check.  A rejected
request must leave the held conversation intact: the next continuation still reuses the state (its DONE's
`from` field), and the engine keeps answering without a restart.

Opt-in, it needs the GPU(s) and a DeepSeek pack:

    MAYA_TEST_DS4=~/kestrel-build-102/maya-ds4 \\
    MAYA_TEST_DS4_PACK=~/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS/maya-ds4 \\
    MAYA_TEST_DS4_ARGS="--tp 1 --threads on --reserve-mib 3072 --dspark on" \\
    MAYA_TEST_DS4_CTX=2048 \\
    LD_LIBRARY_PATH=~/rocm-10.2/lib MAYA_DS4_HELPER=1 MAYA_DS4_HELPER_GB=98 ... \\
        python -m unittest serve.test_ds4_context_contract -v

MAYA_TEST_DS4, MAYA_TEST_DS4_PACK           the engine and its pack (both required, else every test skips)
MAYA_TEST_DS4_CTX     (default 2048)        the context the engine starts with: a small one exercises the
                                            identical prompt_begin check without reading 256K tokens
MAYA_TEST_DS4_ARGS    (default empty)       more engine arguments (the production flags: --tp, --dspark, ...)
MAYA_TEST_DS4_READY_S (default 900)         how long the engine may take to print READY
MAYA_TEST_LOG         (optional)            keep the engine's stderr there

The engine's own environment (LD_LIBRARY_PATH, MAYA_DS4_*, HIP visible devices) is inherited from the
caller, so the run can pin the ROCm runtime and cards exactly as the production config does.  Every read
from the engine is bounded: a missing DONE fails the test after REJECT_S instead of hanging.

Without MAYA_TEST_DS4 / MAYA_TEST_DS4_PACK every test is skipped (this is what macOS CI sees).
"""
from __future__ import annotations

import os
import queue
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ENGINE = os.environ.get("MAYA_TEST_DS4", "")
PACK = os.environ.get("MAYA_TEST_DS4_PACK", "")
CTX = int(os.environ.get("MAYA_TEST_DS4_CTX", "2048"))
READY_S = float(os.environ.get("MAYA_TEST_DS4_READY_S", "900"))
GEN_S = 600.0        # a whole request (small prompts: minutes at the rig's slowest measured read speed)
REJECT_S = 15.0      # a refusal's ERR+DONE must arrive within this: the old engine's missing DONE fails here

# DONE fields (single stream): produced prompt_n prompt_ms decode_ms finish kept offered from ...
DONE_FROM = 7


def ids(n: int, base: int = 1000) -> list[int]:
    """n ordinary vocabulary ids: real tokens of the pack's range, no specials (those sit at the top of the
    DeepSeek vocabulary), deterministic so a continuation's prefix match is about state, not content."""
    return list(range(base, base + n))


@unittest.skipUnless(ENGINE and PACK, "set MAYA_TEST_DS4 and MAYA_TEST_DS4_PACK to run the over-context "
                                      "contract (needs the GPU(s) and a DeepSeek pack)")
class Ds4OverContextContract(unittest.TestCase):
    """One engine for the whole class (its start takes minutes); the tests run in name order, and later
    cases reuse the conversation state earlier ones left behind - which is the point."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.log_path = Path(os.environ.get("MAYA_TEST_LOG") or Path(cls.tmp.name) / "ds4-engine.log")
        cls.log = open(cls.log_path, "a", encoding="utf-8")
        args = [ENGINE, "--serve", "--pack", PACK, "--max-context", str(CTX),
                *shlex.split(os.environ.get("MAYA_TEST_DS4_ARGS", ""))]
        cls.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=cls.log,
                                    text=True, encoding="utf-8", bufsize=1)
        cls.lines: queue.Queue = queue.Queue()

        def pump():
            for line in cls.proc.stdout:
                cls.lines.put(line.rstrip("\n"))
            cls.lines.put(None)
        threading.Thread(target=pump, daemon=True).start()
        cls.ready = None
        end = time.time() + READY_S
        while time.time() < end:
            try:
                line = cls.lines.get(timeout=1)
            except queue.Empty:
                continue
            if line is None:
                break
            if line.startswith("READY"):
                cls.ready = line
                break
        if cls.ready is None:
            cls.proc.kill()
            cls.proc.wait(timeout=30)
            raise AssertionError(f"the engine printed no READY within {READY_S:.0f} s; log: {cls.log_path}")
        # the context READY names is what every boundary below is computed against
        cls.ctx = int(cls.ready.split()[1])

    @classmethod
    def tearDownClass(cls):
        if cls.proc.poll() is None:
            try:
                cls.proc.stdin.write("QUIT\n")
                cls.proc.stdin.flush()
                cls.proc.wait(timeout=30)
            except Exception:
                pass
        if cls.proc.poll() is None:
            cls.proc.kill()
            cls.proc.wait(timeout=30)
        cls.log.close()
        cls.tmp.cleanup()

    # ---------------------------------------------------------------- helpers
    def send(self, line: str):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def read(self, timeout: float, what: str) -> str:
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            self.fail(f"the engine said nothing for {timeout:.0f} s ({what}); log: {self.log_path}")
        if line is None:
            self.fail(f"the engine ended (exit code {self.proc.poll()}) waiting for {what}; log: {self.log_path}")
        return line

    def gen(self, max_new: int, prompt: list[int], timeout: float = GEN_S) -> dict:
        """A greedy GEN to its DONE: {"T": [ids], "DONE": [fields]}.  An ERR fails: every caller either
        expects a normal answer or uses refuse() for the ERR path."""
        self.send(f"GEN {max_new} temperature=0 {','.join(map(str, prompt))}")
        got = {"T": []}
        end = time.time() + timeout
        while True:
            line = self.read(max(0.1, end - time.time()), f"DONE of a GEN {max_new}")
            head = line.split(" ", 1)[0]
            if head == "T":
                got["T"].append(int(line.split()[1]))
            elif head == "DONE":
                got["DONE"] = line.split()[1:]
                return got
            elif head == "ERR":
                self.fail(f"ERR from the engine for a request expected to run: {line}")
            # PP / STAT / NOTE / DP / INFO: progress lines, not the request's end

    def refuse(self, max_new: int, prompt: list[int]) -> dict:
        """A GEN expected to be refused for its context: its ERR and the exactly-one cancel DONE that must
        follow it, both within REJECT_S and with no T / PP line before the ERR (nothing was read)."""
        self.send(f"GEN {max_new} temperature=0 {','.join(map(str, prompt))}")
        got = {"ERR": None, "DONE": None, "before_err": []}
        end = time.time() + REJECT_S
        while got["DONE"] is None:
            line = self.read(max(0.1, end - time.time()),
                             "the cancel DONE after the over-context ERR (PR #2088: a bare ERR hangs a "
                             "strict DONE waiter)")
            head = line.split(" ", 1)[0]
            if head == "ERR":
                if got["ERR"] is not None:
                    self.fail(f"a second ERR for one refused request: {line}")
                got["ERR"] = line
            elif head == "DONE":
                if got["ERR"] is None:
                    self.fail(f"a DONE with no ERR first for a request expected to be refused: {line}")
                got["DONE"] = line
            elif head in ("T", "PP"):
                self.fail(f"a refused request touched the model ({line!r} after the send): the over-context "
                          f"check must come before the prompt is read")
            # STAT / NOTE / DP: a refusal prints no progress of its own, but a stray one is not the contract
        self.assertIn("more than the context", got["ERR"], got["ERR"])
        f = got["DONE"].split()[1:]
        self.assertEqual("cancel", f[4], f"the refusal's DONE: {got['DONE']}")
        self.assertEqual("0", f[0], f"the refusal's DONE claims generated tokens: {got['DONE']}")
        return got

    # ---------------------------------------------------------------- the contract
    def test_a_valid_request_answers(self):
        """A request well inside the context answers normally: T lines and a DONE that counts them."""
        got = self.gen(8, ids(24))
        self.assertTrue(got["T"], "a valid request produced no tokens")
        self.assertEqual(str(len(got["T"])), got["DONE"][0], f"DONE counts: {got['DONE']}")
        self.assertEqual(str(24), got["DONE"][1])

    def test_b_boundary_request_is_accepted(self):
        """prompt + max_new exactly at the context is *not* over it (the check is >, not >=): it runs."""
        p = ids(CTX - 4)
        got = self.gen(4, p)   # the whole point: no ERR for a request that exactly fits
        self.assertTrue(got["DONE"])

    def test_c_over_context_is_refused_with_a_done(self):
        """One token over: ERR *and* the cancel DONE, no token read, within REJECT_S (the old engine
        printed ERR alone, after the state was already disturbed - a strict DONE waiter hung on it)."""
        self.refuse(5, ids(CTX - 4))

    def test_d_huge_max_new_cannot_wrap_past_the_check(self):
        """LLONG_MAX with a small prompt: the sum wrapped the old int64 check and the prompt started
        reading (PP lines); the long-long-per-side comparison refuses it."""
        self.refuse(9223372036854775807, ids(32))

    def test_e_conversation_survives_a_refusal_and_the_engine_keeps_answering(self):
        """The held conversation must be exactly as it was before the refusal: a continuation of it still
        reuses the state (DONE's from field), and the engine answers afterwards with no restart.  The old
        engine looked the state up, took or set it aside, *then* refused - the continuation came back
        from=none and read the prompt whole."""
        a = ids(32)
        first = self.gen(16, a)
        conv = a + first["T"]                      # the conversation as the state now holds it
        second = self.gen(8, conv + [777])
        self.assertGreaterEqual(int(second["DONE"][DONE_FROM]), len(conv) - 2,
                                f"the continuation did not reuse the held conversation: {second['DONE']}")
        conv2 = conv + [777] + second["T"]
        self.refuse(CTX, conv2 + ids(64, base=4000))          # refused: prompt + max_new over the context
        third = self.gen(8, conv2 + [778])
        self.assertGreaterEqual(int(third["DONE"][DONE_FROM]), len(conv2) - 2,
                                "the refusal displaced the held conversation: the continuation read the "
                                f"whole prompt again (DONE: {third['DONE']})")

    def test_f_engine_still_healthy(self):
        """After the refusals the same engine process still answers - no restart was needed."""
        self.assertIsNone(self.proc.poll(), "the engine process is gone")
        got = self.gen(6, ids(16, base=9000))
        self.assertTrue(got["T"])


if __name__ == "__main__":
    unittest.main()
