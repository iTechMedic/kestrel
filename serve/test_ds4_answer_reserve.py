"""DeepSeek's answer reserve: a client's max_tokens at or below the thinking budget no longer lets the
reasoning consume the whole capped output.

The observed failure (a real Pi coding session, 2026-12): DeepSeek with the default 32768-token thinking
budget and a harness max_tokens of 32768 wrote 32 768 reasoning tokens, never closed the thinking and
returned no answer at all (finish length); halving the budget to 16 384 restored service.  The server's
answer reserve (Service.lowered_think_budget, reserve_answer) is what keeps a capped request's answer
alive; it was gated on the Qwen4 template alone.  These tests run the real request path (prepare + run)
against DeepSeek's real template with a scripted engine that reads the thinking budget off the request's
sampling and closes the reasoning there, the way the engine does, and pin:

  * the observed 32768/32768 case: the engine is handed hard 25087 / soft 24575, the thinking closes,
    and the answer arrives (7680 tokens of answer room stay after the hard close and its forced token);
  * what the gate alone changes: with the reserve flag off for the same request, the burn reproduces -
    budget == cap, no soft, no answer (the old behaviour, kept as the contrast);
  * what must NOT change: an explicitly smaller budget, a cap above budget+reserve, no cap at all,
    thinking off, a tiny max_tokens (its own reserve branch), and MAYA_GLM_ANSWER_RESERVE /
    MAYA_GLM_THINK_RESERVE, which keep their arithmetic.

No model or GPU.  Run with: python -m unittest serve.test_ds4_answer_reserve -v
"""
from __future__ import annotations

import os
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve import server as SV
from serve.frontend import ChatTemplate, openai_to_messages
from serve.server import Service
from serve.test_loop_guard import DeepTok, DS_EOS

ROOT = Path(__file__).resolve().parents[1]
# 40 000 characters of digits: longer than the 32 768-token cap, with no sentence or line boundary for
# the soft close and no repeated block for the loop guard (every 5-character group is unique)
REASONING = "".join(f"{i:05d}" for i in range(8000))
ANSWER = "The answer is 4."


class BudgetProbeEngine:
    """The engine's thinking budget as the server writes it into the request's sampling: reasoning until
    `_think_budget` tokens, then the forced `_think_end` (GEN think_budget forces think_end as the next
    token), then the answer, then the turn's end.  A reasoning block that reaches max_new still open ends
    there: no close, no answer (the burn).  Records every call's (max_new, sampling)."""

    def __init__(self, tok, reasoning=REASONING, answer=ANSWER):
        self.tok, self.max_context = tok, 1 << 20
        self.reasoning = tok.encode(reasoning)
        self.answer = tok.encode(answer, parse_special=True) + tok.encode(DS_EOS, parse_special=True)
        self.calls: list[tuple[int, dict]] = []
        self.closed_at = None                       # reasoning tokens written before the close

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        s = dict(sampling or {})
        self.calls.append((int(max_new), s))
        budget = int(s.get("_think_budget") or 0)
        end = s.get("_think_end")
        n = 0
        if end is not None:                         # (thinking on: reasoning, close, answer)
            for t in self.reasoning:
                if n >= max_new or cancel.is_set():
                    self.closed_at = None           # (out of room with the reasoning still open)
                    return
                if budget and n >= budget:
                    break
                yield t
                n += 1
            if n >= max_new or cancel.is_set():
                self.closed_at = None
                return
            self.closed_at = n
            yield int(end)
            n += 1
        for t in self.answer:
            if n >= max_new or cancel.is_set():
                return
            yield t
            n += 1


def ask(reasoning=REASONING, thinking=True, max_tokens=32768, budget=32768, reserve_gate=True):
    """A Chat Completions request through the DeepSeek service: (service, engine, done, reasoning, answer).
    `reserve_gate` False takes the DeepSeek flag off the template - the pre-fix state of this call site."""
    tok = DeepTok()
    eng = BudgetProbeEngine(tok, reasoning)
    svc = Service(eng, tok, ChatTemplate(ROOT / "tools/ds4/chat_template.jinja"))
    if not reserve_gate:
        svc.template.deepseek = False
    svc.think_budget = budget
    messages, tools, kwargs = openai_to_messages({"messages": [{"role": "user", "content": "hi"}]})
    kwargs.update(reasoning_effort="high" if thinking else "none", enable_thinking=thinking)
    ids, actual, max_new = svc.prepare(messages, tools, kwargs, max_tokens)
    assert bool(actual) == thinking
    items = list(svc.run(ids, actual, tools, max_new, {}, threading.Event()))
    assert not [k for k, _ in items if k not in ("event", "done", "ping")], items
    evs = [v for k, v in items if k == "event"]
    done = [v for k, v in items if k == "done"][-1]
    text = lambda kind: "".join(e.text or "" for e in evs if e.kind == kind)   # noqa: E731
    return svc, eng, done, text("reasoning"), text("content")


class RequestPath(unittest.TestCase):
    """The thinking budget the server hands the engine for a DeepSeek request."""

    def test_the_observed_32768_burn_now_closes_and_answers(self):
        _, eng, done, reasoning, content = ask()
        max_new, s = eng.calls[0]
        self.assertEqual(max_new, 32768)
        self.assertEqual((s.get("_think_budget"), s.get("_think_soft")), (25087, 24575))
        self.assertEqual(eng.closed_at, 25087)                  # (the engine's forced close at the hard budget)
        self.assertEqual(reasoning, REASONING[:25087])
        self.assertEqual((content, done["finish"]), (ANSWER, "stop"))

    def test_without_the_gate_the_burn_reproduces(self):
        """The same request with the DeepSeek flag off the template: budget == cap, no soft, the reasoning
        runs to max_tokens and there is no answer (the behaviour this change removes)."""
        _, eng, done, reasoning, content = ask(reserve_gate=False)
        _, s = eng.calls[0]
        self.assertEqual(s.get("_think_budget"), 32768)
        self.assertNotIn("_think_soft", s)
        self.assertIsNone(eng.closed_at)
        self.assertEqual(reasoning, REASONING[:32768])
        self.assertEqual((content, done["finish"]), ("", "length"))

    def test_an_explicitly_smaller_budget_is_left_alone(self):
        _, eng, done, _, content = ask(reasoning="Short thought. ", thinking=True, max_tokens=32768, budget=8192)
        _, s = eng.calls[0]
        self.assertEqual((s.get("_think_budget"), s.get("_think_soft")), (8192 + SV.THINK_GRACE, 8192))
        self.assertEqual((content, done["finish"]), (ANSWER, "stop"))

    def test_a_cap_above_budget_plus_reserve_is_left_alone(self):
        _, eng, done, _, content = ask(reasoning="Short thought. ", max_tokens=65536)
        _, s = eng.calls[0]
        self.assertEqual((s.get("_think_budget"), s.get("_think_soft")), (32768 + SV.THINK_GRACE, 32768))
        self.assertEqual((content, done["finish"]), (ANSWER, "stop"))

    def test_no_client_cap_the_context_room_leaves_the_budget_alone(self):
        """No max_tokens: max_new is the context left, far above budget + reserve - the budget and the
        soft close are exactly what an unreserved request always got."""
        _, eng, done, _, content = ask(reasoning="Short thought. ", max_tokens=None)
        _, s = eng.calls[0]
        self.assertEqual((s.get("_think_budget"), s.get("_think_soft")), (32768 + SV.THINK_GRACE, 32768))
        self.assertEqual((content, done["finish"]), (ANSWER, "stop"))

    def test_thinking_off_gets_no_budget_at_all(self):
        _, eng, done, reasoning, content = ask(thinking=False, max_tokens=32768)
        _, s = eng.calls[0]
        self.assertNotIn("_think_budget", s)
        self.assertNotIn("_think_end", s)
        self.assertEqual((reasoning, content, done["finish"]), ("", ANSWER, "stop"))

    def test_a_tiny_max_tokens_keeps_the_tiny_branch_reserve(self):
        """max_tokens at THINK_TINY_LIMIT or less: the side-request branch (MAYA_GLM_THINK_RESERVE floor)
        is what already lowered the budget for every family; the answer reserve does not double-count."""
        _, eng, done, _, content = ask(max_tokens=64)
        _, s = eng.calls[0]
        reserve = max(64 // 4, min(1024, 64 // 2))              # 32: the tiny branch's own reserve
        self.assertEqual(s.get("_think_budget"), 64 - reserve - 1)
        self.assertNotIn("_think_soft", s)
        self.assertEqual((content, done["finish"]), (ANSWER, "stop"))


class ReserveArithmetic(unittest.TestCase):
    """Service.lowered_think_budget with the reserve on: the numbers, and what they guarantee."""

    def test_the_observed_case_and_the_answer_room_it_leaves(self):
        hard, soft = Service.lowered_think_budget(32768, 32768, reserve_answer=True)
        self.assertEqual((hard, soft), (25087, 24575))
        # the answer's guaranteed floor: the cap minus the hard close minus its forced token, which is the
        # reserve (8192) minus THINK_GRACE minus the forced token - grace and the close come off the reserve
        self.assertGreaterEqual(32768 - hard - 1, 8192 - SV.THINK_GRACE - 1)
        self.assertEqual(32768 - hard - 1, 7680)

    def test_smaller_budget_and_larger_cap_are_untouched(self):
        self.assertEqual(Service.lowered_think_budget(16384, 32768, reserve_answer=True),
                         (16384 + SV.THINK_GRACE, 16384))
        self.assertEqual(Service.lowered_think_budget(32768, 65536, reserve_answer=True),
                         (32768 + SV.THINK_GRACE, 32768))
        self.assertEqual(Service.lowered_think_budget(32768, None, reserve_answer=True),
                         (32768 + SV.THINK_GRACE, 32768))

    def test_the_tiny_branch_is_the_same_with_the_reserve_as_without(self):
        for max_new in (64, 512, 1024):
            self.assertEqual(Service.lowered_think_budget(32768, max_new, reserve_answer=True),
                             Service.lowered_think_budget(32768, max_new), max_new)

    def test_the_environment_overrides_keep_their_arithmetic(self):
        with mock.patch.dict(os.environ, {"MAYA_GLM_ANSWER_RESERVE": "1"}):
            for reserve in (False, True):       # (the env branch runs first: the flag cannot change it)
                self.assertEqual(Service.lowered_think_budget(32768, 32768, reserve_answer=reserve),
                                 (30719 + SV.THINK_GRACE, 30719))
        with mock.patch.dict(os.environ, {"MAYA_GLM_THINK_RESERVE": "2048"}):
            for reserve in (False, True):       # (the tiny branch's floor: same for both)
                self.assertEqual(Service.lowered_think_budget(32768, 1024, reserve_answer=reserve),
                                 (1024 - min(2048, 512) - 1, None))

    def test_the_reserve_floor_and_ceiling(self):
        # 512 at the floor (max_new 2048: a quarter is 512); the grace shrinks to half the room left (256)
        self.assertEqual(Service.lowered_think_budget(32768, 2048, reserve_answer=True), (1535 + 256, 1535))
        # 8192 at the ceiling: a cap above budget + 8192 + forced leaves the budget alone entirely
        hard, soft = Service.lowered_think_budget(32768, 65536, reserve_answer=True)
        self.assertEqual((hard, soft), (32768 + SV.THINK_GRACE, 32768))


if __name__ == "__main__":
    unittest.main()
