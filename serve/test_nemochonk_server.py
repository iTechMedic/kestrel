# SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
"""serve/test_nemochonk_server.py - the shared server's NemoChonk path, without an engine.

What these pin are the three things that only show up when the real engine answers: the item that closes a
thinking block, the vision tower that lives in the engine rather than in the server, and the thinking level the
page shows when a request names none.
"""
import unittest
from unittest import mock

from serve import server as S


class ThinkClosedStaysInsideRun(unittest.TestCase):
    """(THINK_CLOSED, n) is _answer's own item and, as line 737 of server.py says, "never leaves run()".

    NemoChonk reaches it the way DeepSeek does - the server closes a long reasoning block itself when the request
    puts a ceiling on the output (NC_THINK_RESERVE_LIMIT) - so run() has to hand its stream to the one function
    that consumes the item.  When it did not, the item fell through openai_chunks' terminal branch, which reads
    x["finish"] of it, and every plain (non-streaming) NemoChonk request answered
    "malformed request (TypeError: 'int' object is not subscriptable)" - found on the rig, on the first real
    start, with streaming unaffected because a stream that never reasons does not close a block."""

    def _run(self, family_flag):
        svc = S.Service.__new__(S.Service)                     # the generator wiring only: no engine, no model
        tpl = mock.Mock()
        setattr(tpl, family_flag, True)
        for other in ("deepseek", "nemochonk", "inkling"):
            if other != family_flag:
                setattr(tpl, other, False)
        svc.template = tpl
        svc.think_end_id = 35                                  # [/THINK], as the Mistral pack names it
        items = [("event", S.Event(kind="reasoning", text="thinking")),
                 (S.THINK_CLOSED, 9),                          # the item in question
                 ("event", S.Event(kind="content", text="answer")),
                 ("done", {"finish": "stop", "completion_tokens": 3})]
        def _gen():                                # reclose_as_reasoning closes the stream it wraps: a generator
            yield from items
        with mock.patch.object(S.Service, "_answer", side_effect=lambda *a, **k: _gen()), \
             mock.patch.object(S.Service, "_as_written", side_effect=lambda x: x):
            return list(S.Service.run(svc, [], True, None, 64, {}, None))

    def test_the_item_never_reaches_the_answer(self):
        for flag in ("deepseek", "nemochonk"):
            out = self._run(flag)
            kinds = [k for k, _ in out]
            self.assertNotIn(S.THINK_CLOSED, kinds, flag)
            self.assertEqual(kinds[-1], "done", flag)
            self.assertIsInstance(out[-1][1], dict, flag)      # the terminal item, still the dict openai_chunks reads

    def test_nemochonk_is_routed_to_the_consumer(self):
        src = open("serve/server.py", encoding="utf-8").read()
        i = src.index("def run(self, ids, thinking, tools, max_new, sampling, cancel)")
        body = src[i:i + 900]
        self.assertIn('getattr(self.template, "nemochonk", False)', body.split("return answer")[0])


class VisionInTheEngine(unittest.TestCase):
    """NemoChonk's Pixtral tower runs inside maya-nemochonk, on demand, with nothing resident on a card.  The
    engine says so in its INFO line; the server has to believe it, or it reports the model as text-only and
    refuses pictures it can actually read."""

    def test_the_engine_says_vision_and_the_server_offers_pictures(self):
        src = open("serve/server.py", encoding="utf-8").read()
        self.assertIn('engine.info.get("vision") == "nemochonk"', src)
        self.assertLess(src.index('engine.info.get("vision") == "nemochonk"'),
                        src.index('engine.info.get("vision") == "off"'),
                        "the engine's own vision must be read before the tower-did-not-load branch")

    def test_the_geometry_comes_from_the_info_line(self):
        from serve import nemochonk_vision as NV
        g = NV.Geometry.from_info({"vision": "nemochonk", "vision_max_size": 1024, "vision_patch": 14})
        self.assertEqual((g.max_size, g.patch), (1024, 14))
        # a value the engine did not state stays the built-in one, and a non-number is not read as one
        d = NV.Geometry.from_info({"vision": "nemochonk", "vision_max_size": "1024"})
        self.assertEqual(d.max_size, g.__class__().max_size)


class ThinkingLevelWords(unittest.TestCase):
    """The level the page shows when a request names none: NemoChonk's template has its own words (low/high/max),
    like Qwen4's, and not Hy4's and Ling's (none/high)."""

    def test_the_template_names_its_own_default(self):
        src = open("serve/server.py", encoding="utf-8").read()
        for site in range(2):                                  # the two places that show the level
            i = src.index('getattr(svc.template, "hy4", False) or getattr(svc.template, "ling", False) or',
                          0 if site == 0 else src.index('getattr(svc.template, "hy4", False) or') + 10)
            self.assertIn('getattr(svc.template, "nemochonk", False)', src[i:i + 260],
                          "the effort words at site %d" % (site + 1))


class ModelFolderFromTheEngineArgs(unittest.TestCase):
    """The model's folder - what the Models page sizes, and what the trained-context reader looks in - comes from
    --model for an engine that reads a GGUF in place.  NemoChonk is the second of those on the AMD path after
    Qwen4; without the branch its folder is unknown and the page shows nothing."""

    def test_the_family_is_on_the_in_place_branch(self):
        src = open("serve/server.py", encoding="utf-8").read()
        self.assertIn('models.family(cfg) in ("qwen4moe", "nemochonk")', src)


if __name__ == "__main__":
    unittest.main()
