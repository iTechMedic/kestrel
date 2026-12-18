"""`phase8a-longctx.py` without a rig: its document, its scoring, its boundary arithmetic, its stop conditions.

Nothing here touches an engine. What it is for is the parts a live start cannot show you - the needle that must
survive a rebuild of the same seed, a prompt sized one token past the window, a guard that has to fire. The
sampler readings below are keyed the way `ds4-scored-run.py`'s `Sample.measure()` keys them; a fixture that
invents its own keys tests the fixture, which is how one version of this file passed with a stop condition that
could never fire.

    python3 tools/hardware-validation/test-phase8a-longctx.py [path/to/phase8a-longctx.py]
"""
import importlib.util, json, os, sys, types, urllib.error, io, time
p = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                       "phase8a-longctx.py")
spec = importlib.util.spec_from_file_location("p8a", p)
m = importlib.util.module_from_spec(spec); sys.modules["p8a"] = m; spec.loader.exec_module(m)

fails = []
seen = []


def check(name, cond, detail=""):
    seen.append(name)
    print(("ok   " if cond else "FAIL ") + name + (" :: " + str(detail) if detail else ""))
    if not cond: fails.append(name)

# 1. the document: needles at 1%, 50%, 98%, readings fixed by the seed
doc = m.Document(8001)
text = doc.build(2000)
for name, frac in m.NEEDLES:
    line = [i for i, l in enumerate(text.split("\n")) if name in l]
    check("needle %s sits in the document" % name, bool(line))
    check("needle %s near %.0f%%" % (name, frac * 100), line and abs(line[0] / 2000 - frac) < 0.01, line)
check("readings are 4-decimal", all(len(v.split(".")[1]) == 4 for v in doc.readings.values()), doc.readings)
check("same seed same readings", m.Document(8001).readings == doc.readings)
check("another seed differs", m.Document(8008).readings != doc.readings)
check("question names all three", all(n in m.question() for n, _ in m.NEEDLES))
check("one-needle question names one", m.question("BUOY-2459").count("BUOY") == 1)

# 2. size_to: a fake /tokenize that counts 4 characters per token
def fake_count(mod, port, key, content, timeout):
    return max(1, len(content) // 4)
m.count_tokens = fake_count
n, text2, tokens = m.size_to(None, 1, "k", doc, 20000, 30)
check("size_to lands within 0.2%% of the target: %d tokens" % tokens, abs(tokens - 20000) <= max(3, 0.002 * 20000), tokens)
check("size_to returns the document, question not yet attached", not text2.endswith(m.question()) and text2.startswith("00000."))

# 3. ask(): the scoring, timings and headroom, through a fake front end
def ask_block(m, doc, text2):
    """ask()'s scoring and headroom, through a fake front end.

    It runs only where the Phase 7 runner is beside the tool: `ask()` scores a cut answer with that
    file's `is_truncated`, and a stand-in of our own would test the stand-in.
    """
    real = m.harness()
    fake = types.SimpleNamespace(is_truncated=real.is_truncated)
    answer = doc.readings["BUOY-1137"] + "\n" + doc.readings["BUOY-2459"] + "\n"   # the third deliberately absent
    fake.chat = lambda port, key, body, timeout: (answer, "", "stop",
        {"prompt_tokens": 60000, "completion_tokens": 12, "prompt_tokens_details": {"cached_tokens": 59000}},
        {"prompt_ms": 300000.0, "predicted_ms": 120.0, "prompt_per_second": 200.0, "predicted_per_second": 100.0,
         "predicted_n": 12}, 4.2, None, 0, 305.1)
    rec = m.ask(fake, 1, "k", "fit", "fit", text2, 384, doc.readings, 60, 65536)
    check("ask scores a printed reading as a hit", rec["needles"]["BUOY-1137"]["in_answer"]
          and rec["needles"]["BUOY-2459"]["in_answer"], rec["needles"])
    check("ask scores the absent reading as a miss", rec["needles"]["BUOY-3781"]["in_answer"] is False,
          rec["needles"]["BUOY-3781"])
    check("ask records the prompt it was answered with", rec["prompt_tokens"] == 60000)
    check("ask reads the cache line", rec["cached_tokens"] == 59000)
    check("ask computes the room the front end had", rec["room_tokens"] == 65536 - m.CTX_SLACK - 60000, rec["room_tokens"])
    check("ask calls a finished answer untruncated", rec["truncated"] is False)
    check("ask says the answer fitted the room", rec["headroom_ok"] is True)

    def boom(port, key, body, timeout):
        raise urllib.error.HTTPError("http://x/v1/chat/completions", 400, "Bad Request", None,
                                     io.BytesIO(json.dumps({"error": {"code": "context_length_exceeded",
                                                                      "message": "requests are never truncated"}}).encode()))
    fake.chat = boom
    bad = m.ask(fake, 1, "k", "overflow", "overflow", text2, 384, doc.readings, 60, 65536)
    check("a 400 is recorded as refused, not as an answer", bad["http"] == 400 and bad.get("prompt_tokens") is None)
    check("a 400 keeps the front end's own words", "never truncated" in json.dumps(bad.get("error_body")), bad.get("error_body"))
    check("a refused rung carries no needle scores", bad.get("needles") is None)

    def timeout(port, key, body, timeout):
        raise TimeoutError("timed out")
    fake.chat = timeout
    late = m.ask(fake, 1, "k", "r0.9", "rung", text2, 384, doc.readings, 60, 65536)
    check("a hung rung is a refusal with the reason", late["http"] is None and "TimeoutError" in late["error"])

try:
    ask_block(m, doc, text2)
except SystemExit as gone:              # the published tree carries no ds4-scored-run.py beside the tool
    print("skip ask()'s block: %s" % gone)

# 4. the watch: the two floors that stop a start
class FakeSampler:
    # as the rig reports them: the R9700's 31.9 GiB, and the 8060S's own 512 MiB window, which Sample
    # labels "discrete" as well
    cards = {"card1": ("/x", "discrete", 34208743424), "card2": ("/y", "discrete", 536870912)}
    def __init__(self, readings): self.readings, self.peak, self.i = readings, {}, 0
    def measure(self):
        got = self.readings[min(self.i, len(self.readings) - 1)]
        self.i += 1
        return got
s = FakeSampler([{"memavailable_gib": 20.0, "card1:discrete:vram_free_mib": 2900.0},
                 {"memavailable_gib": 7.4, "card1:discrete:vram_free_mib": 2800.0}])
sink = io.StringIO()
w = m.Watch(s, sink, interval=0.01, stop_memavail_gib=8.0, stop_vram_free_mib=256)
check("the watch defaults to the runner's rate", m.Watch(s, sink).interval == 0.5)
w.measure(); w.measure()
check("the watch flags MemAvailable under the floor", w.breach and "MemAvailable" in w.breach, w.breach)
check("the watch keeps the floors it saw", w.floor["card1:discrete:vram_free_mib"] == 2800.0, w.floor)
check("the watch wrote its series", len(sink.getvalue().strip().split("\n")) == 2)
s2 = FakeSampler([{"memavailable_gib": 12.0, "card1:discrete:vram_free_mib": 180.0}])
w2 = m.Watch(s2, io.StringIO(), stop_memavail_gib=8.0, stop_vram_free_mib=256); w2.measure()
check("the watch flags free VRAM under its floor", w2.breach and "card1" in w2.breach, w2.breach)
check("the watch picks the layer card, not the smallest headroom", w2.watch_card == "card1", w2.watch_card)
s3 = FakeSampler([{"memavailable_gib": 12.0, "card1:discrete:vram_free_mib": 2700.0, "card2:discrete:vram_free_mib": 340.0}])
w3 = m.Watch(s3, io.StringIO(), stop_memavail_gib=8.0, stop_vram_free_mib=256)
for _ in range(3): w3.measure()
check("a healthy run never breaches", w3.breach is None)
check("the APU's own 512 MiB window is not read as the layer card's headroom", w3.watch_card == "card1"
      and w3.breach is None, (w3.watch_card, w3.breach))
# 6. the stop condition follows the label the sampler emits, whatever that label says the card is: a
#    rebuilt key goes missing quietly, and a missing figure inside a guard is a guard that never fires
s5 = FakeSampler([{"memavailable_gib": 12.0, "card1:apu:vram_free_mib": 180.0}])
w5 = m.Watch(s5, io.StringIO(), stop_memavail_gib=8.0, stop_vram_free_mib=256)
w5.measure()
check("free VRAM under a label the runner did not predict still stops the start",
      w5.breach is not None and "card1" in w5.breach, w5.breach)
s6 = FakeSampler([{"memavailable_gib": 12.0}])
w6 = m.Watch(s6, io.StringIO(), stop_memavail_gib=8.0, stop_vram_free_mib=256)
w6.measure()
check("a reading with no free-VRAM figure neither stops the start nor crashes", w6.breach is None, w6.breach)

print("\n%s" % ("SELFTEST FAILED: " + ", ".join(fails) if fails
                else "selftest: %d checks, all passed" % len(seen)))
sys.exit(1 if fails else 0)
