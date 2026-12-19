# Phase 9J — what the loop guard's retraction hold costs a streaming client, measured on the engine's own clock

Offline analysis of one instrumented start (rig-01, 2026-12-19 13:35-13:38).  No engine was rebuilt or modified, no
production file, setting, model or running service was touched, nothing was committed, pushed, tagged or published, and
the validated binary was the one that served.

## 1. Verdict

**The hold is real but small; the starvation is the engine's, and removing the hold does not touch it.**  In the arm
that keeps the shipped delivery (the guard on, its retraction hold at its default 64 tokens) 97 of the decoding
conversation's 350 tokens reached the wire later than the engine wrote them, and every one of those 97 was a token
`serve/loop_guard.py` was holding back; the worst of them was 104 ms late, and no token's wait grew by a second.  In
the arm with no guard for the request nothing was late at all - the worst per-token gap difference between the engine's
clock and the client's was **1 ms**.  Both arms then sat silent for the same six silences totalling **43.9 s** and
**41.7 s** of the request's wall time, with a longest silence of **11.84 s** and **11.67 s**, and in both arms the
engine's own clock says it was silent for exactly that long: each of the six silences matches one piece of the other
conversation's 24 000-token read, piece wall against client silence, within **+29 ms to +66 ms**.

So: the client-visible starvation during concurrent prefill is not a delivery-layer effect at all in this workload.  The
front end's whole contribution is tens of milliseconds per token.  The lever is the read's pieces - above all its last
one, which ran at **298 tok/s** while the full pieces ran at 649-716 tok/s - and that is Phase 9G/9H's DS4 scheduling
question, not the loop guard's.

What the hold *can* cost is not visible from a quiet answer, and this start shows why: repeat 2's answer replayed through
the guard against its own engine timings - the guard off for the run, on for the replay - would have held 162 of its 350
tokens and made one of them wait **17.83 s** for its release.  It cost 104 ms here only because the tokens the guard chose
to hold happened to fall where the engine was already producing freely.  9H-A's archived `C-3` start, whose held tokens
waited *while* the read was running, is the other end of that lottery: there the guard held 585 of 1 000 tokens and a token
waited **5.88 s** for its release - measured on that start's own wire, not projected (9I §3, re-measured here with this
campaign's tool).  The exposure is a function of *where* in the stream the held tokens fall, and its upper bound is a whole
piece.  That is the case for bounding the hold by time rather than by count (§13), which the numbers here also say is a
small change with almost nothing to lose.

## 2. What was asked, and what the 240-second budget allowed

Three matched repeats per arm was the brief.  With the mandated configuration it does not fit, and the arithmetic is
short: at `--prefill-chunk 4096` the arriving 24 000-token prompt alone takes 41.4-43.7 s to read, so a repeat's wall is
47.8-56.8 s as measured here, six repeats are 290-340 s, and the 63 s load of a 262 144 × 2 engine and its shutdown are
charged to the same clock - about 400 s against a 240 s bound.  Even two repeats per arm would need ~290 s.  The probe
enforces the bound rather than truncating an answer to meet it: it keeps a 62 s estimate of a repeat and a 45 s reserve
for the shutdown, and stops when the remaining budget is less than the two together.  It ran

| repeat | arm | engine seconds used at its start | outcome |
|---|---|---|---|
| 1 | R0 (guard on, retraction hold 64) | 65.1 | ran, 56.8 s of request wall |
| 2 | R1 (no guard for the request) | 122.0 | ran, 47.8 s of request wall |
| 3 | R1 | — | **skipped by the budget guard**: 70.2 s of the 240 s left, a repeat plus its shutdown needs 107.0 s |

Engine runtime for the start was **182.1 s** of the 240 s allowed, from the engine's start through its shutdown
(`engine_seconds`, and the campaign's own line `arm J start 1: 4 probes answered in 182 s`); the watchdog never fired
(`guard_fired: null`, `watch_breach: null`) and `failure` is empty.  This report is therefore a matched pair - one repeat per arm
- and every claim about *throughput* is a single sample, said so wherever it is made.  The delivery claims are not: they
rest on 350 per-token comparisons per arm.

The brief's R1 was `MAYA_LOOP_HOLD_MAX=0`, a setting of the serving process; the arms had to share one process to share
one engine.  They do, and the shipped per-request control carries the arm instead (§4); §7 closes the gap between "no
guard" and "guard with the hold bounded to zero" for this workload with a replay rather than with a second start.

## 3. The configuration, and who was running

Everything is 9F's arm C exactly, which is 9C's arm plus one flag.  Each line is read out of the run's own records:

| | |
|---|---|
| engine | `~/phase8a/kestrel/build-hip/maya-ds4`, sha256 `e2e834d00ab5c0c4…aec` (pid 286373), byte-identical to 9H's `~/phase9h/validated-maya-ds4`; HIP, ROCm 10.1, R9700 gfx1201 + 8060S gfx1151 |
| engine's arm | `--parallel 2` (its own cmdline and the front end's line `[kestrel] 2 conversations at once (--parallel)`), `--prefill-chunk 4096` (asked 4096, reported 4096), `--max-context 262144` per slot (the model reports `meta_n_ctx` 262144), `--dspark on`, `--reserve-mib 3072`, `--ablate …` loaded, `--tp 1` |
| environment | `DS4_DRAFT_COST` **unset** (`engine_env_draft_cost: null`, no `draft cost (DS4_DRAFT_COST)` line); `MAYA_DS4_READ_PROF=1` for the piece walls; `DS4_PROF` off; the engine's 18 `DS4_*`/`MAYA_*` settings were read back from `/proc/286373/environ` and matched (`identity.env_verified`), and the front end's six decisive settings from `/proc/286371/environ` (§4) |
| bench config | `~/phase9j/cfg-9j.json`, sha256 `872b79884bc4aa2b…` - a byte-for-byte copy of 9C's `cfg-9c-par2.json` (`cmp` reports them identical), so nothing in the engine's arm was edited for this campaign |
| front end | `~/phase9j/kestrel/serve/server.py`, sha256 `a335579e54603f05…`, a private copy of this worktree's `serve/` with only the log-only trace patch added: **31 lines added, none removed, no decision changed** (`raw/phase9j-hold/front-end/server.py.patched.diff`) |
| placement | 2 611 of 15 744 routed experts in VRAM, 13 133 on the CPU lane (93.7 GB, in place in the model's files), 3 012 MiB free at load, `parallel_alloc 0.25`, `multi_attn_mb 10.5` |
| gates before the start | MemAvailable 22.9 GiB, GPU reclaimable pool 90.7 GiB, GTT ceiling 124 GiB, 0 OOM kills so far |
| limits kept | stop at 8 GiB MemAvailable and 2048 MiB free VRAM; both floors held (§9) |
| workload | one conversation decoding 350 tokens; 6 s later the other arrives with a fresh ~24 000-token document (24 000 and 24 014 tokens) and answers for 5 tokens; thinking off (`enable_thinking: false`), temperature 0 |
| stamps | engine line routed (`9hA T`): 722 · chunk written and flushed (`9hA W`): 719 · keep-alive (`9hA P`): 24 · per-request attestation (`9hA A`): 5, one for each streaming request: the warm-up plus two per repeat · `/health` canaries: 1064 |

The front end's behaviour under the patch is not assumed: on the rig, with the rig's own Python 3.15.3, against exactly
the staged file, `serve/test_ds4_reclose`, `serve/test_ds4_reclose_timing`, `serve.test_loop_guard` and
`serve.test_deepseek_tool_block` - 114 tests, the ones that pin what this server writes and when - all pass, as do the
4 arm-equivalence tests written for this campaign
(`raw/phase9j-hold/front-end/unit-tests-on-rig.txt`, `raw/phase9j-hold/arm-equivalence-test.py`).

## 4. The two arms, and the proof of which one served

Both arms live in one process because the difference between them is a field of the request.  `serve/server.py:_loop_guard_on`
takes the guard for a request from that request's own `loop_guard` field when it sends one, and from the server
otherwise (`serve/server.py:5481-5484`, validated in `check_request_sampling` at `serve/server.py:1102-1109`), so:

* **R0** sends `"loop_guard": true`.  The guard runs, holds back the retractable tail of the answer, and can cut it.  That
  is what every production request gets by default.
* **R1** sends no such field into a server started with `MAYA_LOOP_GUARD=0`.  Nothing is held and nothing is cut; every
  token the engine writes goes out as it arrives.

Nothing was inferred from a parent shell.  Four independent readings, all in the evidence:

1. `/proc/286371/environ` of the serving process itself: `MAYA_LOOP_GUARD=0`, `KESTREL_SSE_TRACE=1`, `MAYA_TURN_TRACE=1`,
   and **no** `MAYA_LOOP_HOLD_MAX` (`serve/server.py:751` falls back to `loop_guard.HOLD_MAX` when the name is absent) - so
   the server's bound is its own default, not something this campaign lowered.  The probe refuses the start if that read
   does not match what was claimed (`--expect-front-env`).
2. The server's own startup line: `13:36:13 [kestrel] loop guard: off (a request's "loop_guard": true turns it on for that request)`.
3. One line per streaming request, printed by the patched server: `9hA A … guard=True asked=True hold_max=64` for both
   of repeat 1's requests, `guard=False asked=None hold_max=64` for both of repeat 2's, plus one `guard=False asked=None`
   for the start's unmeasured warm-up request.  `hold_max=64` in every line, which is also the proof that R1 was produced by
   the shipped per-request control and not by 9I's environment knob.
4. The measured delivery: 97 late tokens in R0 and 0 in R1 (§5).  If the arms had not been different, that number would
   have been the same twice.

R1 is *no guard*, not *guard with hold 0*; the two differ in detection, not in delivery.  9I's offline test already showed
them identical on a stream with nothing to retract, and §7 shows it again on this start's own token ids: the guard ran
over all 350 tokens of R0's answer and detected **no loop**, so on these bytes it had nothing to do except hold.

## 5. Three clocks over one stream

The engine stamps a token when its `T <rid> <tid>` line is routed to its request's queue; the server stamps a chunk once
it has been written and flushed; the client clock notes when bytes land.  In both arms the three clocks carry exactly 350
tokens for the decoding conversation, so token *i* of one clock is token *i* of the next: the join is positional, exact,
and needs no bound.

| arm | tokens | client longest silence | client cumulative >1 s | engine longest silence | engine cumulative >1 s | worst client gap over its engine gap | tokens late to the wire (>2 ms) | worst lateness |
|---|---|---|---|---|---|---|---|---|
| **R0** guard on, retraction hold 64 | 350 | 11.843 s | 43.92 s | 11.843 s | 43.92 s | **+103 ms** | **97** | 104 ms |
| **R1** no guard | 350 | 11.671 s | 41.70 s | 11.672 s | 41.70 s | **+1 ms** | **0** | 1.0 ms |

Read the two middle columns together: whatever silence the client saw, the engine saw too, to the millisecond.  The
delivery layer's entire contribution in the shipped arm is 97 tokens held for a mean of 42 ms (median 36 ms) and at worst
104 ms, and in the guard-free arm it is one millisecond.  Client arrivals land behind their own flush within 1.0 ms (R0)
and 0.4 ms (R1), median 0.1 ms: the bytes are not stuck in a socket buffer either.

R0's single pair over the 100 ms acceptance bound sits on an engine gap of 0.00 s and a client gap of 0.103 s, and the guard
replay names the same event - its token 276, two tokens held.  That is a held token being released in a burst, exactly as 9I
described, at a scale of a tenth of a second, because here its release was not starved.

## 6. Where every silence comes from

The read's pieces are the engine's own figures (its `MAYA_DS4_READ_PROF` turns), and the client's silences are this
campaign's clock.  Six pieces, six silences, in the order they happened.  The offset between the two clocks is not
assumed: it is fitted from the pairing itself (`phase9j-analyze.py:read_offset`) - 0.78 s and 0.19 s between a request
being sent and its read beginning, which is the 24 000-token prompt being tokenised and handed over.

**repeat 1, arm R0** — read 43.71 s, its prefill window 44.53 s:

| piece | tokens | its wall | rate | the client's silence | difference |
|---|---|---|---|---|---|
| 1 | 4 096 | 7.369 s | 556 tok/s | 7.405 s | +36 ms |
| 2 | 4 096 | 6.094 s | 672 | 6.131 s | +37 ms |
| 3 | 4 096 | 6.307 s | 649 | 6.344 s | +37 ms |
| 4 | 4 096 | 6.059 s | 676 | 6.095 s | +36 ms |
| 5 | 4 096 | 6.069 s | 675 | 6.106 s | +37 ms |
| **6, the tail** | **3 520** | **11.814 s** | **298 tok/s** | **11.843 s** | +29 ms |

**repeat 2, arm R1** — read 41.43 s, its prefill window 41.67 s:

| piece | tokens | its wall | rate | the client's silence | difference |
|---|---|---|---|---|---|
| 1 | 4 096 | 6.164 s | 664 tok/s | 6.202 s | +38 ms |
| 2 | 4 096 | 5.717 s | 716 | 5.755 s | +38 ms |
| 3 | 4 096 | 6.016 s | 681 | 6.082 s | +66 ms |
| 4 | 4 096 | 5.782 s | 708 | 5.832 s | +50 ms |
| 5 | 4 096 | 6.117 s | 670 | 6.155 s | +38 ms |
| **6, the tail** | **3 534** | **11.630 s** | **304 tok/s** | **11.671 s** | +41 ms |

Ordinary prefill-piece gaps and the final-tail gap, as the brief asked for them separately: **ordinary 5.72-7.37 s**
(five per repeat), **tail 11.63-11.81 s** (one per repeat, the largest).  Every gap above a second in both arms is one of
these six; no other silence exists.  The residuals - 29 ms to 66 ms - are the whole of the delivery layer, and they do not
distinguish the arms.

The tail piece deserves its own sentence, because it is the largest single number in this report and no front-end code
touches it: it carried **15 % of the prompt's tokens and 27-28 % of the read's wall**, running at 298-304 tok/s against the
full pieces' 649-716.  9H-B measured why - the last piece streams 2.30 experts a token where the earlier pieces had already
streamed most of theirs.

## 7. What the hold cost, measured and counterfactual

`serve/loop_guard.py`, the production module, replayed over the token ids the engine stamped - the answer as the engine wrote
it, not as the client was allowed to see it.  Where a stream was really served with the guard on, the replay can be checked
against what its wire did, and it agrees: for the archived `C-3` the replay predicts a worst wait of 5.88 s
and that start's own trace measured a worst lateness of **5.879 s** (token 250), so the 17.83 s projection below is the same
model on timings 3.5× longer, not a guess.

| stream | tokens | held at hold=0 | held at hold=8 | held at hold=64 | longest retractable tail | loops detected | tokens dropped | longest wait for release | cumulative >1 s waits |
|---|---|---|---|---|---|---|---|---|---|
| repeat 1 R0, this start's timings | 350 | 0 | 174 (50 %) | 174 (50 %) | 6 | 0 | 0 | 0.16 s | 0.00 s |
| repeat 2 R1, replayed as if the guard had run | 350 | 0 | 162 (46 %) | 162 (46 %) | 6 | 0 | 0 | **17.83 s** | **47.69 s** |
| 9H-A archived `C-3`, the shipped front end | 1000 | 0 | 585 (58 %) | 585 (58 %) | 6 | 0 | 0 | **5.88 s** | 11.49 s |
| the same archived stream, its first 350 tokens | 350 | 0 | 159 (45 %) | 159 (45 %) | 6 | 0 | 0 | 5.88 s | 11.49 s |

Four things fall out of that table, and they are the whole design argument:

* **The count bound is not the lever.**  Caps of 8, 64 and (measured in the 9I run) 1000 give identical hold sets on all
  four streams, because the retractable tail never once grew past **6 tokens** in the 1 700 tokens replayed here (350 + 350 +
  1 000).  A bound of 8 already captures everything a bound of 64 captures.
* **The duration is the lever.**  A held token's release is "when `h` further tokens have arrived", so while the other
  slot reads, the hold inherits the piece schedule: 0.16 s worst when the engine was streaming, 5.88 s measured when it was
  not, 17.83 s projected when a hold spanned the tail piece.  The upper bound of the shipped hold is not a number of tokens;
  it is one piece of a 4096-token read, 5.7-11.8 s.
* **The measured improvement in this start is bounded by the same fact.**  R0's 97 late tokens cost ≤104 ms because the
  tokens the guard chose to hold happened to fall where the engine was producing freely.  Removing the hold cannot promise
  that again; it removes the *possibility*.
* **The guard's protection was not being spent at all in these streams.**  Zero loops detected and zero tokens dropped in
  all four replays, including the archived 1 000-token answer whose held tokens waited 5.88 s: the hold is what the guard
  keeps while it is still *unsure*, and it keeps up to 6 tokens whatever the prose, so an ordinary enumerating answer pays
  the full wait for no retraction at all.  Its retraction power is only spent on answers that really loop, and detection
  does not need the hold (§13).

And the direct measurement beside the replay: in R0, of the 97 tokens that reached the wire more than 2 ms after their
engine line, **all 97 were in the held set and none of the 253 unheld tokens was late**; 77 held tokens went out within 2 ms
because their successors were already queued.  In R1, zero of 350 were late.  The hold is the entire measured difference
between the arms.

## 8. What the serving process was doing while the client starved

The `/health` canary - GET on the same socket, answered by a thread of the same process, never touching the engine -
ran every 100 ms for the whole start: **1064 requests, 0 failures, p50 1.8 ms, p95 2.0 ms, maximum 6.2 ms.**  Inside
repeat 1's worst silence (11.84 s) it answered 118 times, never slower than 2.3 ms; inside repeat 2's, 117 times, max
2.2 ms.

That settles the question 9I could not settle from archived logs: while a held token waited, and while the client saw
nothing for 11.8 s, the serving process was **idle, not busy**.  Nothing in it was starved of CPU or of the GIL; the
silence is the absence of anything to write.  The stream also stayed alive throughout - the server wrote 14 keep-alive
comments in repeat 1 and 11 in repeat 2 (median spacing 6.08 s), 3 of them inside the worst silence, which is why the
client never saw a broken connection, only a still one.  The client clock in these tables counts `data:` lines, so these
are silences of *content*, not of transport.

## 9. Throughput, needles, floors

| | repeat 1 (R0) | repeat 2 (R1) | for comparison |
|---|---|---|---|
| arriving read: tokens, wall, rate | 24 000, 43.71 s, **546 tok/s** | 24 014, 41.43 s, **576 tok/s** | 9F's same arm C, six repeats of the identical workload: 572.4, 583.3, 592.8, 581.1, 589.8, 602.3 |
| arriving request's ttft | 44.53 s | 41.67 s | — |
| decoding slot during the read | **0.28 tok/s** (10 tokens in 44.5 s) | **0.42 tok/s** (11 tokens in 41.7 s) | solo decode 46.3-55.5 tok/s (9F §5) |
| decoding slot, whole request | 7.0 tok/s | 7.3 tok/s | — |
| aggregate over request wall | 6.25 tok/s | 7.42 tok/s | — |
| needle in the arriving answer | **HIT** (BUOY-1137) | **HIT** | 9H-A's same seeds: `40701c0f…`, `cf65980f…` |
| finish reasons | decode `length` (cut at the asked 350), arrive `stop` | same | engine log: 0 truncation lines |
| prefix reuse | decode cached 0 tokens (cold, ttft 6.632 s); arrive cached 0 | decode cached 208 (ttft 0.041 s); arrive cached 0 | a fresh prompt must read whole; a warm 209-token prompt should not re-read |
| free VRAM floor (card 1) | 2 607 MiB | 2 607 MiB | limit 2 048 MiB ✓ |
| MemAvailable floor | 19.5 GiB over the start | 19.5 GiB over the start | limit 8 GiB ✓; the samples run on one clock, not one per repeat; engine RSS peaked 5.48 GiB, card 2 never below 343 MiB free |

The prefill rates are the honest weak point of this campaign: 5.5 % apart between the arms, against a 2 % acceptance bound.
Nothing in the front end is in the read's path - it copies bytes off a socket and writes bytes to one - and the same
workload measured 5.2 % apart across six repeats of *one* arm in 9F.  One visible confound settles it further: repeat 1 had
to read the decode conversation's 209-token prompt cold as well (ttft 6.632 s; its first piece 7.369 s, 20 % slower than
repeat 2's 6.164 s), repeat 2 found it cached.  This is reported as **not met, and not measurable at one repeat per arm**.

## 10. The answers, and every difference between them

| file | characters | sha256 | notes |
|---|---|---|---|
| `asym-r1.arrive.txt` (R0) | 6 | `40701c0faa276c07` | byte-identical to 9H-A's archived answer for the same seed |
| `asym-r2.arrive.txt` (R1) | 7 | `cf65980fece880ba` | byte-identical to 9H-A's archived answer for the same seed |
| `asym-r1.decode.txt` (R0) | 1 658 | `1d542d1d0c9cce4a` | first difference from repeat 2 at character 623 |
| `asym-r2.decode.txt` (R1) | 1 627 | `c62d2ddaa963c043` | — |

Every difference, reported:

* The two arriving answers - the ones the needle check scores - are **byte-identical to the archived 9H-A answers for the
  same seeds**.  The patched front end changed nothing that the model produced where it is scored.
* The two decoding answers differ from each other at character 623 of ~1 650 (both 350 tokens, both cut at the asked 350),
  deep inside a long enumerated list: same list, same shape, one item's wording differing ("The file has no header row, so
  the reader treats the columns positionally" against "The CSV has a different delimiter than expected").
* Both differ from the answer **19 of the 28 archived answers for this workload produced identically** (`ecfc565dc20c13bf`,
  4 735 characters at the 1 000-token budget: 6 of 9D's repeats, 9 of 9F's, 4 of 9H-A's) at one place only:
  **character 105**.  The majority reads "…the service opens nothing and crashes with
  FileNotFoundError."; ours reads "…the service opens nothing or the wrong file."
* That fork is where the workload's answer is unstable, and it is not this campaign's doing.  Every other answer that leaves
  the majority - 9F's `A-1` ×3 (4 648 chars), 9F's `B-1` ×3 (4 802 chars), 9H-A's `C-2` (357 chars) - also leaves it at
  character 105 and at no earlier place, and after it the texts fan out (498, 623, 651) the way one early near-tie makes a
  deterministic decode drift.  Those nine answers were produced at prefill chunks 32 768, 8 192 and 4 096 and with the guard
  both on (`C-2`) and off (our R1); none of the settings this phase varied reaches character 105, which arrives 105 characters
  into an answer whose first token was written 6.6 s into a cold prompt.
* Our two answers and 9H-A's `C-2` match each other character for character over all 357 characters that answer has: our
  start and that one took the same branch out of character 105.

Nothing about the two arms reaches that fork: it is 105 characters deep, it is shared by starts whose chunk sizes differ by
8×, and it separates two answers written in the same start from each other only 518 characters later.  What can move a
near-tie is a different logit, not a different delivery; the plausible mechanism is DSpark's verification running in a batch
whose composition differs - 9H-B's seam counts show the experts each piece streams differing by tens of percent between
starts - which is engine-side and is not what this campaign set out to measure.  No repetition appeared that was not there
before: the longest exactly repeated block is 33 characters seen twice in each of our answers, which is what it is in the
archived majority's answers too (the 9F `A-1` branch has a 35-character one); the guard detected 0 loops and dropped 0 tokens
over the 1 700 tokens replayed; the engine log shows 0 truncation lines.
[INFERENCE] - a control repeat with the canary off and the 1 000-token budget (~150 s of engine time) would separate "the
instrument moved the answer" from "this start's branch"; the phase's remaining budget could not pay for it.

## 11. Acceptance criteria, one by one

| criterion | verdict | the number |
|---|---|---|
| client gaps track the corresponding engine gaps within 100 ms | **R1 met; R0 missed by 3 ms on one pair of 349** | worst pair +1 ms (R1), +103 ms (R0), and that pair is a held token's release |
| prefill throughput within 2 % of the matched baseline | **not met, and not measurable at n = 1 per arm** | 546 vs 576 tok/s = 5.5 %; six repeats of one identical arm in 9F spread 5.2 %; repeat 1 additionally read a cold 209-token prompt |
| every needle check passes | **met** | 2 of 2 HIT; arriving answers byte-identical to the archive |
| report every answer difference; investigate any new repetition | **met** | §10: four files, every difference located by character, one shared branch identified, 0 loops, 0 drops |
| original target: maximum silence ≤ 6 s | **not met, and unchanged by the arm** | 11.84 s (R0), 11.67 s (R1); 6 and 6 silences above a second, of which 6 and 4 exceed 6 s; all are read pieces |
| original target: prefill retention ≥ 80 % | **not met, and unchanged by the arm** | 52 % and 54 % against 9F's same-session control `A-1` (1 060 tok/s at the default 32 768-token chunk) - the same basis 9F §4 used; no start has ever read this prompt with nothing else running, so the target still has no truly matched solo baseline |
| distinguish server delivery from engine scheduling | §12 | delivery: ≤104 ms of any token's wait, 0 s cumulative; engine: 41.7-43.9 s of silence, unchanged |

## 12. What this decides

| | removed by taking the hold away | not removable that way |
|---|---|---|
| tokens reaching the wire late (>2 ms after the engine wrote them) | 97 → **0** | — |
| worst lateness of a token | 104 ms → **1 ms** | — |
| silence attributable to the front end (silence minus the engine's own) | 0.00 s → **0.00 s** | — |
| per-piece handover (silence minus the piece's own wall) | 29-66 ms → 38-66 ms | — |
| silences over a second | 6 → **6** | 41.7-43.9 s of a 47.8-56.8 s request: 77-87 % of it |
| longest silence | 11.84 s → 11.67 s | the read's tail piece: 15 % of the prompt's tokens, 27-28 % of the read's wall |
| decode rate while the other slot reads | 0.28 → 0.42 tok/s | 46-55 tok/s solo, so the slot is getting ~1 % of its own rate |
| prefill rate | 546 → 576 tok/s | 1 060 tok/s at the default chunk |

The delivery layer is finished work for this class of stream: with nothing to retract it already costs one millisecond a
token, and the process is provably idle during the waits.  Everything left in this result belongs to the engine's DS4
scheduler: the pieces, and above all the tail piece.

## 13. The next engineering step

**1. The tail piece, engine-side.**  The last piece of a read runs at 298-304 tok/s against 649-716 for a full one, and it is
the single largest silence in every repeat; 9H-B attributed the difference to re-streaming experts - 2.30 a token.  Splitting it - or
giving the other slot a round inside it - is worth the most client-visible seconds left anywhere in this configuration: cutting
that piece into two would take the worst silence from 11.8 s to ~6.1 s without touching throughput.  This is engine work in
`src/ds4/*` and needs a hardware start; the measurement instrument for it now exists (§15) and costs nothing extra per repeat.

**2. The piece-boundary yield.**  Five 5.7-7.4 s silences per repeat are the decoding slot waiting a whole piece for its
round (0.28-0.42 tok/s against 46-55 solo).  9G and 9H-A measured what a piece's wall is made of and 9H-B what each piece
re-streams; the lever left is a scheduler that lets an eligible decoding slot into the middle of a piece.  This is the real
subject of the ≥80 % retention target, and no front-end change can reach it.

**3. Bound the hold by time, and release it on an idle stream.**  Not implemented here, as instructed; the data says exactly
what shape it should have.  Shipped behaviour holds a token until `hold` further tokens have arrived, which during a piece
means up to 5.7-11.8 s, and the hold's own tail never exceeded 6 tokens in the 1 700 replayed tokens.  So:

* `MAYA_LOOP_HOLD_MS` (a first guess 250 ms): a held token goes to the wire once that long has passed since it was
  produced, whatever the count.  Worst case stops being "one piece" and becomes "250 ms plus a token".
* Release before writing a keep-alive.  The server already knows the stream had nothing to write - that is where the three
  `: keep-alive` writes sit (`serve/server.py:8480, 8502, 8568`) - and a heartbeat that overtakes a held token prolongs a
  silence for no reason at all.  This needs no timer: the hold becomes `min(count, time, idle)`, and it is the rule that would have cut
  9I's `C-3` 26.5 s of front-end waiting down to the tokens' own gaps.
* `MAYA_LOOP_HOLD_MAX` stays as it is (64); §7 shows its value is not where the cost is.
* What is given up, precisely: if a loop is found *after* its boundary tokens were released, those ≤6 tokens are already on
  the wire and cannot be retracted.  Detection and the cut of everything after the finding are untouched - that cut is what
  protects the token budget and the user's view of the answer, and it happens after detection, not inside the hold.  Before
  any code changes, measure the loss offline: run the looping answers that `serve/test_loop_guard.py` is built on through the
  guard with the release rules and count what it still cuts and where it still ends.  If one of those shipped answers loses
  its cut, `MAYA_LOOP_HOLD_MS` goes up; the detector does not go down.
* With a time bound available, `MAYA_LOOP_HOLD_MAX=0` and this campaign's per-request arm trick both stop being needed as
  deployment levers.

**4. The three controls this budget could not pay for,** in the order that costs least engine time: the same repeat with
`--canary-ms 0` and the 1 000-token budget (~150 s) to settle §10's question; a 24 000-token read with nothing else running
at chunk 4096 (~90 s), which is the baseline the ≥80 % retention target has never had; and three repeats per arm (~430 s), if
the 2 % throughput criterion is to be judged at all rather than declared unmeasurable.

**5. One instrument defect to chase.** `MAYA_TURN_TRACE=1` was set and read back from the serving process's own environment,
and the start produced **no `[maya] trace` line at all**.  That is a missing line, not a missing pipe: the front end is launched
with `stdout=log, stderr=subprocess.STDOUT` into `server.log` (`tools/hardware-validation/phase9j-hold.py:451-455`), which is the
file those stamps would have appeared in.  Its marks and its one print site are on the path this request took
(`turn_mark("gen_start")` at `serve/server.py:1992` inside `Engine.generate`, the first-token print at `serve/server.py:2036-2038`),
so the reason is not obvious and this phase did not spend engine time finding it; it would have shown up in a code read of
`TURN`'s lifetime, which is the other half of the finding: `TURN` is one process-global dict (`serve/server.py:3138`) cleared by
every `turn_print`, so with two conversations streaming at once its marks cross whatever else prints them.  Fix: make the marks
per-request and find out why the line never came.  Nothing in this campaign depended on it - the three moments were carried by
`KESTREL_SSE_TRACE` and the client clock - but a trace that silently does nothing is worse than an absent one.

## 14. Restoring the rig, and the state it was left in

| check | result |
|---|---|
| processes | 0 engine, front-end or probe processes left (`pgrep -af "maya-ds4\|serve.server\|phase9j-hold"`, with the checking command itself excluded, → empty); nothing listening on 8437-8449 |
| production tree | `~/phase8a/kestrel/serve/server.py` still `113100dc4306559d` (= this worktree's HEAD); `find ~/phase8a/kestrel -newer ~/phase9j/phase9j-run.sh` (the campaign's own staged runner, 13:33:19) outside `.venv`, `__pycache__`, `build-hip` lists nothing |
| engine binaries | `~/phase8a/kestrel/build-hip/maya-ds4` and `~/phase9h/validated-maya-ds4` both still `e2e834d00ab5c0c4` |
| bench configs | `~/phase9c/cfg-9c-par2.json` still `872b79884bc4aa2b`; nothing installed or reconfigured; the campaign served from its own copy at `~/phase9j/kestrel` |
| models | 0 files in the pack newer than Phase 9B's scripts - the model was read, never written |
| memory at rest | MemAvailable 24.73 GiB (it was 19.46 GiB at the campaign's floor); `/proc/meminfo` reports `SwapTotal: 0`, so "no swap in use" is structural on this rig, not a measurement |
| VRAM at rest | card 1: `/sys/.../mem_info_vram_used` 59 953 152 B = 57 MiB of 34 208 743 424 B (32 624 MiB), i.e. 32 567 MiB free; card 2: 162 MiB used, 350 MiB free |
| scratch | `/tmp/kestrel-9j-dryrun` (a `--dry-run` gate check that started no engine) removed |
| kept | `~/phase9j` (19 MB: the campaign's tree copy, its runner, its config, its `run-J-1.log` and `evidence/J-1`), and `~/phase9b/phase9j-hold.py` beside the probes it imports - the same layout 9F, 9H-A and 9H-B left their evidence in |

Nothing was committed, pushed, tagged, published or merged; no download was made; no upstream file was contacted.

## 15. Reproducing every number here

```bash
# the start (on rig-01; it enforces its own 240 s engine bound)
ssh rig-01 'cd ~/phase9j && bash phase9j-run.sh'          # evidence: ~/phase9j/evidence/J-1

# every table in this report, offline, over the mirrored evidence
cd "$(git rev-parse --show-toplevel)"
python3 tools/hardware-validation/phase9j-analyze.py table  --run docs/hardware-validation/raw/phase9j-hold/J-1 --baseline 1060
python3 tools/hardware-validation/phase9j-analyze.py gaps   --run docs/hardware-validation/raw/phase9j-hold/J-1 --repeat 1
python3 tools/hardware-validation/phase9j-analyze.py hold   --run docs/hardware-validation/raw/phase9j-hold/J-1 --repeat 1 --bounds 0,8,64
python3 tools/hardware-validation/phase9j-analyze.py canary --run docs/hardware-validation/raw/phase9j-hold/J-1
python3 tools/hardware-validation/phase9j-analyze.py identity --run docs/hardware-validation/raw/phase9j-hold/J-1 \
        --compare docs/hardware-validation/raw/phase9h-a-scheduling/C-1
# §7's archived rows
python3 tools/hardware-validation/phase9j-analyze.py hold --run docs/hardware-validation/raw/phase9h-a-scheduling/C-3 \
        --repeat 1 --bounds 0,8,64

# the front end's behaviour under the patch: 114 tests, run twice - on the rig against the staged file (§3, whose output
# is kept as front-end/unit-tests-on-rig.txt) and here in this worktree, both `OK`
python3 -m unittest serve.test_ds4_reclose serve.test_ds4_reclose_timing serve.test_loop_guard \
        serve.test_deepseek_tool_block
```

Evidence kept in `docs/hardware-validation/raw/phase9j-hold/`: `J-1/` (the start's own records: engine log, server log with
the 1 465 trace stamps, per-token clocks of engine, wire and client, 1 064 canary samples, samples, answers, probe records),
`analysis-tables.txt` (every table above, as the tool printed it), `front-end/` (the patched server, its 31-line diff, the
rig's unit-test output), `arm-equivalence-test.py`, `phase9j-run.sh` and `run-J-1.log` (the runner and the campaign's console
record, as staged on the rig).

New tools, in `tools/hardware-validation/`: `phase9j-hold.py` (the campaign's probe: 9F's, plus request-carried delivery
arms, the `/health` canary, a read of the serving process's own environment, and an engine bound that skips a repeat rather
than truncating an answer), `phase9j-run.sh` (the start), and `phase9j-analyze.py` (the three-clock join, the silence
classification against the piece walls, the guard replay, the canary and the answer comparison - written so that 9H-A's
archived starts read the same way, which is how §7's contrast rows were produced).
