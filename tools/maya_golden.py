"""tools/maya_golden.py - saved expected answers: --bench's fixed requests, greedy, kept per model / layout / release.

    python tools/maya_golden.py --config maya-<model>.json --capture --text-ref v1.1.76   # save this build's answers
    python tools/maya_golden.py --config maya-<model>.json --check                         # a build against them
    python tools/maya_golden.py --config maya-<model>.json --check --strict                # the same, as a release gate
    python tools/maya_golden.py --list

A capture runs ./maya.sh --bench once (its quiet-machine check, GPU lock and warm-up included) with --bench-tokens,
and stores every request's answer - the token ids, their hash and the first words as text - in
data/golden/<machine>/<model>-<layout>.json: one small file per model and layout, written on the machine that ran it
(nothing is shipped for a machine that is not ours; the folder is not in git).  --check runs the same requests on the
build in this folder and prints exactly which request differs, and from which token.  --from-tokens <file> does
either from a --bench-tokens file some other run wrote (the nightly's --compare run): no second engine start.

What makes two runs comparable is checked, not assumed:
  - the prompts: the 2K / 8K prompts are cut from the docs, so a set remembers the git ref they came from
    (--text-ref, passed on as --bench-text-ref) and each request's input hash; a request whose input changed is
    listed as "not compared", never as a difference;
  - the saved per-PC choices: some models' greedy answers legitimately depend on a measurement the engine saved on
    this PC (an expert profile, a route choice).  A set is keyed by the layout, the config's own settings and the hash
    of those files; a check takes the set with the same key, else the newest one - and then says which file changed,
    so a difference is read as "maybe the new measurement", not as an engine bug.

--check --strict puts a release gate over that comparison and prints what it assumed.  A difference it can see is
always a failure, and never quietly accepted as "equal" because the other side is missing too:
  - every request of the saved set was asked and compared (a request whose prompt changed fails here, it is not
    skipped), each on a nonempty input hash on both sides, a usable prompt-token count on both sides, and the saved
    token ids;
  - the same GPUs, in the order the run was handed them: the engine log names its devices sorted, so "CUDA0,CUDA1"
    cannot show a swapped or re-ordered selection - gpu_index and the card summary can;
  - one placement record per answer round, and every device the run put a part on named in it: the GPU list and the
    layer split say which cards took part, so a device they name and the placement states nothing about is a gap even
    when the other side omits it too.  Each placed device states the layers it holds, its pool's min and max VRAM
    slots a layer and its RAM tier's slots, and is equal between the two runs field by field.  Equal totals are not
    equal placement: two runs can hold the same 3 588 VRAM and 3 598 RAM slots split differently over the two cards,
    and that is a different set of resident experts (the run whose numbers the test quotes:
    docs/hardware-validation/raw/integration/p6-prefill.log);
  - no config difference this run did not declare.  --allow-config-diff takes *environment variables only*: it
    excuses that one variable (MAYA_GLM_RAM_GB), says so, and the *measured* slots that budget buys still have to
    match.  An argument, a backend or the argument list cannot be declared away - argv is where the request stops
    being the same request - and a declaration that matched nothing is said out loud too.  The argument list is
    compared as given, in order, whatever else matched or was allowed: a flag name holds one value there, so the
    earlier occurrence of --gpus 0 1 --gpus 0 1 is visible nowhere else.

A start's raw token artifact - the token ids, the placement of every round, the engine log it kept - is written to a
temporary folder and removed with it; --keep-tokens DIR copies it out first, one file per start, a failed run's too.

The caps a run asked for and the VRAM it found free at load stay telemetry: compared when both sides state them,
never required.  A setting named like a credential, or whose value looks like one, is stored and printed as a hash of
itself - one mark per value, in either spelling of a flag's value (--api-key sk-… and --api-key=sk-…), and read back
out of a set an older harness saved with the key in plaintext - so a config that carried an API key cannot leak it
into a saved file or a report.

Exit code: 0 equal, 1 something differs, 2 nothing to compare with (no saved set) or the run failed.  --strict: 1 when
it sees a difference, 2 when it cannot say - no saved set, metadata a capture predates, an empty or unusable value, a
round with no placement record, a device whose slots no log stated.  Both are non-passing, and a difference is still
printed while the gaps are listed beside it.

The pure parts (the file's shape, picking a set, the comparison) need no GPU: tools/test_golden.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import maya_bench as MB  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KEEP_SETS = 12           # sets kept a file (the oldest dropped): a few releases x a few saved-choice states


# ------------------------------------------------------------------------------------------------ pure parts
def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", text.lower()).strip("-")


def machine_name() -> str:
    return slug(socket.gethostname().split(".")[0]) or "this-pc"


def auto_layout(tokens: dict) -> str:
    """A layout's default name: its GPUs and context ('2x-tesla-v100-pcie-32gb-32k')."""
    return slug(f"{tokens.get('gpus', 'gpu')}-{int(tokens.get('context', 0)) // 1024}k")


def golden_path(folder: Path, tokens: dict, layout: str = "") -> Path:
    return folder / f"{slug(tokens.get('model', 'model'))}-{slug(layout) or auto_layout(tokens)}.json"


def config_hash(cfg: dict) -> str:
    """A hash of what a config asks the engine for (its arguments and environment - not the port, host or keys)."""
    core = {"args": cfg.get("args") or [], "env": cfg.get("env") or {}, "backend": cfg.get("backend", "cuda")}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:16]


# A config's environment and arguments can carry a credential - an inference API key, a download token - and maya.py
# accepts arbitrary entries in both.  The saved file is a local one and a report goes to a terminal and into pasted
# output, so a value whose setting is named like a secret, or that looks like one, is kept as a hash of itself: the
# gate still sees that it moved, nobody reads what it was.
SECRET_NAME = re.compile(r"(?:^|[-_])(?:API[-_]?KEY|KEY|TOKEN|SECRET|PASSW\w*|CREDENTIAL\w*|AUTH\w*|COOKIE"
                         r"|LICEN[CS]E)(?:$|[-_])", re.I)
SECRET_VALUE = re.compile(r"(?:^|[^A-Za-z0-9])(sk|ghp|gho|ghs|github_pat|xox[baprs]|AKIA|ASIA)[A-Za-z0-9_-]{6,}"
                          r"|Bearer[ =]", re.I)


MARK = "#secret:"


def redact(name: str, value) -> str:
    """The value, or a mark for it: the same value gives the same mark, so a changed credential is still a finding
    and a kept one is still recognised as kept - and a value that is a mark already keeps it, because hashing a mark
    would give one credential two names in the same report, and would make a set captured before the redaction disagree
    with the same run captured after it."""
    v = str(value)
    if v.startswith(MARK):
        return v
    hit = SECRET_NAME.search(str(name)) or SECRET_VALUE.search(v)
    return (MARK + hashlib.sha256(v.encode()).hexdigest()[:12]) if hit else v


def argv_parts(args):
    """An argument list read the way the engine reads it: (flag, the value it takes), one entry per flag, where a
    value may hang inside the flag's own token (--api-key=sk-…) or sit in the next one.  Naming a config's settings,
    rendering them in a report and comparing two saved lists all have to agree about where a value ends and the next
    flag begins, or the same request spelled two ways is read as two requests - and a secret is looked up by the
    wrong name, which is how a key ends up printed."""
    args, i = [str(a) for a in (args or [])], 0
    while i < len(args):
        flag, sep, inline = args[i].partition("=")
        if not flag.startswith("-"):
            yield None, args[i]                                   # a value with no flag in front of it
            i += 1
        elif sep:
            yield flag, inline
            i += 1
        else:
            nxt = args[i + 1] if i + 1 < len(args) and not args[i + 1].startswith("-") else ""
            yield flag, nxt
            i += 2 if nxt else 1


def argv_shown(args) -> list:
    """The argument list as a report shows it: each flag followed by the value it takes, either marked when the flag
    or the value says it is a secret.  A list saved by an older harness - which kept --api-key=K as one token, key
    and all - renders into the same two tokens a capture stores now, so the two spellings read as one request and
    neither prints its key."""
    out = []
    for flag, value in argv_parts(args):
        if flag is None:
            out.append(redact("", value))
        elif value:
            out += [flag, redact(flag, value)]
        else:
            out.append(flag)
    return out


def item_name(label) -> str:
    """A saved item's name as a report shows it: an argument saved before --flag=value was split off carries its value
    inside its *name* ("arg --api-key=sk-…"), so the name is split the same way and the item is named after the flag -
    the name a capture taken now gives it, which is what lets an old set be read against the run it came from at all."""
    name, sep, _ = str(label).partition("=")
    return name if sep and name.rsplit(" ", 1)[-1].startswith("-") else str(label)


def config_items(cfg: dict) -> dict:
    """What a config asks the engine for, named: its environment variables, its argument flags (with the value each
    takes) and its backend, plus the argument list as given - one flag, one item, so a repeated flag keeps only its
    last value there and the ordered list is what tells the occurrences apart.  config_hash() hashes these same fields
    as one value; a --strict check reads them to say *which* setting moved, and a check without --strict never looks
    at them.  They are saved with the answers - in data/golden/<machine>/, on the machine that ran it, which is not in
    git; the port and the api_key a config carries are not among them, and a secret named in the env or the arguments
    is stored hashed (redact).  A flag may carry its value inside its own token (--api-key=sk-…), which is split off
    here: the item is named after the flag, never after the key."""
    items = {"backend": str(cfg.get("backend", "cuda"))}
    shown = []
    for a, nxt in argv_parts(cfg.get("args")):
        if a is None:
            shown.append(redact("", nxt))              # a value with no flag: nothing to name it by, hash the value
            continue
        items[f"arg {a}"] = redact(a, nxt) if nxt else "(flag)"
        shown += [a, items[f"arg {a}"]] if nxt else [a]
    items.update({f"env {k}": redact(k, v) for k, v in sorted((cfg.get("env") or {}).items())})
    return {"items": items, "args": shown}


def choices_hash(choices: dict) -> str:
    return hashlib.sha256(json.dumps(choices or {}, sort_keys=True).encode()).hexdigest()[:16]


def ids_hash(ids) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:16]


def make_set(tokens: dict, cfg: dict) -> dict:
    """A --bench-tokens file -> one saved set.  Rounds of this build that differ from each other (an engine that
    varies between its own starts) are all kept: 'also' holds the other answers seen."""
    rounds = tokens["runs"]["this"]
    answers = {}
    for name, ids in rounds[0].items():
        also = []
        for r in rounds[1:]:
            if name in r and r[name] != ids and r[name] not in also:
                also.append(r[name])
        answers[name] = {"n": len(ids), "hash": ids_hash(ids), "head": (tokens.get("heads") or {}).get(name, ""),
                         "ids": ids, **({"also": also} if also else {})}
    return {"release": tokens.get("version", "?"), "commit": tokens.get("commit", "?"),
            "date": tokens.get("date", time.strftime("%Y-%m-%d")), "text_ref": tokens.get("text_ref", ""),
            "gpus": tokens.get("gpus", ""), "driver": tokens.get("driver", ""), "context": tokens.get("context", 0),
            "config_hash": config_hash(cfg), "config_items": config_items(cfg),
            "gpu_index": tokens.get("gpu_index") or [],   # which cards, in the order the run was handed them
            "rounds": len(rounds),
            "choices": tokens.get("choices") or {},
            "choices_hash": choices_hash(tokens.get("choices")), "inputs": tokens.get("inputs") or {},
            "input_tokens": tokens.get("input_tokens") or {},
            "placement": (tokens.get("placement") or {}).get("this") or [],   # where the experts sat, one per round
            "answers": answers}


def set_key(s: dict) -> tuple:
    return s.get("release"), s.get("config_hash"), s.get("choices_hash")


def add_set(doc: dict, new: dict) -> dict:
    """The file with `new` in it: a set of the same release, config and saved choices is replaced."""
    sets = [s for s in doc.get("sets", []) if set_key(s) != set_key(new)] + [new]
    return dict(doc, sets=sets[-KEEP_SETS:])


def pick_set(doc: dict, cfg_hash: str, ch_hash: str, release: str = ""):
    """The set to check against (None: none saved).  Newest first: the same config and saved choices; else the
    same config; else the newest (compare() then says what changed).  `release` narrows it to that release's sets."""
    sets = [s for s in doc.get("sets", []) if not release or s.get("release") == release.lstrip("v")]
    for cfg_h, ch_h in ((cfg_hash, ch_hash), (cfg_hash, None), (None, None)):
        for s in reversed(sets):
            if cfg_h in (None, s.get("config_hash")) and ch_h in (None, s.get("choices_hash")):
                return s
    return None


def changed_choices(saved: dict, now: dict) -> list:
    """The saved-choice files that differ between a set and this run."""
    return sorted(k for k in set(saved) | set(now) if saved.get(k) != now.get(k))


def compare(s: dict, tokens: dict, cfg_hash: str) -> dict:
    """One saved set against a run's tokens -> {'status': 'PASS' / 'DIFF' / 'NOTHING', 'diffs': [...],
    'skipped': [...], 'notes': [...], 'compared': n}.  Every round of this build has to match (the saved answer or
    one of its 'also' answers)."""
    diffs, skipped, compared = [], [], 0
    rounds = tokens["runs"]["this"]
    now_in = tokens.get("inputs") or {}
    for name, a in s["answers"].items():
        if s.get("inputs", {}).get(name) != now_in.get(name):
            skipped.append(f"{name}: not compared - its prompt changed (docs edited? check with --text-ref "
                           f"{s.get('text_ref') or '<the ref it was saved with>'})")
            continue
        compared += 1
        for k, r in enumerate(rounds):
            tag = f" (round {k + 1})" if len(rounds) > 1 else ""
            if name not in r:
                diffs.append(f"{name}{tag}: missing in this run")
                continue
            hits = [MB.first_difference(v, r[name]) for v in [a["ids"]] + a.get("also", [])]
            if None in hits:
                continue
            i = max(hits)                        # (the saved answer it follows longest)
            saved = ([a["ids"]] + a.get("also", []))[hits.index(i)]
            diffs.append(f"{name}{tag}: differs from token {i} (saved {saved[i] if i < len(saved) else 'end'}, now "
                         f"{r[name][i] if i < len(r[name]) else 'end'}; {len(saved)} vs {len(r[name])} tokens)")
            break
    notes = []
    ch = changed_choices(s.get("choices") or {}, tokens.get("choices") or {})
    if ch:
        notes.append("saved per-PC choices changed since the capture: " + ", ".join(ch[:4]) +
                     (" ..." if len(ch) > 4 else "") +
                     (" - a new measurement can explain a difference; capture again if it is meant" if diffs
                      else " - the answers are still equal"))
    if s.get("config_hash") != cfg_hash:
        notes.append("the config's settings changed since the capture")
    status = "DIFF" if diffs else "PASS" if compared else "NOTHING"
    return {"status": status, "diffs": diffs, "skipped": skipped, "notes": notes, "compared": compared,
            "against": f"v{s.get('release')} {s.get('commit')} {s.get('date')}"}


# the per-device facts a --strict check requires to be the same.  A part's caps ("expert pool GB", "RAM tier GB") and
# the VRAM it found free are what the run asked for and what the box happened to have: they explain a placement, they
# cannot be reproduced on purpose, so they are reported (PLACEMENT_REPORT) but never required.  Same for the CPU lane's
# mode, which is a config choice the config diff already sees, and which a first start times and a later one reads.
PLACEMENT_MATCH = ("layers", "slots a layer", "draft layer", "pool slots", "RAM-tier slots", "warmed experts", "lane",
                   "complete pool")
PLACEMENT_REPORT = ("expert pool GB", "RAM tier GB", "VRAM free MiB")
PLACEMENT_MATCH_LOG = ("GPUs", "engine", "split")
PLACEMENT_REPORT_LOG = ("lane pool", "lane times")


def placement_diff(saved: dict, now: dict) -> tuple:
    """(findings, telemetry) between the placement of a saved round and of this one, device by device: a device one
    side's engine log never named is a finding, so is a fact one side stated and the other did not - including the
    slots a layer's min or max and a RAM tier's slots, which is the difference equal totals can hide."""
    findings, tele = [], []
    a_devs, b_devs = saved.get("devices") or {}, now.get("devices") or {}
    for d in sorted(set(a_devs) | set(b_devs)):
        a, b = a_devs.get(d), b_devs.get(d)
        if a is None or b is None:
            findings.append(f"placement {d}: named only by the {'capture' if b is None else 'run under check'}"
                            f"'s engine log ({'-' if a is None else 'held'} -> {'-' if b is None else 'held'})")
            continue
        findings += [f"placement {d} {k}: {a.get(k, '-')} -> {b.get(k, '-')}"
                     for k in PLACEMENT_MATCH if a.get(k) != b.get(k)]
        tele += [f"{d} {k}: {a.get(k, '-')} -> {b.get(k, '-')}" for k in PLACEMENT_REPORT if a.get(k) != b.get(k)]
    a_log, b_log = saved.get("log") or {}, now.get("log") or {}
    findings += [f"placement {k}: {a_log.get(k, '-')} -> {b_log.get(k, '-')}"
                 for k in PLACEMENT_MATCH_LOG if a_log.get(k) != b_log.get(k)]
    tele += [f"{k}: {a_log.get(k, '-')} -> {b_log.get(k, '-')}"
             for k in PLACEMENT_REPORT_LOG if a_log.get(k) != b_log.get(k)]
    return findings, tele


def placement_gaps(p: dict) -> list:
    """The placement a release cannot be assumed without, missing from one round's read: for every device the
    placement names, the layers it holds, its pool's min and max VRAM slots a layer, and its RAM tier's slot count.
    Those three are what says which experts sit where, so an absent one is not "the same as an absent one" - it is a
    placement nobody can compare.  A layer range may come from the split line, which is how --bench states it when
    the engine log's pool line carries no tail."""
    gaps, log = [], p.get("log") or {}
    split, devices = log.get("split", ""), p.get("devices") or {}
    named = set(devices) | set(re.findall(r"CUDA\d+|HIP\d+|dev\d+", f"{log.get('GPUs', '')} {split}"))
    for d in sorted(named - set(devices)):
        # the log says the run put a part on this device and then states no fact about it: the same omission on both
        # sides is not agreement, it is a device whose placement nobody read
        gaps.append(f"{d}: named by the GPU list or the split, but its placement is not stated")
    for d in sorted(devices):
        v = devices[d]
        ranged = v.get("layers") or re.search(r"\[\s*\d+\s*,\s*\d+\s*[\)\]]\s+on\s+" + re.escape(d), split)
        if not ranged:
            gaps.append(f"{d}: no layer range (neither a pool line nor the split names one for it)")
        mm = (v.get("slots a layer") or "").split("-")
        if not (len(mm) == 2 and mm[0].isdigit() and mm[1].isdigit()):
            gaps.append(f"{d}: no min and max VRAM slots a layer (states {v.get('slots a layer') or 'nothing'})")
        if not (v.get("RAM-tier slots") or "").isdigit():
            gaps.append(f"{d}: no RAM-tier slot count (states {v.get('RAM-tier slots') or 'nothing'})")
    return gaps


def gpu_selection(src: dict) -> dict:
    """Which GPUs the run ended up on, in the order it was handed them: `gpu_index` (the indices maya.py resolved
    from the config) and `gpus` (the card summary it printed).  The engine log's device names come out sorted, so
    "CUDA0,CUDA1" cannot show a swapped or re-ordered selection - CUDA0 is whichever card the run put first."""
    return {"index": list(src.get("gpu_index") or []), "gpus": src.get("gpus", "")}


def config_diff(saved: dict, now: dict, allow=()) -> tuple:
    """(the differences this run declared, the ones it did not, the declarations that matched nothing) between a
    saved config and this one, by name.  `allow` is what --allow-config-diff was given, and it takes *environment
    variables only*: one named variable excuses that variable and nothing else.  An argument, the backend, or the
    argument list cannot be declared away - argv is where the request a check compares stops being the same request
    - and a declaration nobody needed is said out loud instead of doing nothing quietly.  The argument list is compared
    as given, in order, whatever else matched or was declared: one item per flag name keeps only the last value a
    repeated flag took, so the earlier occurrence of --gpus 0 1 --gpus 0 1 shows up nowhere else.  Both sides are read
    through argv_parts()/item_name() first - one flag, its value, its mark - so a set an older harness saved with the
    key in plaintext, in either spelling and whether it sits in the argument list or in an item's own name, neither
    puts that key into a report nor differs from the same run saved after the redaction."""
    ok = {a.strip().lstrip("-").lower(): a.strip() for a in allow if a.strip()}     # lowered -> as the run wrote it
    # both sides are read as the report shows them - under the names a capture uses now, and with a credential as its
    # mark - so a set saved before the values were hashed still agrees with the same run saved after it, instead of
    # "differing" from itself under a name this side does not have
    def view(src: dict) -> dict:
        return {n: redact(n, v) for k, v in (src.get("items") or {}).items() for n in [item_name(k)]}
    a, b = view(saved), view(now)

    def argv(src):   # the arguments in order, each value named by the flag that took it
        return argv_shown(src.get("args"))

    allowed, findings = [], []
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            declared = k.startswith("env ") and k[4:].lower() in ok
            (allowed if declared else findings).append((k, redact(k, a.get(k, "(absent)")),
                                                        redact(k, b.get(k, "(absent)"))))
    if argv(saved) != argv(now):                              # the arguments in order: not declarable, always read
        findings.append(("args", " ".join(argv(saved)), " ".join(argv(now))))
    used = {k[4:].lower() for k, _, _ in allowed}
    return allowed, findings, sorted(ok[n] for n in ok.keys() - used)


def compare_strict(s: dict, tokens: dict, cfg: dict, allow=()) -> dict:
    """compare()'s answer comparison with everything a release has to be entitled to assume about the run that
    answered, added to it: every request of the saved set asked and compared, each one on a nonempty input hash on
    both sides and a usable prompt-token count on both sides, with the same generated tokens; the same GPUs, in
    order; one placement record per answer round, complete for every device the placement names (layer range, min
    and max VRAM slots a layer, RAM-tier slots) and equal between the two runs field by field; and no config
    difference this run declared by naming its environment variable.  Adds to compare()'s keys: 'expected',
    'problems', 'allowed', 'telemetry', 'inconclusive' ('strict').
    What the gate cannot certify is neither equal nor different: metadata a capture predates, an empty or unusable
    value, a round without a placement record, a device whose slots no log stated, a capture whose own starts
    already disagreed - all of that leaves 'inconclusive', and a release is not a pass.  A difference it *can* see
    is still reported while those gaps are listed next to it: the verdict is DIFF, never watered down to
    inconclusive."""
    res = dict(compare(s, tokens, config_hash(cfg)))
    res["strict"], res["allowed"] = True, []
    problems, tele, inconclusive = [], [], []
    expected = sorted(s.get("answers") or {})
    rounds = (tokens.get("runs") or {}).get("this") or []
    asked = set().union(*(set(r) for r in rounds)) if rounds else set()
    if not rounds:
        inconclusive.append("this run recorded no rounds at all: nothing answered the saved requests")
    problems += [f"request {n}: the saved set asks it, this run never did" for n in sorted(set(expected) - asked)]
    problems += [f"request {n}: this run asked it, the saved set has no answer for it"
                 for n in sorted(asked - set(expected))]
    problems += ["request " + x for x in res["skipped"]]
    problems += ["answer " + d for d in res["diffs"]]
    now_in, saved_in = tokens.get("inputs") or {}, s.get("inputs") or {}
    now_ct, saved_ct = tokens.get("input_tokens") or {}, s.get("input_tokens") or {}
    if not saved_ct or not now_ct:
        inconclusive.append("no prompt-token counts on both sides (the capture or the --bench-tokens file predates "
                            "them): the requests are matched by their hash alone")
    for n in sorted(set(expected) & asked):
        hs, hn = saved_in.get(n), now_in.get(n)
        if not hs or not hn:                       # an empty hash matches an empty hash: that is nothing compared
            inconclusive.append(f"input {n}: no prompt hash on " +
                                ("either side" if not hs and not hn else "the capture" if not hs else "this run") +
                                ", so the two runs are not known to have asked the same thing")
        if saved_ct and now_ct:                    # a count of nothing, or of "8", says as little as no count at all
            cs, cn = saved_ct.get(n), now_ct.get(n)
            if not (isinstance(cs, int) and cs > 0) or not (isinstance(cn, int) and cn > 0):
                inconclusive.append(f"input {n}: no usable prompt-token count (the capture says "
                                    f"{cs if cs is not None else 'nothing'}, this run says "
                                    f"{cn if cn is not None else 'nothing'})")
            elif cs != cn:
                problems.append(f"input {n}: this run sent {cn} prompt tokens, the capture sent {cs}")
    g0, g1 = gpu_selection(s), gpu_selection(tokens)
    if not (g0["index"] or g0["gpus"]) or not (g1["index"] or g1["gpus"]):
        inconclusive.append("neither side recorded which GPUs the run was given and in what order: CUDA0 of one arm "
                            "can be the other arm's CUDA1, and the engine log names them sorted")
    else:
        moved = [f"{k} {g0[k] or '-'} -> {g1[k] or '-'}" for k in ("index", "gpus")
                 if g0[k] and g1[k] and g0[k] != g1[k]]
        if moved:
            problems.append("GPUs used: " + "; ".join(moved))
    saved_pl, now_pl = s.get("placement") or [], (tokens.get("placement") or {}).get("this") or []
    if not saved_pl or not now_pl or not saved_pl[0].get("devices") or not now_pl[0].get("devices"):
        inconclusive.append("no per-device placement on both sides (the artifact predates it, or neither engine log "
                            "stated one): where the experts sat is not known, so equal answers say nothing about "
                            "the two builds agreeing")
    else:
        if s.get("rounds") is not None and s["rounds"] != len(saved_pl):
            inconclusive.append(f"the saved set counts {s['rounds']} answer round(s) and kept {len(saved_pl)} "
                                "placement record(s): a round whose placement is unknown is not compared")
        if len(now_pl) != len(rounds):
            inconclusive.append(f"this run answered over {len(rounds)} round(s) and placed {len(now_pl)}: a round "
                                "whose placement is unknown is not compared")
        inconclusive += [f"the capture: {g}" for g in placement_gaps(saved_pl[0])]
        for i, r in enumerate(now_pl):
            tag = f" (round {i + 1})" if len(now_pl) > 1 else ""
            inconclusive += [f"this run{tag}: {g}" for g in placement_gaps(r)]
        drift = [d for i in range(1, len(saved_pl)) for d in placement_diff(saved_pl[0], saved_pl[i])[0]]
        if drift:
            inconclusive.append("the capture's own starts disagree about placement (" + "; ".join(drift[:3]) +
                                (" ..." if len(drift) > 3 else "") + "): there is no one placement to check against")
        for i, r in enumerate(now_pl):
            tag = f" (round {i + 1})" if len(now_pl) > 1 else ""
            d, t = placement_diff(saved_pl[0], r)
            problems += [x + tag for x in d]
            tele += [x + tag for x in t]
    if not s.get("config_items"):
        inconclusive.append("the saved set kept only the hash of its config, not its named settings: a difference in "
                            "what the two configs ask for cannot be told from a difference in the build")
    else:
        allowed, cfg_problems, unused = config_diff(s["config_items"], config_items(cfg), allow)
        res["allowed"] = [f"config {k}: {a} -> {b}" for k, a, b in allowed]
        problems += [f"config {k}: {a} -> {b}" + (f" (undeclared: say --allow-config-diff {k[4:]})"
                                                  if k.startswith("env ") else " (an argument: not declarable)")
                     for k, a, b in cfg_problems]
        if unused:
            res["notes"].append("declared and not needed: --allow-config-diff " + ", ".join(unused) +
                                " - nothing the two configs differ by matches it")
        budget = sorted({k.split(" ", 1)[-1] for k, _, _ in allowed if re.search(r"RAM|POOL|VRAM", k, re.I)})
        if budget:
            res["notes"].append("declared budget difference: " + ", ".join(budget) + " - the slots those caps buy "
                                "still have to land the same, and the placement above is compared either way")
    varied = sorted(n for n, a in (s.get("answers") or {}).items() if a.get("also"))
    if varied:
        res["notes"].append(f"the capture saw its own starts disagree on {len(varied)} request(s) (" +
                            ", ".join(varied[:4]) + (" ..." if len(varied) > 4 else "") +
                            "): a round matching any of its recorded answers counts as equal here")
    res["notes"].append(f"checked against {res['against']} with this build v{tokens.get('version', '?')} "
                        f"{tokens.get('commit', '?')} - a build apart is what a check is for")
    res["problems"], res["telemetry"], res["inconclusive"] = problems, tele, inconclusive
    res["expected"] = len(expected)
    res["status"] = ("DIFF" if problems else "INCONCLUSIVE" if inconclusive else "PASS" if expected else "NOTHING")
    return res


def verdict_line(res: dict) -> str:
    """One line for a results table: 'PASS 10/10', 'DIFF decode 2: differs from token 117 ... (+1 more)'.  A strict
    run says STRICT and names the first thing the gate would not accept."""
    if res.get("strict"):
        why = res["problems"] or res["inconclusive"]
        if not why:
            return f"STRICT {res['status']} {res['compared']}/{res['expected']}"
        more = f" (+{len(why) - 1} more)" if len(why) > 1 else ""
        return f"STRICT {res['status']}: {why[0]}{more}"
    total = res["compared"] + len(res["skipped"])
    if res["status"] == "DIFF":
        more = f" (+{len(res['diffs']) - 1} more)" if len(res["diffs"]) > 1 else ""
        return f"DIFF {res['diffs'][0]}{more}"
    if res["status"] == "NOTHING":
        return f"NOTHING compared ({len(res['skipped'])} prompts changed)"
    return f"PASS {res['compared']}/{total}" + (" (saved choices changed)" if res["notes"] else "")


def report(res: dict, path: Path) -> list:
    """The lines of a check.  A strict one keeps every line the plain check prints - the gate failing is exactly
    when the per-request detail is wanted - and adds what it did not accept (FAIL), what it allowed (allow) and what
    it only says out loud (tel: the caps and the free VRAM) or could not certify (unc)."""
    out = [f"saved answers: {path.name} ({res['against']})"]
    out += ["  DIFF  " + d for d in res["diffs"]] + ["  skip  " + x for x in res["skipped"]]
    if res.get("strict"):
        out += ["  FAIL  " + x for x in res["problems"]] + ["  allow " + x for x in res["allowed"]]
    out += ["  note  " + n for n in res["notes"]]
    if res.get("strict"):
        out += ["  tel   " + x for x in res["telemetry"]] + ["  unc   " + x for x in res["inconclusive"]]
        return out + [f"  STRICT {res['status']}: {res['compared']}/{res['expected']} request(s) compared, "
                      f"{len(res['diffs'])} differ, {len(res['skipped'])} not compared, "
                      f"{len(res['problems'])} gate finding(s), {len(res['allowed'])} declared config difference(s)"]
    out.append(f"  {res['status']}: {res['compared']} request(s) compared, {len(res['diffs'])} differ, "
               f"{len(res['skipped'])} not compared")
    return out


# ------------------------------------------------------------------------------------------------ files and runs
def read_doc(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_doc(path: Path, doc: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def golden_dir(root: Path = ROOT) -> Path:
    return root / "data" / MB.GOLDEN_DIR / machine_name()


def bench_command(root: Path, config: Path, tokens_file: Path, text_ref: str = "", compare: str = "",
                  rounds: int = 2, wait_min: float = 10.0, smoke: bool = False) -> list:
    """The --bench run that writes a tokens file (this Python, this folder's maya.py).  smoke: the short run
    (--bench-smoke: two short answers, no 2K / 8K prompts, no other build)."""
    cmd = [sys.executable, str(root / "maya.py"), "--config", str(config), "--bench", "--bench-tokens",
           str(tokens_file), "--bench-wait", f"{wait_min:g}"]
    if smoke:
        return cmd + ["--bench-smoke"]
    if text_ref:
        cmd += ["--bench-text-ref", text_ref]
    if compare:
        cmd += ["--compare", compare, "--bench-rounds", str(rounds)]
    return cmd


def keep_tokens(f: Path, keep_dir: Path | None) -> str:
    """--keep-tokens: copy the run's raw token artifact out of the temporary folder before it is cleaned, so a start
    can be re-read afterwards (which token ids, which placement, which input hashes, which engine log lines the run
    kept).  A failed run's partial artifact is kept too - it is the evidence of the failure - and an existing file is
    never overwritten, so several starts of one investigation can share a folder.  Returns the sentence about it."""
    if not keep_dir:
        return ""
    if not f.exists():
        return ", and it left no token artifact to keep"
    keep_dir.mkdir(parents=True, exist_ok=True)
    n = 1
    while (to := keep_dir / f"tokens-{n}.json").exists():      # numbered, so a folder lists in the order it ran
        n += 1
    shutil.copyfile(f, to)
    return f", tokens kept in {to}"


def run_bench(root: Path, config: Path, text_ref: str, wait_min: float, smoke: bool = False,
              keep_dir: Path | None = None) -> dict:
    """One --bench run of this folder's maya.py, its raw token artifact optionally kept in `keep_dir`."""
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "tokens.json"
        r = subprocess.run(bench_command(root, config, f, text_ref, wait_min=wait_min, smoke=smoke), cwd=str(root))
        kept = keep_tokens(f, keep_dir)      # before the temporary folder takes the artifact away
        if r.returncode or not f.exists():
            raise RuntimeError("the --bench run failed (exit %d)%s"
                               % (r.returncode, kept if keep_dir else ""))
        return json.loads(f.read_text(encoding="utf-8"))


def saved_text_ref(folder: Path, config: Path, layout: str = "") -> str:
    """The git ref the saved set of this config (and layout) cut its prompts from: a check asks the same."""
    ref = ""
    for p in sorted(folder.glob("*.json")):
        doc = read_doc(p)
        if doc.get("config") == str(Path(config).resolve()) and (not layout or doc.get("layout") == slug(layout)):
            ref = next((s.get("text_ref", "") for s in reversed(doc.get("sets", []))), ref)
    return ref


def capture(tokens: dict, cfg: dict, folder: Path, layout: str = "") -> tuple:
    path = golden_path(folder, tokens, layout)
    new = make_set(tokens, cfg)
    doc = read_doc(path) or {"model": tokens.get("model", ""), "machine": machine_name(),
                             "layout": slug(layout) or auto_layout(tokens)}
    doc["config"] = str(Path(tokens["config"]).resolve()) if tokens.get("config") else ""
    write_doc(path, add_set(doc, new))
    return path, new


def check(tokens: dict, cfg: dict, folder: Path, layout: str = "", release: str = "", strict: bool = False,
          allow=()):
    """(the comparison or None when there is no saved set, the golden file's path).  The same set is picked either
    way; strict=compare_strict, so a release reads the same answers with its assumptions checked and named."""
    path = golden_path(folder, tokens, layout)
    s = pick_set(read_doc(path), config_hash(cfg), choices_hash(tokens.get("choices")), release)
    if s is None:
        return None, path
    return (compare_strict(s, tokens, cfg, allow) if strict else compare(s, tokens, config_hash(cfg))), path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Saved expected answers of --bench's fixed requests.")
    ap.add_argument("--config", type=Path, help="the installed config (the one the setup wrote)")
    ap.add_argument("--capture", action="store_true", help="save this build's answers")
    ap.add_argument("--check", action="store_true", help="compare this build's answers with the saved ones")
    ap.add_argument("--list", action="store_true", help="the saved sets on this machine")
    ap.add_argument("--from-tokens", type=Path, metavar="FILE", help="use a --bench-tokens file instead of a run")
    ap.add_argument("--text-ref", default="", help="the git ref the 2K / 8K prompts are cut from (a release tag); "
                                                   "--check without it uses the saved set's")
    ap.add_argument("--layout", default="", help="a name for this layout (default: its GPUs and context)")
    ap.add_argument("--release", default="", help="--check: against this release's set (default: the newest)")
    ap.add_argument("--strict", action="store_true", help="--check as a release gate: every request of the saved set "
                                                          "asked and compared, on the same input hash and prompt-token "
                                                          "count, on the same per-device placement in every round, "
                                                          "with no config difference you did not declare.  Exit 0 only "
                                                          "when all of it holds (2 says the gate could not say)")
    ap.add_argument("--allow-config-diff", action="append", default=[], metavar="VAR",
                    help="--strict: one *environment variable* this build may differ from the capture by (repeatable, "
                         "e.g. MAYA_GLM_RAM_GB). Only that variable is excused, and it is reported; an argument, the "
                         "backend or the argument list cannot be declared away, and a declared RAM or pool budget "
                         "still has to land on the same measured slots")
    ap.add_argument("--dir", type=Path, default=None, help="the folder of this machine's files "
                                                           "(default data/golden/<machine>)")
    ap.add_argument("--wait", type=float, default=10.0, help="minutes to wait for a quiet machine (default 10)")
    ap.add_argument("--smoke", action="store_true", help="the short run (--bench-smoke: two short answers, no 2K / 8K "
                                                         "prompts) - for a model too large for its box to run the "
                                                         "standard; give it its own --layout name")
    ap.add_argument("--keep-tokens", type=Path, metavar="DIR", help="also copy this run's raw --bench-tokens artifact "
                                                                    "into DIR: it is written to a temporary folder and "
                                                                    "removed otherwise, and it holds the token ids, the "
                                                                    "per-device placement and the engine log of every "
                                                                    "round.  One file per start (tokens-1.json, "
                                                                    "tokens-2.json, ...); a failed run's artifact is "
                                                                    "kept too")
    a = ap.parse_args(argv)
    folder = a.dir or golden_dir()
    if a.list:
        for p in sorted(folder.glob("*.json")):
            for s in read_doc(p).get("sets", []):
                print(f"{p.name}: v{s.get('release')} {s.get('commit')} {s.get('date')} "
                      f"{len(s.get('answers', {}))} answers, prompts from {s.get('text_ref') or 'the docs then'}, "
                      f"choices {s.get('choices_hash')}")
        return 0
    if not (a.capture or a.check) or (not a.config and not a.from_tokens):
        ap.error("give --capture or --check, with --config (or --from-tokens)")
    if (a.strict or a.allow_config_diff) and not a.check:
        ap.error("--strict and --allow-config-diff go with --check (a capture only saves what it saw)")
    try:
        if a.from_tokens:
            tokens = json.loads(a.from_tokens.read_text(encoding="utf-8"))
        else:
            ref = a.text_ref or (saved_text_ref(folder, a.config, a.layout) if a.check else "")
            tokens = run_bench(ROOT, a.config, ref, a.wait, a.smoke, a.keep_tokens)
        cfg = json.loads(Path(a.config or tokens["config"]).read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        print(f"maya_golden: {e}", file=sys.stderr)
        return 2
    if a.capture:
        path, s = capture(tokens, cfg, folder, a.layout)
        print(f"saved: {path} - v{s['release']} {s['commit']}, {len(s['answers'])} answers, prompts from "
              f"{s['text_ref'] or 'the docs of this folder (give --text-ref <release tag> to pin them)'}")
        return 0
    res, path = check(tokens, cfg, folder, a.layout, a.release, a.strict, a.allow_config_diff)
    if res is None:
        print(f"no saved answers for this model and layout yet ({path}): run --capture on the release first")
        return 2
    print("\n".join(report(res, path)))
    return {"PASS": 0, "DIFF": 1}.get(res["status"], 2)        # INCONCLUSIVE (a strict run that cannot say): 2


if __name__ == "__main__":
    sys.exit(main())
