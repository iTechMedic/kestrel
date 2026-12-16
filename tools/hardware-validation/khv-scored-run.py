#!/usr/bin/env python3
"""Ask the frozen corpus of one engine start, greedy, one fresh conversation per item, and record what came back.

Runs on the rig, from the production tree, against the installed binary started the way production starts it: the
engine's command line and environment come from `serve.server.engine_args` / `engine_environment` of *that* tree, read
from the live production config, so the only difference between the two arms is the one this experiment is about
(`MAYA_GLM_RESIDENT_TOPK`).  Nothing here builds a prompt by hand: the pack's tokenizer and the server's own chat
template render it, the same calls `serve/server.py` makes when a real request arrives.

    python3 khv-scored-run.py --tree ~/khval/prod-1215-legacy \
        --config ~/kestrel/maya-maya-s24-hip.json \
        --corpus bench-corpus --arm turbo --start-index 1 --out ~/khval/scored-<stamp>/turbo-1

It refuses to start unless the corpus on disk still matches `bench-corpus/manifest.json`, unless the engine's
`/proc/<pid>/exe` digest matches `--expect-sha`, and unless the process environment it can read matches the arm's
declared environment - the launcher's cheerful "Turbo effective" line is not evidence, `/proc` is.  Immediately
before the engine is forked it reads the process table once more (`khv-exe-verify.py --foreign`, the same gate
`khv-prod-stability.sh` runs before every stage) and refuses if an engine that is not this run's is live - or if the
table cannot be read at all, because "nothing was detected" is not "nothing is there".  Detection only: an engine
started by somebody else is stopped by whoever started it, never by this tool.

Each item is asked once per start, in corpus order, and appended to `answers.jsonl` the moment it returns, so an
engine that dies at item 300 loses 1 item and not the start.  One directory is one engine process: an output
directory that already holds evidence is refused, never resumed - a second engine process answering into the first
one's `answers.jsonl` would file two starts under one identity, which is the exact distinction this instrument
exists to keep.  Existing evidence is never rewritten; recovery is a new `--out` directory, or a deletion done by
hand with full knowledge of what the old records are.
"""

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
READY_TIMEOUT = 420          # the production load of this model is ~40 s; minutes more covers a cold page cache
ITEM_TIMEOUT = 900           # one greedy item, 640 tokens at the slowest observed rate, with room
PLACE_PATTERNS = [
    r"resident_ok[^\n]*", r"resident top-?k[^\n]*", r"[^\n]*resident_topk[^\n]*", r"glm fast:[^\n]*", r"helper[^\n]*",
    r"[^\n]*VRAM[^\n]*", r"[^\n]*swap[^\n]*", r"[^\n]*placement[^\n]*", r"[^\n]*P2P[^\n]*",
    r"[^\n]*settings from the environment[^\n]*",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


# ------------------------------------------------------------------ the corpus, frozen
def check_corpus(corpus_dir):
    """The corpus is only 'the same corpus' if its bytes are.  Refuse to ask anything otherwise."""
    corpus_dir = Path(corpus_dir)
    manifest_path = corpus_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit("no manifest.json in %s: freeze the corpus first" % corpus_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad = []
    for name, want in manifest["files"].items():
        path = corpus_dir / name
        if not path.exists():
            # the scoring tools are not inside the corpus directory: a tool verifies itself, so an entry names the
            # file this program was loaded from, and a copy of the corpus anywhere else can still be checked
            path = Path(__file__).resolve().parent / name
        got = sha256_file(path) if path.exists() else None
        if got != want:
            bad.append("%s: %s, manifest says %s" % (name, (got or "missing")[:16], want[:16]))
    if bad:
        raise SystemExit("corpus does not match its manifest (it was edited after freezing?):\n  " + "\n  ".join(bad))
    # `items` in the manifest is the item count; the file it names is `items_file`
    items = load_jsonl(corpus_dir / manifest["items_file"])
    if len(items) != manifest["items"]:
        raise SystemExit("the corpus has %d items, its manifest says %d" % (len(items), manifest["items"]))
    return items, manifest


# ------------------------------------------------------------------ the engine, as production starts it
def start_command(tree, config_path):
    """[cmd, env] from the tree's own serve.server, in a separate interpreter so its modules never mix with ours."""
    code = ("import json,sys,pathlib; sys.path[:0]=[sys.argv[1], sys.argv[1]+'/tools']; import serve.server as SV; "
            "c=json.load(open(sys.argv[2])); print(json.dumps([[c['exe'],'--serve']+SV.engine_args(c),"
            "(SV.engine_environment(c, pathlib.Path(sys.argv[2]).resolve().with_name('vision-memory.json')) "
            "if hasattr(SV,'engine_environment') else SV.child_env(c))]))")
    r = subprocess.run([sys.executable, "-c", code, str(tree), str(config_path)], capture_output=True, text=True,
                       cwd=str(tree))
    if r.returncode:
        raise SystemExit("the tree's start command could not be read: %s" % r.stderr.strip()[-400:])
    cmd, env = json.loads(r.stdout.strip().splitlines()[-1])
    return cmd, env, code


def glm_pack_of(cmd):
    for i, a in enumerate(cmd):
        if a == "--glm-pack":
            return Path(cmd[i + 1])
    raise SystemExit("the engine's command line has no --glm-pack: the prompt could not be rendered")


def prompt_ids(tree, pack, prompt):
    """The production server's own pair of calls for one user turn, thinking off."""
    code = ("import json,sys,pathlib; sys.path[:0]=[sys.argv[1], sys.argv[1]+'/tools'];"
            "import serve.server as SV; import strata_tokenizer as ST; from serve.frontend import ChatTemplate;"
            "tp=pathlib.Path(sys.argv[2])/'tokenizer'; tok=ST.Tokenizer.from_dir(tp);"
            "glm=SV.glm_dsa_product.config_is_glm_dsa({}) or SV.glm_dsa_product.pack_is_glm_dsa(tp.parent);"
            "chat=ChatTemplate(SV.chat_template_path(tp), glm_dsa=glm);"
            "text=chat.render([{'role':'user','content':sys.stdin.read()}], enable_thinking=False);"
            "print(json.dumps({'ids':[int(i) for i in tok.encode(text, parse_special=True)],"
            "'template':str(SV.chat_template_path(tp))}))")
    r = subprocess.run([sys.executable, "-c", code, str(tree), str(pack)], input=prompt,
                       capture_output=True, text=True, cwd=str(tree))
    if r.returncode:
        raise SystemExit("the prompt could not be rendered: %s" % r.stderr.strip()[-400:])
    return json.loads(r.stdout.strip().splitlines()[-1])


_RENDERERS = {}


def prompt_renderer(tree, pack):
    """The same two production calls, kept in one process for a whole start: 140 prompts, one tokenizer load.

    `prompt_ids` above is the probe that proves the renderer works before a 94 GB model is loaded; this is what asks
    the questions, because an interpreter and a tokenizer per item would cost minutes of every start for nothing.
    """
    key = str(pack)
    if key not in _RENDERERS:
        code = ("import json,sys,pathlib; sys.path[:0]=[sys.argv[1], sys.argv[1]+'/tools'];"
                "import serve.server as SV; import strata_tokenizer as ST; from serve.frontend import ChatTemplate;"
                "tp=pathlib.Path(sys.argv[2])/'tokenizer'; tok=ST.Tokenizer.from_dir(tp);"
                "glm=SV.glm_dsa_product.config_is_glm_dsa({}) or SV.glm_dsa_product.pack_is_glm_dsa(tp.parent);"
                "chat=ChatTemplate(SV.chat_template_path(tp), glm_dsa=glm); print('READY', flush=True)\n"
                "for line in sys.stdin:\n"
                "    if line.strip():\n"
                "        text = chat.render([{'role': 'user', 'content': json.loads(line)}], enable_thinking=False)\n"
                "        print(json.dumps([int(i) for i in tok.encode(text, parse_special=True)]), flush=True)\n")
        _RENDERERS[key] = subprocess.Popen([sys.executable, "-c", code, str(tree), str(pack)],
                                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                           text=True, cwd=str(tree))
        _RENDERERS[key + "_out"] = _RENDERERS[key].stdout
        if _RENDERERS[key + "_out"].readline().strip() != "READY":
            raise SystemExit("the prompt renderer died while loading (pack %s)" % pack)

    def render(prompt):
        proc = _RENDERERS[key]
        proc.stdin.write(json.dumps(prompt) + "\n")
        proc.stdin.flush()
        line = _RENDERERS[key + "_out"].readline()
        if not line:
            raise SystemExit("the prompt renderer died mid-run: the item was never rendered, so it was never asked")
        return json.loads(line)

    return render


class Engine:
    """The engine's serve contract over its pipes: READY, GEN, T tokens, DONE/ERR, QUIT."""

    def __init__(self, cmd, env, cwd, log_path):
        self.log_path = Path(log_path)
        self.log = open(self.log_path, "w", encoding="utf-8")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                  text=True, env=env, cwd=str(cwd), bufsize=1)
        self.ready_lines = []
        self.multi = False
        self.ready_at = None
        deadline = time.time() + READY_TIMEOUT
        while True:
            line = self.p.stdout.readline()
            if not line:
                self.close()
                raise SystemExit("the engine stopped while loading (log: %s)" % self.log_path)
            self.log.write(line if line.endswith("\n") else line + "\n")
            self.log.flush()
            if line.startswith("READY"):
                self.multi = any(w.startswith("multi=") for w in line.split())
                self.ready_at = dict(w.split("=", 1) for w in line.split()[1:] if "=" in w)
                break
            self.ready_lines.append(line.rstrip())
            if time.time() > deadline:
                self.close()
                raise SystemExit("the engine never said READY within %d s" % READY_TIMEOUT)
        self.install_stop()

    def install_stop(self):
        """A runner that is killed must not leave a loaded engine behind: this one holds ~90 GB of RAM tiers and
        24 GB of VRAM, and an orphan would block every later start and any production restart."""
        engine = self

        def stop(signum, _frame):
            engine.close()
            raise SystemExit("stopped by signal %s: the engine was closed first" % signum)

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, stop)
            except ValueError:                                # not the main thread: the caller owns shutdown
                pass

    def gen(self, ids, n_new):
        """(done fields, generated token ids).  Raises TimeoutError / RuntimeError on a wedged or dead engine."""
        self.p.stdin.write(gen_line(n_new, ids, self.multi))
        self.p.stdin.flush()
        toks, deadline = [], time.time() + ITEM_TIMEOUT
        while True:
            if not self.p.stdout.readable():
                raise RuntimeError("the engine's output closed")
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("the engine stopped during the run (log: %s)" % self.log_path)
            if time.time() > deadline:
                raise TimeoutError("no DONE for this item within %d s" % ITEM_TIMEOUT)
            if line.startswith("T "):
                f = line.split()
                if self.multi and len(f) >= 3:
                    if f[1] == "0":
                        toks.append(int(f[2]))
                else:
                    toks.append(int(f[-1]))
                continue
            f = line.split()
            if not f or f[0] not in ("DONE", "ERR"):
                continue
            if self.multi and len(f) > 1 and f[1].isdigit():
                f = f[:1] + f[2:]
            if f[0] == "ERR":
                raise RuntimeError("the engine refused the request: " + " ".join(f[1:]))
            return parse_done(f), toks

    def identity(self):
        """What the kernel says this process is: /proc/<pid>/exe, hashed."""
        pid = self.p.pid
        try:
            resolved = os.readlink("/proc/%d/exe" % pid)
            digest = sha256_file(resolved)
        except OSError as e:
            return {"pid": pid, "error": str(e)}
        return {"pid": pid, "exe": resolved, "sha256": digest}

    def process_env(self):
        try:
            raw = Path("/proc/%d/environ" % self.p.pid).read_bytes()
        except OSError:
            return None
        env = {}
        for chunk in raw.split(b"\0"):
            if b"=" in chunk:
                k, v = chunk.split(b"=", 1)
                env[k.decode(errors="replace")] = v.decode(errors="replace")
        return env

    def close(self):
        try:
            if self.p.poll() is None:
                self.p.stdin.write("QUIT\n")
                self.p.stdin.flush()
                self.p.wait(timeout=60)
        except (OSError, subprocess.TimeoutExpired, ValueError):
            pass
        if self.p.poll() is None:
            self.p.kill()
            self.p.wait()
        self.log.close()


def gen_line(n_new, ids, multi):
    """One greedy request, in the form tools/maya_bench.py:gen_line sends it and serve/server.py reads it."""
    return "GEN %d temperature=0%s %s\n" % (n_new, " rid=0" if multi else "", ",".join(map(str, ids)))


def parse_done(f):
    def num(i, kind=float):
        try:
            return kind(f[i])
        except (IndexError, ValueError):
            return kind(0)
    return {"produced": num(1, int), "prompt": num(2, int), "prompt_ms": num(3), "decode_ms": num(4),
            "finish": f[5] if len(f) > 5 else "", "d_acc": num(6, int), "d_off": num(7, int),
            "reused": num(8, int)}


# ------------------------------------------------------------------ the arm
ARMS = {"turbo": "4", "nonturbo": "0"}
DECLARED = {
    "MAYA_GLM_RESIDENT_TOPK": "the setting under test: 4 (production Turbo) versus 0 (off)",
    "MAYA_GLM_P2P": "0 in both arms: the peer path is not part of this question",
}


def arm_environment(base, arm, resident_key="MAYA_GLM_RESIDENT_TOPK"):
    env = dict(base)
    env[resident_key] = ARMS[arm]
    env["MAYA_GLM_P2P"] = "0"
    return env


def environment_diff(a, b):
    """Which settings actually differ between two arms: everything but the declared ones is a broken comparison."""
    keys = set(a) | set(b)
    out = {}
    for k in sorted(keys):
        if a.get(k) != b.get(k):
            out[k] = (a.get(k), b.get(k))
    return out


def undeclared_changes(base, arm_env):
    """Settings the arm moved that nobody declared: a stray MAYA_* here would make the two arms two configurations."""
    return [k for k in environment_diff(base, arm_env) if k not in DECLARED]

def fresh_start_dir(out):
    """Claim an output directory for exactly one engine start, or refuse.

    Answers appended by a second engine process under one `--arm/--start-index` would read as one start's evidence
    while describing two machines' worth of state - the cross-start non-repeatability this corpus exists to measure
    would hide inside a single `answers.jsonl`, and the `start-summary.json` of the identity, environment and
    placement would describe only the second process.  So a directory with evidence in it is not resumed: it stays
    untouched, and the operator recovers by choosing a new one (or by deleting the old one themselves).
    """
    out = Path(out).expanduser()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(
            "%s already holds evidence of an earlier engine start (%s): this runner files one engine process per "
            "directory and will not append a second one's answers under one start identity.  Recovery: run this "
            "start with a new --out directory - everything here stays exactly as it is - or delete this directory "
            "yourself, once you know what its records are worth."
            % (out, ", ".join(sorted(p.name for p in out.iterdir())[:6])))
    out.mkdir(parents=True, exist_ok=True)
    return out


def guard_no_live_engine(proc=None):
    """Refuse to start a second engine beside a live one - and refuse to guess about it.

    `khv-exe-verify.py --foreign` is the canonical gate (the same one `khv-prod-stability.sh` runs before every
    stage): an engine is whatever the process table says is executing a GLM serve start, outside this run's own
    process tree, so a differently built or differently named engine counts too.  Exit 1 means one is running; exit
    2 - or a gate that cannot answer - means the table itself is unavailable, and a machine that cannot see its own
    process table cannot promise that the model is not already held.  Both stop the start.  Nothing here sends a
    signal to any process but this runner's own child.
    """
    argv = [sys.executable, str(HERE / "khv-exe-verify.py"), "--foreign"]
    if proc:
        argv += ["--proc", str(proc)]
    try:
        r = subprocess.run(argv, capture_output=True, text=True)
    except OSError as e:                        # the gate itself missing is detection failing, not detection passing
        raise SystemExit("refusing to start an engine: production-engine detection could not run (%s).  A start "
                         "that cannot check for a live engine is a start taken beside one." % e)
    if r.returncode == 0:
        return
    seen = (r.stdout or r.stderr).strip().replace("\n", "  ")
    if r.returncode == 1:
        raise SystemExit("refusing to start: an engine is already running - %s.  Stop it first, by whoever started "
                         "it: this tool never terminates an engine it did not start." % seen)
    raise SystemExit("refusing to start an engine: production-engine detection is unavailable - %s.  Run this where "
                     "the process table can be read (Linux, /proc; PROC=<table> points the gate elsewhere)." % seen)


# ------------------------------------------------------------------ the run
def run_start(args):
    tree = Path(args.tree).expanduser().resolve()
    config = Path(args.config).expanduser().resolve()
    out = fresh_start_dir(args.out)
    items, manifest = check_corpus(args.corpus)
    answers_path = out / "answers.jsonl"
    if args.limit:
        items = items[: args.limit]

    cmd, base_env, _ = start_command(tree, config)
    env = arm_environment(base_env, args.arm)
    declared = environment_diff(base_env, env)
    undeclared = undeclared_changes(base_env, env)
    if undeclared:
        raise SystemExit("the arm changes settings nobody declared: %s" % ", ".join(undeclared))
    print("arm %s: RESIDENT_TOPK=%s P2P=%s; %d settings of %d come from the production config, %d moved by the arm"
          % (args.arm, env.get("MAYA_GLM_RESIDENT_TOPK"), env["MAYA_GLM_P2P"], len(base_env), len(env),
             len(declared)))

    pack = glm_pack_of(cmd)
    template_info = prompt_ids(tree, pack, "ping")     # proves the renderer works before the engine is loaded
    render = prompt_renderer(tree, pack)
    print("prompt renderer: %s (%d tokens for 'ping')" % (template_info["template"], len(template_info["ids"])))

    log_path = out / "engine.log"
    guard_no_live_engine()      # the last read of the process table before the fork, not a check made minutes ago
    started = time.time()
    engine = Engine(cmd, env, tree, log_path)
    ident = engine.identity()
    if ident.get("sha256") != args.expect_sha:
        engine.close()
        raise SystemExit("the running binary is %s, expected %s" % (ident.get("sha256"), args.expect_sha))
    procs = engine.process_env()
    wrong = {k: (procs.get(k), v) for k, v in env.items() if procs is not None and procs.get(k) != v} \
        if procs is not None else {"environ": "unreadable"}
    if wrong:
        engine.close()
        raise SystemExit("the process environment is not what the arm declared: %s" % wrong)
    summary = {
        "arm": args.arm, "start_index": args.start_index, "tree": str(tree), "config": str(config),
        "cmd": cmd, "cwd": str(tree), "corpus_manifest": manifest["manifest_sha256"],
        "corpus_items": len(items), "identity": ident,
        "engine_ready": engine.ready_at, "load_s": round(time.time() - started, 1),
        "env_declared": {k: digest_of(env[k]) for k in sorted(env)},
        # the setting under test, in the clear: what the arm claims to measure, as the process was actually started.
        # A launcher's "Turbo effective" banner is printed, not observed, so the report reads this instead of it.
        "arm_settings": {k: env.get(k) for k in sorted(DECLARED)},
        "env_undeclared_diff": {}, "template": template_info["template"],
        "ready_lines": engine.ready_lines[-40:],
    }
    print("engine: pid %s, %s, loaded in %.0f s" % (ident.get("pid"), ident["sha256"][:16], summary["load_s"]))

    asked = 0
    try:
        with answers_path.open("a", encoding="utf-8") as sink:
            for item in items:
                rendered = render(item["prompt"])
                t0 = time.time()
                try:
                    fields, toks = engine.gen(rendered, int(item["max_tokens"]))
                except (TimeoutError, RuntimeError) as e:
                    summary["stopped_at"] = item["id"]
                    summary["stop_reason"] = "%s: %s" % (type(e).__name__, e)
                    print("  %s: %s" % (item["id"], summary["stop_reason"]))
                    break
                wall = time.time() - t0
                text = decode(tree, pack, toks)
                rec = {"id": item["id"], "category": item["category"], "arm": args.arm,
                       "start_index": args.start_index, "answer": text, "prompt_tokens": fields["prompt"],
                       "reused": fields["reused"], "prompt_ms": fields["prompt_ms"],
                       "decode_ms": fields["decode_ms"], "produced": fields["produced"],
                       "finish": fields["finish"], "draft_accepted": fields["d_acc"], "draft_offered": fields["d_off"],
                       "wall_s": round(wall, 2), "token_count": len(toks),
                       "truncated": fields["produced"] >= int(item["max_tokens"]) and fields["finish"] not in
                                   ("eos", "stop", "end")}
                sink.write(json.dumps(rec, ensure_ascii=True) + "\n")
                sink.flush()
                asked += 1
                if asked % 10 == 0:
                    print("  %d/%d asked (last %s: %d tok in %.1f s, finish %s)"
                          % (asked, len(items), item["id"], fields["produced"], wall,
                             fields["finish"] or "-"), flush=True)
    finally:
        engine.close()
        text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        summary["placement"] = sorted({l.strip() for pat in PLACE_PATTERNS for l in
                                       re.findall(pat, text)})[:60]
        summary["asked"] = asked
        summary["answered"] = len(load_jsonl(answers_path)) if answers_path.exists() else 0
        summary["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
        summary["total_s"] = round(time.time() - started, 1)
        (out / "start-summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    if summary.get("stop_reason"):
        print("start %s/%s incomplete: %s" % (args.arm, args.start_index, summary["stop_reason"]))
        return 1
    print("start %s/%s: %d items answered, %.0f s total" % (args.arm, args.start_index, summary["answered"],
                                                            summary["total_s"]))
    return 0


def digest_of(value):
    return value if len(value) <= 24 else "#digest:" + hashlib.sha256(value.encode()).hexdigest()[:12]


_DECODER = {}


def decode(tree, pack, ids):
    """Token ids back to text with the pack's tokenizer, in one subprocess per start (it is slow to load).

    `Tokenizer.decode` answers with a whole record (text, tokens, offsets, token_types); the text is what the scorer
    reads, and it is unwrapped in the child so only that crosses the pipe.
    """
    key = str(pack)
    if key not in _DECODER:
        code = ("import sys; sys.path[:0]=[sys.argv[1], sys.argv[1]+'/tools']; import strata_tokenizer as ST;"
                "tok=ST.Tokenizer.from_dir(sys.argv[2]+'/tokenizer'); print('READY', flush=True)\n"
                "import json\n"
                "for line in sys.stdin:\n"
                "    if line.strip():\n"
                "        got = tok.decode(json.loads(line))\n"
                "        print(json.dumps(got['text'] if isinstance(got, dict) else got), flush=True)\n")
        _DECODER[key] = subprocess.Popen([sys.executable, "-c", code, str(tree), str(pack)],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=str(tree))
        _DECODER[key + "_stdout"] = _DECODER[key].stdout
        if _DECODER[key].stdout.readline().strip() != "READY":
            raise SystemExit("the tokenizer decoder died while loading (pack %s)" % pack)
    proc = _DECODER[key]
    proc.stdin.write(json.dumps(ids) + "\n")
    proc.stdin.flush()
    line = _DECODER[key + "_stdout"].readline()
    if not line:
        raise SystemExit("the tokenizer decoder died mid-run: the tokens came back but no text was read from them")
    return json.loads(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tree", required=True, help="the production tree the engine runs from")
    ap.add_argument("--config", required=True, help="the live production config JSON, read untouched")
    ap.add_argument("--corpus", required=True, help="bench-corpus directory (items.jsonl + manifest.json)")
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--start-index", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-sha", required=True, help="sha256 the running binary must have")
    ap.add_argument("--limit", type=int, default=0, help="ask only the first N items (a preflight)")
    args = ap.parse_args()
    try:
        return run_start(args)
    finally:
        for registry in (_DECODER, _RENDERERS):
            for proc in list(registry.values()):
                if hasattr(proc, "stdin"):
                    try:
                        proc.kill()
                    except OSError:
                        pass


if __name__ == "__main__":
    sys.exit(main())
