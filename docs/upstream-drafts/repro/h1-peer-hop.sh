#!/usr/bin/env bash
# H1 minimal reproducer: MAYA_GLM_P2P=1 corrupts greedy generations on a two-GPU AMD split.
#
#   TREE=/path/to/checkout CFG=/path/to/maya-glm-....json bash docs/upstream-drafts/repro/h1-peer-hop.sh
#
# TREE  a checkout with the engine built at $TREE/build-hip/maya
# CFG   an ordinary engine config produced by `./maya.sh setup` for a two-GPU AMD box (it supplies the
#       pack, the drafter and the tuned args; the reproducer changes one key in it)
#
# Two arms run the same eight greedy requests through the project's own launcher; the configs differ
# only in MAYA_GLM_P2P. Exit 0 = peer arm coherent and matching (H1 absent), 1 = H1 reproduced,
# 2 = could not run.
#
# NOTE: derived from the arms recorded in docs/hardware-validation/PEER_PATH_DEFECT.md (which were run
# through tools/hardware-validation/khv-df2.sh); this standalone form has not itself been re-run on
# hardware, so treat its defaults (reserve, context, prompt corpus) as a starting point.
set -uo pipefail

TREE=${TREE:?TREE=<checkout with build-hip/maya>}
CFG=${CFG:?CFG=<engine config json from ./maya.sh setup>}
EXE=${EXE:-$TREE/build-hip/maya}
OUT=${OUT:-/tmp/h1-repro}
SPLIT=${SPLIT:-24}
GPUS=${GPUS:-0,1}
CONTEXT=${CONTEXT:-32768}
RESERVE=${RESERVE:-3072}
MAXNEW=${MAXNEW:-64}
PORT0=${PORT0:-18321}
KEY=${KEY:-repro}
INCOHERENT_BELOW=${INCOHERENT_BELOW:-0.40}
mkdir -p "$OUT"
[ -x "$EXE" ] || { echo "no engine at $EXE"; exit 2; }

python3 - "$OUT" <<'PY'
import pathlib, sys
out = pathlib.Path(sys.argv[1])
lead = "Summarise what this file does and name its main components. Be concrete. "
line = ("The handler registers a slot, drains the queue, records the completion event, "
        "and reports the byte count for step ")
for i in range(8):
    (out / f"prompt-{i}.txt").write_text(lead + " ".join(f"{line}{j}." for j in range(90)))
PY

mk_cfg() {                                  # $1 = MAYA_GLM_P2P, $2 = tag, $3 = port
  python3 - "$CFG" "$OUT/cfg-$2.json" "$EXE" "$TREE" "$OUT" "$1" "$2" "$3" "$SPLIT" "$GPUS" \
      "$CONTEXT" "$RESERVE" <<'PY'
import json, pathlib, sys
src, dst, exe, tree, out, p2p, tag, port, split, gpus, ctx, reserve = sys.argv[1:13]
cfg = json.load(open(src))
cfg["exe"] = exe
cfg["cwd"] = tree
cfg["host"] = "127.0.0.1"
cfg["port"] = int(port)
cfg["api_key"] = "repro"
cfg["log"] = f"{out}/engine-{tag}.log"
cfg["gpu"] = [int(x) for x in gpus.split(",") if x.strip()]
cfg["layer_split"] = int(split)
cfg["sampling"] = {"temperature": 0.0, "top_p": 1.0}
cfg.pop("vision", None)                       # text only
args = list(cfg.get("args") or [])
def setarg(name, val):
    if name in args:
        args[args.index(name) + 1] = val
    else:
        args.extend([name, val])
setarg("--max-context", ctx)
setarg("--vram-reserve-mib", reserve)
if "--expert-profile" in args:                # learned for a different layout: drop it
    i = args.index("--expert-profile"); del args[i:i+2]
cfg["args"] = args
env = {k: v for k, v in (cfg.get("env") or {}).items()}
for drop in ("MAYA_GLM_EXPERT_HELPER", "MAYA_GLM_RESIDENT_TOPK"):
    env.pop(drop, None)
env["MAYA_GLM_SPLIT"] = split
env["MAYA_GLM_WIN_PIPE"] = "1"                # the pipelined window H1 runs on
env["MAYA_GLM_MTP_DECODE"] = "0"              # the shipped drafter configuration
env["MAYA_GLM_RESERVE_MB"] = reserve
env["MAYA_GLM_P2P"] = p2p                     # <-- the one variable between the arms
cfg["env"] = env
json.dump(cfg, open(dst, "w"), indent=1)
PY
}
mk_cfg 0 staged $PORT0
mk_cfg 1 peer $((PORT0 + 1))
diff <(python3 -c "import json,sys;print(json.dumps(json.load(open('$OUT/cfg-staged.json')),sort_keys=True,indent=1))") \
     <(python3 -c "import json,sys;print(json.dumps(json.load(open('$OUT/cfg-peer.json')),sort_keys=True,indent=1))") \
     > "$OUT/cfg.diff" || true
echo "config delta (should be the port and MAYA_GLM_P2P only):"; cat "$OUT/cfg.diff"

run_arm() {                                   # $1 = tag
  python3 - "$OUT/cfg-$1.json" "$TREE" "$OUT" "$1" "$MAXNEW" "$INCOHERENT_BELOW" <<'PY'
import json, os, signal, subprocess, sys, time, urllib.request, hashlib
cfg_path, tree, out, tag, maxnew, bad_below = sys.argv[1:7]
cfg = json.load(open(cfg_path)); port = cfg["port"]
log = open(cfg["log"], "w")
p = subprocess.Popen([os.environ.get("KESTREL_PY") or sys.executable, "-m", "serve.server", "--engine", "maya",
                      "--config", cfg_path, "--port", str(port), "--api-key", cfg["api_key"]],
                     cwd=tree, env=dict(os.environ), stdout=log, stderr=subprocess.STDOUT,
                     start_new_session=True)
ready = False
for _ in range(240):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            ready = r.status < 500; break
    except Exception:
        time.sleep(2.5)
res = []
try:
    if not ready:
        print(f"[{tag}] engine never became ready - see {cfg['log']}"); sys.exit(2)
    for i in range(8):
        prompt = open(f"{out}/prompt-{i}.txt").read()
        body = json.dumps({"model": "glm-5.3-flash",
                           "messages": [{"role": "user", "content": prompt}],
                           "max_tokens": int(maxnew), "temperature": 0.0}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
              headers={"Content-Type": "application/json",
                       "Authorization": f"Bearer {cfg['api_key']}"})
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                j = json.loads(r.read().decode())
            text = (j["choices"][0].get("message") or {}).get("content", "")
        except Exception as e:
            text = f"<error {e}>"
        toks = text.split()
        ratio = len(set(toks)) / max(len(toks), 1)
        res.append({"i": i, "distinct_ratio": round(ratio, 3),
                    "sha": hashlib.sha256(text.encode()).hexdigest()[:12], "text": text[:200]})
        print(f"[{tag}] {i} distinct={ratio:.2f} sha={res[-1]['sha']} :: {text[:80]!r}")
finally:
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGINT)
        for _ in range(90):
            if p.poll() is not None: break
            time.sleep(1)
        else:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
    except Exception:
        pass
    log.close()
json.dump(res, open(f"{out}/answers-{tag}.json", "w"), indent=1)
PY
}

echo "=== arm 1: MAYA_GLM_P2P=0 (staged hop, the reference) ==="
run_arm staged || exit 2
echo "=== arm 2: MAYA_GLM_P2P=1 (peer hop) ==="
run_arm peer || exit 2

python3 - "$OUT" "$INCOHERENT_BELOW" <<'PY'
import json, sys
out, below = sys.argv[1], float(sys.argv[2])
a = json.load(open(f"{out}/answers-staged.json")); b = json.load(open(f"{out}/answers-peer.json"))
bad = [r["i"] for r in b if r["distinct_ratio"] < below]
diff = [x["i"] for x, y in zip(a, b) if x["sha"] != y["sha"]]
staged_ok = all(r["distinct_ratio"] >= below for r in a)
print(f"\nstaged coherent (>= {below} distinct-token ratio): {staged_ok}")
print(f"peer arm incoherent on requests: {bad}")
print(f"answers differ on requests: {diff}")
if staged_ok and (bad or len(diff) >= len(b) - 1):
    print("H1 REPRODUCED - the only difference between the arms is MAYA_GLM_P2P")
    sys.exit(1)
print("H1 not reproduced on this run")
PY
