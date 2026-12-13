#!/usr/bin/env bash
# The peer-hop suite, with the drafter configuration maya.py actually ships:
# --dflash <file> AND MAYA_GLM_MTP_DECODE=0. The first pass left MTP on, which stacks two
# speculators and produced repetition garbage - that was my config, so the earlier garbage and the
# "nondeterminism" seen from it are re-measured here before anything is attributed to the engine.
#
#   dfq0  batched window, staged hop      -> is DFlash2 itself sane?
#   dfq1  pipelined window, staged hop
#   dfq2  pipelined window, peer hop      -> the transport under review
#   dfq2r repeat of dfq2                  -> determinism of the pipelined path
#   dfs   slot-reuse stress on the peer path
#   dfc   repeated teardown with the drafter loaded
set -uo pipefail
# (HOME comes from the login; nothing to pin)
cd /tmp/khv
DF=$HOME/khval/DFlash/GLM-5.3-Flash-DFlash2-Q4_K_M.gguf
OUT=$HOME/khval/dflogs
LOG=$OUT/df2.log
: > "$LOG"

mkcfg() { # name tree exe p2p pipe port
  python3 - "$OUT/cfg-$1.json" "$2" "$3" "$4" "$5" "$1" "$6" "$DF" <<'PY'
import json, os, sys
dst, tree, exe, p2p, pipe, name, port, df = sys.argv[1:9]
src = json.load(open(os.path.expanduser("~/khval/cfg/cfg-mix0.json")))
src["exe"] = f"{exe}/maya"
src["cwd"] = tree
src["lib_dirs"] = ["/opt/rocm-10.1/lib"]
src["env"] = {k: v for k, v in src["env"].items() if k != "LD_PRELOAD"}
src["env"]["MAYA_GLM_P2P"] = p2p
src["env"]["MAYA_GLM_WIN_PIPE"] = pipe
src["env"]["MAYA_GLM_MTP_DECODE"] = "0"       # drafter config per maya.py
src["env"]["LD_PRELOAD"] = "/tmp/khv/p2p-shim.so"
src["port"] = port
src["log"] = f"$HOME/khval/cfg/engine-{name}.log"
src["args"] = list(src.get("args", [])) + ["--dflash", df]
json.dump(src, open(dst, "w"), indent=1)
PY
}

arm() { # name tree exe p2p pipe port
  mkcfg "$1" "$2" "$3" "$4" "$5" "$6" || { echo "@@EXIT $1=cfg-fail" | tee -a "$LOG"; return 1; }
  echo "@@STAGE $1 exe=$3 p2p=$4 pipe=$5" | tee -a "$LOG"
  timeout 900 python3 khv.py --tree "$2" --out "$OUT" run --tag "$1" --cfg "$OUT/cfg-$1.json" \
      --max-new 64 --prompt-tokens 1024 --short-requests 0 2>&1 |
      grep -E "req [0-9]|stream ttft|FAIL|median decode|dflash|window" | tee -a "$LOG"
  echo "@@EXIT $1=$?" | tee -a "$LOG"
  sleep 8
}

arm dfq0  "$HOME/khval/B" "$HOME/khval/r101-B" 0 0 8301
arm dfq1  "$HOME/khval/B" "$HOME/khval/r101-B" 0 1 8302
arm dfq2  "$HOME/khval/B" "$HOME/khval/r101-B" 1 1 8303
arm dfq2r "$HOME/khval/B" "$HOME/khval/r101-B" 1 1 8304
arm dfA2  "$HOME/khval/A" "$HOME/khval/r101-A" 1 1 8305

echo "@@STAGE dfs stress on the peer path" | tee -a "$LOG"
timeout 1500 python3 khv.py --tree "$HOME/khval/B" --out "$OUT" run --tag dfs \
    --cfg "$OUT/cfg-dfq2.json" --max-new 24 --prompt-tokens 256 --requests 8 --short-requests 18 2>&1 |
    grep -E "median decode|stream ttft|FAIL" | tee -a "$LOG"
echo "@@EXIT dfs=$?" | tee -a "$LOG"

echo "@@STAGE dfc teardown cycles" | tee -a "$LOG"
timeout 1200 python3 khv.py --tree "$HOME/khval/B" --out "$OUT" cycles --tag dfc \
    --cfg "$OUT/cfg-dfq2.json" --n 3 --prompts 1 2>&1 | grep -E "^cycle" | tee -a "$LOG"
echo "@@EXIT dfc=$?" | tee -a "$LOG"
echo "@@ALL-DONE" | tee -a "$LOG"
