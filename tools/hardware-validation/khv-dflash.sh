#!/usr/bin/env bash
# The MAYA_GLM_P2P hop, exercised on hardware.
#
# Why a new configuration is needed: the peer hop lives on the split's *pipelined window*
# (src/core/glm_window.cu:1504 win_run, :1772 win_pipe_part). That path needs a DFlash drafter
# (dflash > 0) and dflash_pipelined() (include/maya/core/glm_dflash.hpp:30), which with two parts
# is off unless MAYA_GLM_WIN_PIPE=1. The rig's packs draft with the model's MTP block, so in every
# run so far enable_peer_cached() was never reached - hence zero peer API calls.
#
# Drafter: Anbeeld/GLM-5.3-Flash-DFlash2-GGUF @f3569acb, sha256 verified after download
# (maya.py:749 DFLASH), 697 MB, at ~/khval/DFlash/.
set -uo pipefail
# (HOME comes from the login; nothing to pin)
cd /tmp/khv
B=$HOME/khval/B
DF=$HOME/khval/DFlash/GLM-5.3-Flash-DFlash2-Q4_K_M.gguf
OUT=$HOME/khval/dflogs
mkdir -p "$OUT"
LOG=$OUT/dflash.log
: > "$LOG"

mkcfg() { # name p2p pipe port
  python3 - "$OUT/cfg-$1.json" "$2" "$3" "$1" "$4" "$DF" <<'PY'
import json, os, sys
dst, p2p, pipe, name, port, df = sys.argv[1:7]
src = json.load(open(os.path.expanduser("~/khval/cfg/cfg-mix0.json")))
src["env"] = dict(src["env"])
src["env"]["MAYA_GLM_P2P"] = p2p
src["env"]["MAYA_GLM_WIN_PIPE"] = pipe
src["env"]["MAYA_GLM_MTP_DECODE"] = "0"   # maya.py sets this to 0 for a drafter config: MTP + DFlash together is not the shipped combination
src["env"]["LD_PRELOAD"] = "/tmp/khv/p2p-shim.so"
src["port"] = port
src["log"] = f"$HOME/khval/cfg/engine-{name}.log"
args, out = list(src.get("args", [])), []
i = 0
while i < len(args):                       # drop any existing --dflash <path> pair, keep the rest
    if args[i] == "--dflash":
        i += 2
        continue
    out.append(args[i]); i += 1
src["args"] = out + ["--dflash", df]
json.dump(src, open(dst, "w"), indent=1)
PY
}

arm() { # name p2p pipe port mode extra...
  local name=$1 p2p=$2 pipe=$3 port=$4 mode=$5; shift 5
  local flags=(--max-new 64 --prompt-tokens 1024 --short-requests 0)
  [ "$mode" = cycles ] && flags=(--cycles 2 --requests-per-cycle 2 --max-new 64 --prompt-tokens 1024)
  mkcfg "$name" "$p2p" "$pipe" "$port" || { echo "@@EXIT $name=cfg-fail" | tee -a "$LOG"; return 1; }
  echo "@@STAGE $name p2p=$p2p pipe=$pipe mode=$mode" | tee -a "$LOG"
  timeout 1200 python3 khv.py --out "$OUT" "$mode" --tag "$name" --cfg "$OUT/cfg-$name.json" \
      "${flags[@]}" "$@" 2>&1 |
      grep -E "ready in|req [0-9]|stream ttft|FAIL|median decode|TOTAL|residual|interrupted|after restart|hipDevice|peer hop" | tee -a "$LOG"
  echo "@@EXIT $name=$?" | tee -a "$LOG"
  sleep 8
}

# 1. the pipelined window without peer copies: the reference answers
arm df0 0 1 8191 run
# 2. the same with the peer transport: must answer identically
arm df1 1 1 8192 run
# 3. and again, to show the peer arm is reproducible
arm df1r 1 1 8193 run
# 4. slot reuse: many short requests over the peer transport in one process
arm dfs 1 1 8194 run --max-new 24 --prompt-tokens 256 --short-requests 12
# 5. repeated teardown with live peer slots
arm dfc 1 1 8195 cycles --cycles 3 --requests-per-cycle 2
