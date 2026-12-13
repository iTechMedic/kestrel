#!/usr/bin/env bash
# Decisive control for the MAYA_GLM_P2P equivalence question.
#
# Measured so far: same binary, byte-identical configs differing only in MAYA_GLM_P2P -> 7 of 8
# long answers differ (0 vs 1); two P2P=1 runs differ from EACH OTHER; two P2P=0 runs are
# bit-identical; baseline A agrees with itself across the flag (8/8). The interposer saw zero
# hipDeviceCanAccessPeer / hipDeviceEnablePeerAccess / hipMemcpyPeer* calls in every arm.
#
# The outlier arm's only difference from its agreeing twin turned out to be WHICH interposer was
# preloaded (the first shim version), so this batch settles it without and with the shim, on eight
# forced-answer prompts whose thinking is capped at 256 tokens so the answer itself is compared.
set -uo pipefail
# (HOME comes from the login; nothing to pin)
cd /tmp/khv
B=$HOME/khval/B
A=$HOME/khval/A
OUT=$HOME/khval/probe
mkdir -p "$OUT"
LOG=$OUT/probe.log
: > "$LOG"

mkcfg() { # name base-cfg tree p2p shim port
  python3 - "$OUT/cfg-$1.json" "$2" "$3" "$4" "$1" "$5" <<'PY'
import json, os, sys
dst, base, p2p, shim, name, port = sys.argv[1:7]
src = json.load(open(os.path.expanduser(f"~/khval/cfg/{base}")))
src["env"] = dict(src["env"])
src["env"]["MAYA_GLM_P2P"] = p2p
if shim == "1":
    src["env"].setdefault("LD_PRELOAD", "/tmp/khv/libp2p-shim.so")
else:
    src["env"].pop("LD_PRELOAD", None)
src["port"] = port
src["thinking_budget"] = 256           # thinking is cut, so a 320-token request reaches the answer
src.setdefault("installer", {})["thinking_budget_set"] = True
src["log"] = f"$HOME/khval/cfg/engine-probe-{name}.log"
json.dump(src, open(dst, "w"), indent=1)
PY
}

arm() { # name base-cfg p2p shim port
  local name=$1 base=$2 p2p=$3 shim=$4 port=$5
  mkcfg "$name" "$base" "$p2p" "$shim" "$port" || { echo "@@EXIT $name=cfg-fail" | tee -a "$LOG"; return 1; }
  echo "@@STAGE $name base=$base p2p=$p2p shim=$shim port=$port" | tee -a "$LOG"
  timeout 900 python3 khv.py --out "$OUT" run --tag "p-$name" --cfg "$OUT/cfg-$name.json" \
      --tiny --max-new 320 2>&1 | grep -E "ready in|req [0-9]|stream ttft|FAIL|median decode" | tee -a "$LOG"
  echo "@@EXIT $name=$?" | tee -a "$LOG"
  sleep 8
}

arm B0  cfg-mix0.json 0 0 8181
arm B0r cfg-mix0.json 0 0 8182
arm B1  cfg-mix0.json 1 0 8183
arm B1r cfg-mix0.json 1 0 8184
arm B1s cfg-mix0.json 1 1 8185
arm A1  cfg-mixA.json 1 0 8187
echo "@@ALL-DONE" | tee -a "$LOG"
