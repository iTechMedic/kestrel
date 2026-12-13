#!/usr/bin/env bash
# H4 reproducer: the same binary does not reproduce its own greedy answers between starts.
#
#   TREE=/path/to/checkout CFG=/path/to/maya-glm-....json \
#     bash docs/upstream-drafts/repro/h4-placement-replay.sh
#
# One capture, then three --check runs against the SAME binary. If a build differs from itself, an
# A-vs-B answer difference proves nothing. Each start's memory layout is printed, because that is the
# variable under suspicion; the last block repeats the checks with MAYA_GLM_VRAM_GB pinned to the first
# start's total, which is the discriminator between "load-time slot count decides" and something else.
#
# TREE a checkout with build-hip/maya; CFG an engine config from ./maya.sh setup; VENV a Python env
# with jinja2 (serve.frontend needs it) - the same prerequisites as tools/hardware-validation/
# khv-golden.sh, which this script mirrors.
#
# Exit: 0 = the build reproduced itself (H4 absent here), 1 = it differed from its own capture,
# 2 = could not run.
set -uo pipefail

TREE=${TREE:?TREE=<checkout with build-hip/maya>}
CFG=${CFG:?CFG=<engine config json from ./maya.sh setup>}
G=${G:-/tmp/h4-repro}
VENV=${VENV:-$HOME/kestrel/.venv}
WAIT=${WAIT:-2}
CHECKS=${CHECKS:-3}
export MAYA_BENCH_LOCK_OK=1                 # the GPU lock is ours to take by hand on a validation box
mkdir -p "$G" "$TREE/build-hip"
[ -x "$TREE/build-hip/maya" ] || { echo "no engine at $TREE/build-hip/maya"; exit 2; }
if [ -e "$TREE/.venv" ] && [ ! -L "$TREE/.venv" ]; then rm -rf "$TREE/.venv"; fi
ln -sfn "$VENV" "$TREE/.venv"
"$VENV/bin/python" -c "import jinja2" 2>/dev/null || { echo "no jinja2 in $VENV"; exit 2; }

layout() {                                   # the engine prints the plan it loaded; that is the point
  python3 - "$1" <<'PY'
import re, sys, pathlib
txt = pathlib.Path(sys.argv[1]).read_text(errors="replace") if pathlib.Path(sys.argv[1]).is_file() else ""
pat = {"vram_slots": r"vram_slots[= ](\d+)",
       "ram_slots": r"RAM[^0-9]{0,24}(\d{3,6})[^0-9]{0,24}slots",
       "free_mib": r"(?:VRAM|CUDA0) free (\d+)"}
print("  layout: " + "  ".join(f"{k}={m.group(1)}" for k, p in pat.items()
                               if (m := re.search(p, txt))))
PY
}

run() {                                      # $1 = mode (capture|check), $2 = tag, rest = env assignments
  local mode=$1 tag=$2; shift 2
  local cfg="$G/cfg-$tag.json"
  python3 - "$CFG" "$cfg" "$@" <<'PY'
import json, sys
src, dst, envs = sys.argv[1], sys.argv[2], sys.argv[3:]
cfg = json.load(open(src))
env = dict(cfg.get("env") or {})
for e in envs:
    k, _, v = e.partition("=")
    env[k] = v
cfg["env"] = env
cfg["log"] = f"{sys.argv[2]}.log"
json.dump(cfg, open(dst, "w"), indent=1)
PY
  echo "--- $tag ($mode)"
  ( cd "$TREE" && python3 tools/maya_golden.py --config "$cfg" "--$mode" --dir "$G" --wait "$WAIT" 2>&1 |
      tail -12 )
  local rc=$?
  layout "$G/cfg-$tag.log"
  echo "    rc=$rc  (0 equal, 1 something differs, 2 nothing to compare with)"
  return $rc
}

echo "=== capture once with this binary ==="
run capture base || exit 2

echo; echo "=== the same binary checking its own capture, $CHECKS starts ==="
worst=0
for i in $(seq 1 "$CHECKS"); do run check "self$i" || worst=1; done

echo; echo "=== the same binary with MAYA_GLM_VRAM_GB pinned (PIN=<GiB>): does the layout stop moving? ==="
# (a check can only follow a capture taken the same way: the pinned starts are compared against a capture
#  taken with the pin, never against the unpinned one, whose placement was already free to move)
PIN_GB=${PIN:-}
if [ -z "$PIN_GB" ]; then
  PIN_GB=$(python3 - "$G/cfg-base.log" <<'PY'
import re, pathlib, sys
txt = pathlib.Path(sys.argv[1]).read_text(errors="replace")
m = re.search(r"(?:VRAM|CUDA0)[^\n]{0,40}?total[= ](\d+)", txt)
if m:                                    # MiB as the engine prints them
    print(max(1, int(m.group(1)) // 1024 // 1024) if int(m.group(1)) > 4096 else m.group(1))
else:
    print("")
PY
)
fi
if [ -n "$PIN_GB" ]; then
  run capture pinbase "MAYA_GLM_VRAM_GB=$PIN_GB" || true
  pinworst=0
  for i in 1 2 3; do run check "pin$i" "MAYA_GLM_VRAM_GB=$PIN_GB" || pinworst=1; done
  if [ "$pinworst" = 0 ]; then
    echo "    pinned to ${PIN_GB} GiB: every start matched its own capture - the load-time slot count is the"
    echo "    mechanism, so a parity harness pins MAYA_GLM_VRAM_GB (and the ambient VRAM) to be deterministic"
  else
    echo "    pinned to ${PIN_GB} GiB and still differing: the slot count is NOT the whole mechanism"
    worst=1
  fi
else
  echo "    no total in the log; re-run with PIN=<GiB> to test the mechanism"
fi

echo
if [ "$worst" = 1 ]; then
  echo "H4 REPRODUCED: this build does not reproduce its own greedy answers start to start"
  exit 1
fi
echo "H4 not reproduced: every check matched this build's own capture"
