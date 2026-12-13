#!/usr/bin/env bash
# Phase 1 remainder: the three open diagnostics, ordered to answer most with the least GPU time.
#
#   bash khv-p1b.sh                      # on the Strix Halo + R9700 host
#
# A  H1 standalone reproducer with NO LD_PRELOAD instrumentation (h1-peer-hop.sh)
# C  exact replay of the config that died at request 2 with "no kernel image is available"
#    ($CRASH_CFG) - reproducible on demand, or bound to VRAM occupancy at the time?
# B  H4 placement replay, then the same checks with MAYA_GLM_VRAM_GB pinned (h4-placement-replay.sh)
#
# The historic crash logs under ~/khval/cfg are evidence: every replay config gets its own log
# path in $P, so nothing overwrites them. One engine at a time; ~/kestrel untouched.
set -uo pipefail

B=${B:-$HOME/khval/B}
EXE=${EXE:-$HOME/khval/r101-B/maya}
VENV=${VENV:-$HOME/kestrel/.venv}
PERF_CFG=${PERF_CFG:-$HOME/khval/perf/cfg/cfg-B.json}
CRASH_CFG=${CRASH_CFG:-$HOME/khval/cfg/cfg-p2p0-off.json}
REPRO=${REPRO:-/tmp/khv}
KHV=${KHV:-/tmp/khv/khv.py}
P=${P:-$HOME/khval/p1b}
export MAYA_BENCH_LOCK_OK=1
mkdir -p "$P"
[ -x "$EXE" ] || { echo "no engine at $EXE"; exit 2; }
[ -f "$KHV" ] || { echo "no harness at $KHV"; exit 2; }
mkdir -p "$B/build-hip" && ln -sfn "$EXE" "$B/build-hip/maya"   # the reproducers want build-hip/maya
if [ -e "$B/.venv" ] && [ ! -L "$B/.venv" ]; then rm -rf "$B/.venv"; fi   # a real dir here would take the link inside it
ln -sfn "$VENV" "$B/.venv"

echo "@@STAGE-A h1-peer-hop, no instrumentation"
printf '  LD_PRELOAD mentions in the reproducer: %s\n' \
  "$(grep -c LD_PRELOAD "$REPRO/h1-peer-hop.sh" 2>/dev/null || echo 0)"
OUT="$P/h1" TREE="$B" CFG="$PERF_CFG" EXE="$EXE" MAXNEW=48 KESTREL_PY="$VENV/bin/python3" \
  bash "$REPRO/h1-peer-hop.sh" > "$P/stage-A.log" 2>&1
echo "@@A exit=$?  (0 coherent+matching, 1 H1 reproduced, 2 could not run)"
grep -E "distinct=|H1 |delta" "$P/stage-A.log" | head -24 | sed 's/^/  /'

if [ "${SKIP_C:-0}" = 1 ]; then
  echo "@@STAGE-C skipped (answered: two exact replays ran 6 requests each, no death)"
else
echo "@@STAGE-C exact replay of the request-2 death ($CRASH_CFG)"
python3 - "$PERF_CFG" "$CRASH_CFG" <<'PY' | sed 's/^/  /'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
for k in sorted(set(a) | set(b)):
    if a.get(k) != b.get(k):
        print(f"{k}: survived={str(a.get(k))[:110]!r} crashed={str(b.get(k))[:110]!r}")
PY
for n in 1 2; do
  python3 - "$CRASH_CFG" "$P/cfg-replay$n.json" "$P" "$n" <<'PY'
import json, sys
src, dst, out, n = sys.argv[1:5]
cfg = json.load(open(src))
cfg["log"] = f"{out}/engine-replay{n}.log"
json.dump(cfg, open(dst, "w"), indent=1)
PY
  timeout 1200 python3 "$KHV" --tree "$B" --out "$P" run --tag "replay$n" --cfg "$P/cfg-replay$n.json" \
      --max-new 24 --prompt-tokens 2694 --short-requests 4 > "$P/run-replay$n.log" 2>&1
  echo "@@C replay$n exit=$?"
  grep -E "req [0-9]+|FAIL" "$P/run-replay$n.log" | head -6 | sed 's/^/  /'
  printf '  death-lines=%s  %s\n' \
    "$(grep -c 'no kernel image' "$P/engine-replay$n.log" 2>/dev/null)" \
    "$(grep -m1 -oE 'VRAM free CUDA0 [0-9.]+ of [0-9.]+' "$P/engine-replay$n.log" 2>/dev/null)"
  sleep 10
done
fi

echo "@@STAGE-B h4-placement-replay (self-checks, then pinned MAYA_GLM_VRAM_GB)"
G="$P/h4" TREE="$B" CFG="$PERF_CFG" VENV="$VENV" CHECKS=2 \
  bash "$REPRO/h4-placement-replay.sh" > "$P/stage-B.log" 2>&1
echo "@@B exit=$?  (0 self-reproducing, 1 H4 reproduced, 2 could not run)"
grep -E "layout:|rc=|pinned|H4 " "$P/stage-B.log" | head -30 | sed 's/^/  /'
echo "@@ALL-DONE"
