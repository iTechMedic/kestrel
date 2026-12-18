#!/bin/bash
# Phase 8A campaign driver: the 65536 qualification starts, serially, one engine each.
#
# Every start is `phase8a-longctx.py` with its own output directory, its own port and its own copy of every
# file the engine learns into, so the starts are independent in the way the requirement asks for and no start
# can read another's learned state. They run one at a time: two engines on this box would measure each
# other's memory, not the context's.
#
# The campaign stops at the first start that does not end clean (rc 1: the ladder was cut short, by the watch
# or by a refused rung; rc 2: the pack changed under the start). A box that had to be stopped once is not
# asked for four more starts in the same hour.
#
# Order: three primary starts at 65536, then the convergence start (4), which is given start 3's learned
# vram-late.txt and asks whether the keep-aside the engine measures for itself closes the reserve gap; then
# the control at 32768 on the same pack, the same empty learned state and the same ladder scaled to its own
# context. The configs differ in exactly one argument, `--max-context`.
set -u

R=${PHASE8A:-$HOME/phase8a}          # the arm root: this campaign ran it with PHASE8A=$HOME/phase8a
TREE=$R/kestrel
PY=$TREE/.venv/bin/python3
PROBE=$TREE/tools/hardware-validation/phase8a-longctx.py
PACK=$R/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS/maya-ds4
SHA=e2e834d00ab5c0c4371d646de6b53941200fc1e1e5795b0b107871d5ab140aec
SMOKE=$TREE/tools/hardware-validation/ds4-scored-smoke7.json
E=$R/evidence

start() {                                        # start <arm> <index> <ctx> <port> [extra probe args...]
  local arm=$1 idx=$2 ctx=$3 port=$4; shift 4
  echo "=== $arm start $idx (ctx $ctx, port $port) $(date -Is)"
  "$PY" "$PROBE" --tree "$TREE" --pack "$PACK" --arm "$arm" --start-index "$idx" \
      --bench-config "$R/cfg-8a-$ctx.json" --out "$E/$arm-$idx" --ctx "$ctx" --port "$port" \
      --venv "$PY" --expect-sha "$SHA" --gen 384 --expect-reserve-mib 3072 \
      --smoke "$SMOKE" --max-probe-seconds 2400 --max-engine-seconds 5400 "$@"
  local rc=$?
  echo "=== $arm start $idx rc=$rc $(date -Is)"
  return $rc
}

mkdir -p "$E"
rc=0
for i in 1 2 3; do
  start ctx65536 $i 65536 $((8410 + i)) || rc=$?
  [ $rc -ne 0 ] && break
  sleep 25
done

# 4: what the engine's own learned keep-aside does when it is allowed to carry over
if [ $rc -eq 0 ] && [ -f "$E/ctx65536-3/vram-late.txt" ]; then
  start ctx65536-conv 4 65536 8414 --late-from "$E/ctx65536-3/vram-late.txt" || rc=$?
elif [ $rc -eq 0 ]; then
  echo "=== convergence start skipped: start 3 learned no vram-late.txt"; echo "0" > "$E/03-no-learned-file"
fi
[ $rc -ne 0 ] && { echo "campaign stopped after a start that did not end clean (rc $rc)"; exit $rc; }

sleep 25
start ctx32768 1 32768 8415 || rc=$?
[ $rc -ne 0 ] && { echo "campaign stopped after the control did not end clean (rc $rc)"; exit $rc; }

echo "=== campaign complete $(date -Is)"
ls -la "$E"
