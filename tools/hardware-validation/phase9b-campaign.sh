#!/bin/bash
# Phase 9B driver: the two drafting arms at 32768 and the one 262144 validation, serially, one engine each.
#
# The tree and the pack are Phase 8A's arm, used read-only: every start writes only inside its own directory
# under $E, and the runner digests the pack either side of the fork and exits 2 if it moved. Two engines on this
# box at once would measure each other's memory, so they never overlap.
#
# The arms differ in exactly one engine argument, `--dspark on` / `--dspark none`; the cells inside a start
# differ in exactly one request key, `strata_tune.suffix_draft`. The 256K start is the winning arm's args with
# `--max-context 262144` and nothing else changed.
#
# Each start is gated before it forks (MemAvailable, the depth of the GPU page cache, the GTT ceiling, no live
# engine) and stops on its own watch (MemAvailable, free VRAM on the layer card, the engine process, the wall
# clock, prefill liveness). The campaign stops at the first start that does not end clean.
set -u

R=${PHASE9B:-$HOME/phase9b}
A=${PHASE8A:-$HOME/phase8a}
TREE=$A/kestrel
PY=$TREE/.venv/bin/python3
PROBE=$R/phase9b-spec256k.py
PACK=$A/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS/maya-ds4
SHA=e2e834d00ab5c0c4371d646de6b53941200fc1e1e5795b0b107871d5ab140aec
E=$R/evidence
REQ_MEM=${REQ_MEM:-15}          # see the 9B report §1: this box never shows 120 GiB once an engine has run
REQ_POOL=${REQ_POOL:-60}
STOP_MEM=${STOP_MEM:-8}
STOP_VRAM=${STOP_VRAM:-2048}

mkdir -p "$E"

await_ram() {                    # give the last start's memory a chance to come back before blaming it
  local want=$1 waited=0
  while [ "$waited" -lt 300 ]; do
    local got
    got=$(awk '/^MemAvailable:/{printf "%d", $2/1048576}' /proc/meminfo)
    [ "$got" -ge "$want" ] && { echo "MemAvailable ${got} GiB"; return 0; }
    sleep 10; waited=$((waited + 10))
  done
  echo "MemAvailable still $(awk '/^MemAvailable:/{printf \"%d\", $2/1048576}' /proc/meminfo) GiB after 300 s"
  return 1
}

start() {                        # start <arm> <index> <ctx> <port> <mode> <cells> <gen> [extra args...]
  local arm=$1 idx=$2 ctx=$3 port=$4 mode=$5 cells=$6 gen=$7; shift 7
  echo "=== $arm start $idx (mode $mode, ctx $ctx, port $port, cells $cells) $(date -Is)"
  await_ram "$REQ_MEM" || { echo "=== $arm start $idx refused before the fork: RAM"; return 1; }
  "$PY" "$PROBE" --tree "$TREE" --pack "$PACK" --arm "$arm" --start-index "$idx" \
      --bench-config "$R/cfg-9b-$arm.json" --out "$E/$arm-$idx" --ctx "$ctx" --port "$port" \
      --mode "$mode" --cells "$cells" --gen "$gen" \
      --venv "$PY" --expect-sha "$SHA" --expect-reserve-mib 3072 \
      --require-memavailable-gib "$REQ_MEM" --require-gpu-pool-gib "$REQ_POOL" \
      --stop-memavailable-gib "$STOP_MEM" --stop-vram-free-mib "$STOP_VRAM" \
      --max-probe-seconds 2400 --max-engine-seconds 5400 "$@"
  local rc=$?
  echo "=== $arm start $idx rc=$rc $(date -Is)"
  echo "live log: $E/$arm-$idx/engine.log"
  return $rc
}

rc=0
# START_A / START_B: the runner files one engine process per directory and refuses to append to a directory that
# already holds one, so an attempt that died early is kept as it is and the retry gets the next index.
start specA "${START_A:-1}" 32768 8431 spec ds_lk,ds_nolk 640 || rc=$?
[ $rc -ne 0 ] && { echo "campaign stopped after specA (rc $rc)"; exit $rc; }
sleep 25
start specB "${START_B:-1}" 32768 8432 spec nk_lk,nk_nolk 640 || rc=$?
[ $rc -ne 0 ] && { echo "campaign stopped after specB (rc $rc)"; exit $rc; }
echo "=== step 2 complete $(date -Is)"
ls -la "$E"
