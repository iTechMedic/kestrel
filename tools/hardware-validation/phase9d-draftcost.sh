#!/bin/bash
# Phase 9D: one arm per engine start - A = Phase 9C's configuration as it stands, B = the same start with
# DS4_DRAFT_COST=1 in the engine's environment.  The arm file is 9C's own config, read and never written, so the
# difference between the two starts is one environment key and the evidence says which arm ran from the engine's
# own /proc/<pid>/environ.  Its own tree (~/phase9d) keeps it apart from 9B's and 9C's.
set -u

R=${PHASE9B:-$HOME/phase9b}
A=${PHASE8A:-$HOME/phase8a}
C=${PHASE9C:-$HOME/phase9c}
D=${PHASE9D:-$HOME/phase9d}
TREE=$A/kestrel
PY=$TREE/.venv/bin/python3
PROBE=$R/phase9d-draftcost.py      # beside phase9b-spec256k.py and phase9c-par2.py, which this campaign imports
PACK=$A/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS/maya-ds4
SHA=e2e834d00ab5c0c4371d646de6b53941200fc1e1e5795b0b107871d5ab140aec
E=$D/evidence
ARM=${ARM:?ARM=A (the default) or ARM=B (DS4_DRAFT_COST=1)}
IDX=${IDX:-1}
PORT=${PORT:-8435}                 # 9B used 8431-8433 and 9C 8434; the production front end uses none of them
CTX=${CTX:-262144}
mkdir -p "$D" "$E"

CFG=${CFG:-$C/cfg-9c-par2.json}    # 9C's arm, unchanged: the key under test is injected by the probe, not by this file
[ -f "$CFG" ] || { echo "9C's arm is not on this rig: $CFG"; exit 1; }
[ -f "$PROBE" ] || { echo "the probe is not staged: $PROBE"; exit 1; }
echo "arm $ARM: bench config $(sha256sum "$CFG" | cut -c1-16) $(sed "s|$HOME|~|" <<<"$CFG")"
[ "$ARM" = B ] && echo "arm $ARM: the engine will be started with DS4_DRAFT_COST=1" \
               || echo "arm $ARM: nothing injected - DS4_DRAFT_COST stays at its default (off)"

OUT=${OUT:-$E/$ARM-$IDX}
echo "=== 9D arm $ARM start $IDX (ctx $CTX per slot, port $PORT, $(date -Is))"
echo "live engine log: $OUT/engine.log   live front-end log: $OUT/server.log"
"$PY" "$PROBE" --tree "$TREE" --pack "$PACK" --arm "$ARM" --start-index "$IDX" \
    --bench-config "$CFG" --out "$OUT" --ctx "$CTX" --port "$PORT" \
    --venv "$PY" --expect-sha "$SHA" --expect-parallel 2 \
    --gen-short "${GEN_SHORT:-1600}" --solo-gen "${SOLO_GEN:-600}" \
    --asym-gen "${ASYM_GEN:-1000}" --asym-answer "${ASYM_ANSWER:-64}" --asym-tokens "${ASYM_TOKENS:-24000}" \
    --asym-delay "${ASYM_DELAY:-6}" --repeats "${REPEATS:-3}" --min-overlap-seconds "${MIN_OVERLAP:-20}" \
    --require-memavailable-gib "${REQ_MEM:-15}" --require-gpu-pool-gib "${REQ_POOL:-60}" \
    --stop-memavailable-gib "${STOP_MEM:-8}" --stop-vram-free-mib "${STOP_VRAM:-2048}" \
    --max-probe-seconds "${MAX_PROBE:-600}" --max-engine-seconds "${MAX_ENGINE:-540}" \
    ${DRY:+--dry-run}
rc=$?
echo "=== 9D arm $ARM start $IDX rc=$rc $(date -Is)"
echo "evidence: $OUT"
exit $rc
