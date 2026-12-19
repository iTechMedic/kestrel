#!/bin/bash
# Phase 9H-B: does a prompt piece re-copy weights the same read already streamed, and what does the read's last piece do?
#
# One engine start on 9H-A's arm C conditions exactly - the same front end (the phase8a tree), the same pack, the same
# GPU pair, --parallel 2, 262 144 a slot, --prefill-chunk 4096, DSpark on, DS4_DRAFT_COST unset, DS4_PROF off,
# DS4_PROMPT_TRACE + DS4_FLOW_STATS + MAYA_DS4_READ_PROF on - and one thing added: DS4_SEAM_STATS=1, whose per-part
# line says how many of the piece's streamed (layer, expert) weights the read had streamed before, how many the piece
# just before it, their bytes, the rows the piece's layers routed, and each trunk layer's item count.  Bits and
# counters only: no synchronisation, and no decision behind any of it changes (9H-B checks that on the answer bytes).
#
# Workload, in this order so a cut budget still leaves both controls:
#   repeat 1  an arriving prompt of 24 000 tokens, read in 6 pieces    (a boundary series to attribute)
#   repeat 2  an arriving prompt of 20 480 tokens, read in 5 full pieces (the control: 4 boundaries, no small tail)
#   repeat 3  an arriving prompt of 24 000 tokens again                (a second boundary series, same arm)
# A conversation decodes through every one of them (--asym-gen 800, released --asym-delay before the prompt arrives),
# so the seam is measured while the other slot is eligible to run.  The engine's cumulative runtime is bounded by
# --max-engine-seconds: the guard closes the engine at it, so the 240-second budget is enforced, not hoped for.
set -u

A=${PHASE8A:-$HOME/phase8a}
B=${PHASE9B:-$HOME/phase9b}
H=${PHASE9H:-$HOME/phase9h}
H2=${PHASE9HB:-$HOME/phase9h-b}
TREE=$A/kestrel                       # the front end 9F and 9H-A served from, unchanged
PY=$TREE/.venv/bin/python3
PROBE=$B/phase9hb-seam.py             # 9H-B's probe: 9F's, plus --asym-sizes
PACK=$A/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS/maya-ds4
EXE=${EXE:-$H2/maya-ds4-diag2}
SHA=${SHA:-$(sha256sum "$EXE" | cut -d' ' -f1)}
CFG=${CFG:-$H2/cfg-9h3.json}          # 9H-A's cfg-9h2 with this exe and DS4_SEAM_STATS=1: nothing else
IDX=${IDX:-1}
CTX=${CTX:-262144}
PORT=${PORT:-8442}
E=$H2/evidence
OUT=${OUT:-$E/B-$IDX}
mkdir -p "$E"

echo "=== 9H-B diagnostic start $IDX (chunk 4096, ctx $CTX per slot, port $PORT, $(date -Is))"
echo "engine: $(sha256sum "$EXE" | cut -c1-16) $EXE"
echo "bench config: $(sha256sum "$CFG" | cut -c1-16) $CFG"
"$PY" "$PROBE" --tree "$TREE" --pack "$PACK" --arm C --start-index "$IDX" \
    --bench-config "$CFG" --out "$OUT" --ctx "$CTX" --port "$PORT" \
    --venv "$PY" --expect-sha "$SHA" --expect-parallel 2 \
    --chunk 4096 --expect-chunk 4096 \
    --gen-short 1000 --solo-gen 500 --repeats "${REPEATS:-3}" --conc-repeats 1 \
    --skip-solo --skip-conc \
    --asym-gen "${ASYM_GEN:-800}" --asym-answer 64 \
    --asym-sizes "${SIZES:-24000,20480,24000}" --asym-delay 6 \
    --min-overlap-seconds 20 \
    --require-memavailable-gib "${REQ_MEM:-15}" --require-gpu-pool-gib "${REQ_POOL:-60}" \
    --stop-memavailable-gib "${STOP_MEM:-8}" --stop-vram-free-mib "${STOP_VRAM:-2048}" \
    --max-probe-seconds "${MAX_PROBE:-900}" --max-engine-seconds "${MAX_ENGINE:-240}" \
    ${EXTRA:-}
rc=$?
echo "=== 9H-B start $IDX rc=$rc $(date -Is)"
echo "evidence: $OUT"
exit $rc
