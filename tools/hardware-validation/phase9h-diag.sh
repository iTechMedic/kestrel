#!/bin/bash
# Phase 9H-A: where does a prompt piece's wall time actually go, and does an answer's round run between two pieces?
#
# One engine start, 9F's arm C conditions exactly: the same front end (the phase8a tree), the same pack, the same
# asymmetric workload (one conversation decoding, another arriving with ~24 000 tokens, three repeats), DSpark on,
# --parallel 2, 262 144 a slot, DS4_DRAFT_COST unset, --prefill-chunk 4096.  Two things differ from 9F:
#
#   * the engine's bytes: a diagnostic build (DS4_PROMPT_TRACE=1 prints one line a prompt run: the wall before its
#     room was lent with its RAM-copy time and expert count, the wall before the layers started, the devices', the
#     room's hand-back with its time and expert count, the head's wait, and whether the room was kept between parts);
#   * MAYA_DS4_READ_PROF=1, which 9F set too, now also prints the prompt's end (VRAM line / pictures / checkpoint /
#     pin), its first token's sample, and one line a scheduler turn while a prompt is being read (piece or round, the
#     tokens it wrote, the conversations it stepped, and every conversation's eligibility flags).
#
# Nothing here changes what the engine decides: the gates are one static getenv each, and the lines carry timestamps
# and counters the engine already kept.  DS4_PROF stays off - its own banner says its per-stage event records cost a
# measured 21-24 % of decode throughput.
set -u

A=${PHASE8A:-$HOME/phase8a}
B=${PHASE9B:-$HOME/phase9b}
H=${PHASE9H:-$HOME/phase9h}
TREE=$A/kestrel                       # the front end 9F served from, unchanged
PY=$TREE/.venv/bin/python3
PROBE=$B/phase9f-chunksweep.py        # 9F's probe, unchanged
PACK=$A/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS/maya-ds4
EXE=${EXE:-$H/maya-ds4-diag}
SHA=${SHA:-$(sha256sum "$EXE" | cut -d' ' -f1)}
CFG=${CFG:-$H/cfg-9h.json}            # 9C's arm with two changes: this exe, and DS4_PROMPT_TRACE=1 in its env
IDX=${IDX:-1}
CTX=${CTX:-262144}
PORT=${PORT:-8441}
E=$H/evidence
OUT=${OUT:-$E/C-$IDX}
mkdir -p "$E"

echo "=== 9H-A diagnostic start $IDX (chunk 4096, ctx $CTX per slot, port $PORT, $(date -Is))"
echo "engine: $(sha256sum "$EXE" | cut -c1-16) $EXE"
echo "bench config: $(sha256sum "$CFG" | cut -c1-16) $CFG"
"$PY" "$PROBE" --tree "$TREE" --pack "$PACK" --arm C --start-index "$IDX" \
    --bench-config "$CFG" --out "$OUT" --ctx "$CTX" --port "$PORT" \
    --venv "$PY" --expect-sha "$SHA" --expect-parallel 2 \
    --chunk 4096 --expect-chunk 4096 \
    --gen-short 1000 --solo-gen 500 --repeats "${REPEATS:-3}" --conc-repeats 1 \
    --skip-solo --skip-conc \
    --asym-gen 1000 --asym-answer 64 --asym-tokens 24000 --asym-delay 6 \
    --min-overlap-seconds 20 \
    --require-memavailable-gib "${REQ_MEM:-15}" --require-gpu-pool-gib "${REQ_POOL:-60}" \
    --stop-memavailable-gib "${STOP_MEM:-8}" --stop-vram-free-mib "${STOP_VRAM:-2048}" \
    --max-probe-seconds "${MAX_PROBE:-900}" --max-engine-seconds "${MAX_ENGINE:-600}" \
    ${EXTRA:-}
rc=$?
echo "=== 9H-A start $IDX rc=$rc $(date -Is)"
echo "evidence: $OUT"
exit $rc
