#!/bin/bash
# Phase 9J: what does the loop guard's retraction hold cost a streaming client?  Two delivery arms, ONE engine start.
#
# Engine and workload are 9F's arm C exactly - Maya-XS 1214 GGUF, --parallel 2, 262 144 a slot, --prefill-chunk 4096,
# DSpark on, DS4_DRAFT_COST unset, DS4_PROF off, MAYA_DS4_READ_PROF=1 for the piece walls - and the asymmetric
# workload 9H ran: one conversation decoding while, 6 s in, another arrives with a fresh ~24 000-token prompt whose
# needles it must answer.  Nothing here rebuilds or modifies an engine: the validated binary is the one that runs.
#
# Both arms live in this one front-end process, because the difference between them is a request field:
#
#   MAYA_LOOP_GUARD=0   the front end holds nothing back for a request that does not ask for the guard  -> arm R1
#   "loop_guard": true  every R0 request asks the guard back for itself, which is exactly what a production
#                       request gets by default (serve/server.py:_loop_guard_on)                        -> arm R0
#
# The process-wide setting is off and R0 asks back in - rather than the default being left on and R1 needing a new
# knob in the delivery path - so that both sides of the comparison are shipped code.  The probe reads MAYA_LOOP_GUARD
# out of the serving process's /proc/<pid>/environ and refuses the start if it is not what is claimed, and the server
# attests each request's own state on a `9hA A` line (KESTREL_SSE_TRACE=1, the harness tree's copy only).
#
# One start is not a convenience.  The engine's whole budget is 240 s including its 48 s load and its shutdown; a
# 262 144 x 2 load costs 48 s and one asymmetric repeat costs ~55 s of reading, so two starts could pay for one
# repeat each and one start pays for three - with the same session, the same placement and the same page caches on
# both sides.  Repeats the remaining budget cannot hold are skipped whole by the probe, never truncated.
set -u

A=${PHASE8A:-$HOME/phase8a}
B=${PHASE9B:-$HOME/phase9b}
H=${PHASE9H:-$HOME/phase9h}
J=${PHASE9J:-$HOME/phase9j}
TREE=$J/kestrel                   # 9J's own copy of the tree 9F/9H served from, carrying the trace hunks
PY=${PY:-$A/kestrel/.venv/bin/python3}
PROBE=$B/phase9j-hold.py
PACK=$A/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS/maya-ds4
EXE=${EXE:-$H/validated-maya-ds4}
SHA=${SHA:-$(sha256sum "$EXE" | cut -d' ' -f1)}
CFG=${CFG:-$J/cfg-9j.json}
IDX=${IDX:-1}
CTX=${CTX:-262144}
PORT=${PORT:-8443}
E=$J/evidence
OUT=${OUT:-$E/J-$IDX}
mkdir -p "$E"
for f in "$CFG" "$PROBE" "$TREE/serve/server.py" "$PACK" "$EXE"; do
    [ -e "$f" ] || { echo "not staged on this rig: $f"; exit 1; }
done

export MAYA_LOOP_GUARD=0          # arm R1's side: no guard, so nothing held, for a request that does not ask
export KESTREL_SSE_TRACE=1        # the three stamped moments: line routed, chunk flushed, keep-alive sent
export MAYA_TURN_TRACE=1          # the server's per-request clock marks (docs/SETTINGS.md)
unset MAYA_LOOP_HOLD_MAX          # R0 must carry the shipped bound; nothing in this start lowers it
unset MAYA_THINK_RECLOSE_WAIT_MS  # left disabled, as instructed (and no probe here opens a thinking span)

echo "=== 9J start $IDX (chunk 4096, ctx $CTX per slot, port $PORT, arms ${ARMS:-R0,R1,R1}, $(date -Is))"
echo "engine: $(sha256sum "$EXE" | cut -c1-16) $EXE"
echo "front end: $(sha256sum "$TREE/serve/server.py" | cut -c1-16) $TREE/serve/server.py"
echo "bench config: $(sha256sum "$CFG" | cut -c1-16) $CFG"
"$PY" "$PROBE" --tree "$TREE" --pack "$PACK" --arm J --start-index "$IDX" \
    --bench-config "$CFG" --out "$OUT" --ctx "$CTX" --port "$PORT" \
    --venv "$PY" --expect-sha "$SHA" --expect-parallel 2 \
    --chunk 4096 --expect-chunk 4096 \
    --gen-short 1000 --solo-gen 500 --repeats "${REPEATS:-3}" --conc-repeats 1 \
    --skip-solo --skip-conc \
    --asym-gen "${ASYM_GEN:-350}" --asym-answer 64 --asym-tokens 24000 --asym-delay 6 \
    --asym-arms "${ARMS:-R0,R1,R1}" \
    --rep-estimate-seconds "${REP_EST:-62}" --rep-reserve-seconds "${REP_RESERVE:-45}" \
    --canary-ms "${CANARY_MS:-100}" \
    --expect-front-env MAYA_LOOP_GUARD=0 --expect-front-env KESTREL_SSE_TRACE=1 \
    --expect-front-env MAYA_TURN_TRACE=1 \
    --min-overlap-seconds 20 \
    --require-memavailable-gib "${REQ_MEM:-15}" --require-gpu-pool-gib "${REQ_POOL:-60}" \
    --stop-memavailable-gib "${STOP_MEM:-8}" --stop-vram-free-mib "${STOP_VRAM:-2048}" \
    --max-probe-seconds "${MAX_PROBE:-900}" --max-engine-seconds "${MAX_ENGINE:-240}" \
    ${EXTRA:-}
rc=$?
echo "=== 9J start $IDX rc=$rc $(date -Is)"
echo "evidence: $OUT"
exit $rc
