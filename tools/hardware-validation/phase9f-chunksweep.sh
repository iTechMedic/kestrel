#!/bin/bash
# Phase 9F: what does the prompt chunk cost the other slot?  One chunk per engine start, everything else 9D's arm
# exactly - which is 9C's configuration, read and never written, with DSpark on, --parallel 2 and 262144 a slot.
#
#   ARM=A  no --prefill-chunk: the load-time default, which 9B and 9D both measured at 32 768 tokens here
#   ARM=B  --prefill-chunk 8192
#   ARM=C  --prefill-chunk 4096
#
# The flag is the only difference between the starts; DS4_DRAFT_COST stays unset, and DS4_BORROW,
# MAYA_DS4_READ_ROUNDS and MAYA_DS4_READ_SHARE are set in none of them (9D §10, and 9E §2).  The probe fails an arm
# whose engine reports a chunk other than the one asked for, so a silently ignored override cannot pass as a result.
#
# Engine budget: --max-engine-seconds closes the engine at the arm's own bound, so the 20-minute ceiling on this
# campaign is enforced rather than hoped for: three arms of at most MAX_ENGINE seconds of engine life each.
set -u

R=${PHASE9B:-$HOME/phase9b}
A=${PHASE8A:-$HOME/phase8a}
C=${PHASE9C:-$HOME/phase9c}
F=${PHASE9F:-$HOME/phase9f}
TREE=$A/kestrel
PY=$TREE/.venv/bin/python3
PROBE=$R/phase9f-chunksweep.py      # beside phase9b-spec256k.py and phase9c-par2.py, which this campaign imports
PACK=$A/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS/maya-ds4
SHA=e2e834d00ab5c0c4371d646de6b53941200fc1e1e5795b0b107871d5ab140aec
E=$F/evidence
ARM=${ARM:?ARM=A (the default chunk), B (--prefill-chunk 8192) or C (--prefill-chunk 4096)}
IDX=${IDX:-1}
CTX=${CTX:-262144}
case "$ARM" in
  A) CHUNK=${CHUNK:-0};     EXPECT_CHUNK=${EXPECT_CHUNK:-32768}; PORT=${PORT:-8437} ;;
  B) CHUNK=${CHUNK:-8192};  EXPECT_CHUNK=${EXPECT_CHUNK:-8192};  PORT=${PORT:-8438} ;;
  C) CHUNK=${CHUNK:-4096};  EXPECT_CHUNK=${EXPECT_CHUNK:-4096};  PORT=${PORT:-8439} ;;
  *) echo "ARM must be A, B or C"; exit 1 ;;
esac
mkdir -p "$F" "$E"

CFG=${CFG:-$C/cfg-9c-par2.json}    # 9C's arm, unchanged: the chunk is the one thing this campaign adds
[ -f "$CFG" ] || { echo "9C's arm is not on this rig: $CFG"; exit 1; }
[ -f "$PROBE" ] || { echo "the probe is not staged: $PROBE"; exit 1; }

OUT=${OUT:-$E/$ARM-$IDX}
echo "=== 9F arm $ARM start $IDX (chunk asked=$CHUNK expected=$EXPECT_CHUNK, ctx $CTX per slot, port $PORT, $(date -Is))"
echo "arm $ARM: bench config $(sha256sum "$CFG" | cut -c1-16) $(sed "s|$HOME|~|" <<<"$CFG")"
"$PY" "$PROBE" --tree "$TREE" --pack "$PACK" --arm "$ARM" --start-index "$IDX" \
    --bench-config "$CFG" --out "$OUT" --ctx "$CTX" --port "$PORT" \
    --venv "$PY" --expect-sha "$SHA" --expect-parallel 2 \
    --chunk "$CHUNK" --expect-chunk "$EXPECT_CHUNK" \
    --gen-short "${GEN_SHORT:-1000}" --solo-gen "${SOLO_GEN:-500}" --repeats "${REPEATS:-3}" \
    --conc-repeats "${CONC_REPEATS:-1}" \
    --asym-gen "${ASYM_GEN:-1000}" --asym-answer "${ASYM_ANSWER:-64}" --asym-tokens "${ASYM_TOKENS:-24000}" \
    --asym-delay "${ASYM_DELAY:-6}" --min-overlap-seconds "${MIN_OVERLAP:-20}" \
    --require-memavailable-gib "${REQ_MEM:-15}" --require-gpu-pool-gib "${REQ_POOL:-60}" \
    --stop-memavailable-gib "${STOP_MEM:-8}" --stop-vram-free-mib "${STOP_VRAM:-2048}" \
    --max-probe-seconds "${MAX_PROBE:-600}" --max-engine-seconds "${MAX_ENGINE:-380}" \
    ${EXTRA:-} ${DRY:+--dry-run}
rc=$?
echo "=== 9F arm $ARM start $IDX rc=$rc $(date -Is)"
echo "evidence: $OUT"
exit $rc
