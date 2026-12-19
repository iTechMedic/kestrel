#!/bin/bash
# Phase 9B step 3: the one 256K validation, on the decoding configuration step 2 chose.
#
# WIN / CELLS / GEN come from the comparison: WIN names the arm whose engine arguments win, CELLS the cell within
# it (the lookup factor the arm comparison settled), GEN the answer budget to hold.  The context is the only thing
# this script changes in the engine's arguments, and one start is made: no ladder, no second arm.
set -u

R=${PHASE9B:-$HOME/phase9b}
A=${PHASE8A:-$HOME/phase8a}
TREE=$A/kestrel
PY=$TREE/.venv/bin/python3
PROBE=$R/phase9b-spec256k.py
PACK=$A/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS/maya-ds4
SHA=e2e834d00ab5c0c4371d646de6b53941200fc1e1e5795b0b107871d5ab140aec
E=$R/evidence
WIN=${WIN:-specA}
CELLS=${CELLS:-ds_lk}
GEN=${GEN:-384}
CTX=262144
IDX=${IDX:-1}
PORT=${PORT:-8433}
REQ_MEM=${REQ_MEM:-15}
REQ_POOL=${REQ_POOL:-60}

CFG=$R/cfg-9b-256k-$WIN.json
"$PY" - "$WIN" "$CFG" "$CTX" <<'PY'
import copy, json, os, sys
win, out, ctx = sys.argv[1], sys.argv[2], int(sys.argv[3])
src = json.load(open(os.path.expanduser("~/phase9b/cfg-9b-%s.json" % win)))
args = src["args"]
args[args.index("--max-context") + 1] = str(ctx)
src["args"] = args
src["port"] = 8433
src["note"] = ("Phase 9B step 3: %s winning arm's arguments with --max-context %d and nothing else changed; "
               "derived from cfg-9b-%s.json" % (win, ctx, win))
json.dump(src, open(out, "w"), indent=1)
print(out, "ctx", args[args.index("--max-context") + 1], "dspark", args[args.index("--dspark") + 1])
PY

echo "=== 256k start $IDX (arm $WIN, cell $CELLS, ctx $CTX, gen $GEN, port $PORT) $(date -Is)"
"$PY" "$PROBE" --tree "$TREE" --pack "$PACK" --arm "256k-$WIN" --start-index "$IDX" \
    --bench-config "$CFG" --out "$E/256k-$IDX" --ctx "$CTX" --port "$PORT" \
    --mode 256k --cells "$CELLS" --gen "$GEN" \
    --venv "$PY" --expect-sha "$SHA" --expect-reserve-mib 3072 \
    --require-memavailable-gib "$REQ_MEM" --require-gpu-pool-gib "$REQ_POOL" \
    --stop-memavailable-gib "${STOP_MEM:-8}" --stop-vram-free-mib "${STOP_VRAM:-2048}" \
    --max-probe-seconds "${MAX_PROBE:-3600}" --max-engine-seconds "${MAX_ENGINE:-7200}"
rc=$?
echo "=== 256k start $IDX rc=$rc $(date -Is)"
echo "live log: $E/256k-$IDX/engine.log"
exit $rc
