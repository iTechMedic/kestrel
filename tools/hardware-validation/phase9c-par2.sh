#!/bin/bash
# Phase 9C: one engine start with --parallel 2 at --max-context 262144 - two whole conversations at once.
#
# The arm is phase 9B's winning 256K configuration (specA: DSpark on, --reserve-mib 3072, --tp 1, GPUs 0,1) with
# --parallel 2 added and nothing else changed; the derivation below prints the diff it made, so the evidence records
# that the only difference is the slot count.  Its own evidence tree (~/phase9c) keeps it apart from 9B's.
set -u

R=${PHASE9B:-$HOME/phase9b}
A=${PHASE8A:-$HOME/phase8a}
C=${PHASE9C:-$HOME/phase9c}
TREE=$A/kestrel
PY=$TREE/.venv/bin/python3
PROBE=$R/phase9c-par2.py            # beside phase9b-spec256k.py, which this campaign imports
PACK=$A/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS/maya-ds4
SHA=e2e834d00ab5c0c4371d646de6b53941200fc1e1e5795b0b107871d5ab140aec
E=$C/evidence
CTX=262144
IDX=${IDX:-1}
PORT=${PORT:-8434}                  # 9B's starts used 8431-8433; the production front end uses neither
mkdir -p "$C" "$E"

CFG=$C/cfg-9c-par2.json
"$PY" - "$CFG" <<'PY'
import json, os, sys
out, base_path = sys.argv[1], os.path.expanduser("~/phase9b/cfg-9b-256k-specA.json")
base = json.load(open(base_path))
src = json.loads(json.dumps(base))
args = list(src["args"])
if "--parallel" in args:
    args[args.index("--parallel") + 1] = "2"
else:
    args += ["--parallel", "2"]
src["args"], src["port"] = args, 8434
src["note"] = ("Phase 9C: phase 9B's 256K winning arm (specA) with --parallel 2 and nothing else changed; "
               "derived from cfg-9b-256k-specA.json")
json.dump(src, open(out, "w"), indent=1)
diff = {k: [base.get(k), src.get(k)] for k in sorted(set(base) | set(src)) if base.get(k) != src.get(k)}
print("derived %s" % out)
print("diff from 9B's 256K arm: %s" % json.dumps(diff, sort_keys=True)[:600])
assert set(diff) <= {"args", "port", "note"}, "the derived arm changed more than the slot count: %s" % sorted(diff)
assert [a for a in src["args"] if a.endswith("PAR_MAX")] == [] and not any(
    k.endswith("PAR_MAX") for k in (src.get("env") or {})), "MAYA_PAR_MAX would cap --parallel"
PY
rc=$?
[ $rc -eq 0 ] || { echo "the arm could not be derived (rc=$rc)"; exit $rc; }

OUT=${OUT:-$E/par2-$IDX}
echo "=== parallel-2 start $IDX (ctx $CTX per slot, port $PORT, $(date -Is))"
echo "live engine log: $OUT/engine.log   live front-end log: $OUT/server.log"
"$PY" "$PROBE" --tree "$TREE" --pack "$PACK" --arm par2 --start-index "$IDX" \
    --bench-config "$CFG" --out "$OUT" --ctx "$CTX" --port "$PORT" \
    --venv "$PY" --expect-sha "$SHA" --expect-reserve-mib 3072 --expect-parallel 2 \
    --gen-short "${GEN_SHORT:-1600}" --gen-long "${GEN_LONG:-384}" \
    --require-memavailable-gib "${REQ_MEM:-15}" --require-gpu-pool-gib "${REQ_POOL:-60}" \
    --stop-memavailable-gib "${STOP_MEM:-8}" --stop-vram-free-mib "${STOP_VRAM:-2048}" \
    --max-probe-seconds "${MAX_PROBE:-2400}" --max-engine-seconds "${MAX_ENGINE:-4800}" \
    ${SKIP3:+--skip-phase3} ${DRY:+--dry-run}
rc=$?
echo "=== parallel-2 start $IDX rc=$rc $(date -Is)"
echo "evidence: $OUT"
exit $rc
