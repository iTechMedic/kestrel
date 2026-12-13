#!/usr/bin/env bash
# Phase 1.1 - the hipBLASLt discriminator on the two-GPU split, plus a launch-localising arm.
#
#   bash tools/hardware-validation/khv-ltdiag.sh [tree] [base-cfg]
#
# Why: the split runtime dies at the second request in one process with
# `dequant launch: no kernel image is available for execution on the device`
# (docs/hardware-validation/REGRESSION_RESULTS.md section 7). The plan's hypothesis (docs/
# UPSTREAM_INTEGRATION_PLAN.md section 3) was that a hipBLASLt Tensile module fails at launch and the
# sticky error is reported by the next kernel check. The engine log of that run says, on the line before
# the death: every tuning table rejected (version/arch mismatch) and `using hipBLASEx` - so this script
# decides the question by removing hipBLASLt from the process entirely and asking whether anything
# changes. It also re-runs the base arm under HIP_LAUNCH_BLOCKING=1, which serialises launches so the
# failing one is named by the log line above it rather than by whichever check reads the error last.
#
# Arms (one engine at a time; the harness refuses to start while another engine holds a GPU):
#   lt0  base config unchanged                      - reproduce
#   nolt base config with MAYA_HIPBLASLT_TUNING removed - the discriminator
#   blk  base config + HIP_LAUNCH_BLOCKING=1        - name the failing launch
set -uo pipefail
TREE=${1:-$HOME/khval/B}
BASE=${2:-$HOME/khval/perf/cfg/cfg-B.json}
OUT=${OUT:-$HOME/khval/lt}
KHV=${KHV:-/tmp/khv}
REQS=${REQS:-3}              # the death is at request 2, so three is enough
PROMPT=${PROMPT:-2048}
MAXNEW=${MAXNEW:-24}
mkdir -p "$OUT"
cd "$KHV" || exit 2

variant() {                                # $1 = tag, rest = "DROP:key" / "SET:key=value"
  local tag=$1; shift
  python3 - "$BASE" "$OUT/cfg-$tag.json" "$OUT/engine-$tag.log" "$@" <<'PY'
import json, sys
src, dst, log, *ops = sys.argv[1:]
cfg = json.load(open(src))
cfg["log"] = log
env = dict(cfg.get("env") or {})
for op in ops:
    if op.startswith("DROP:"):
        env.pop(op[5:], None)
    elif op.startswith("SET:"):
        k, _, v = op[4:].partition("=")
        env[k] = v
cfg["env"] = env
json.dump(cfg, open(dst, "w"), indent=1)
print(f"{dst}: MAYA_HIPBLASLT_TUNING {'set' if 'MAYA_HIPBLASLT_TUNING' in env else 'ABSENT'}, "
      f"HIP_LAUNCH_BLOCKING={env.get('HIP_LAUNCH_BLOCKING','-')}")
PY
}

arm() {                                    # $1 = tag, $2 = timeout
  local t=$1 to=$2
  timeout "$to" python3 khv.py --tree "$TREE" --out "$OUT" run --tag "$t" --cfg "$OUT/cfg-$t.json" \
      --max-new "$MAXNEW" --prompt-tokens "$PROMPT" --short-requests "$REQS" > "$OUT/run-$t.log" 2>&1
  echo "@@EXIT $t=$?"                                   # the run's own exit, not a pipeline's
  grep -E "req [0-9]+|stream ttft|FAIL" "$OUT/run-$t.log" | sed "s/^/    /"
}

echo "@@STAGE lt0 base config (hipBLASLt tables present, as shipped)"
variant lt0 >/dev/null
arm lt0 1500

echo "@@STAGE nolt hipBLASLt removed (hipBLASEx path, no tuning table at all)"
variant nolt "DROP:MAYA_HIPBLASLT_TUNING"
arm nolt 1500

echo "@@STAGE blk base config with HIP_LAUNCH_BLOCKING=1 (localise the failing launch)"
variant blk "SET:HIP_LAUNCH_BLOCKING=1"
arm blk 1800

echo "@@VERDICT"
for t in lt0 nolt blk; do
  L="$OUT/engine-$t.log"
  printf "%-5s exit=%-3s answers_ok=%s lt_attempted=%s lt_fallback=%s death=%s\n" "$t" \
    "$(grep -o "@@EXIT $t=[0-9]*" "$OUT/run-$t.log" "$OUT/run-$t.log" 2>/dev/null | tail -1 | cut -d= -f2)" \
    "$(grep -cE "^\[$t\] req [0-9]+ .* [0-9.]+ tok/s" "$OUT/run-$t.log" 2>/dev/null)" \
    "$(grep -c "prefill gemm:" "$L" 2>/dev/null)" \
    "$(grep -c "using hipBLASEx" "$L" 2>/dev/null)" \
    "$(grep -m1 -oE "no kernel image is available for execution on the device" "$L" 2>/dev/null)"
done
echo "  (the failing launch is the engine-log line above the death in the blk arm:)"
grep -n -B3 "no kernel image" "$OUT/engine-blk.log" 2>/dev/null | cut -c1-150 | head -8
echo "@@ALL-DONE"
