#!/bin/bash
# Phase 9L-A: matched baselines and single-variable configuration arms, one start per arm.
#
# B - the matched baseline this campaign never had: solo decode, the ~24 000-token prompt read ALONE at
#     chunk 4096 (the ≥80 % retention target's reference), and the asymmetric 24 K read + decode repeat
#     twice, with the shipped delivery (guard on, hold bound 64) and the default scheduler.
# C - identical to B's asymmetric phase except MAYA_DS4_READ_ROUNDS=3 in the engine's environment: does
#     owing the decoding slot three rounds per piece deliver it more tokens, and what does it cost?
# D - identical to the baseline except DS4_PROMPT_LIGHT=8: the ≤8-row experts of a prompt chunk computed
#     on the helper GPU instead of copied.  DS4_HELPER_PROMPT stays unset (the two are mutually exclusive,
#     ds4_model.cu:4531); the engine says on stderr whether the path is live, and the analysis reads that.
# E - MAYA_LOOP_HOLD_MAX=0 with the guard ON - the live zero-hold run 9J substituted away (it ran the
#     guard off).  Diagnostic only; nothing here changes a production default.
#
# One start per arm because B/C/D move ENGINE environment variables and E a serving-process one, all read
# once per process.  Engine, pack, tree, prompts, budgets, seeds and the workload are 9J's, unchanged; the
# evidence directories are new.  The probe (9J's, forked with the solo24k phase) enforces its own engine
# budget and skips any repeat the remaining budget cannot hold whole.
set -u

A=${PHASE8A:-$HOME/phase8a}
B=${PHASE9B:-$HOME/phase9b}
H=${PHASE9H:-$HOME/phase9h}
J=${PHASE9J:-$HOME/phase9j}
L=${PHASE9LA:-$HOME/phase9la}
TREE=${TREE:-$L/kestrel}                  # 9J's served tree (trace + 9I delivery hunks), copied, not edited
PY=${PY:-$A/kestrel/.venv/bin/python3}
PROBE=${PROBE:-$B/phase9la-hold.py}       # 9J's probe + the solo24k phase, beside its imported siblings
PACK=$A/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS/maya-ds4
EXE=${EXE:-$H/validated-maya-ds4}
SHA=${SHA:-$(sha256sum "$EXE" | cut -d' ' -f1)}
CFG=${CFG:-$J/cfg-9j.json}
PORT=${PORT:-8443}
ARM=${ARM:?ARM=B, C, D or E}
E=$L/evidence
OUT=${OUT:-$E/LA-$ARM-1}
mkdir -p "$E"
for f in "$CFG" "$PROBE" "$TREE/serve/server.py" "$PACK" "$EXE"; do
    [ -e "$f" ] || { echo "not staged on this rig: $f"; exit 1; }
done

# the baseline environment, identical in every arm: the shipped delivery (guard on by default, hold bound
# at its shipped 64), the default scheduler, no byte-reducing knobs.  Each arm then changes exactly one.
unset MAYA_LOOP_GUARD MAYA_LOOP_HOLD_MAX MAYA_THINK_RECLOSE_WAIT_MS \
      MAYA_DS4_READ_ROUNDS MAYA_DS4_READ_PIECE MAYA_DS4_READ_SHARE MAYA_DS4_READ_ORDER \
      DS4_PROMPT_LIGHT DS4_PROMPT_LIGHT_FILES DS4_HELPER_PROMPT DS4_HELPER_DIRECT \
      DS4_YOCO DS4_YOCO_KEEP DS4_YOCO_CONE \
      DS4_CHUNK_AUTO EXTRA
export KESTREL_SSE_TRACE=1 MAYA_TURN_TRACE=1

REPEATS=2; MAXENG=255; SOLO=1; SOLO24K=1; SOLO24K_REPS=1; EXPECT=(--expect-front-env KESTREL_SSE_TRACE=1 --expect-front-env MAYA_TURN_TRACE=1)
# 9L-B arms.  9L-A's C-1 and D-1 are WITHDRAWN: a shell export never reached the engine (its environment is
# start_command's, built from the bench config, not from os.environ).  Every 9L-B arm carries its variable in
# a derived config and gates on it (--expect-engine-env); verify_engine then checks every declared pair
# against the engine's own /proc environ, so an arm cannot silently degrade to the baseline again.
case "$ARM" in
  # B0 - the warm baseline: cold and warm solo 24 K reads (different documents, so the warm one measures a
  # warm expert pool, not prefix reuse - cached_tokens must read 0 in both), then two warm concurrent repeats.
  B0) REPEATS=2; MAXENG=330; SOLO=0; SOLO24K=1; SOLO24K_REPS=${REPS24:-2} ;;
  # B1 - DS4_YOCO_CONE=1 (plain getenv, no MAYA_ alias, ds4_model.cu:24593).  Offline preflight: yoco_mode
  # defaults 1, keep is the default formula (no DS4_YOCO_KEEP, mode!=2), yoco_one_gpu holds (the helper carries
  # "no target layers"), and the tail piece's skip of 852 rows exceeds the 128-row window, so the cone builds.
  B1) CFG=$L/cfg-9la-b1.json; REPEATS=2; MAXENG=300; SOLO=0; SOLO24K=1
      EXPECT+=(--expect-engine-env DS4_YOCO_CONE=1) ;;
  # B2 - DS4_PROMPT_LIGHT=8 is REFUSED by offline preflight, before any hardware: light_ok
  # (ds4_model.cu:8028-8030) requires L0.lay.fmt != gg::kFmtMXFP4 and documents the path for "an EXL3 pack in
  # place"; this pack is a GGUF whose IQ1_S/IQ2_XXS experts are laid out by expert_layout_mx, which sets
  # fmt=kFmtMXFP4 (ds4_model.cu:3746, 3787; the load line "CUDA0 IQ1_S/IQ1_S/IQ2_XXS" in every LA-B-1 engine
  # log).  The variable would reach /proc and the path would still be dead - running it measures the baseline.
  B2) echo "B2 skipped: DS4_PROMPT_LIGHT cannot activate on this GGUF pack (light_ok's fmt gate, ds4_model.cu:8028)"; exit 2 ;;
  # B3 - MAYA_DS4_READ_ROUNDS=3, secondary: two warm concurrent repeats (9L-A C-2 proved the variable reaches
  # the engine's /proc and leaves solo reads untouched, but its concurrent repeat was skipped by budget).
  B3) CFG=$L/cfg-9la-c.json; REPEATS=2; MAXENG=300; SOLO=0; SOLO24K=1
      EXPECT+=(--expect-engine-env MAYA_DS4_READ_ROUNDS=3) ;;
  # ---- 9L-C arms.  Offline eligibility (9L-C §2): hp_active() (ds4_model.cu:2026-2028) wants pk.gguf - this
  # pack qualifies - a live helper with a non-empty pool, one layer device, no chunk_par (LANE_PARITY off), no
  # rh_lead (no DS4_RHELPER), no prompt_light; every condition holds on the existing rig with no repack.
  # C1 - DS4_HELPER_PROMPT=1 alone: static helper-owned experts computed on the 8060S during prefill instead
  # of streamed.  Execution evidence: the "prompt path ready" line (ds4_model.cu:18401), the close-time
  # "prompt: N jobs, R expert-rows, launch/wait ms" line (18503, reached because the server quits the engine
  # gracefully), helper-card VRAM deltas, and the piece walls.
  C1) CFG=$L/cfg-9lc-c1.json; REPEATS=2; MAXENG=300; SOLO=0; SOLO24K=1
      EXPECT+=(--expect-engine-env DS4_HELPER_PROMPT=1 --forbid-engine-env DS4_PROMPT_LIGHT
               --forbid-engine-env DS4_HELPER_DIRECT --forbid-engine-env DS4_YOCO_CONE
               --forbid-engine-env MAYA_DS4_READ_ROUNDS) ;;
  # C2 - cone + rounds together, both independently clean in 9L-B; disjoint mechanisms (plan-time row skips
  # vs queue-time round grants).
  C2) CFG=$L/cfg-9lc-c2.json; REPEATS=2; MAXENG=300; SOLO=0; SOLO24K=1
      EXPECT+=(--expect-engine-env DS4_YOCO_CONE=1 --expect-engine-env MAYA_DS4_READ_ROUNDS=3
               --forbid-engine-env DS4_HELPER_PROMPT --forbid-engine-env DS4_PROMPT_LIGHT
               --forbid-engine-env DS4_HELPER_DIRECT) ;;
  # C3 - all three, only if C1 proved meaningful (the run script does not judge; the operator decides).
  C3) CFG=$L/cfg-9lc-c3.json; REPEATS=2; MAXENG=300; SOLO=0; SOLO24K=1
      EXPECT+=(--expect-engine-env DS4_HELPER_PROMPT=1 --expect-engine-env DS4_YOCO_CONE=1
               --expect-engine-env MAYA_DS4_READ_ROUNDS=3 --forbid-engine-env DS4_PROMPT_LIGHT
               --forbid-engine-env DS4_HELPER_DIRECT) ;;
  *) echo "unknown arm $ARM"; exit 1 ;;
esac
ARGS=(--skip-conc)
[ "$SOLO" = 1 ] || ARGS+=(--skip-solo)
[ "$SOLO24K" = 1 ] && ARGS+=(--solo24k --solo24k-reps "$SOLO24K_REPS")
[ "${DRY:-0}" = 1 ] && ARGS+=(--dry-run)

echo "=== 9L arm $ARM start $(date -Is)  engine=$(sha256sum "$EXE" | cut -c1-16)  tree=$(sha256sum "$TREE/serve/server.py" | cut -c1-16)"
"$PY" "$PROBE" --tree "$TREE" --pack "$PACK" --arm J --start-index 1 \
    --bench-config "$CFG" --out "$OUT" --ctx 262144 --port "$PORT" \
    --venv "$PY" --expect-sha "$SHA" --expect-parallel 2 \
    --chunk 4096 --expect-chunk 4096 \
    --gen-short 1000 --solo-gen 500 --repeats "$REPEATS" --conc-repeats 0 \
    --asym-gen 350 --asym-answer 64 --asym-tokens 24000 --asym-delay 6 \
    --asym-arms R0 --rep-estimate-seconds 56 --rep-reserve-seconds 20 \
    --canary-ms 100 "${EXPECT[@]}" \
    --min-overlap-seconds 20 \
    --require-memavailable-gib "${REQ_MEM:-15}" --require-gpu-pool-gib "${REQ_POOL:-60}" \
    --stop-memavailable-gib "${STOP_MEM:-8}" --stop-vram-free-mib "${STOP_VRAM:-2048}" \
    --max-probe-seconds "${MAX_PROBE:-900}" --max-engine-seconds "$MAXENG" \
    "${ARGS[@]}"
rc=$?
echo "=== 9L arm $ARM rc=$rc $(date -Is)"
echo "evidence: $OUT"
exit $rc
