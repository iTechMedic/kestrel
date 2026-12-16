#!/usr/bin/env bash
# Ask the frozen corpus of the installed production engine four times, ABBA, then score and report.
#
#   ./khv-scored-abba.sh                       # turbo, nonturbo, nonturbo, turbo
#   LIMIT=6 ./khv-scored-abba.sh               # a preflight of the first six items, one start
#   RUNS=$PWD/runs-2 ORDER="turbo:1" ./khv-scored-abba.sh    # redo one start - into fresh evidence, never into
#                                                            # a directory that already holds a start's answers
#
# What it refuses to do:
#   * run anything but the binary you named (checked against the image on disk before the engine starts, and again
#     through /proc/<pid>/exe inside the runner);
#   * run beside a live production engine - the model is one copy of 94.7 GB, and a second instance would either fail
#     to load or change what the first one measures.  The table is read fail-closed (an unreadable table is not an
#     empty one) before the first start, and the runner repeats that read immediately before every engine it forks;
#   * append a second engine process into a start directory that already holds answers - one directory is one
#     start, so a broken ABBA is continued with fresh directories, not resumed in place;
#   * keep going after a start fails: an ABBA with a missing pair is not a comparison, and the third start would burn
#     another load cycle to produce nothing;
#   * touch the live config: the runner reads it and changes one environment variable per arm (RESIDENT_TOPK) plus
#     MAYA_GLM_P2P=0, and refuses an undeclared change.
#
# Nothing here edits production state.  Evidence lands in runs/ next to this script: one directory per start
# (engine.log, answers.jsonl, start-summary.json, and the runner's console log as runner.log - carried in only
# once that runner has finished, so no log is ever written into a directory the runner has not yet claimed),
# plus report.md and this driver's own log.
set -euo pipefail

HARNESS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TREE=${TREE:-$HOME/kestrel}                        # the installed tree, not a checkout
CFG=${CFG:-$TREE/maya-maya-s24-hip.json}           # the live production config, read untouched
PY=${PY:-$TREE/.venv/bin/python3}                  # the tree's own interpreter: it renders the prompt the way the
                                                   # production server does, so the template is identical
[ -x "$PY" ] || PY=$(command -v python3)
CORPUS=${CORPUS:-$HARNESS/bench-corpus}
RUNS=${RUNS:-$HARNESS/runs}
EXPECT_SHA=${EXPECT_SHA:?EXPECT_SHA=<sha256 of build-hip/maya> is required: the run must name the binary it measured}
ORDER=${ORDER:-"turbo:1 nonturbo:2 nonturbo:3 turbo:4"}   # ABBA: each arm's second start follows the other arm's
LIMIT=${LIMIT:-0}

log() { printf '%s %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { printf 'REFUSED: %s\n' "$*" >&2; exit 2; }

command -v sha256sum >/dev/null || die "sha256sum is needed to prove which binary ran"
BIN="$TREE/build-hip/maya"
[ -x "$BIN" ] || die "no production binary at $BIN (TREE=<installed tree>)"
GOT_SHA=$(sha256sum "$BIN" | cut -d" " -f1)
[ "$GOT_SHA" = "$EXPECT_SHA" ] || die "$BIN is $GOT_SHA, expected $EXPECT_SHA: the installed engine changed, or the\
 expected digest did"
[ -f "$CORPUS/manifest.json" ] || die "$CORPUS has no manifest.json: freeze the corpus first"
# Fail-closed preflight: khv-exe-verify --foreign exits 1 when the process table shows an engine that belongs to
# nobody in this run, and 2 when the table cannot be read at all - "nothing was detected" is not "nothing is there",
# so both stop the ABBA before the first 90 GB load.  An old pgrep -f preflight treated a missing pgrep, and a
# command line that does not match the pattern, as an empty machine.  Detection only: nothing here kills an engine
# it did not start, and the runner repeats this exact gate before every engine it forks.
if ! DET=$(python3 "$HARNESS/khv-exe-verify.py" --foreign 2>&1); then
  die "cannot start an ABBA: $(printf '%s' "$DET" | tr '\n' ' ')"
fi

MANIFEST_SHA=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["manifest_sha256"])' \
               "$CORPUS/manifest.json")
log "corpus $MANIFEST_SHA ($CORPUS)"
log "engine $BIN"
log "config $CFG"
log "python $PY"
log "order  $ORDER${LIMIT:+ (limit $LIMIT per start)}"

EXTRA=()
[ "$LIMIT" != "0" ] && EXTRA=(--limit "$LIMIT")
mkdir -p "$RUNS"
trap 'rm -f "$RUNS"/.runner-*.log.$$' EXIT   # a driver killed mid-pipeline leaves no orphan log behind (mv'd logs are gone, rm -f says nothing)

for spec in $ORDER; do
  arm=${spec%%:*}; index=${spec##*:}
  case "$arm" in turbo | nonturbo) ;; *) die "unknown arm '$arm' (turbo or nonturbo)" ;; esac
  out="$RUNS/$arm$index"
  # Claim the directory for this one engine start before any process or file enters it: mkdir without -p is
  # atomic and fails on an existing name, so two competing drivers cannot both take it, and a directory with
  # an earlier start's evidence - empty leftovers included - is never entered at all.  (The runner repeats
  # fresh_start_dir() inside; the claim has to precede even a log, which is exactly what tee below must not
  # do into $out.)
  if ! mkdir "$out" 2>/dev/null; then
    die "$out already exists: one directory is one engine start, and evidence is never continued into.  \
Recover with fresh evidence: the whole ORDER under RUNS=<new dir>, or the missing starts at unused indices."
  fi
  log "start $arm/$index -> $out"
  start=$(date +%s)
  # tee must not create, or truncate, anything inside $out: the log lives outside until the runner has run -
  # pass or fail - and is moved in afterwards, beside the evidence it describes, into a directory only this
  # driver holds.  pipefail still propagates a failing runner through a succeeding tee.
  runnerlog="$RUNS/.runner-$arm$index.log.$$"
  if ! { "$PY" "$HARNESS/khv-scored-run.py" --tree "$TREE" --config "$CFG" --corpus "$CORPUS" \
         --arm "$arm" --start-index "$index" --out "$out" --expect-sha "$EXPECT_SHA" "${EXTRA[@]}" \
         2>&1 | tee "$runnerlog"; }; then
    mv "$runnerlog" "$out/runner.log"
    die "start $arm/$index failed (see $out/runner.log): stopping without running the rest, because a half ABBA answers\
 nothing.  The answers already collected stay untouched and are NOT resumed - the runner refuses to append a second\
 engine process under one start identity.  Continue with fresh evidence: re-run the whole ORDER with RUNS=<new dir>,\
 or the missing starts at unused indices."
  fi
  mv "$runnerlog" "$out/runner.log"
  python3 - "$out/start-summary.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
arm = s.get("arm_settings") or {}
print("  identity %s (%s)" % ((s.get("identity") or {}).get("sha256", "?")[:16], (s.get("identity") or {}).get("exe")))
print("  asked %s of %s in %.0f s (load %.0f s); RESIDENT_TOPK=%s P2P=%s"
      % (s.get("answered"), s.get("corpus_items"), s.get("total_s", 0), s.get("load_s", 0),
         arm.get("MAYA_GLM_RESIDENT_TOPK"), arm.get("MAYA_GLM_P2P")))
if s.get("stop_reason"):
    print("  INCOMPLETE: %s at %s" % (s["stop_reason"], s.get("stopped_at")))
PY
  log "start $arm/$index done in $(( $(date +%s) - start )) s"
done

ARMS_ASKED=$(for spec in $ORDER; do echo "${spec%%:*}"; done | sort -u | paste -sd, -)
if [ "$LIMIT" != "0" ] || [ "$ARMS_ASKED" != "nonturbo,turbo" ]; then
  log "no report: a comparison needs both arms, two starts each, and the whole corpus (LIMIT=$LIMIT ORDER=$ORDER)"
  exit 0
fi
log "scoring every answer in the sandbox and writing the report"
# the spec is arm=dir, and the starts live under $RUNS: `turbo=turbo1` would point the report at a bare name in the
# working directory and it would refuse the run for having no answers
RUNSPEC=$(for spec in $ORDER; do printf '%s=%s/%s%s\n' "${spec%%:*}" "$RUNS" "${spec%%:*}" "${spec##*:}"; done | paste -sd, -)
"$PY" "$HARNESS/khv-scored-report.py" --corpus "$CORPUS" --runs "$RUNSPEC" --out "$RUNS/report.md" | tail -40
log "report: $RUNS/report.md"
