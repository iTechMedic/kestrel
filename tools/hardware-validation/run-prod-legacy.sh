#!/usr/bin/env bash
# The production stability run of the installed binary, as it was launched on 2026-12-15: the environment lives here so
# the command line a report quotes is the command that ran.  The rig deployed this under `~/khval/harness-prod-1215/`;
# in the repo it sits beside its driver and resolves it by directory, so the run of record is reproducible from any
# checkout.  Every path below is `$HOME`-relative or overridable; nothing names one machine.
#
# GOLDEN=legacy is the instrument the run of record was made with.  The failed prime of 2026-12-15 15:16 (engine
# loaded in 50 s, process identity already MATCHing, first benchmark request refused with `ERR malformed GEN line`,
# ~/khval/prod-stab-1215-151508/prime/stage.log) was later established NOT to be the engine refusing a protocol: the
# isolated harness tree had been built from the .py files alone, so --bench cut its prompt text out of README.md,
# docs/*.md and bench/results/*.md that were not there and sent a request with no tokens.  The installed engine
# answers the same GEN line with `rid=` from production's own harness (the run of record below proves it), and
# khv-prod-stability.sh now refuses such a text-less tree before paying for a load (its TEXT_SRC guard).
# The tree below is prod-1215 with its harness replaced by production's own (~/kestrel) and the branch's files kept
# under `.a-harness/`; the binary is the installed one by symlink, `data/` and `tools/hip` a production snapshot.
#
# Run of record: ~/khval/prod-stab-1215-154243 - capture + 6 independent starts byte-identical, prime kept apart
# because it placed differently and answered differently on 5 of 10 requests (HANDOFF, "Production stability
# validation").  `CHECKS=6` is what that run used; the default below is the reference run's shorter setting.
KESTREL=${KESTREL:-$HOME/kestrel}                         # the installed production tree
T=${T:-$HOME/khval/prod-1215-legacy}
export HV=${HV:-$HOME/khval}
export PROD_TREE=$T
export PROD_CFG=${PROD_CFG:-$KESTREL/maya-maya-s24-hip.json}   # the live installed config, read untouched
export EXPECT_PROD_SHA=${EXPECT_PROD_SHA:-c4834081b95a2459ac181301698d24d8b07fc149b13c2fe496e59f94e9f06f1b}  # the validated build
export CHECKS=${CHECKS:-6} PRIME=1 SAMPLE=10 FIXED=10 PROD_STAGE_TIMEOUT=3000 MAYA_GLM_P2P=0
export GOLDEN=legacy
export DEV_CWD=$T
export DEV_PATH="$KESTREL/data>$T/data;$KESTREL/tools/hip>$T/tools/hip;$KESTREL/maya-maya-s24-hip.log>$T/production-engine.log"
# A `NAME=value` written after the command is an argument, not an environment variable, and the driver reads its
# settings from the environment: `run-prod-legacy.sh PREFLIGHT=1` would otherwise start five engines while meaning to
# rehearse.  Translate the ones that look like settings, so both ways of asking mean the same run.  (Measured
# 2026-12-15: a rehearsal asked for this way ran, and its evidence directory is named `preflight`.)
for arg in "$@"; do
  case $arg in
    [A-Z][A-Z0-9_]*=*) export "$arg" ;;
    *) ;;
  esac
done
# beside this file in the repo; the rig deployed the same pair into a harness tree, where the driver sat under
# tools/hardware-validation/ relative to the launch directory - try both, refuse if neither is there.
DRIVER=$(dirname "$0")/khv-prod-stability.sh
[ -r "$DRIVER" ] || DRIVER=$(dirname "$0")/tools/hardware-validation/khv-prod-stability.sh
[ -r "$DRIVER" ] || { echo "khv-prod-stability.sh is not beside $(dirname "$0") nor under ./tools/hardware-validation" >&2; exit 2; }
exec bash "$DRIVER" "$@"
