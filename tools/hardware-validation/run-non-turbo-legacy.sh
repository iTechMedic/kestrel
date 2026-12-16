#!/usr/bin/env bash
# The non-Turbo reference of the installed production binary: `run-prod-legacy.sh` with exactly one setting changed, so
# the two runs differ in `MAYA_GLM_RESIDENT_TOPK` and in nothing else this instrument can see.
#
# The change goes into the copy of the live config the stages run on - never into `~/kestrel` - and is required of every
# stage three ways: the config's digest, `/proc/<pid>/environ` (`@@engine-env`), and the engine's own
# `glm settings from the environment` line (`@@prod-engine-env`).  A stage whose engine reports another value stops the
# run.  Everything else that can change an answer stays as production has it, because a reference run changes one thing:
# the int8 latent KV cache, the CPU lane, MTP drafting, the CUDA1 expert helper, the hipBLASLt tuning files.
#
# Compare it with the Turbo run afterwards, on CPU:
#   python3 tools/hardware-validation/cmp-run-tokens.py ~/khval/prod-stab-1215-154243 <this run's G> \
#       --label-a turbo --label-b non-turbo
# which reports placement, speed and where the answers stop agreeing - and does not claim either answer is better.
SET_ENV=${SET_ENV:-"MAYA_GLM_RESIDENT_TOPK=0"}
CHECKS=${CHECKS:-3}
export SET_ENV CHECKS
exec "$(dirname "$0")/run-prod-legacy.sh" "$@"
