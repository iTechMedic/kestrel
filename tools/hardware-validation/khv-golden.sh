#!/usr/bin/env bash
# Stage 9: the repository's own golden-answer mechanism, baseline against patched.
#
#   bash tools/hardware-validation/khv-golden.sh
#
# `tools/maya_golden.py --capture` then `--check` is the engine's saved-answers test: it runs
# `maya.py --bench`'s fixed greedy requests and compares token ids, not prose. Capture runs in the
# baseline tree (A), the check in the patched one (B).
#
# One wrinkle the tool cannot know about: it cuts its 2K / 8K prompts from `README.md` plus
# `docs/*.md` of the tree it runs in, and the patched tree's docs differ (that is half of what this
# validation is about). Left alone, the check marks those requests "not compared" - honest, but it
# silently drops most of the comparison. So the check runs in a copy of B whose README and docs are
# A's: docs do not affect a binary, and `maya.py`, `tools/` and the engine that answers stay B's.
# With identical input text, every request is compared by input hash.
#
# The binary is found through `build-hip/maya`, which is what `exe_for_target` resolves for the HIP
# backend, so each tree gets a symlink to the binary built for it.
#
# Overridable: A B Bp BIN_A BIN_B CFG_A CFG_B G
set -uo pipefail

A=${A:-$HOME/khval/A}
B=${B:-$HOME/khval/B}
Bp=${Bp:-$HOME/khval/Bp}
BIN_A=${BIN_A:-$HOME/khval/r101-A/maya}
BIN_B=${BIN_B:-$HOME/khval/r101-B/maya}
CFG_A=${CFG_A:-$HOME/khval/perf/cfg/cfg-A.json}
CFG_B=${CFG_B:-$HOME/khval/perf/cfg/cfg-B.json}
G=${G:-$HOME/khval/golden}
mkdir -p "$G"

if [ ! -d "$Bp" ]; then cp -a "$B" "$Bp"; fi
rm -rf "$Bp/docs" "$Bp/README.md"
cp -a "$A/docs" "$Bp/docs"
cp "$A/README.md" "$Bp/README.md"
mkdir -p "$A/build-hip" "$Bp/build-hip"
ln -sf "$BIN_A" "$A/build-hip/maya"
ln -sf "$BIN_B" "$Bp/build-hip/maya"
# `./maya.sh` re-execs into `$ROOT/.venv`, and an extracted source tree has none; `serve.frontend`
# needs jinja2, so the run dies on import before it reaches the engine. The installed launcher's venv
# is what supplies those dependencies on this host, and linking it is what the engine driver does for
# the server too. (A symlink is safe here: maya.sh's "broken .venv" repair is `rm -rf .venv`, which
# unlinks and never follows.)
VENV=${VENV:-$HOME/kestrel/.venv}
for t in "$A" "$Bp"; do
    # A plain `ln -s` into a directory that already exists puts the link *inside* it, which is what
    # happened first: maya.sh had made a real, dependency-free .venv, so the link went to
    # .venv/.venv and jinja2 was still missing. A directory here is always one of those empty
    # maya.sh-made venvs (the installed one lives in $VENV), so it is replaced, not merged.
    if [ -e "$t/.venv" ] && [ ! -L "$t/.venv" ]; then rm -rf "$t/.venv"; fi
    ln -sfn "$VENV" "$t/.venv"
done
[ -x "$A/.venv/bin/python" ] || { echo "no usable venv at $VENV"; exit 1; }
"$A/.venv/bin/python" -c "import jinja2" || { echo "the linked venv has no jinja2"; exit 1; }
echo "A docs+$(cd "$A" && ls docs/*.md | wc -l) files; Bp docs+$(cd "$Bp" && ls docs/*.md | wc -l) files (A's)"

python3 - "$CFG_B" "$Bp" "$G/cfg-Bp.json" <<'PY'
import json, pathlib, sys
cfg = json.load(open(sys.argv[1]))
cfg["exe"] = str(pathlib.Path(sys.argv[2]) / "build-hip/maya")
json.dump(cfg, open(sys.argv[3], "w"), indent=1)
PY

# --wait 2 rather than the default 10: `--bench` insists on a quiet machine, and on a box used for
# other things a refusal after two minutes is worth more than ten minutes of waiting.
# MAYA_BENCH_LOCK_OK=1: the GPU lock is ours to take by hand when nothing else holds it (the tool's
# own documented escape), which on a validation box with no launcher service is the normal state.
export MAYA_BENCH_LOCK_OK=1
echo "=== capture: baseline A ($(sha1sum "$BIN_A" | cut -c1-12)) ==="
(cd "$A" && python3 tools/maya_golden.py --config "$CFG_A" --capture --dir "$G" --wait 2 2>&1 | tail -25)
echo "=== check: patched B with A's docs ($(sha1sum "$BIN_B" | cut -c1-12)) ==="
(cd "$Bp" && python3 tools/maya_golden.py --config "$G/cfg-Bp.json" --check --dir "$G" --wait 2 2>&1 | tail -30)
echo "rc=$?  (0 equal, 1 something differs, 2 nothing to compare with)"
