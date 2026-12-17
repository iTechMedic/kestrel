#!/usr/bin/env bash
# The six primary starts of the 1214 route comparison, in the order the plan fixes, with the checks that stop it.
#
# This script decides nothing about what counts as a result.  It asks `ds4-scored-run.py` for one engine start at a
# time, alternating arms - A1 B1 A2 B2 A3 B3 - so that whatever drift the box has is spread over both routes instead
# of being hoarded by whichever one ran first, and after every start it reads that start's *own* summary for the
# conditions §7 says stop the run without retrying: free VRAM under the floor, a start that did not finish, an
# installed pack that changed.  The report is produced at the end from the evidence on disk, so it can be
# regenerated a hundred times without asking the engine another question.
#
# usage: ds4-scored-bench.sh [run-root]          (default ~/ds4-1214-phase5-bench)
#
# Run it detached; six starts is hours.  A download taught this rig the lesson: a process in a login session's cgroup
# dies with the session, so it goes under its own unit -
#   systemd-run --user --collect --unit=ds4-bench -p WorkingDirectory=$HOME \
#     ./ds4-scored-bench.sh ~/ds4-1214-phase5-bench
# or, where lingering is not enabled, from a terminal that stays open:
#   ./ds4-scored-bench.sh ~/ds4-1214-phase5-bench 2>&1 | tee ~/ds4-1214-phase5-bench/driver.log
set -euo pipefail

RUN="${1:-$HOME/ds4-1214-phase5-bench}"
TREE="$HOME/kestrel-src-f8cbd3e0"
TOOLS="$TREE/tools/hardware-validation"
EXE_SHA="5ac524d2c4ca3a892dfdf803dd1ebeae22335195c671e78761b8943d15de202b"   # Phase 4's build; a rebuild changes the comparison
CORPUS="$TOOLS/bench-subset-40-v2"          # the same forty items, budgets fitted to a thinking-off 1214
SMOKE="$TOOLS/ds4-scored-smoke7.json"       # the seven Phase 2 functional prompts, after each arm's items
CTX=32768
VRAM_FLOOR_MIB=256          # §7: under this a new allocation can fail rather than merely warn
MAX_ENGINE_SECONDS=3600     # per start: §6's ceiling is ~25 min, so an hour means something is stuck, not slow
PORT_BASE=8331
ARMS=(gguf-xs exl3-29)

pack_of() { case "$1" in
  gguf-xs) echo "$HOME/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS/maya-ds4" ;;
  exl3-29) echo "$HOME/models/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw/maya-ds4" ;;
  *) echo "no pack configured for arm $1" >&2; return 1 ;;
esac; }
cfg_of() { case "$1" in
  gguf-xs) echo "$HOME/ds4-1214-phase5/bench-gguf.json" ;;
  exl3-29) echo "$HOME/ds4-1214-phase5/bench-exl3.json" ;;
esac; }

mkdir -p "$RUN/runs"
echo "== driver $(date '+%F %T') on $(hostname), run root $RUN"
echo "   engine must be $EXE_SHA; corpus $(basename "$CORPUS"); ctx $CTX; ${#ARMS[@]} arms x 3 starts, alternating"
free -g | awk 'NR<=3 {printf "   %-8s total %s GiB used %s GiB free %s GiB available %s GiB\n", $1, $2, $3, $4, $7}'
for card in /sys/class/drm/card[0-9]; do
  [ -e "$card/device/mem_info_gtt_used" ] || continue
  printf '   %s vram_used %.2f GiB gtt_used %.2f GiB\n' "$(basename "$card")" \
    "$(awk '{printf "%.2f", $1/1073741824}' "$card/device/mem_info_vram_used")" \
    "$(awk '{printf "%.2f", $1/1073741824}' "$card/device/mem_info_gtt_used")"
done
awk '/^GPUReclaim:/ {printf "   GPUReclaim counter reads %.0f GiB with no engine running: a counter, not a reservation\n", $2/1048576}' /proc/meminfo

for start in 1 2 3; do
  for arm in "${ARMS[@]}"; do
    dir="$RUN/runs/$arm-$start"
    echo "== start $arm/$start $(date '+%F %T')"
    python3 "$TOOLS/ds4-scored-run.py" --tree "$TREE" --bench-config "$(cfg_of "$arm")" --pack "$(pack_of "$arm")" \
      --arm "$arm" --start-index "$start" --out "$dir" --corpus "$CORPUS" --smoke "$SMOKE" --ctx "$CTX" \
      --port "$((PORT_BASE + start - 1))" --expect-sha "$EXE_SHA" --expect-starts 3 \
      --max-engine-seconds "$MAX_ENGINE_SECONDS"
    python3 - "$dir/start-summary.json" "$VRAM_FLOOR_MIB" <<'PY'
import json, sys

summary = json.load(open(sys.argv[1]))
floor = float(sys.argv[2])
peaks = summary.get("peaks") or {}
print("   ready %s s, total %s s, answered %s/%s, pack_modified %s, smoke %s"
      % (summary.get("ready_s"), summary.get("total_s"), summary.get("answered"), summary.get("corpus_items"),
         summary.get("pack_modified"), (summary.get("smoke") or {}).get("version") or "not asked"))
for key in sorted(peaks):
    if key.endswith(("vram_free_mib", "gtt_gib")) or key in ("engine_rss_gib", "memavailable_gib"):
        print("   %-42s %s" % (key, peaks[key]))
free = [peaks[k] for k in peaks if k.endswith("vram_free_mib") and isinstance(peaks[k], (int, float))]
if free and min(free) < floor:
    raise SystemExit("STOP: free VRAM fell to %.0f MiB, under the %.0f MiB floor this run is required to keep"
                     % (min(free), floor))
if summary.get("stop_reason"):
    raise SystemExit("STOP: this start did not finish (%s)" % summary["stop_reason"][:200])
if summary.get("pack_modified"):
    raise SystemExit("STOP: the installed pack changed during this start; its files are evidence, not scratch")
PY
  done
done

echo "== grading and report $(date '+%F %T')"
python3 "$TOOLS/ds4-scored-report.py" --corpus "$CORPUS" --expect-starts 3 \
  --runs "gguf-xs=$RUN/runs/gguf-xs-1,gguf-xs=$RUN/runs/gguf-xs-2,gguf-xs=$RUN/runs/gguf-xs-3,exl3-29=$RUN/runs/exl3-29-1,exl3-29=$RUN/runs/exl3-29-2,exl3-29=$RUN/runs/exl3-29-3" \
  --out "$RUN/report.md"
echo "== done $(date '+%F %T'): $RUN/report.md"
