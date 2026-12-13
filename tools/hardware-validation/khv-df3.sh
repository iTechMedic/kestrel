#!/usr/bin/env bash
# Peer-path robustness, run on the shipped drafter configuration (MAYA_GLM_MTP_DECODE=0) after H1 was
# confirmed: does the corrupt transport also break slot reuse, teardown and interruption?
#
#   dfs   8 long + 18 short requests back to back on live peer slots   (cfg from dfq2)
#   dfs0  the same against the staged transport, as the reference
#   dfc   three start -> answer -> stop cycles with the drafter and the peer hop live
#   dfsig SIGINT mid-generation on the peer path, then a fresh engine answers
set -uo pipefail
# (HOME comes from the login; nothing to pin)
cd /tmp/khv
OUT=$HOME/khval/dflogs
LOG=$OUT/df3.log
: > "$LOG"

echo "@@STAGE dfs peer slot-reuse stress" | tee -a "$LOG"
timeout 1500 python3 khv.py --tree "$HOME/khval/B" --out "$OUT" run --tag dfs \
    --cfg "$OUT/cfg-dfq2.json" --max-new 24 --prompt-tokens 256 --short-requests 18 2>&1 |
    grep -E "median decode|stream ttft|FAIL|usage:|error:" | tee -a "$LOG"
echo "@@EXIT dfs=$?" | tee -a "$LOG"

echo "@@STAGE dfs0 staged slot-reuse stress" | tee -a "$LOG"
timeout 1500 python3 khv.py --tree "$HOME/khval/B" --out "$OUT" run --tag dfs0 \
    --cfg "$OUT/cfg-dfq1.json" --max-new 24 --prompt-tokens 256 --short-requests 18 2>&1 |
    grep -E "median decode|stream ttft|FAIL|usage:|error:" | tee -a "$LOG"
echo "@@EXIT dfs0=$?" | tee -a "$LOG"

echo "@@STAGE dfc teardown cycles on the peer path" | tee -a "$LOG"
timeout 1500 python3 khv.py --tree "$HOME/khval/B" --out "$OUT" cycles --tag dfc \
    --cfg "$OUT/cfg-dfq2.json" --cycles 3 --requests-per-cycle 2 2>&1 |
    grep -E "^cycle|residual|FAIL|usage:|error:" | tee -a "$LOG"
echo "@@EXIT dfc=$?" | tee -a "$LOG"

echo "@@STAGE dfsig interrupt on the peer path" | tee -a "$LOG"
timeout 900 python3 khv.py --tree "$HOME/khval/B" --out "$OUT" sigint --tag dfsig \
    --cfg "$OUT/cfg-dfq2.json" --prompt-tokens 4096 --kill-after 20 2>&1 |
    grep -E "sigint|exit|tokens|FAIL|usage:|error:" | tee -a "$LOG"
echo "@@EXIT dfsig=$?" | tee -a "$LOG"
echo "@@ALL-DONE" | tee -a "$LOG"
