#!/bin/bash
# Phase 8A's two follow-up starts, after `phase8a-campaign.sh`: the ones that show the harness fixes work.
#
# Start 5 is a primary start on the fixed harness — sizing sends the request's own `chat_template_kwargs`, so its
# `/tokenize` count and the front end's count for the same prompt are the same number, which is what lets §4 say the
# count checked against the window is the count that was read.
#
# Start 6 raises the watch's free-VRAM floor to 2600 MiB — above the 2511.6 MiB every campaign start measured — to
# show the condition that was dead in the first version fires: it must record `stop_reason` and exit 1, the exit the
# campaign driver treats as "stop the campaign". A start cut short for safety is evidence about the limit, not a
# clean start, so this one is *supposed* to fail.
#
# Same arguments as `phase8a-campaign.sh`'s `start()`: one engine, one port, one output directory, the pack digested
# either side of the fork, `--expect-reserve-mib 3072`. `PHASE8A` overrides the arm root; `PHASE8A_WAIT` names the
# campaign transcript to wait for (this run's was `campaign2.out`, the campaign restarted after §6's third fix).
set -u
R=${PHASE8A:-$HOME/phase8a}
TREE=$R/kestrel; PY=$TREE/.venv/bin/python3
PROBE=$TREE/tools/hardware-validation/phase8a-longctx.py
PACK=$R/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-XS/maya-ds4
SHA=e2e834d00ab5c0c4371d646de6b53941200fc1e1e5795b0b107871d5ab140aec
SMOKE=$TREE/tools/hardware-validation/ds4-scored-smoke7.json
E=$R/evidence

one() {                                          # one <arm> <index> <context> <port> [extra probe args...]
  echo "=== $1 start $2 (ctx $3, port $4) $(date -Is)"
  "$PY" "$PROBE" --tree "$TREE" --pack "$PACK" --arm "$1" --start-index "$2" \
     --bench-config "$R/cfg-8a-$3.json" --out "$E/$1-$2" --ctx "$3" --port "$4" \
     --venv "$PY" --expect-sha "$SHA" --gen 384 --expect-reserve-mib 3072 \
     --smoke "$SMOKE" --max-probe-seconds 2400 --max-engine-seconds 5400 "${@:5}"
  echo "=== $1 start $2 rc=$? $(date -Is)"
}

# wait for the campaign to clear the box: two engines would measure each other's memory, not the context's
WAIT=${PHASE8A_WAIT:-$R/work/campaign.out}
for _ in $(seq 1 60); do grep -q "campaign complete" "$WAIT" && break; sleep 20; done
sleep 25
one ctx65536 5 65536 8416
sleep 25
one guardvram 6 65536 8417 --stop-vram-free-mib 2600
echo "=== follow-ups done $(date -Is)"
