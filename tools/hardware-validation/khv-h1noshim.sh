#!/usr/bin/env bash
# H1 without the instrument: is MAYA_GLM_P2P=1 still corrupting when nothing is LD_PRELOADed?
#
#   bash khv-h1noshim.sh          # on the Strix Halo + R9700 host
#
# Every arm recorded in docs/hardware-validation/PEER_PATH_DEFECT.md ran through khv-df2.sh /
# khv-dflash.sh, which put the peer-call counter (p2p-shim.so) into the engine's environment. So the
# corruption has only ever been seen with that interposer loaded. This script runs the SAME config
# (cfg-dfq2.json: --dflash + MAYA_GLM_WIN_PIPE=1 + MAYA_GLM_P2P=1) twice with the shim dropped, then
# once with it re-added as the positive control. If the two uninstrumented starts are coherent and the
# shimmed one is garbage, the defect is a timing race the interposer itself provokes - which changes
# what a fix has to prove.
#
# Coherence is scored from the harness' own summary lines (distinct-word ratio of the answer prefix):
# the recorded garbage is "']]]]…'", "' models models models …'", "'the the the'".
set -uo pipefail
B=${B:-$HOME/khval/B}
KHV=${KHV:-/tmp/khv/khv.py}
BASE=${BASE:-$HOME/khval/dflogs/cfg-dfq2.json}
P=${P:-$HOME/khval/h1ns}
REQS=${REQS:-8}
PROMPT=${PROMPT:-1024}
MAXNEW=${MAXNEW:-64}
export MAYA_BENCH_LOCK_OK=1
mkdir -p "$P"
[ -f "$BASE" ] || { echo "no arm config at $BASE"; exit 2; }

variant() {                                  # $1 = tag, $2 = keep|drop the LD_PRELOAD shim
  python3 - "$BASE" "$P/cfg-$1.json" "$P" "$1" "$2" <<'PY'
import json, sys
src, dst, out, tag, shim = sys.argv[1:6]
cfg = json.load(open(src))
env = dict(cfg.get("env") or {})
if shim == "keep":
    env["LD_PRELOAD"] = "/tmp/khv/p2p-shim.so"
else:
    env.pop("LD_PRELOAD", None)
env["MAYA_GLM_P2P"] = "1"                    # the corrupt arm's transport, in every arm here
cfg["env"] = env
cfg["log"] = f"{out}/engine-{tag}.log"
json.dump(cfg, open(dst, "w"), indent=1)
print(f"  {tag}: LD_PRELOAD={'present' if shim == 'keep' else 'ABSENT'} P2P=1 "
      f"dflash={'--dflash' in ' '.join(cfg.get('args') or [])}")
PY
}

score() {                                    # $1 = tag -> distinct-word ratio of each answer prefix
  python3 - "$P" "$1" <<'PY'
import pathlib, re, sys
p, tag = sys.argv[1:3]
txt = pathlib.Path(f"{p}/run-{tag}.log").read_text(errors="replace")
bad = []
rows = []
for m in re.finditer(rf"\[{tag}\] req (\d+) \S+ wall [0-9.]+s tok (\d+) [0-9.]+ tok/s (.*)", txt):
    i, n, rest = m.group(1), int(m.group(2)), m.group(3)
    words = re.findall(r"\w+|[^\w\s]", rest)
    ratio = len(set(w.lower() for w in words)) / max(1, len(words))
    rows.append((int(i), ratio, rest[:52]))
    if ratio < 0.45:
        bad.append(int(i))
print(f"    answers={len(rows)} incoherent={bad or 'none'}")
for i, r, t in rows[:4]:
    print(f"      req {i} ratio={r:.2f} :: {t!r}")
PY
}

arm() {                                      # $1 = tag, $2 = keep|drop
  local t=$1 shim=$2
  variant "$t" "$shim" >/dev/null
  timeout 1500 python3 "$KHV" --tree "$B" --out "$P" run --tag "$t" --cfg "$P/cfg-$t.json" \
      --max-new "$MAXNEW" --prompt-tokens "$PROMPT" --short-requests "$REQS" > "$P/run-$t.log" 2>&1
  echo "@@ARM $t exit=$?  shim=$shim"
  score "$t"
  grep -m1 -oE "peer[^|]{0,70}|P2P[^|]{0,60}" "$P/engine-$t.log" 2>/dev/null | sed 's/^/    transport: /'
  sleep 8
}

echo "@@STAGE noshim1 - the corrupt config, interposer dropped"
variant noshim1 drop
arm noshim1 drop
echo "@@STAGE noshim2 - second start, same config, still no interposer"
arm noshim2 drop
echo "@@STAGE shim - positive control, interposer back in"
arm shim keep

echo "@@VERDICT"
python3 - "$P" <<'PY'
import pathlib, re, sys
p = pathlib.Path(sys.argv[1])
def shas(tag):
    txt = (p / f"run-{tag}.log").read_text(errors="replace")
    return re.findall(r"\[" + tag + r"\] req \d+ \S+ wall [0-9.]+s tok \d+ [0-9.]+ tok/s (\S+ \S+)", txt)
a, b, c = shas("noshim1"), shas("noshim2"), shas("shim")
same_ab = sum(1 for x, y in zip(a, b) if x == y)
same_ac = sum(1 for x, y in zip(a, c) if x == y)
print(f"  uninstrumented start-to-start agreement: {same_ab}/{min(len(a), len(b)) or 0}")
print(f"  uninstrumented vs shimmed agreement:     {same_ac}/{min(len(a), len(c)) or 0}")
print("  if the shimmed arm alone differs, H1 needs the interposer present - a timing-probe artefact to prove,")
print("  not a proven transport defect; if all three differ from each other, the transport is not the only variable.")
PY
echo "@@ALL-DONE"
