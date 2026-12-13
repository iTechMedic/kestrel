#!/usr/bin/env bash
# Quiet-box A/B benchmark for the Strix Halo 8060S + R9700 rig. Run it with nothing else on the
# GPUs; the OMP session's Qwen backend is on another host (192.0.2.11), so this box only has to
# be free of validation engines of its own:
#     pgrep -a -f "maya --serve"
#
#   ./khv-bench-quiet.sh                      # 1024/8192/32768 tokens, 3 reps, 256 new tokens
#   ./khv-bench-quiet.sh quiet 4096 5 128 A B # one size, five reps, two arms
#
# Arms:  A        pristine ae5eb3c5, ROCm 10.1 build
#        B        corrected tree, ROCm 10.1 build
#        Bd       B with the DFlash2 drafter and MAYA_GLM_WIN_PIPE=1 (staging hop)
#        Bd_p2p   the same, MAYA_GLM_P2P=1 (the only pair that measures the peer hop at all:
#                 with the MTP drafter the flag is inert - see docs/HARDWARE_TEST_RUNBOOK.md stage 5)
#
# Everything else is identical between arms: same pack, same args, same sampling, production HIP
# libraries, no LD_PRELOAD. Reports model load time, TTFT, prompt throughput, decode rate, and the
# per-GPU memory the sysfs sampler recorded; medians over the reps after one warm-up.
set -uo pipefail
KHV=${KHV:-/tmp/khv/khv.py}
OUT=${OUT:-$HOME/khval/perf}
CFGD=${CFGD:-$HOME/khval/perf/cfg}
DF=${DF:-$HOME/khval/DFlash/GLM-5.3-Flash-DFlash2-Q4_K_M.gguf}
# Busy means "something holding a GPU or an engine port" — deliberately not the names of these scripts.
# An engine takes a few seconds to give its 30 GB back, and a wrapper still holding its port makes the
# next arm fail as "never became ready" instead of as what it happened; but a command line that merely
# mentions khv-df3.sh or this script is not load. Counting those made the guard refuse its own
# invocation, which is how a 200 s wait and an exit 3 got mistaken for a busy machine.
BUSY='maya --serve|serve\.server --engine'
busy_count() { pgrep -f "$BUSY" | grep -vw -e $$ -e $PPID | wc -l; }
for i in $(seq 40); do
  [ "$(busy_count)" -eq 0 ] && break
  sleep 5
done
if [ "$(busy_count)" -gt 0 ]; then
  echo "still busy after 200 s:"; pgrep -a -f "$BUSY" | head -6
  exit 3
fi
mkdir -p "$OUT" "$CFGD"
tag=${1:-quiet}; sizes=${2:-1024,8192,32768}; reps=${3:-3}; maxnew=${4:-256}; shift 4 2>/dev/null || true
if [ "$#" -gt 0 ]; then arms=("$@"); else arms=(A B Bd Bd_p2p); fi   # word-splitting the default added a stray 5th arm once

mk() { # arm bindir srcdir p2p dflash port
  python3 - "$CFGD/cfg-$1.json" "$2" "$3" "$4" "$5" "$6" "$DF" <<'PY'
import json, os, sys
dst, tree, cwd, p2p, dflash, port, df = sys.argv[1:8]
src = json.load(open(os.path.expanduser("~/khval/cfg/cfg-mix0.json")))
src["exe"] = f"{tree}/maya"
src["cwd"] = cwd      # the source tree: python -m serve.server lives there
src["lib_dirs"] = ["/opt/rocm-10.1/lib"]
src["env"] = {k: v for k, v in src["env"].items() if k != "LD_PRELOAD"}
src["env"]["MAYA_GLM_P2P"] = p2p
src["env"]["MAYA_GLM_WIN_PIPE"] = "1" if dflash == "1" else "0"
src["port"] = port
src["log"] = f"$HOME/khval/perf/engine-{os.path.basename(dst)}.log"
args, out, i = list(src.get("args", [])), [], 0
while i < len(args):
    if args[i] == "--dflash":
        i += 2
        continue
    out.append(args[i]); i += 1
if dflash == "1":
    out += ["--dflash", df]
if os.environ.get("PC", "1") == "0":
    # The engine caches a prompt's KV, and the reps send the same text: with the cache on, TTFT measures a
    # cache hit (0.2 s for 8 192 tokens), not prompt throughput. PC=0 turns it off for a prompt sweep.
    out += ["--prompt-cache", "0"]
src["args"] = out
json.dump(src, open(dst, "w"), indent=1)
PY
}

port=8210
for a in "${arms[@]}"; do
  case $a in
    A)      bin=$HOME/khval/r101-A; src=$HOME/khval/A; p2p=0; df=0 ;;
    B)      bin=$HOME/khval/r101-B; src=$HOME/khval/B; p2p=0; df=0 ;;
    Bd)     bin=$HOME/khval/r101-B; src=$HOME/khval/B; p2p=0; df=1 ;;
    Bd_p2p) bin=$HOME/khval/r101-B; src=$HOME/khval/B; p2p=1; df=1 ;;
    *)      echo "unknown arm $a"; exit 2 ;;
  esac
  mk "$a" "$bin" "$src" "$p2p" "$df" "$port" || exit 1
  port=$((port + 1))
  echo "=== arm $a ($bin p2p=$p2p dflash=$df) ==="
  python3 "$KHV" --tree "$src" --out "$OUT" bench --tag "$tag-$a" --cfg "$CFGD/cfg-$a.json" \
      --sizes "$sizes" --reps "$reps" --max-new "$maxnew"
done

python3 - "$OUT" "$tag" <<'PY'
import json, pathlib, sys
out, tag = pathlib.Path(sys.argv[1]), sys.argv[2]
rows = []
for p in sorted(out.glob(f"bench-{tag}-*.json")):
    d = json.loads(p.read_text())
    arm = p.stem.replace(f"bench-{tag}-", "")
    for s in d.get("sizes", []):
        rows.append((arm, s["prompt_tokens"], d.get("server_up_s"), s.get("ttft_med"),
                     s.get("prefill_tok_s"), s.get("decode_med")))
print(f"{'arm':<9}{'prompt':>8}{'ready s':>10}{'ttft med':>10}{'prefill tok/s':>14}{'decode tok/s':>14}")
for r in rows:
    fmt = lambda v, w: (f"%{w}.{1 if v and v < 10 else 0}f" % v) if v else f"{'-':>{w}}"
    print(f"{r[0]:<9}{r[1]:>8}{fmt(r[2], 9)}{fmt(r[3], 10)}{fmt(r[4], 14)}{fmt(r[5], 14)}")
print("\nversus arm A at the same prompt size (median decode / median TTFT):")
for r in rows:
    b = next((y for y in rows if y[0] == "A" and y[1] == r[1]), None)
    if not b or r[0] == "A":
        continue
    d = f"decode {100 * (r[5] / b[5] - 1):+.1f} %" if (r[5] and b[5]) else "decode -"
    t = f"  ttft {100 * (r[3] / b[3] - 1):+.1f} %" if (r[3] and b[3]) else "  ttft -"
    print(f"  p{r[1]:<6}{r[0]:<8}{d}{t}")
print("\nand the peer hop alone (Bd_p2p versus Bd):")
for r in rows:
    if r[0] != "Bd_p2p":
        continue
    b = next((y for y in rows if y[0] == "Bd" and y[1] == r[1]), None)
    if b and r[5] and b[5]:
        print(f"  p{r[1]:<6}decode {100 * (r[5] / b[5] - 1):+.1f} %  ttft {100 * (r[3] / b[3] - 1):+.1f} %")
PY
