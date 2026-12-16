#!/usr/bin/env bash
# Does the production engine answer the same question the same way twice - measured on the production binary and the
# live production configuration, with nothing added to either.
#
# Why this is a separate driver and not `khv-golden-pinned.sh DIAG=1`.  The pinned driver is the right tool for the
# question it was written for (does one *pinned* build reproduce itself, and how often), and three of its behaviours
# are wrong for a production measurement.  Line numbers are this branch's:
#
#   * `:116-118` selects the HV/A tree and the `p6-cfg/gp6pin-A.json` config, and defaults `POOL=20 RAM=24`;
#   * `:449-475` then *rewrites* the arm's configuration - it writes `MAYA_GLM_POOL_GB`, `MAYA_GLM_RAM_GB`, drops
#     `MAYA_GLM_VRAM_GB` and stamps `layout` - so a "production" run through it would measure a config production does
#     not run (and, since RESIDENT_TOPK is read once at load, would measure it under tiers production never asks for);
#   * `:527-537` runs every diagnostic check whatever the one before it said, on purpose: H4 asks how often a
#     divergence happens.  A production validation asks whether one happens at all, and must stop at the first.
#
# Pinned mode keeps all three.  This file therefore reuses the pieces that are shared in fact (`khv-exe-verify.py` for
# which binary answered, `tools/maya_golden.py` for capture and the strict gate) and owns the rest: its own resolution
# of the production configuration, its own refusal list, its own fail-closed stage loop.
#
# What "production" means here, and the one deviation:
#
#   * the binary is `<PROD_TREE>/build-hip/maya` after the symlink - what `maya.py` execs (`maya.py:1327`), which is
#     not what the config's `exe` names.  Its SHA-256 must equal `EXPECT_PROD_SHA`, and each stage re-reads the image
#     the kernel says was executing from `/proc/<pid>/exe` while the engine is alive.  A config that names a *different*
#     binary than the tree holds is refused outright: on 2026-12-14 that disagreement made four arms of probe output be
#     printed by the release build, and a production run that cannot say what executed says nothing;
#   * the configuration is the live installed config, byte for byte.  It is copied into the evidence folder unchanged
#     except `env.MAYA_GLM_P2P`, which is stated as `0` - the engine's own default when the name is unset
#     (`src/core/glm_window.cu:98-102` returns false), so this states the default rather than changing it, and H1
#     (docs/upstream-drafts/H1-peer-hop-silent-corruption.md) documents the peer hop as silently corrupting.  The
#     original is snapshotted next to the copy, so a later edit of the live config cannot rewrite what this run asked;
#   * automatic memory allocation is production's: `MAYA_GLM_POOL_GB`, `MAYA_GLM_VRAM_GB` and `MAYA_GLM_RAM_GB` must
#     be absent from the config *and* from the caller's environment, because a pinned tier is a different machine.
#     The same refusal covers every diagnostic knob (`GLM_CB_DIR`, `MAYA_GLM_DET_TRACE`, `MAYA_GLM_WARM_SUM`,
#     `PROBE_*`, `LD_PRELOAD`): an instrumented engine is not the engine users run;
#   * Turbo (`MAYA_GLM_RESIDENT_TOPK`) is kept at whatever the live config says unless `SET_ENV` declares otherwise.
#     What that setting does, read out of the code rather than from a launcher's message: the engine reads
#     `MAYA_GLM_RESIDENT_TOPK` and `MAYA_GLM_RESIDENT_SKIP_W` once at load and passes them to the kernel only through
#     `resident_ok` (`src/kernels/cuda/glm_fast.cu:8287-8297`), which the route call site passes as `il != mtp_il_`
#     (`src/core/glm_fast_path.cu:7909`) and the header defaults to true
#     (`include/maya/kernels/glm_fast.hpp:459`); no expert is left out of a route unless one of the two is above 0
#     (`src/kernels/cuda/glm_fast.cu:4990`), so `MAYA_GLM_RESIDENT_TOPK=0` with `RESIDENT_SKIP_W` unset (its default,
#     `:8289`) is the approximation switched off.  It changes the answers, which is why a run that turns it off has to
#     prove it in the process that answered, and not in this script's prose: see `SET_ENV` below;
#   * `SET_ENV="NAME=value ..."` writes the named settings into the *copy* of the production config and nowhere else,
#     for a reference run that has to differ from production in exactly one declared way (the non-Turbo reference of
#     2026-12-15: `MAYA_GLM_RESIDENT_TOPK=0`).  It refuses a hand-pinned tier or an instrumentation knob (those are the
#     `ARTIFICIAL` refusal), refuses `MAYA_GLM_P2P` (declared above, once), and refuses anything whose name looks like a
#     credential.  The copy is still taken back to the live config by undoing the declared changes, so an undeclared
#     difference still stops the run.  Every declared pair is then required of the engine three ways: in the config copy,
#     in `/proc/<pid>/environ` (`@@engine-env`, `khv-exe-verify.py --expect-env`), and in the engine's own report line
#     `glm settings from the environment` (`src/program/generate.cpp:4849`), which is checked per stage
#     (`@@prod-engine-env`) and stops the run when it disagrees or is absent;
#   * what a non-Turbo reference is *not*.  `MAYA_GLM_RESIDENT_TOPK=0` removes the route's expert drop, and - because
#     the drop test is an OR over two independently-read settings (`src/kernels/cuda/glm_fast.cu:4990-5001`) - it only
#     removes it while `RESIDENT_SKIP_W` and `ROUTE_AFFINITY` are unset (their defaults) or 0.  Everything else that can
#     change an answer stays exactly as production has it, because a reference run changes one thing: the int8 latent
#     KV cache (`MAYA_GLM_KV_INT8`, on through the wrapper's default, `src/program/generate.cpp:5167-5169`, printed as
#     `kv=int8` in each start's INFO line), the CPU lane (on by default, one thread per physical core,
#     `src/core/glm_fast_path.cu:4333-4341`), MTP drafting, the CUDA1 expert helper, and the hipBLASLt tuning files.
#     Two of those are why this run is not a bit-exactness test: the CPU lane computes the RAM tier's experts on the
#     host, which docs/SETTINGS.md:393-398 measured as the difference between 17 of 70 pairs of starts matching and all
#     of them; and on a helper-routed layer the route is planned by the peer's kernel from `PeerRouteArgs`
#     (`include/maya/kernels/glm_hip_mailbox.hpp:37-72`), which carries no `res_k`, `res_w` or `affinity` at all - so
#     Turbo never applied to those routes, and turning it off cannot change them either.
#   * greedy sampling (`temperature=0`) is the fixture's, not production's: `tools/maya_bench.py:65` builds every
#     request of the saved set with `temperature=0`, and `maya_golden --strict` compares token ids.  Production
#     samples (`sampling.temperature` is recorded from the live config and printed as the declared deviation).  A
#     repeatability test has to remove sampling first, or a difference it finds could be the sampler;
#   * `MAYA_BENCH_LOCK_OK=1` is the harness's own lock acknowledgement and nothing to do with the model.
#
# The run: a discarded prime, one capture, then up to `CHECKS` strict A/A checks of that capture, stopping at the
# first check that is not a pass (`1` = something differs, `2` = the strict gate cannot say).  Each stage keeps its own
# log, raw token artifact, engine log, telemetry and identity record, and the prime's evidence is kept under `$G/prime/`
# and analysed apart - a first start and every later one have been measured to differ (the pinned driver's header), so
# mixing the prime into the capture's evidence would hide exactly that.
#
# A non-passing check is classified before it is reported, because "the answers differ" and "the run was not the same
# run" are different findings and the strict gate mixes them into one exit code: `answers=N` counts requests whose
# tokens differ, `placement=N` the gate findings about where the experts sat, `config=N` the findings about GPUs or
# named settings, `cannot-say=N` the metadata the gate could not certify.  A DIFF with `answers=0` is a placement or
# configuration difference, and says nothing about the arithmetic.
#
# The instrument, and why there are two of them.  `GOLDEN=strict` (the default) runs this branch's golden tool: it
# starts the bench, keeps the raw token artifact where it is told to, and refuses to call two runs compared unless they
# were the same run in every way a report can read (same GPUs in order, one placement record per round, no undeclared
# config difference).  Its GEN line carries request keys (`GEN 256 temperature=0 rid=0 <ids>`).  The failed prime of
# 2026-12-15 - loaded in 50 s, `ERR malformed GEN line`, identity already MATCHing - was established later to be a
# harness tree with no prompt text for --bench to cut from, not an engine refusing a protocol it never spoke (the
# TEXT_SRC guard below refuses such a tree now, and run-prod-legacy.sh carries the corrected note); production's own
# harness sends `rid=` and the installed engine answered it throughout the run of record.  `GOLDEN=legacy` remains
# for an installed build that predates the request-key protocol outright, and because the run of record was made
# with it: the tree's bench runs with its tokens file named by this driver, and the tree's own golden tool is asked
# over that file
# afterwards, on CPU.  What legacy mode therefore cannot say is what the strict gate adds: it compares answers, and
# this driver's own record of each start's placement facts has to carry the "was it the same run" question - which it
# does, from each stage's engine log, and is printed beside every verdict.
#
# Overridable: HV PROD_TREE PROD_CFG LAY G CHECKS PRIME SAMPLE FIXED PROC EXPECT_PROD_SHA PY STATED_ENV
#              PROD_STAGE_TIMEOUT DEV_CWD DEV_PATH PREFLIGHT GOLDEN SET_ENV ENV_RECORD
set -uo pipefail
HV=${HV:-$HOME/khval}
PROD_TREE=${PROD_TREE:-$HOME/kestrel}                    # the installed tree: production's maya.py, harness and .venv
PROD_CFG=${PROD_CFG:-$PROD_TREE/maya-maya-s24-hip.json}  # the live installed config, not a harness copy of it
LAY=${LAY:-prod}
G=${G:-$HV/prod-stab-$(date +%m%d-%H%M%S)}               # fresh every run: a capture is one run, or it is nothing
MAN=$G/prod-manifest.json
CHECKS=${CHECKS:-6}
PRIME=${PRIME:-1}
SAMPLE=${SAMPLE:-5}
FIXED=${FIXED:-10}          # warm-up + 3 decodes + 3x2K + 3x8K: the whole fixture, counted in the artifact
PROC=${PROC:-/proc}
OWNER_PID=$$                # taken before anything forks: a backgrounded function's $PPID names a stranger (see pinned)
EXPECT_PROD_SHA=${EXPECT_PROD_SHA:-}
# Isolation the caller declares out loud, because the live config's own paths point at the files production updates
# between starts (its expert profiles, route and draft choices, its server log): reading them through the live config
# means this run writes production's state.  DEV_CWD moves the start's working directory, DEV_PATH rewrites literal
# path prefixes (`from>to`, semicolon-separated) in every string of the config.  Both are recorded, and the copy is
# checked by undoing them, so nothing else can differ.
DEV_CWD=${DEV_CWD:-}
DEV_PATH=${DEV_PATH:-}
# The one kind of change this driver is allowed to make to the production configuration: a declared setting written
# into the copy, for a reference run (`SET_ENV=MAYA_GLM_RESIDENT_TOPK=0`).  Nothing else: the copy still has to reduce
# to the live config when the declared pairs are undone, and the engine process still has to carry them.
SET_ENV=${SET_ENV:-}
# the accuracy-affecting settings worth writing down from the process, whether or not this run changes them
ENV_RECORD=${ENV_RECORD:-"MAYA_GLM_RESIDENT_TOPK,MAYA_GLM_RESIDENT_SKIP_W,MAYA_GLM_ROUTE_AFFINITY,MAYA_GLM_TRUNK_KEEP,MAYA_GLM_DISK_SKIP_FROM,MAYA_GLM_DISK_SKIP_W,MAYA_GLM_MISS_SKIP_W,MAYA_GLM_KV_INT8,MAYA_GLM_CPU_LANE,MAYA_GLM_EXPERT_HELPER,MAYA_GLM_SPLIT,MAYA_GLM_MTP_DECODE,MAYA_GLM_RAM_HEADROOM_GB,MAYA_GLM_P2P"}
EXPECTED_ENV=${EXPECTED_ENV:-}
PY=${PY:-}                  # interpreter for the harness; default: the production tree's own venv, else python3
PROD_STAGE_TIMEOUT=${PROD_STAGE_TIMEOUT:-2400}
GOLDEN=${GOLDEN:-strict}        # strict: this branch's gate; legacy: the installed tree's own bench and gate
# The variables this measurement turns on, stated by value in the manifest: the settings that change an answer (Turbo
# and the other route-drop knobs, the int8 KV cache, the CPU lane, the expert helper), the peer hop, the split, the
# draft, the RAM headroom the automatic tiers read, and the three ways a start can be pointed at different cards.
# Everything else a stage inherits is named and digested, never copied: a live config can carry a credential, and a
# rule about which names *look* like one is the thing that fails.  A name the engine does not read is worse than an
# absent one - `MAYA_GLM_RESIDENT_WARM_GB` was listed as one until 2026-12-15 found no `getenv` for it in src/ at all.
STATED_ENV=${STATED_ENV:-"MAYA_GLM_RESIDENT_TOPK MAYA_GLM_RESIDENT_SKIP_W MAYA_GLM_ROUTE_AFFINITY
                          MAYA_GLM_TRUNK_KEEP MAYA_GLM_DISK_SKIP_FROM MAYA_GLM_DISK_SKIP_W MAYA_GLM_MISS_SKIP_W
                          MAYA_GLM_KV_INT8 MAYA_GLM_CPU_LANE MAYA_GLM_EXPERT_HELPER MAYA_GLM_SPLIT
                          MAYA_GLM_MTP_DECODE MAYA_GLM_RAM_HEADROOM_GB MAYA_GLM_P2P MAYA_BENCH_LOCK_OK
                          CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES"}
# names that mean this is not a production run: memory tiers pinned by hand, and any instrumentation.
ARTIFICIAL=${ARTIFICIAL:-"MAYA_GLM_POOL_GB MAYA_GLM_VRAM_GB MAYA_GLM_RAM_GB MAYA_GLM_KDA_FP GLM_CB_DIR
                          MAYA_GLM_DET_TRACE MAYA_GLM_WARM_SUM LD_PRELOAD PROBE_PROV"}
log() { echo "@@[$(date +%H:%M:%S)] $*"; }
export MAYA_BENCH_LOCK_OK=1
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EXEV=$HERE/khv-exe-verify.py
[ -r "$EXEV" ] || { log "this harness directory is incomplete: $EXEV is not there, and without it no stage's engine"
                    log "can be identified, which is the one thing every stage here has to be able to say"; exit 2; }

RESULTS=""
note() { RESULTS="$RESULTS $1=$2"; }
EXES=""
note_exe() { EXES="$EXES $1=$2"; }

# The prime answered, and its answers are thrown away: what is kept is the record of the start that produced them.
# Collected here, at the one place every way out passes through, rather than in the prime's own block - a prime that
# stops the run (its engine unidentifiable, its answers wrong) must not lose the evidence that it did.
collect_prime() {
  [ -e "$G/stage-prime.log" ] || return 0
  mkdir -p "$G/prime"
  mv -f "$G/stage-prime.log" "$G/prime/stage.log" 2>/dev/null
  for pair in "engine-logs/prime.log:engine.log" "engine-identity/prime.json:identity.json" \
              "engine-identity/prime.txt:identity.txt" "telemetry/prime.csv:telemetry.csv"; do
    [ -e "$G/${pair%%:*}" ] && mv -f "$G/${pair%%:*}" "$G/prime/${pair##*:}" 2>/dev/null
  done
  [ -d "$G/prime-scratch" ] && mv -f "$G/prime-scratch" "$G/prime/discarded-answers" 2>/dev/null
  return 0
}

finish() {   # finish <rc> <where>: the verdict, the throughput and the placement into the manifest - on every way out
  collect_prime
  python3 - "$MAN" "$RESULTS" "$EXES" "$2" <<'PY' || log "manifest: $MAN not written"
import json, pathlib, statistics, sys
man, results, exes, where = sys.argv[1:5]
p = pathlib.Path(man)
try:
    doc = json.loads(p.read_text())
except (OSError, ValueError):
    doc = {"stages": []}
doc["verdict"] = dict(r.split("=", 1) for r in results.split())
doc["exe_gate"] = dict(r.split("=", 1) for r in exes.split())
doc["stopped_at"] = where
stages = [s for s in doc["stages"] if s.get("stage")]
primed = [s for s in stages if s.get("prime")]
run = [s for s in stages if not s.get("prime")]


def spread(vals):
    vals = sorted(v for v in vals if isinstance(v, (int, float)))
    if not vals:
        return None
    return [round(vals[0], 2), round(statistics.median(vals), 2), round(vals[-1], 2)]


dec = spread([t for s in run for t in s.get("decode_tps") or []])
pro = spread([t for s in run for t in s.get("prompt_tps") or []])
load = spread([s.get("load_s") for s in run])
doc["summary"] = {"starts": len(run), "primed": len(primed), "decode_tps_min_med_max": dec,
                  "prompt_tps_min_med_max": pro, "load_s_min_med_max": load}
p.write_text(json.dumps(doc, indent=1))          # the verdict is on disk before anything is said about it
print("@@prod-throughput decode t/s %s  prompt t/s %s  engine load s %s  (%d start(s), prime kept apart)" % (
    dec or "?", pro or "?", load or "?", len(run)))
# Placement across the starts that were compared: what the tiers actually took, not what they were capped at.
base = next((s for s in run if s.get("stage") == "capture"), None)
for s in run:
    if s.get("stage") in (None, "capture"):
        continue
    a, b = (base or {}).get("placement_facts"), s.get("placement_facts")
    if not a or not b:
        print("@@prod-placement %s: placement facts missing on one side (capture %s, this start %s)"
              % (s["stage"], "yes" if a else "no", "yes" if b else "no"))
    elif a != b:
        print("@@prod-placement %s differs from the capture: %s -> %s" % (s["stage"], a, b))
others = [s for s in run if s.get("stage") != "capture"]
if base is not None and len(others) > 1 and all(s.get("placement_facts") == base.get("placement_facts")
                                                for s in others):
    print("@@prod-placement all %d checked start(s) placed as the capture did: %s"
          % (len(others), base.get("placement_facts")))
PY
  echo "@@PROD-VERDICT$RESULTS"
  [ -n "$EXES" ] && echo "@@PROD-EXE-VERDICT$EXES"
  echo "@@PROD-DONE rc=$1 ($2) manifest: $MAN"
  exit "$1"
}

# An engine that is not this run's: a second engine on the card is inside the free VRAM the automatic tiers size
# themselves from, so its placement and this stage's answers would describe two processes at once.  Detection only -
# an engine belongs to whoever started it, and nothing here kills one.  It runs immediately before every stage's
# engine start, and it fails closed: a process table that cannot be read (rc 2) is not an empty table, and a stage
# that cannot show the model is free starts on an assumption instead of a measurement.
foreign_check() {   # foreign_check <stage>
  local out rc
  out=$(python3 "$EXEV" --foreign --proc "$PROC" --self-pid $$ 2>&1); rc=$?
  if [ "$rc" = 2 ]; then
    log "$1: $(printf '%s' "$out" | tr '\n' ' ')"
    finish 2 "engine detection unavailable before $1"
  fi
  [ "$rc" = 0 ] && return 0
  log "$1: $(printf '%s' "$out" | tr '\n' ' ')"
  log "not starting it: stop that run first - this stage would measure two engines at once.  Nothing here kills it."
  finish 2 "foreign engine before $1"
}

TMO=$(command -v timeout || command -v gtimeout || true)
guarded() { if [ -n "$TMO" ]; then "$TMO" "$PROD_STAGE_TIMEOUT" "$@"; else "$@"; fi; }

sampler() {   # sampler <file> <pid of the shell that owns the run>: samples until that shell is gone; on a box without
              # amdgpu sysfs nodes it writes the header and idles.  Watching the owner is what makes it end on its own:
              # a sampler killed from outside nowhere keeps a loop and an open file for hours (2026-12-14).
  echo "epoch,card,vram_used,gtt_used,gpu_busy" > "$1"
  echo "$BASHPID" > "$1.pid"
  while kill -0 "${2:-0}" 2>/dev/null; do
    for d in /sys/class/drm/card[0-9]*; do
      [ -r "$d/device/mem_info_vram_used" ] || continue
      printf "%s,%s,%s,%s,%s\n" "$(date +%s)" "$(basename "$d")" \
        "$(cat "$d/device/mem_info_vram_used" 2>/dev/null)" "$(cat "$d/device/mem_info_gtt_used" 2>/dev/null)" \
        "$(cat "$d/device/gpu_busy_percent" 2>/dev/null)" >> "$1"
    done
    sleep "${SAMPLE:-5}"
  done
}

# How the strict gate's one exit code splits into findings.  `report()` in tools/maya_golden.py prints the requests
# whose tokens differ as `DIFF`, everything the gate would not accept as `FAIL`, and what it could not certify as
# `unc`; a placement or a config finding makes the verdict DIFF exactly as a token difference does.  So "the engine
# answered differently" and "this was not the same run" arrive under one exit code, and a tier that moved would be
# reported as an arithmetic divergence unless the findings are sorted by what they are about.
classify() {   # classify <stage log file> -> "answers=N placement=N config=N coverage=N cannot-say=N kind=<word>"
  python3 - "$1" <<'PY'
import re, sys
txt = open(sys.argv[1], errors="replace").read()
fail = re.findall(r"^\s+FAIL\s+(.*)$", txt, re.M)
# The FAIL lines are named by what they are about: `answer <request>: differs from token N` for the tokens,
# `placement <device> <fact>: a -> b` for where the experts sit, `config env X` / `GPUs used` / `input N` for this not
# being the run it is compared against, `request N: ... never did` for a request nobody answered.
n_ans = len([x for x in fail if x.startswith("answer ")]) or len(re.findall(r"^\s+DIFF\s+", txt, re.M))
n_pl = len([x for x in fail if x.startswith("placement ")])
n_cfg = len([x for x in fail if x.startswith(("config ", "GPUs used", "input "))])
n_cov = len([x for x in fail if x.startswith("request ")])
n_unc = len(re.findall(r"^\s+unc\s+", txt, re.M))
# the pre-gate tool (GOLDEN=legacy) prints no FAIL/unc lines at all: `DIFF` per request, `skip` for a request it did
# not compare, and a `NOTHING compared` line when the saved set and this run share no request.
n_none = len(re.findall(r"NOTHING compared", txt))
# a stage that never reached a verdict (the engine died, the tool errored) has none of these lines at all: calling
# that "same" would be the one reading of a failed stage that is guaranteed wrong.
n_saved = len(re.findall(r"^\s*saved:", txt, re.M))
no_verdict = not re.search(r"STRICT|DIFF|PASS|FAIL|unc |NOTHING", txt)
# a start that wrote answers and compared none (the prime, the capture) is not a failed check: calling it "no-verdict"
# reads like an engine that could not answer, which is a different and much worse thing
kind = ("not-a-check" if no_verdict and n_saved else "no-verdict" if no_verdict else "answers" if n_ans
        else "placement" if n_pl else "config" if n_cfg
        else "coverage" if n_cov else "nothing" if n_none else "cannot-say" if n_unc else "same")
print("answers=%d placement=%d config=%d coverage=%d nothing=%d cannot-say=%d saved=%d kind=%s"
      % (n_ans, n_pl, n_cfg, n_cov, n_none, n_unc, n_saved, kind))
PY
}

RC=0

stage() {   # stage <name> <golden dir> <--capture|--check>; sets RC to the gate's code, or the bench's if it failed
  local name=$1 dir=$2 mode=$3
  local out=$G/stage-$name.log tel=$G/telemetry/$name.csv EXERC
  mkdir -p "$G/telemetry" "$G/engine-identity" "$G/engine-logs"
  foreign_check "$name"
  sampler "$tel" "$OWNER_PID" & local TEL=$!
  # backgrounded so the engine's identity can be read from `/proc/<pid>/exe` while it is alive; `wait` still reports
  # the gate's own exit code, not that of whatever prints or filters its output afterwards.
  # the prime's raw artifact goes under prime/ from the start, so the manifest's path to it survives the collection
  local tok=$G/tokens/$name; [ "$name" = prime ] && tok=$G/prime/tokens
  mkdir -p "$tok"
  # strict: the branch's golden tool starts the bench itself and keeps the token artifact where it is told to.  A
  # re-check asks for the strict gate by name: without it the tool compares answers only, which is the reading this
  # instrument exists to refuse.
  # legacy: the tree's own bench, with the tokens file named here, because the installed engine does not answer this
  # branch's GEN line; the tree's own gate then reads that file after the engine is gone (see the header).
  local strict_flag=""
  if [ "$GOLDEN" = legacy ]; then
    ( cd "$PROD_TREE" && guarded "$PYBIN" maya.py --config "$PCFG" --bench \
          --bench-tokens "$tok/bench-tokens.json" ) >"$out" 2>&1 &
  else
    [ "$mode" = --check ] && strict_flag=--strict
    ( cd "$PROD_TREE" && guarded "$PYBIN" tools/maya_golden.py --config "$PCFG" "$mode" $strict_flag \
          --dir "$dir" --layout "$LAY" --wait 10 --keep-tokens "$tok" ) >"$out" 2>&1 &
  fi
  local SP=$!
  # the settings this run declared, required of the process that answers (`--expect-env`) alongside the settings worth
  # writing down either way (`--env-record`): a launcher's line about what it enabled proves nothing about the engine.
  # ${arr[@]+...} because bash 3.2 calls an empty array unbound under `set -u`.
  local -a EVCHK=()
  [ -s "${EXPECTED_ENV:-}" ] && EVCHK=(--expect-env "$(tr '\n' ' ' < "$EXPECTED_ENV")")
  python3 "$EXEV" --proc "$PROC" --arm prod --config "$PCFG" --tree "$PROD_TREE" --stage-pid "$SP" \
      --expected-sha "$EXPECT_PROD_SHA" --tries "${EXEV_TRIES:-120}" --delay "${EXEV_DELAY:-1}" \
      ${EVCHK[@]+"${EVCHK[@]}"} --env-record "$ENV_RECORD" \
      --out "$G/engine-identity/$name.json" >"$G/engine-identity/$name.txt" 2>&1 &
  local VP=$!
  wait "$SP"; RC=$?
  wait "$VP"; EXERC=$?            # 0 the declared binary ran, 1 a different one, 2 it cannot be said
  kill "$TEL" 2>/dev/null; wait "$TEL" 2>/dev/null; rm -f "$tel.pid"
  if [ "$GOLDEN" = legacy ] && [ "$RC" = 0 ]; then
    # the gate, on CPU, over the tokens file this very start wrote: its exit code is the stage's verdict (0 same,
    # 1 differs, 2 nothing compared), and its lines go into the same log so one file holds the whole stage.
    { echo "--- gate: tools/maya_golden.py $mode over $tok/bench-tokens.json"
      "$PYBIN" "$PROD_TREE/tools/maya_golden.py" --config "$PCFG" "$mode" --dir "$dir" --layout "$LAY" \
        --from-tokens "$tok/bench-tokens.json"; } >>"$out" 2>&1
    RC=$?
  fi
  log "$name rc=$RC ($(wc -l <"$out" | tr -d ' ') lines kept in ${out##*/})"
  sed 's/^/  /' "$G/engine-identity/$name.txt" 2>/dev/null | head -3
  local keep=4; [ "$RC" = 0 ] || keep=20
  grep -E "layout:|saved:|STRICT|DIFF|FAIL|unc |skip |NOTHING|no saved answers|rror|Traceback" "$out" | tail -"$keep"
  # the engine's own log first, then the manifest record: which expert state this start took is read out of that log,
  # and maya_bench keeps only the newest start's, so copying it after the record would record nothing (or, worse, the
  # stage before it).
  # one file per round (`<side>-r<N>.log`), so a run of several rounds leaves several: the start's own facts are in the
  # first, and all of them are kept, because `cp` refuses to merge sources into one name and silently losing the log
  # would mean losing the only record of where this start put its experts.
  local round1; round1=$(ls -1v "$PROD_TREE"/.bench-logs/*.log 2>/dev/null | head -1)
  if [ -n "$round1" ]; then
    cp -f "$round1" "$G/engine-logs/$name.log"
    mkdir -p "$G/engine-logs/$name.rounds" && cp -f "$PROD_TREE"/.bench-logs/*.log "$G/engine-logs/$name.rounds/"
  else
    log "no engine log to keep from $PROD_TREE"
  fi
  # The engine's own report of the settings it read (`glm settings from the environment`,
  # src/program/generate.cpp:4849): the kernel's environment says a name was passed, this line says the engine read it -
  # and where a run exists to have turned something off, a log without the line is not a run that can say it did.
  ENG_STATUS=$(python3 - "${EXPECTED_ENV:-}" "$G/engine-logs/$name.log" <<'PY'
import pathlib, sys
efile, log = sys.argv[1:3]
want = []
if efile and pathlib.Path(efile).exists():
    want = [tuple(x.strip().split("=", 1)) for x in pathlib.Path(efile).read_text().splitlines() if "=" in x]
if not want:
    print("off (no settings were declared for this run)")
    raise SystemExit
txt = pathlib.Path(log).read_text(errors="replace") if pathlib.Path(log).exists() else ""
lines = [l for l in txt.splitlines() if l.startswith("glm settings from the environment")]
if not lines:
    print("ABSENT the engine log holds no `glm settings from the environment` line, so what the engine read is not"
          " recorded: expected " + " ".join("%s=%s" % kv for kv in want))
    raise SystemExit
seen = {}
for item in lines[-1].split(":", 1)[1].split(","):
    k, _, v = item.strip().partition("=")
    if k:
        seen[k] = v
bad = []
for n, v in want:
    got = seen.get(n)
    if v == "(unset)":
        if got is not None:
            bad.append("%s=%s, expected unset" % (n, got))
    elif got != v:
        bad.append("%s=%s, expected %s" % (n, "(absent)" if got is None else got, v))
print(("OK " + " ".join("%s=%s" % (n, seen.get(n, "-")) for n, _ in want)) if not bad else "MISMATCH " + "; ".join(bad))
PY
)
  export ENG_STATUS
  local kind; kind=$(classify "$out")
  record_stage "$name" "$out" "$kind"
  note "$name" "$RC"
  note_exe "$name" "$EXERC"
  echo "@@prod-engine-env $name $ENG_STATUS"
  echo "@@prod-kind $name $kind"
  case $ENG_STATUS in
    OK*|off*) ;;
    *) log "$name: the settings the engine reported running with are not the settings this run declared -"
       log "  $ENG_STATUS"
       log "  the pairs are in ${EXPECTED_ENV:-nowhere}; the stage's log, tokens and engine log are in $G, and"
       log "  nothing later starts: a reference run whose engine did not run with the reference setting is not one."
       finish 2 "engine settings ($name)" ;;
  esac
  if [ "${EXERC:-2}" != 0 ]; then
    log "$name: the engine that ran is not the production binary, or does not carry the settings declared for it -"
    log "  $(sed -n 's/.*-> [A-Z]*: //p' "$G/engine-identity/$name.txt" 2>/dev/null | head -1)"
    log "  the stage's log, tokens and engine log are in $G; nothing later starts, because nothing later is comparable."
    finish "$EXERC" "engine identity ($name)"
  fi
}

record_stage() {   # record_stage <name> <stage log> <classification>
  GOLDEN=$GOLDEN python3 - "$MAN" "$1" "$RC" "$LAY" "$STATED_ENV" "$2" "$3" "$PROD_TREE" "$PROD_CFG" "$PCFG" \
      "$ARTIFICIAL" <<'PY'
import hashlib, json, os, pathlib, re, sys, time
man, stage, rc, lay, stated, out, kind, tree, live, copy, forbidden = sys.argv[1:12]
STATED = set(stated.split())
FORBIDDEN = set(forbidden.split())


def sha(*p):
    try:
        return hashlib.sha256(pathlib.Path(*p).read_bytes()).hexdigest()
    except OSError:
        return ""


exe = os.path.realpath(pathlib.Path(tree) / "build-hip" / "maya")
rec = {"stage": stage, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "rc": int(rc), "tree": tree,
       "layout": lay, "exe": exe,
       "sha256": hashlib.sha256(pathlib.Path(exe).read_bytes()).hexdigest() if os.path.isfile(exe) else "",
       "config": copy, "config_sha256": sha(copy), "production_config": live,
       "production_config_sha256": sha(live), "classification": kind}
text = pathlib.Path(out).read_text(errors="replace")
rec["decode_tps"] = [float(x) for x in re.findall(r"decode\s+([0-9.]+)\s+tokens/s", text)]
rec["prompt_tps"] = [float(x) for x in re.findall(r"prompt\s+([0-9.]+)\s+tokens/s", text)]
m = re.search(r"loaded in (\d+(?:\.\d+)?) s", text)
rec["load_s"] = float(m.group(1)) if m else None
# what the engine ran with: this process's variables, with what the config names over them, values stated for the
# names this measurement turns on and digested for every other - so a config that carries a credential cannot put it
# in the manifest, and a variable nobody thought of still shows up as a difference.
try:
    cfg = json.loads(pathlib.Path(copy).read_text())
except (OSError, ValueError):
    cfg = {}
env = {k: v for k, v in os.environ.items() if k.startswith(("MAYA_", "HIP", "ROCR", "CUDA_", "IK2_"))}
env.update({k: str(v) for k, v in (cfg.get("env") or {}).items()})
rec["env"] = {k: (v if k in STATED else "#digest:" + hashlib.sha256(v.encode()).hexdigest()[:12])
              for k, v in sorted(env.items())}
rec["harness"] = {"maya.py": sha(tree, "maya.py"), "tools/maya_bench.py": sha(tree, "tools", "maya_bench.py"),
                  "tools/maya_golden.py": sha(tree, "tools", "maya_golden.py")}
# what the engine said it read (its own settings line, matched against what this run declared): the answer to "was the
# approximation actually off in the thing that answered", per stage, beside the identity record's process environment
rec["engine_settings"] = os.environ.get("ENG_STATUS", "")
try:
    rec["engine_identity"] = json.loads(pathlib.Path(man).parent.joinpath("engine-identity", stage + ".json").read_text())
except (OSError, ValueError):
    rec["engine_identity"] = {"verdict": "UNVERIFIED", "why": "no identity record was written for this stage"}
where = pathlib.Path(man).parent / ("prime/tokens" if stage == "prime" else f"tokens/{stage}")
kept = sorted(where.glob("*.json"))      # this branch's tokens-*.json, or the tree's own bench-tokens.json
rec["tokens"] = str(kept[-1]) if kept else ""
pl = []
if kept:
    try:
        doc_t = json.loads(kept[-1].read_text())
    except (OSError, ValueError):
        doc_t = {}
    for r in (doc_t.get("placement") or {}).get("this") or []:
        pl.append({d: {k: v for k, v in facts.items() if k in ("layers", "slots a layer", "pool slots",
                                                                "RAM-tier slots", "complete pool")}
                   for d, facts in (r.get("devices") or {}).items()})
rec["placement"] = pl
eng = pathlib.Path(man).parent / "engine-logs" / (stage + ".log")
rec["tier_state"] = rec["mem_avail_gb"] = None
# What this start says it did with the memory it was given: slots per tier, which cards, what context, which layers.
# The strict gate answers "was it the same run" from the run's own per-round placement records above; these facts, read
# out of the engine's own log, answer it for either instrument, which is why legacy mode records them too.  A fact
# this build's log does not print stays absent - it is not guessed from another build's wording.
facts = {}
if eng.exists():
    txt = eng.read_text(errors="replace")
    # `vram_slots=` contains `ram_slots=`, and the lookbehind has to be one character wide: in that substring only a
    # `v` stands in front of `ram_slots=`, so a two-character lookbehind still reads the VRAM tier's number as the RAM
    # tier's - which is how a start whose tiers were 3568 VRAM / 9853 RAM was recorded as 3568 and 3568 on 2026-12-15.
    for key, rx in (("vram_slots", r"vram_slots=(\S+)"), ("ram_slots", r"(?<!v)ram_slots=(\S+)"),
                    ("expert_slots", r"expert_slots=(\d+)"), ("context", r"\bctx=(\d+)"),
                    ("layers", r"\blayers=([\d,\-]+)"), ("kv", r"\bkv=(\S+)"), ("mtp", r"\bmtp=(\d+)"),
                    ("expert_pool_gb", r"expert pool ([\d.]+) GB"),
                    # what the start did with the tiers, not just how big they were: the count of experts the warmed
                    # ring holds, and the share of the MoE work the helper card took.  The second is the one that moved
                    # when Turbo was switched off on 2026-12-15 (106 451 experts over 40 347 routes with TOPK=4,
                    # 198 298 over 38 992 without), so a placement-only comparison would have missed it.
                    ("warmed_experts", r"tiers warm: (\d+) experts"),
                    ("helper_experts", r"helper: CUDA1 computed (\d+) experts in \d+ routes"),
                    ("helper_routes", r"helper: CUDA1 computed \d+ experts in (\d+) routes"),
                    ("slots_per_layer", r"(\d+)-\d+ slots/layer"),
                    ("prefill_staged", r"experts: staged (\d+)"),
                    ("ram_tier_gb", r"RAM tier ([\d.]+) GB pinned")):
        m = re.search(rx, txt)
        if m:
            facts[key] = m.group(1)
    devs = sorted(set(re.findall(r"VRAM dev=(\d+)", txt)))
    if devs:
        facts["vram_devices"] = devs
    # the state the start warmed its tiers to, not what one prompt chunk happened to stage
    m = re.search(r"tiers warm: (\d+) experts", txt) or re.search(r"experts: staged (\d+)", txt)
    rec["tier_state"] = int(m.group(1)) if m else None
    m = re.search(r"MemAvailable\s+([\d.]+)\s*GB", txt)
    rec["mem_avail_gb"] = float(m.group(1)) if m else None
rec["placement_facts"] = facts
rec["instrument"] = os.environ.get("GOLDEN", "strict")   # which gate decided this stage's verdict
rec["prime"] = stage == "prime"
# A run that was supposed to be uninstrumented and unpinneable: stated here as well as refused up front, so the
# manifest cannot quietly describe a diagnostic start as a production one.
rec["forbidden_env_present"] = sorted(n for n in FORBIDDEN if n in os.environ or n in (cfg.get("env") or {}))
try:
    doc = json.loads(pathlib.Path(man).read_text())
except (OSError, ValueError):
    doc = {"layout": lay, "stages": []}
doc["stages"] = [s for s in doc.get("stages", []) if s.get("stage") != stage] + [rec]
pathlib.Path(man).write_text(json.dumps(doc, indent=1))
PY
  [ $? = 0 ] || log "manifest: $MAN not written for $1 (the run itself is unaffected)"
}

# the number of requests the capture answered, read out of the artifact it wrote - a line on the transcript is
# something a quieter tool need not print, and this file is what every later --check reads.
saved_answers() {
  local f
  f=$(find "$G" -maxdepth 1 -name "*$LAY.json" -print -quit 2>/dev/null)
  [ -z "$f" ] && return 0
  python3 -c '
import json, sys
sets = json.load(open(sys.argv[1])).get("sets") or []
print(len((sets[-1] if sets else {}).get("answers") or {}))
' "$f" 2>/dev/null
}

# ---------------------------------------------------------------- preflight: refuse to start anything unfit, first
case "${MAYA_GLM_P2P:-0}" in
  0|"") ;;
  *) log "MAYA_GLM_P2P=${MAYA_GLM_P2P} in the environment: this run measures production with the peer hop off"
     log "(docs/upstream-drafts/H1-peer-hop-silent-corruption.md).  Unset it or set it to 0."; exit 2 ;;
esac
hits=$(for n in $ARTIFICIAL; do [ -n "${!n:-}" ] && printf ' %s=%s' "$n" "${!n}"; done)
if [ -n "$hits" ]; then
  log "refusing to start: this run measures the production engine, and the caller's environment carries"
  log "  $hits"
  log "A pinned expert tier is a different machine (that is what khv-golden-pinned.sh exists to pin), and an"
  log "instrumented start is not the binary users run.  Unset them and rerun."
  exit 2
fi
# A reference run says which setting it changes, in one place, before anything starts.  The names it will not take this
# way are the ones that would make the run something other than the production engine: a pinned tier, an
# instrumented build, the peer hop (declared above, so it is stated once), or a credential.
for pair in $SET_ENV; do
  name=${pair%%=*}
  case $pair in
    *=?*) ;;
    *) log "SET_ENV entry '$pair' has no value: write it as NAME=value (NAME=(unset) is not a thing here - a setting"
       log "this run does not name is simply whatever the engine's default is, and that is recorded, not changed)"; exit 2 ;;
  esac
  case " $ARTIFICIAL " in
    *" $name "*) log "SET_ENV would set $name: that is a pinned tier or an instrumented engine, which this run refuses"
                 log "in the caller's environment too.  A reference run differs from production in its approximation,"
                 log "not in its memory layout."; exit 2 ;;
  esac
  [ "$name" != MAYA_GLM_P2P ] || { log "SET_ENV must not set MAYA_GLM_P2P: this run states the peer hop off itself,"
                                    log "once, in the same place every time."; exit 2; }
  # matched lowercased: `MAYA_API_KEY` is the name that is actually on a production rig, and a guard that only looks
  # for `Key` is a guard that never fires where it was written to fire
  lc=$(printf %s "$name" | tr '[:upper:]' '[:lower:]')
  case $lc in
    *key*|*token*|*secret*|*passw*|*credential*)
      log "SET_ENV would set $name, which names like a credential: a measurement does not write credentials into an"
      log "evidence directory, and a rule about which names look like one is the thing that fails."; exit 2 ;;
  esac
done
if [ -e "$G" ] && [ -n "$(ls -A "$G" 2>/dev/null)" ]; then
  log "refusing to capture into $G: it is not empty, and a saved set a second run joins makes 'the capture' name two"
  log "runs at once.  Give G=<fresh dir>, or remove it."
  exit 2
fi
mkdir -p "$G" || { log "cannot create $G"; exit 2; }
G=$(cd "$G" && pwd)
MAN=$G/prod-manifest.json
PCFG=$G/prod-config.json
PYBIN=${PY:-$PROD_TREE/.venv/bin/python3}
[ -x "$PYBIN" ] || PYBIN=$(command -v python3)
[ -n "$PYBIN" ] || { log "no python to run the harness with (PY=<interpreter>)"; exit 2; }

# The production binary and the live configuration, resolved once, before any engine is paid for.  Every refusal here
# is a claim this run would otherwise have made without being able to back it up.
if ! python3 - "$PROD_TREE" "$PROD_CFG" "$PCFG" "$G/production-config.snapshot.json" "$G/prod-resolved.json" \
                "$EXPECT_PROD_SHA" "$ARTIFICIAL" "$DEV_CWD" "$DEV_PATH" "$SET_ENV" "$G/prod-expected-env.txt" <<'PY'
import hashlib, json, os, pathlib, sys
tree, live, copy, snap, resolved, expect, forbidden, dev_cwd, dev_path, set_env, expected_env = sys.argv[1:12]
FORBIDDEN = set(forbidden.split())
# the declared changes to the copy, and the pairs the engine process will be required to carry (the peer hop first,
# because this run states it off for every stage)
sets = [tuple(p.split("=", 1)) for p in set_env.split() if "=" in p]
EXPECT_PAIRS = [("MAYA_GLM_P2P", "0")] + sets
TIER = {"MAYA_GLM_POOL_GB", "MAYA_GLM_VRAM_GB", "MAYA_GLM_RAM_GB"}
def die(*lines):
    for x in lines:
        print("@@prod-refuse " + x)
    sys.exit(2)
try:
    cfg = json.loads(pathlib.Path(live).read_text())
except (OSError, ValueError) as e:
    die("the live production config " + live + " cannot be read as JSON: " + str(e))
env = cfg.get("env") or {}
# 1. no hand-set tiers, no instrumentation: not in the config, and not added by the caller (checked in bash too).
bad = sorted(n for n in FORBIDDEN if n in env)
if bad:
    die("the live config " + live + " sets " + ", ".join(bad) +
        ": that is a pinned or instrumented engine, not the production one this run is supposed to measure."
        "  Point PROD_CFG at the config production actually runs.",
        "  (If production really does run that way, say so and this run is the wrong experiment: pinned tiers"
        " belong to khv-golden-pinned.sh.)")
# 2. the identity of the binary: maya.py execs the tree's build symlink (maya.py:1327), not the config's `exe`, so the
#    two have to be proved the same *build* - by digest, not by path: the 2026-12-14 trap was a different binary
#    answering under a familiar name, and two paths to one file are nothing to be afraid of.
def digest(path):
    try:
        return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
    except OSError:
        return ""


exe_tree = os.path.realpath(pathlib.Path(tree) / "build-hip" / "maya")
if not os.path.isfile(exe_tree):
    die("no production binary at " + str(pathlib.Path(tree) / "build-hip/maya") + " (PROD_TREE=<installed tree>)")
sha = digest(exe_tree)
exe_cfg = os.path.realpath(cfg["exe"]) if cfg.get("exe") else ""
exe_cfg_sha = digest(exe_cfg) if exe_cfg else ""
if exe_cfg and not exe_cfg_sha:
    die("the config names exe=" + str(cfg["exe"]) + ", which is not a readable file: the run cannot say what the"
        " installer believes answers, and that belief is the thing a report is read for.")
if exe_cfg and exe_cfg_sha != sha:
    die("the config names exe=" + exe_cfg + " (" + exe_cfg_sha[:16] + ") and " + tree + "/build-hip/maya is " +
        exe_tree + " (" + sha[:16] + "): two different builds, and maya.py execs the tree's, so an answer from this"
        " run would belong to a binary the configuration does not describe - which is what 2026-12-14 was.",
        "  Either make the tree hold the binary production names, or state which of the two this run is measuring.")
if not expect:
    die("EXPECT_PROD_SHA is empty: a production validation that cannot name the binary it ran is a measurement of"
        " whatever happened to be installed.  sha256sum " + exe_tree + " and pass it in.")
if expect != sha:
    die("the production binary is " + sha + " and this run was told to expect " + expect + ".",
        "  Either the rig changed since that digest was taken or the digest is wrong; both make the verdict useless.")
# 3. the settings a production run has to keep, stated by value so a change is visible in the record: Turbo, the peer
#    hop, the split, the draft layer, the RAM headroom the automatic tiers read, and the three ways a start can be
#    pointed at different cards.  Every other name the config sets is recorded as a digest, never as a value - a live
#    installed config can carry a credential, and a rule about which names *look* like one is the thing that fails.
NAMED = {"MAYA_GLM_RESIDENT_TOPK", "MAYA_GLM_RESIDENT_SKIP_W", "MAYA_GLM_ROUTE_AFFINITY", "MAYA_GLM_TRUNK_KEEP",
         "MAYA_GLM_DISK_SKIP_FROM", "MAYA_GLM_DISK_SKIP_W", "MAYA_GLM_MISS_SKIP_W", "MAYA_GLM_KV_INT8",
         "MAYA_GLM_CPU_LANE", "MAYA_GLM_EXPERT_HELPER", "MAYA_GLM_SPLIT", "MAYA_GLM_MTP_DECODE",
         "MAYA_GLM_RAM_HEADROOM_GB", "MAYA_GLM_P2P",
         "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"}
# a name this run changes is recorded by value, not digested: "the reference ran with Turbo off" has to be readable
NAMED |= {n for n, _ in sets}
missing = [k for k in ("MAYA_GLM_RESIDENT_TOPK", "MAYA_GLM_SPLIT") if k not in env]
resolved_doc = {"production_config": live, "production_config_sha256": digest(live), "tree": tree,
                "exe": exe_tree, "sha256": sha, "config_exe": exe_cfg, "config_exe_sha256": exe_cfg_sha,
                "context": cfg.get("context") or (cfg.get("installer") or {}).get("as_set_up", {}).get("context")
                           or next((a for a, b in zip(cfg.get("args") or [], (cfg.get("args") or [])[1:])
                                    if a in ("--max-context", "--context")), None),
                "gpu": cfg.get("gpu"), "args": cfg.get("args"),
    "env": {k: (v if k in NAMED else "#digest:" + hashlib.sha256(str(v).encode()).hexdigest()[:12])
            for k, v in sorted(env.items())},
    "sampling": cfg.get("sampling"), "tiers_set_in_config": sorted(set(env) & TIER)}
print("@@prod-binary %s (%s)" % (exe_tree, sha[:16]))
print("@@prod-config %s (%s) context=%s gpu=%s" % (live, resolved_doc["production_config_sha256"][:16],
                                                   resolved_doc["context"], resolved_doc["gpu"]))
print("@@prod-turbo " + " ".join("%s=%s" % (k, resolved_doc["env"].get(k, "(unset)"))
                                 for k in ("MAYA_GLM_RESIDENT_TOPK", "MAYA_GLM_RESIDENT_SKIP_W",
                                           "MAYA_GLM_ROUTE_AFFINITY")))
# What those values mean, from the code - and what does not prove them.  This script's own words are not evidence of
# what a process ran with; the engine's environment (read off the kernel) and the engine's own settings line are, and
# both are required of every stage below.
print("@@prod-turbo reading of it: RESIDENT_TOPK/RESIDENT_SKIP_W are read once at load and reach the kernel through"
      " resident_ok (src/kernels/cuda/glm_fast.cu:8287-8297), passed as (il != mtp_il_) at the route call site"
      " (src/core/glm_fast_path.cu:7909) and defaulted true (include/maya/kernels/glm_fast.hpp:459); a route drops no"
      " expert unless one of them is > 0 (src/kernels/cuda/glm_fast.cu:4990), so TOPK=0 with SKIP_W unset is Turbo off."
      " Proof is per stage: @@engine-env (/proc/<pid>/environ) and @@prod-engine-env (the engine's own report line).")
print("@@prod-approx unchanged by this run, active or not as production has them: the int8 latent KV cache (--kv is"
      " absent from args, so the GLM default applies, src/program/generate.cpp:5167-5169 - each start's INFO line"
      " states kv=), the MTP draft, the CUDA1 expert helper (which experts run on which card follows placement), and"
      " the hipBLASLt tuning files in MAYA_HIPBLASLT_TUNING.  A non-Turbo reference turns Turbo off, not these.")
if missing:
    print("@@prod-note Turbo keys absent from the live config: " + ", ".join(missing) +
          " -> the engine's own defaults apply; stated, not assumed")
if resolved_doc["tiers_set_in_config"]:
    die("the live config sets the tiers " + ", ".join(resolved_doc["tiers_set_in_config"]) +
        ": this run keeps memory allocation automatic")
# 4. the copy the stages run on: byte-identical to the live config except MAYA_GLM_P2P, which is stated as 0 (the
#    engine's default when unset, src/core/glm_window.cu:98-102) so the capture carries it and a strict check reads it.
pathlib.Path(snap).write_bytes(pathlib.Path(live).read_bytes())
before = json.loads(pathlib.Path(live).read_text())
pairs = [tuple(p.split(">", 1)) for p in dev_path.split(";") if p.strip()]
for p in pairs:
    if len(p) != 2 or not p[0] or not p[1]:
        die("DEV_PATH entry '" + p[0] + "' is not `from>to`")


def sub(x, mapping):
    """The declared literal rewrite, applied wherever a string appears: production names its expert profile and its
    log by absolute path inside args, env and the vision block alike."""
    if isinstance(x, str):
        for a, b in mapping:
            x = x.replace(a, b)
        return x
    if isinstance(x, list):
        return [sub(v, mapping) for v in x]
    if isinstance(x, dict):
        return {k: sub(v, mapping) for k, v in x.items()}
    return x


c = sub(before, pairs)
if dev_cwd:
    c["cwd"] = dev_cwd
c.setdefault("env", {})["MAYA_GLM_P2P"] = "0"
live_env = dict(before.get("env") or {})
for n, v in sets:
    c.setdefault("env", {})[n] = v
pathlib.Path(copy).write_text(json.dumps(c, indent=1) + "\n")
after = json.loads(pathlib.Path(copy).read_text())
# Undo the declarations and require the live config back: that catches any change besides them, including one made by
# this script.  A diff of two transformed trees would not - it would agree with whatever the transform did.
undone = sub(after, [(b, a) for a, b in reversed(pairs)])
if dev_cwd:
    if "cwd" in before:
        undone["cwd"] = before["cwd"]
    else:
        undone.pop("cwd", None)
if "MAYA_GLM_P2P" in (before.get("env") or {}):
    undone["env"]["MAYA_GLM_P2P"] = before["env"]["MAYA_GLM_P2P"]
elif undone.get("env", {}).pop("MAYA_GLM_P2P", None) is None and not undone.get("env"):
    undone.pop("env", None)
for n, v in sets:
    if n in live_env:
        undone.setdefault("env", {})[n] = live_env[n]
    elif undone.get("env", {}).pop(n, None) is not None and not undone.get("env"):
        undone.pop("env", None)
if undone != before:
    keys = sorted({k for k in set(undone) | set(before) if undone.get(k) != before.get(k)})
    die("the copy of the production config differs from the live config in ways this run did not declare: "
        + ", ".join(str(k) for k in keys),
        "  declared: " + (", ".join(a + "->" + b for a, b in pairs) or "no path rewrites") +
        ", cwd=" + (dev_cwd or "unchanged") + ", MAYA_GLM_P2P=0")
def touched_by(prefix):
    """How many of the config's own strings the rewrite actually names: a deviation that touched nothing should say
    so, and a count that is the same for every pair is a counter that stopped looking at the pair."""
    return sum(1 for x in json.dumps(before).split('"') if prefix in x)


print("@@prod-deviation MAYA_GLM_P2P stated as 0 in %s (unset means off in the engine, src/core/glm_window.cu:98-102)"
      % copy)
if dev_cwd and before.get("cwd") != dev_cwd:
    print("@@prod-deviation cwd %s -> %s: what this start learns (expert profiles, route and draft choices) is written"
          " to the isolated tree, not into the tree production serves from" % (before.get("cwd"), dev_cwd))
for a, b in pairs:
    print("@@prod-deviation path %s -> %s in %d config string(s): the bytes read at start are the snapshot's, the"
          " writes stay out of production" % (a, b, touched_by(a)))
for n, v in sets:
    print("@@prod-deviation env %s: live=%s run=%s - a declared difference of this reference run, written in %s only;"
          " the live config is untouched" % (n, live_env.get(n, "(unset)"), v, copy))
print("@@prod-verified the copy reduces to the live config when the declared deviations are undone; live config"
      " snapshotted as %s" % snap)
pathlib.Path(expected_env).write_text("".join("%s=%s\n" % kv for kv in EXPECT_PAIRS))
print("@@prod-expect-env %s: %s (required of every stage's engine process and of its own settings line)"
      % (expected_env, " ".join("%s=%s" % kv for kv in EXPECT_PAIRS)))
resolved_doc["declared_deviations"] = {"MAYA_GLM_P2P": "0 (the engine's default when unset)",
                                       "cwd": {"live": before.get("cwd"), "run": dev_cwd or before.get("cwd")},
                                       "path_rewrites": [{"from": a, "to": b} for a, b in pairs],
                                       "env": {n: {"live": live_env.get(n), "run": v} for n, v in sets},
                                       "sampling": "greedy fixture temperature=0"}
resolved_doc["set_env"] = dict(sets)
resolved_doc["engine_settings_required"] = dict(EXPECT_PAIRS)
print("@@prod-sampling the saved-set fixture requests temperature=0 (tools/maya_bench.py:65); the live config asks for"
      " %s - greedy is a declared deviation, without which a difference could be the sampler"
      % (json.dumps(cfg.get("sampling") or {}),))
pathlib.Path(resolved).write_text(json.dumps(resolved_doc, indent=1) + "\n")
print("@@prod-resolved " + resolved)
PY
then
  log "the production configuration could not be resolved; nothing was started.  See the refusals above."
  finish 2 "production configuration preflight"
fi

# The tree's own harness has to have the capability this mode needs, because the tree's harness is what answers (that
# is what makes the run production's).  Dying on an unknown flag after the engine loaded would lose the raw token
# artifact, which is the one thing an unreproducible answer is read from.
case $GOLDEN in
  strict) need=(--strict --keep-tokens); want="$PROD_TREE/tools/maya_golden.py"
          hint="copy this branch's harness file into the tree first (harness only: maya.py never imports it, so the \
serving engine is unaffected)" ;;
  legacy) need=(--from-tokens --check); want="$PROD_TREE/tools/maya_golden.py"
          hint="this tree's golden tool predates --from-tokens: the tokens file is the only way to gate a run whose \
engine protocol this driver must not change" ;;
  *) log "GOLDEN=$GOLDEN: the gate is either strict (this branch's tools/maya_golden.py) or legacy (the tree's own)"
     exit 2 ;;
esac
for flag in "${need[@]}"; do
  grep -q -- "$flag" "$want" || { log "$want has no $flag: $hint"; exit 2; }
done
if [ "$GOLDEN" = legacy ]; then
  grep -q -- "--bench-tokens" "$PROD_TREE/tools/maya_bench.py" || {
    log "$PROD_TREE/tools/maya_bench.py writes no --bench-tokens file: legacy mode compares the tokens one run wrote,"
    log "and without that file there is nothing to compare but a transcript"; exit 2; }
fi
# --bench cuts its 2K / 8K prompts and its warm-up out of the tree's own text (maya.py's bench_prompt_text: README.md,
# docs/*.md, bench/results/*.md).  A tree that has none of them sends the engine a request with no tokens, and the
# engine's answer - after a full 50 s load, with the process identity matching - is `ERR malformed GEN line`.  That
# cost two failed primes on 2026-12-15 (one per instrument) because an isolated harness tree was built from the .py
# files alone, so it is checked here, where it costs nothing.
TEXT_SRC=$(python3 - "$PROD_TREE" <<'PY'
import pathlib, sys
root = pathlib.Path(sys.argv[1])
print(sum(1 for g in ("README.md", "docs/*.md", "bench/results/*.md") if any(root.glob(g))))
PY
)
[ "${TEXT_SRC:-0}" != 0 ] || {
  log "$PROD_TREE has no README.md, docs/*.md or bench/results/*.md: --bench would cut its prompts from nothing and"
  log "the engine would refuse every request (ERR malformed GEN line) after loading; copy them from the installed tree";
  exit 2; }
log "prompt text: $TEXT_SRC of README.md / docs/*.md / bench/results/*.md present in $PROD_TREE (--bench's fixture)"
# PREFLIGHT=1 rehearses everything above - the binary, the configuration, the deviations, the tree - and starts no
# engine.  A production stage costs ten minutes of loading, so the checks that cost nothing are run first, on purpose.
EXPECTED_ENV=$G/prod-expected-env.txt
if [ "${PREFLIGHT:-0}" = 1 ]; then
  echo "@@prod-preflight OK: $PROD_TREE/build-hip/maya answered to no engine here, gated by the $GOLDEN instrument;"
  echo "@@prod-preflight   the resolved configuration is in $G/prod-resolved.json, the copy the stages would run on"
  echo "@@prod-preflight   is $PCFG"
  exit 0
fi

# ---------------------------------------------------------------- the run
SCRATCH=$G/prime-scratch
if [ "$PRIME" = 1 ]; then
  log "priming: one discarded start before the capture (its evidence is kept in \$G/prime and analysed apart)"
  stage prime "$SCRATCH" --capture
  PRIMED_RC=$RC
  if [ "$PRIMED_RC" != 0 ]; then
    log "priming failed (rc=$PRIMED_RC): the capture would fail the same way, so nothing else starts."
    log "  the prime's evidence is collected in $G/prime - a first start that cannot answer is a finding by itself."
    finish "$PRIMED_RC" "prime"
  fi
  collect_prime
  log "priming discarded: the capture below is this box's second start"
fi

log "capture: production binary, live configuration, $GOLDEN gate, fresh evidence dir $G"
stage capture "$G" --capture
if [ "$RC" != 0 ]; then
  log "no capture (rc=$RC): there is nothing to check a later start against"
  finish "$RC" "capture"
fi
SAVED=$(saved_answers)
if [ "${SAVED:-0}" != "$FIXED" ]; then
  log "the capture answered ${SAVED:-no} request(s) and this fixture is $FIXED.  A strict check over four saved"
  log "answers calls that four of four, so no check starts: equal answers over a subset say nothing about the"
  log "requests that were never asked.  $G holds whatever was saved."
  finish 2 "capture answered ${SAVED:-none}"
fi

WORST=0
for i in $(seq 1 "$CHECKS"); do
  log "check $i/$CHECKS: production start $((i + 2)) against the capture, $GOLDEN gate, nothing declared"
  # the gate decides whether this start was the same run; the driver decides whether it goes on (below, on the code)
  stage "AA$i" "$G" --check
  [ "$RC" = 0 ] && continue
  WORST=$RC
  KIND=$(classify "$G/stage-AA$i.log")
  log "check $i did not pass (rc=$RC: 1 = the gate sees a difference, 2 = it cannot say) -"
  log "  $(grep -E 'STRICT|FAIL|unc |  DIFF|NOTHING' "$G/stage-AA$i.log" | head -3 | tr '\n' ' ')"
  log "  $KIND"
  log "stopping here as required: a second start after a difference measures a box that has already diverged.  A"
  log "  kind other than 'answers' means the run differed in something besides its tokens, so nothing was shown to"
  log "  diverge arithmetically."
  finish "$RC" "check $i (${KIND##*kind=})"
done

log "$CHECKS of $CHECKS $GOLDEN checks reproduced the capture; manifest: $MAN" \
    "$(wc -c <"$MAN" 2>/dev/null | tr -d ' ') bytes"
finish 0 "$CHECKS $GOLDEN production checks"
