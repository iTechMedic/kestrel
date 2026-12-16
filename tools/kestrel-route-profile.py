#!/usr/bin/env python3
"""Select, inspect and roll back the GLM expert-route profile of a Kestrel config.

    tools/kestrel-route-profile.py show    --config ~/kestrel/maya-maya-s24-hip.json
    tools/kestrel-route-profile.py set     --config PATH --profile quality [--dry-run]
    tools/kestrel-route-profile.py check   --config PATH --profile quality
    tools/kestrel-route-profile.py rollback --config PATH [--list | --to NAME]

Two profiles.  Each pins the whole route-approximation family: the rank cap (`MAYA_GLM_RESIDENT_TOPK`) plus
seven settings the engine also answers differently for — every one read once at load, every one off by default
(`src/kernels/cuda/glm_fast.cu:8275-8297`, `src/core/glm_fast_path.cu:2541-2558`,
`src/core/glm_fast_path.cu:8143-8148`, `src/core/glm_fast_state.hpp:1177-1185`):

    MAYA_GLM_RESIDENT_TOPK     run only the k heaviest routed experts, wherever they live   0: all run
    MAYA_GLM_RESIDENT_SKIP_W   drop every routed expert under this weight share             0: none
    MAYA_GLM_MISS_SKIP_W       ... the ones VRAM does not hold only (changes the answers)   0: none
    MAYA_GLM_MISS_SKIP_FROM    ... that skip only from this layer on                        inert while W is 0
    MAYA_GLM_DISK_SKIP_FROM    leave disk-only experts at route rank >= n out               8 (the route width)
    MAYA_GLM_DISK_SKIP_W       ... or disk-only experts under this weight share             0: none
    MAYA_GLM_ROUTE_AFFINITY    bias the selection toward the experts VRAM holds             0: off
    MAYA_GLM_DEFER_CPU         the CPU lane's experts join after the next layer's mixer     0: off

  quality  the whole family off: RESIDENT_TOPK=0 pinned, the other seven cleared.  Default.  Accuracy is what it
           is for: every route approximation at its engine default is what the number below was measured on.
           Measured on 140 scored items (corpus `scored-1`, ABBA, greedy, binary c4834081b95a2459).  Two honest
           readings of the same run: pooled over each arm's two starts (an item counts once the arm's repeats
           agree), Quality 127/140 = 90.7 % against Turbo 110/140 = 78.6 %, McNemar b=19 c=2, p=0.0002; between
           single starts picked at the same load state (both warming their expert tiers warm), 90.7 % against
           85.0 %, b=2 c=10, p=0.0386 (tools/hardware-validation/khv-scored-state-match.py).  The pooled pair put
           one Turbo start on a cold page cache, so quote the state-matched number as the effect and the pooled
           one as the worst case (75.0 % with every truncation counted as a failure).  Decode 42.8 tok/s.
  turbo    RESIDENT_TOPK=4 with the other seven cleared — exactly the measured state.  48.3 tok/s (+12.9 %) for
           85.0 % at equal state, 78.6 % pooled.  Speed bought with accuracy; the Models page says so when it
           offers it.

Repeatability is not a property of either profile.  Two starts whose expert-tier counters matched were
byte-identical (140/140 and 12/12); every pair whose counters differed diverged, and that includes a
Quality-versus-Quality pair at 18/40 (tools/hardware-validation/khv-state-audit.py).  The counters are counts per
tier, not expert identities, so this is an association, not a cause: greedy output is repeatable within a start, not
across starts, at either profile.

The Models page's Turbo switch (`serve/models.py:TURBO_ENV`) is a third state, deliberately left uncertifiable
here: it sets `MAYA_GLM_MISS_SKIP_W=0.16` and `MAYA_GLM_MISS_SKIP_FROM=23` together with `RESIDENT_TOPK=4`.  Every
accuracy number quoted above moved `RESIDENT_TOPK` alone, so the page's trio is neither of the profiles measured
here — and `check` refuses either verdict while a skip, an affinity or a deferral is switched on anywhere: config
env, installer snapshot, or the process environment a shell start reads.  Certifying `RESIDENT_TOPK=0` as Quality
while `MAYA_GLM_MISS_SKIP_W=0.16` leaves light experts out of every answer would certify a machine nobody
benchmarked.  Writing the page's exact trio stays the page's own job, and it stays unbenchmarked.

`set` writes the value in two places on purpose: the live `env` map the engine is started with, and
`installer.as_set_up.env`, which is what the Models page's Reset restores.  A profile that only moved the live
map would be undone by an unrelated Reset on the page, which is exactly the silent re-enable this tool exists to
prevent.  Anything exported in the process environment still beats the config file, and `show` reports that too.

Every write keeps a timestamped backup beside the config (`.bak-route-*`, the five newest), writes through a
temporary file in the same directory, and refuses a file that does not parse as a Kestrel config first.

`check` certifies the **file**, not the moment: a value that only the process environment carries is one start,
not a configured machine, and the config itself must pin the requested profile before persistence is certified.
`show` is what reports what a server-launched or shell-started engine would use right now, export included.
"""

import argparse
import datetime
import json
import os
import re
import shutil
import sys
from pathlib import Path

ENV_KEY = "MAYA_GLM_RESIDENT_TOPK"
# The same setting under its older names: `tools/maya_names.py:60-76` hands a config's env to the engine under all
# three, and `src/kernels/cuda/glm_fast.cu:8291-8295` reads MAYA_GLM_RESIDENT_TOPK once at load.  A stale
# STRATA_/KESTREL_ key in the config therefore really does switch the route, so `set` clears them and `check` refuses
# to certify a config that carries the setting under more than one name with different values.
def key_names(name):
    """Every name `tools/maya_names.py:export_env` hands the engine for a setting, MAYA_ first (the name the
    engine's resolution reads first): a config can switch a route setting under an older name, and it obeys."""
    if not name.startswith("MAYA_"):
        return (name,)
    return tuple(name.replace("MAYA_", p, 1) for p in ("MAYA_", "KESTREL_", "STRATA_"))


ENV_ALIASES = key_names(ENV_KEY)
BACKUP_GLOB = ".bak-route-*"
KEEP = 5
PROFILES = {
    "quality": {"RESIDENT_TOPK": "0", "label": "Quality (route family off)", "warning": ""},
    "turbo": {"RESIDENT_TOPK": "4", "label": "Turbo (resident route, rank cap only)",
              "warning": "measured accuracy 90.7 % -> 85.0 % on 140 scored items at equal load state (p=0.0386), "
                         "78.6 % pooled over both starts (p=0.0002), for +12.9 % decode — measured with "
                         "RESIDENT_TOPK alone: the Models page's Turbo adds MISS_SKIP_W=0.16/_FROM=23 and no "
                         "number quoted here covers that trio — and output is not repeatable across starts at "
                         "either profile"},
}
# The rest of the route-approximation family — every setting besides the profile key the engine answers
# differently for.  The `off` predicates are the engine's own defaults: glm_fast.cu:8275-8297 (RESIDENT_SKIP_W,
# ROUTE_AFFINITY), glm_fast_path.cu:2541-2558 with glm_fast_state.hpp:1177-1185 (the DISK and MISS skips;
# DISK_SKIP_FROM defaults to 8 — the route width — so >= 8 leaves nothing out), and glm_fast_path.cu:8148
# (DEFER_CPU).  A `_FROM` key pairs with its `_W`: the engine reaches a layer bar only through a weight bar, so
# one whose `_W` is off everywhere is reported as a note, never as a failure.
NUMERIC = re.compile(r"\s*[-+]?(?:\d+\.?\d*|\.\d+)")


def numeric(value):
    """What the engine's atof/atoi would read: the leading number, or 0 — off — for anything else."""
    m = NUMERIC.match(str(value))
    return float(m.group(0)) if m else 0.0


APPROX_KEYS = (
    {"key": "MAYA_GLM_RESIDENT_SKIP_W", "off": lambda v: v == 0.0,
     "says": "drops routed experts under this weight share, wherever they live"},
    {"key": "MAYA_GLM_MISS_SKIP_W", "off": lambda v: v == 0.0,
     "says": "leaves light experts VRAM does not hold out of the answer"},
    {"key": "MAYA_GLM_MISS_SKIP_FROM", "off": lambda v: v == 0.0, "needs": "MAYA_GLM_MISS_SKIP_W",
     "says": "narrows the light-miss skip to layers from here on"},
    {"key": "MAYA_GLM_DISK_SKIP_FROM", "off": lambda v: v >= 8.0,
     "says": "leaves disk-only experts at route rank 7 or below out of the answer"},
    {"key": "MAYA_GLM_DISK_SKIP_W", "off": lambda v: v == 0.0,
     "says": "leaves disk-only experts under this weight share out of the answer"},
    {"key": "MAYA_GLM_ROUTE_AFFINITY", "off": lambda v: v == 0.0,
     "says": "biases the route toward the experts VRAM holds"},
    {"key": "MAYA_GLM_DEFER_CPU", "off": lambda v: v == 0.0,
     "says": "adds the CPU lane's experts after the next layer's mixer"},
)


class ConfigError(Exception):
    pass


def read_config(path):
    path = Path(path).expanduser()
    if not path.is_file():
        raise ConfigError("%s is not a file" % path)
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as e:
        raise ConfigError("%s does not parse: %s" % (path, e))
    if not isinstance(cfg, dict):
        raise ConfigError("%s is a JSON %s, not a config object" % (path, type(cfg).__name__))
    if "env" in cfg and not isinstance(cfg["env"], dict):
        raise ConfigError("%s has an `env` that is not an object" % path)
    if not any(k in cfg for k in ("env", "model", "pack", "context", "installer")):
        raise ConfigError("%s has none of env/model/pack/context/installer: not a Kestrel config" % path)
    return path, cfg


def route_of(mapping, name=ENV_KEY):
    """(value, name) for a setting a mapping carries under any of its names, MAYA_ first; (None, None) if silent."""
    env = (mapping or {}).get("env") or {}
    for alias in key_names(name):
        if alias in env:
            return env[alias], alias
    return None, None


def alias_conflicts(mapping, name=ENV_KEY):
    """Names the mapping carries the setting under besides the one that wins, when they disagree with it."""
    env = (mapping or {}).get("env") or {}
    value, winner = route_of(mapping, name)
    return {alias: env[alias] for alias in key_names(name)
            if alias in env and alias != winner and env[alias] != value}


def drop_aliases(mapping, keep):
    """Remove the setting from every name but `keep`; returns the (name, value) pairs removed."""
    env = (mapping or {}).get("env") or {}
    gone = []
    for alias in key_names(keep):
        if alias in env and alias != keep:
            gone.append((alias, env.pop(alias)))
    return gone


def profile_of(value):
    for name, spec in PROFILES.items():
        if value == spec["RESIDENT_TOPK"]:
            return name
    return None


def any_on(cfg, snap_cfg, process_env, name):
    """True when a family setting holds an on value in at least one place an engine could start from."""
    spec = next(s for s in APPROX_KEYS if s["key"] == name)
    values = [route_of(cfg, name)[0], route_of(snap_cfg, name)[0],
              next((process_env[n] for n in key_names(name) if n in process_env), None)]
    return any(v is not None and not spec["off"](numeric(v)) for v in values)


def approximations(cfg, process_env=None):
    """Which route approximations besides the profile key an engine could start with, and from where — resolved
    through the same three places as the profile key: the config's env, the installer snapshot a Reset restores,
    and the process environment a shell start reads.  Returns (problems, notes): one problem per switched-on key
    naming every place that switched it, one note per layer bar whose weight bar is off everywhere — the engine
    never reaches it, so it cannot change an answer, but it is a loaded gun for whoever sets the W next."""
    process_env = os.environ if process_env is None else process_env
    snap_cfg = (cfg.get("installer") or {}).get("as_set_up")
    problems, notes = [], []
    for spec in APPROX_KEYS:
        name = spec["key"]
        live, live_name = route_of(cfg, name)
        snap, _snap_name = route_of(snap_cfg, name)
        proc = next((process_env[n] for n in key_names(name) if n in process_env), None)
        gate = spec.get("needs")
        if gate is not None and not any_on(cfg, snap_cfg, process_env, gate):
            if any(v is not None for v in (live, snap, proc)):
                notes.append("%s is set while %s is off everywhere: the engine never reaches the bar"
                             % (name, gate))
            continue
        where = []
        if live is not None and not spec["off"](numeric(live)):
            where.append("config %s=%s" % (live_name, live))
        if snap is not None and not spec["off"](numeric(snap)):
            where.append("the installer snapshot %s" % snap)
        if proc is not None and not spec["off"](numeric(proc)):
            where.append("the process environment %s" % proc)
        conflicts = alias_conflicts(cfg, name)
        if conflicts:
            where.append("named more than once with different values: %s"
                         % ", ".join("%s=%s" % (k, v) for k, v in sorted(conflicts.items())))
        if where:
            problems.append("%s (%s): %s" % (name, spec["says"], "; ".join(where)))
    return problems, notes


def drop_active_approximations(cfg):
    """Clear every switched-on approximation, with its stale aliases, from the live env and the installer
    snapshot: a profile is only what the whole route family is, so `set` cannot certify one it left a skip
    inside.  Settings that already hold the engine's off value, and everything outside the family, are kept
    exactly as they were."""
    gone = []
    for src, label in ((cfg, "config env"), ((cfg.get("installer") or {}).get("as_set_up"), "installer snapshot")):
        env = (src or {}).get("env")
        if not isinstance(env, dict):
            continue
        for spec in APPROX_KEYS:
            for name in key_names(spec["key"]):
                if name in env and not spec["off"](numeric(env[name])):
                    gone.append((name, env.pop(name), label))
    return gone


def effective(path, cfg, process_env=None):
    """What the engine would see, and every place that said something about it.

    Production starts the engine through `serve/server.py:child_env()` (serve/server.py:2934-2944), which copies
    `os.environ` and then overlays the config's `env` on top: **the config file wins over a shell export**, and
    `src/kernels/cuda/glm_fast.cu:8291-8295` reads it once at load.  An engine started straight from a shell
    (`run-*.sh` exec'ing the binary, or a diagnostic harness) reads the export instead.  Both are reported, because
    `export MAYA_GLM_RESIDENT_TOPK=0` next to a config that says 4 changes nothing in production, and that is the
    mistake this tool exists to prevent.
    """
    process_env = os.environ if process_env is None else process_env
    live, live_name = route_of(cfg)
    snap, snap_name = route_of((cfg.get("installer") or {}).get("as_set_up"))
    proc = next((process_env[name] for name in ENV_ALIASES if name in process_env), None)
    server = live if live is not None else proc
    approx, approx_notes = approximations(cfg, process_env)
    return {"process_env": proc, "config_env": live, "config_name": live_name,
            "installer_snapshot": snap, "installer_snapshot_name": snap_name,
            "server_effective": server, "direct_effective": proc if proc is not None else live,
            "effective": server, "profile": profile_of(server),
            "conflict": proc is not None and live is not None and proc != live,
            "aliases": alias_conflicts(cfg),
            "approx": approx,
            "approx_notes": approx_notes,
            "stale_snapshot": snap is not None and live is not None and snap != live,
            "config": str(path)}


def write_config(path, cfg):
    text = json.dumps(cfg, indent=2, ensure_ascii=False) + "\n"
    tmp = path.with_name(path.name + ".route-tmp")
    tmp.write_text(text, encoding="utf-8")
    shutil.copystat(path, tmp)
    os.replace(tmp, path)


def backups(path):
    return sorted(path.parent.glob(path.name + BACKUP_GLOB), reverse=True)


def prune(path):
    for old in backups(path)[KEEP:]:
        old.unlink()


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def diff_lines(before, after):
    a = json.dumps(before, indent=2, ensure_ascii=False, sort_keys=True).splitlines()
    b = json.dumps(after, indent=2, ensure_ascii=False, sort_keys=True).splitlines()
    import difflib
    return [l for l in difflib.unified_diff(a, b, "before", "after", lineterm="", n=1)]


def cmd_show(args):
    path, cfg = read_config(args.config)
    eff = effective(path, cfg)
    spec = PROFILES.get(eff["profile"] or "", {"label": "neither profile", "warning": ""})
    label = spec["label"] + (" — uncertifiable while an approximation is on, see below" if eff["approx"] else "")
    print("%s" % path)
    print("  profile             %s (%s)" % (eff["profile"] or "none of quality/turbo", label))
    if eff["config_env"] is None and eff["effective"] is not None:
        print("  persistence         not configured: the current value comes from the shell only")
    print("  %s" % ENV_KEY)
    print("    process environment %s" % (eff["process_env"] if eff["process_env"] is not None else "unset"))
    print("    config env          %s" % (eff["config_env"] if eff["config_env"] is not None else "unset (engine default)"))
    print("    installer snapshot  %s" % (eff["installer_snapshot"] if eff["installer_snapshot"] is not None else "unset"))
    print("  started by the server %s" % (eff["server_effective"] if eff["server_effective"] is not None
                                          else "engine default (0: no route)"))
    print("  started from a shell  %s" % (eff["direct_effective"] if eff["direct_effective"] is not None
                                          else "engine default (0: no route)"))
    if eff["config_name"] and eff["config_name"] != ENV_KEY:
        print("  WARNING: the config carries this under the older name %s; `set` writes the name the engine reads."
              % eff["config_name"])
    if eff["aliases"]:
        print("  WARNING: the config names the route more than once with different values: %s"
              % ", ".join("%s=%s" % (k, v) for k, v in sorted(eff["aliases"].items())))
    if eff["conflict"]:
        print("  WARNING: the config file (%s) wins over the shell export (%s) when the server starts the engine: the "
              "export does nothing until the config changes." % (eff["config_env"], eff["process_env"]))
    if eff["stale_snapshot"]:
        print("  NOTE: the installer snapshot (%s) differs from the live value: the Models page's Reset would restore "
              "it." % eff["installer_snapshot"])
    for line in eff["approx"]:
        print("  APPROXIMATION ON: %s" % line)
    for line in eff["approx_notes"]:
        print("  NOTE: %s" % line)
    if eff["profile"] == "turbo":
        print("  WARNING: Turbo is on: %s." % PROFILES["turbo"]["warning"])
    return 0


def cmd_set(args):
    path, cfg = read_config(args.config)
    spec = PROFILES[args.profile]
    value = spec["RESIDENT_TOPK"]
    after = json.loads(json.dumps(cfg))
    env = after.setdefault("env", {})
    if not isinstance(env, dict):
        raise ConfigError("%s has an `env` that is not an object" % path)
    env[ENV_KEY] = value
    cleared = drop_aliases(after, ENV_KEY)
    inst = after.setdefault("installer", {})
    snap = inst.setdefault("as_set_up", {})
    snap.setdefault("env", {})[ENV_KEY] = value
    snap_cleared = drop_aliases(snap, ENV_KEY)
    approx_cleared = drop_active_approximations(after)
    was, was_name = route_of(cfg)
    moved_live = was != value or was_name != ENV_KEY
    snap_was, snap_was_name = route_of((cfg.get("installer") or {}).get("as_set_up"))
    moved_snap = snap_was != value or snap_was_name != ENV_KEY
    if args.dry_run:
        print("dry run for %s -> profile %s (%s)" % (path, args.profile, spec["label"]))
        for line in diff_lines(cfg, after):
            print(line)
        print("no file written")
        return 0
    if path.stat().st_size == 0:
        raise ConfigError("%s is empty: refusing to write over it" % path)
    # the stamp goes directly after the marker: a separator that is not a digit sorts the newest backup *last*, and
    # the pruning below would then delete exactly the one copy the operator needs.
    backup = path.with_name("%s.bak-route-%s" % (path.name, stamp()))
    shutil.copy2(path, backup)
    write_config(path, after)
    prune(path)
    back = effective(path, read_config(path)[1])
    print("profile %s (%s) set in %s" % (args.profile, spec["label"], path))
    print("  %s: %s -> %s%s" % (ENV_KEY, was if was is not None else "unset", value,
                                "" if moved_live else " (already set)"))
    for name, old in cleared:
        print("  removed %s (%s) from env: the engine reads the MAYA_ name, and a stale alias left behind keeps "
              "switching the route" % (name, old))
    for name, old in snap_cleared:
        print("  removed %s (%s) from the installer snapshot" % (name, old))
    for name, old, src in approx_cleared:
        print("  removed %s (%s) from the %s: the %s profile was measured without it, and the engine answers "
              "differently with it on" % (name, old, src, args.profile))
    if moved_snap:
        print("  installer.as_set_up.env.%s also set to %s, so the Models page's Reset restores this profile and not "
              "the previous one" % (ENV_KEY, value))
    print("  backup %s (rollback: %s rollback --config %s)" % (backup, Path(__file__).name, path))
    if back["conflict"]:
        print("  WARNING: %s is exported in the process environment as %s; the config wins for a server-launched "
              "engine, and the export wins for one started straight from a shell." % (ENV_KEY, back["process_env"]))
    if args.profile == "turbo":
        print("  WARNING: Turbo is on: %s." % spec["warning"])
    return 0


def cmd_check(args):
    """Certifies persistence, not the moment: every way a config fails to pin a profile in the file itself is
    reported, not just the first, so an operator fixing this should not have to run it four times to find out the
    Reset would undo it.  A value the process environment happens to carry is a start, not a configuration; `show`
    is the command for what the next engine would actually use."""
    path, cfg = read_config(args.config)
    eff = effective(path, cfg)
    want = PROFILES[args.profile]["RESIDENT_TOPK"]
    if eff["effective"] is None:
        print("CHECK FAIL %s: %s is set nowhere; the engine's built-in default decides, which is not a pinned "
              "profile" % (path, ENV_KEY))
        return 1
    problems = []
    if eff["config_env"] is None:
        problems.append("the config itself does not pin %s: the effective %s=%s comes from the shell environment "
                        "only, which is one start and not a configured machine — write it with `set`"
                        % (ENV_KEY, ENV_KEY, eff["effective"]))
    if eff["effective"] != want:
        problems.append("effective %s=%s, wanted %s (profile %s)" % (ENV_KEY, eff["effective"], want, args.profile))
    if eff["conflict"]:
        problems.append("the config says %s but the process environment exports %s: the config wins for the "
                        "server-launched engine, the export wins for a shell start"
                        % (eff["config_env"], eff["process_env"]))
    if eff["aliases"]:
        problems.append("the route is named more than once with different values: %s"
                        % ", ".join("%s=%s" % (k, v) for k, v in sorted(eff["aliases"].items())))
    if eff["config_name"] not in (None, ENV_KEY):
        problems.append("the value sits under the older name %s; write it as %s" % (eff["config_name"], ENV_KEY))
    if eff["direct_effective"] != want:
        problems.append("an engine started straight from this shell would use %s, not %s"
                        % (eff["direct_effective"], want))
    snap = eff["installer_snapshot"]
    if snap is not None and snap != want:
        problems.append("the installer snapshot still says %s; a Reset on the Models page would re-enable the "
                        "other profile" % snap)
    because = ("Quality scored 90.7 % with every route setting at its engine default, and this one is not"
               if args.profile == "quality" else
               "the Turbo numbers were measured with RESIDENT_TOPK alone; the Models page's trio adds the "
               "light-miss skip, and no measurement covers it")
    for line in eff["approx"]:
        problems.append("%s — %s" % (line, because))
    if problems:
        for line in problems:
            print("CHECK FAIL %s: %s" % (path, line))
        return 1
    print("CHECK OK %s: %s=%s (%s)" % (path, ENV_KEY, eff["effective"], args.profile))
    for line in eff["approx_notes"]:
        print("  note: %s" % line)
    return 0


def cmd_rollback(args):
    path, _cfg = read_config(args.config)
    found = backups(path)
    if args.list or not found:
        print("%s backups of %s:" % (len(found), path))
        for b in found:
            print("  %s" % b.name)
        if not found and not args.list:
            print("  none: nothing to roll back to")
        return 0
    chosen = path.with_name(args.to) if args.to else found[0]
    if not chosen.is_file() or not chosen.name.startswith(path.name + ".bak-route-"):
        raise ConfigError("%s is not one of this config's backups" % chosen)
    target, cfg = read_config(chosen)
    if args.dry_run:
        print("would restore %s over %s" % (chosen, path))
        for line in diff_lines(read_config(path)[1], cfg):
            print(line)
        return 0
    safety = path.with_name("%s.bak-route-%s.pre-rollback" % (path.name, stamp()))
    shutil.copy2(path, safety)
    write_config(path, cfg)
    prune(path)
    eff = effective(path, read_config(path)[1])
    print("rolled back %s from %s" % (path, chosen.name))
    print("  now: %s=%s (profile %s); the pre-rollback copy is %s"
          % (ENV_KEY, eff["effective"], eff["profile"] or "unrecognised", safety.name))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["show", "set", "check", "rollback"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--profile", choices=sorted(PROFILES), default="quality")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--list", action="store_true", help="rollback: list the backups instead of restoring one")
    ap.add_argument("--to", default="", help="rollback: restore this backup file")
    args = ap.parse_args(argv)
    try:
        return {"show": cmd_show, "set": cmd_set, "check": cmd_check, "rollback": cmd_rollback}[args.command](args)
    except ConfigError as e:
        print("ERROR %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
