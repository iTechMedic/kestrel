#!/usr/bin/env python3
"""DS4 helper-layout derivation on the machine that will run it.

CPU only: it reads sysfs and the HIP device order, imports maya.py's own helpers, re-derives the
helper budget exactly as write_config_ds4() does, and checks the numbers a setup on THIS host would
write against every constraint the engine's parser enforces (src/ds4/ds4_model.cu, helper_parse).
It starts no engine and touches no model file.

    python3 ds4-helper-check.py            # from the tree root, on Linux
"""
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import maya  # noqa: E402

# PCI id -> (arch, integrated): the parts this validation targets. Anything else is reported and skipped.
IDS = {"0x1586": ("gfx1151", True), "0x16d5": ("gfx1103", True), "0x7551": ("gfx1201", False),
       "0x744c": ("gfx1100", False), "0x7470": ("gfx1030", False)}


def enumerate_amd_gpus():
    """AMD GPUs in the order the driver lists them, as maya's check_pc dicts (vram/gtt in GiB)."""
    out = []
    # cardN only: connector nodes (card0-DP-1) carry the same device symlink and would duplicate every GPU
    for card in sorted(p for p in Path("/sys/class/drm").glob("card[0-9]*") if "-" not in p.name):
        dev = card / "device"
        vp, dp = dev / "vendor", dev / "device"
        if not (vp.exists() and dp.exists()):
            continue
        if vp.read_text().strip().lower() != "0x1002":
            continue
        did = dp.read_text().strip().lower()
        arch, integrated = IDS.get(did, ("unknown", False))
        vram = int((dev / "mem_info_vram_total").read_text()) / 2**30
        gtt = int((dev / "mem_info_gtt_total").read_text()) / 2**30
        name = ""
        p = Path(str(dev)) / "drm" / "product_name"
        if p.exists():
            name = p.read_text().strip()
        out.append({"arch": arch, "integrated": integrated, "vram_gb": vram, "gtt_gb": gtt,
                    "name": name or f"AMD {did}", "drm": card.name})
    return out


def hip_order():
    """HIP's own device order, if hipinfo is available (the order DS4_HELPER indexes into)."""
    for exe in ("/opt/rocm/bin/hipinfo", "/opt/rocm-10.1/bin/hipinfo", "hipinfo"):
        try:
            txt = subprocess.run([exe], capture_output=True, text=True, timeout=120).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        names = re.findall(r"^Device (\d+): (.+)$", txt, re.M)
        if names:
            return names
    return []


def derive(gpus):
    """The budget write_config_ds4() writes for this GPU list (maya.py:10334-10360)."""
    helper_idx = next(i for i, g in enumerate(gpus) if maya.hip_unified_memory(g))
    apu = gpus[helper_idx]
    apu_gb = maya.hy4_apu_gib([apu])
    ram_gb, _ = maya.mem_gb()
    if apu_gb <= 0:
        vram_gb = float(apu.get("vram_gb") or 0)
        if vram_gb > 0:
            apu_gb = max(vram_gb - maya.apu_margin_gb(max(ram_gb, vram_gb)), 0.0)
    warm = min(14, max(0, int(apu_gb // 8)))
    helper = min(1024, max(1, int(apu_gb) - warm))
    return helper_idx, apu_gb, ram_gb, helper, warm


def check():
    fails, notes = [], []
    gpus = enumerate_amd_gpus()
    print(f"AMD GPUs in driver order: {[(g['drm'], g['arch'], round(g['vram_gb'], 2), round(g['gtt_gb'], 1)) for g in gpus]}")
    if len(gpus) < 2:
        return ["need two AMD GPUs for a helper layout"], notes
    pc = {"backend": "hip", "gpus": gpus}
    if not maya.hip_helper_layout(pc):
        fails.append("hip_helper_layout() is false for this topology - the helper layout would not be written")
    helper_idx, apu_gb, ram_gb, helper, warm = derive(gpus)
    layer_devs = [i for i, g in enumerate(gpus) if not maya.hip_unified_memory(g)]
    print(f"APU at visible index {helper_idx}; layer devices {layer_devs}; "
          f"apu_gb={apu_gb:.1f} GiB, host RAM {ram_gb:.1f} GB")
    print(f"derived: MAYA_DS4_HELPER={helper_idx} MAYA_DS4_HELPER_GB={helper} MAYA_DS4_WARM_CAP_GB={warm}")

    # the engine's parser (ds4_model.cu helper_parse)
    if not (0 < float(helper) <= 1024.0):
        fails.append(f"DS4_HELPER_GB={helper} outside the engine's 0 < gb <= 1024")
    if str(helper) != str(int(helper)) or str(warm) != str(int(warm)):
        fails.append("budgets are not plain integers; the parser's strtod tail check would reject them")
    if float(warm) < 0:
        fails.append(f"DS4_WARM_CAP_GB={warm} negative")
    if not (0 <= helper_idx < len(gpus)):
        fails.append(f"DS4_HELPER={helper_idx} outside 0..{len(gpus) - 1}")
    if helper_idx in layer_devs:
        fails.append("DS4_HELPER names a layer device - the engine refuses that unless DS4_HELPER_SHARED=1")
    if (helper + warm) > int(apu_gb):
        fails.append(f"pool + warm ({helper}+{warm}) exceeds the APU budget int({apu_gb:.1f}) = {int(apu_gb)}")

    # the point of the margin: what is left for the OS and the page cache
    headroom = ram_gb - (helper + warm)
    print(f"headroom beside pool+warm: {headroom:.1f} GB "
          f"(maya's own rule keeps max(8 GB, 10 % of RAM) = {maya.apu_margin_gb(ram_gb):.1f} GB free on the APU)")
    if headroom < 4:
        fails.append(f"only {headroom:.1f} GB of host RAM left beside pool+warm - OOM risk at load")
    elif headroom < maya.apu_margin_gb(ram_gb):
        notes.append(f"pool+warm leaves {headroom:.1f} GB, under maya's {maya.apu_margin_gb(ram_gb):.1f} GB margin "
                     "(the margin is applied to apu_gb before the split, so this is the shared-memory accounting, "
                     "not a double count - worth a watched load)")

    order = hip_order()
    if order:
        print(f"HIP device order: {order}")
        hip_apu = [int(i) for i, n in order if re.search(r"80[4-6]\dS|Ryzen AI Max", n, re.I)]
        if hip_apu and hip_apu[0] != helper_idx:
            fails.append(f"derived helper index {helper_idx} is not HIP's unified device {hip_apu[0]}")
        # sysfs order and HIP order agree only if the derived index matches HIP's
        if hip_apu and gpus and len(gpus) == len(order):
            same = all(bool(maya.hip_unified_memory(g)) == bool(re.search(r"80[4-6]\dS|Ryzen AI Max", n, re.I))
                       for g, (_, n) in zip(gpus, order))
            if not same:
                notes.append("driver (sysfs) order and HIP enumeration order disagree - DS4_HELPER must index HIP's order; "
                             "compare before trusting a generated config")
    else:
        notes.append("hipinfo not found: the derived index was checked against driver order only")
    return fails, notes


if __name__ == "__main__":
    fails, notes = check()
    for n in notes:
        print(f"NOTE  {n}")
    for f in fails:
        print(f"FAIL  {f}")
    print("RESULT:", "FAIL" if fails else "PASS")
    sys.exit(1 if fails else 0)
