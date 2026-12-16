"""DeepSeek's Linux RAM budget, including reclaimable ZFS ARC and cgroup v2 limits.

Compile the engine's actual helpers with fixture-backed procfs reads, following the
other host-only DeepSeek tests. No ZFS installation, model or GPU is required.

    python -m unittest tools.test_ds4_ram_avail
"""
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


FIXTURE = r'''
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <unordered_map>

#include "ds4_prompt_mem.hpp"

std::unordered_map<std::string, std::string> files;
std::string read_file(const std::string& path) {
    const auto it = files.find(path);
    return it == files.end() ? std::string() : it->second;
}

HELPERS

constexpr uint64_t GiB = uint64_t{1} << 30;
int checks = 0;
void base(uint64_t available = 8) {
    files.clear();
    files["/proc/meminfo"] = "MemTotal: 67108864 kB\nMemFree: 1024 kB\nMemAvailable: " +
        std::to_string(available << 20) + " kB\n";
}
void arc(uint64_t size = 16, uint64_t floor = 2) {
    files["/proc/spl/kstat/zfs/arcstats"] = "13 1 0x01 0 0\nname type data\nhits 4 123\nsize 4 " +
        std::to_string(size * GiB) + "\nc_min 4 " + std::to_string(floor * GiB) + "\n";
}
void cgroup(const std::string& path, uint64_t limit, uint64_t current, uint64_t file = 0) {
    const std::string dir = "/sys/fs/cgroup" + path;
    files[dir + "/memory.max"] = std::to_string(limit * GiB);
    files[dir + "/memory.current"] = std::to_string(current * GiB);
    files[dir + "/memory.stat"] = "anon 0\nfile " + std::to_string(file * GiB) + "\n";
}
void check(const char* name, uint64_t expected) {
    const uint64_t got = ram_avail();
    if (got != expected) {
        std::fprintf(stderr, "%s: got %llu, expected %llu\n", name,
                     (unsigned long long)got, (unsigned long long)expected);
        std::exit(1);
    }
    ++checks;
}
int main() {
    base(); check("no ZFS", 8 * GiB);
    base(); files["/proc/spl/kstat/zfs/arcstats"] = "size bad malformed\nc_min 4 10\n";
    check("malformed ARC row", 8 * GiB);
    base(); files["/proc/spl/kstat/zfs/arcstats"] = "size 4 17179869184\n";
    check("missing ARC floor", 8 * GiB);
    base(); files["/proc/spl/kstat/zfs/arcstats"] = "c_min 4 2147483648\n";
    check("missing ARC size", 8 * GiB);
    base(); arc(1, 2); check("ARC below floor", 8 * GiB);
    base(); arc(2, 2); check("ARC at floor", 8 * GiB);
    base(); arc(); check("only ARC above floor is reclaimable", 22 * GiB);
    base(); arc(16, 0); check("zero ARC floor", 24 * GiB);
    base(60); arc(); check("physical RAM ceiling", 64 * GiB);
    base(); files["/proc/spl/kstat/zfs/arcstats"] = "size 4 18446744073709551615\nc_min 4 0\n";
    check("ARC addition cannot overflow", 64 * GiB);
    base(); arc(); files["/proc/meminfo"] = "MemAvailable: 8388608 kB\n";
    check("missing MemTotal", 22 * GiB);
    base(); arc(); files["/proc/meminfo"] = "MemTotal: 67108864 kB\n";
    check("missing MemAvailable stays unknown", ~uint64_t{0});
    files.erase("/proc/meminfo");
    check("missing meminfo stays unknown", ~uint64_t{0});

    base(); arc(); files["/proc/self/cgroup"] = "0::/user.slice/maya.service\n";
    files["/sys/fs/cgroup/user.slice/maya.service/memory.max"] = "max\n";
    check("unlimited cgroup", 22 * GiB);
    cgroup("/user.slice/maya.service", 20, 10, 4);
    check("cgroup cap applies after ARC and reclaims file cache", 14 * GiB);
    cgroup("/user.slice", 10, 8);
    check("tighter ancestor cgroup", 2 * GiB);
    cgroup("/user.slice", 10, 12);
    check("exhausted ancestor cgroup", 0);
    cgroup("/user.slice", 10, 8, 12);
    check("file cache above current cannot underflow", 10 * GiB);
    files["/proc/meminfo"] = "MemTotal: 67108864 kB\n";
    check("cgroup caps unknown host availability", 10 * GiB);
    // (Kestrel) GPUReclaim - the GPU drivers' page pool: counted up to what MemAvailable leaves out less what is held
    // (anon, shmem, unreclaimable slab, stacks, page tables, unevictable, reserved huge pages) and the live GTT
    files.clear();
    files["/proc/meminfo"] = "MemTotal: 67108864 kB\nMemAvailable: 8388608 kB\nAnonPages: 4194304 kB\n"
                             "GPUReclaim: 41943040 kB\n";
    check("GPU pool counted", 48 * GiB);
    files["/proc/meminfo"] += "GPUReclaim: 335544320 kB\n";
    check("GPU pool above the RAM: capped by what is not held", 60 * GiB);
    files["/proc/meminfo"] += "Unevictable: 8388608 kB\nHugePages_Total: 4096\nHugepagesize: 2048 kB\n";
    check("unevictable and reserved huge pages are not free", 44 * GiB);
    files["/sys/class/drm/card1/device/mem_info_gtt_used"] = std::to_string(6 * GiB) + "\n";
    files["/sys/class/drm/card2/device/mem_info_gtt_used"] = std::to_string(2 * GiB) + "\n";
    check("the cards' live GTT is not free", 36 * GiB);
    files["/sys/class/drm/card1/device/mem_info_gtt_used"] = std::to_string(60 * GiB) + "\n";
    check("more live GTT than room: nothing counted", 8 * GiB);
    setenv("DS4_GPU_RECLAIM", "0", 1);
    files.erase("/sys/class/drm/card1/device/mem_info_gtt_used");
    check("DS4_GPU_RECLAIM=0: not counted", 8 * GiB);
    unsetenv("DS4_GPU_RECLAIM");
    // (Kestrel) Reconciling upstream uma_cap_free_dedicated with Kestrel's GPUReclaim + GTT accounting:
    // 128 GiB Strix Halo APU (0.5 GiB dedicated carve-out + GTT), after a previous run left 90 GiB in GPUReclaim:
    // live GTT used by another process (10 GiB) is deducted before GPUReclaim is added, and dedicated carve-out
    // is disjoint from MemTotal (never double-counted).
    {
        files.clear();
        files["/proc/meminfo"] = "MemTotal: 134217728 kB\nMemAvailable: 20971520 kB\nAnonPages: 6291456 kB\n"
                                 "GPUReclaim: 94371840 kB\n";
        files["/sys/class/drm/card1/device/mem_info_gtt_used"] = std::to_string(10 * GiB) + "\n";
        // MemTotal=128, MemAvail=20, Anon=6 -> room = 102, room - gtt_used(10) = 92 -> +min(90, 92) = 110 GiB
        check("Strix Halo post-run GPUReclaim with 10 GiB live GTT", 110 * GiB);
        const uint64_t head = maya::ds4::uma_headroom(128 * GiB);   // 12.8 GiB
        const uint64_t half = GiB / 2;
        // Driver reports 118 GiB free; cap is dedicated_free(0.5 GiB) + (110 GiB - 12.8 GiB) = 97.7 GiB
        const uint64_t cap = maya::ds4::uma_cap_free_dedicated(118 * GiB, ram_avail(), head, true, half, 0);
        const uint64_t expected_cap = half + (110 * GiB - head);
        if (cap != expected_cap) {
            std::fprintf(stderr, "UMA+GPUReclaim cap mismatch: got %llu, expected %llu\n",
                         (unsigned long long) cap, (unsigned long long) expected_cap);
            std::exit(1);
        }
        ++checks;
        // Live GTT grows to 90 GiB (active helper pool already allocated): GPUReclaim room shrinks to 12 GiB
        // so live GTT is NEVER double-counted as available free UMA memory.
        files["/sys/class/drm/card1/device/mem_info_gtt_used"] = std::to_string(90 * GiB) + "\n";
        check("Strix Halo active 90 GiB GTT prevents double-counting GPUReclaim", 32 * GiB);
        const uint64_t cap_live = maya::ds4::uma_cap_free_dedicated(28 * GiB, ram_avail(), head, true, half, 0);
        // dedicated_free(0.5) + (32 - 12.8) = 19.7 GiB < driver_free(28) -> capped to 19.7 GiB
        if (cap_live != half + (32 * GiB - head)) {
            std::fprintf(stderr, "UMA+live GTT cap mismatch: got %llu\n", (unsigned long long) cap_live);
            std::exit(1);
        }
        ++checks;
        // Dedicated 96 GiB BIOS carve-out beside 32 GiB system RAM: carve-out is outside MemTotal,
        // so GPUReclaim in system RAM cannot double-count carve-out free VRAM.
        files.clear();
        files["/proc/meminfo"] = "MemTotal: 33554432 kB\nMemAvailable: 20971520 kB\nAnonPages: 4194304 kB\n"
                                 "GPUReclaim: 4194304 kB\n";
        // room = 32 - 20 - 4 = 8 GiB -> +4 GiB = 24 GiB
        check("Carve-out host RAM GPUReclaim bounded by system MemTotal", 24 * GiB);
        const uint64_t head32 = maya::ds4::uma_headroom(32 * GiB);  // 8 GiB
        const uint64_t cap_carve = maya::ds4::uma_cap_free_dedicated(95 * GiB, ram_avail(), head32, true, 96 * GiB, 1 * GiB);
        // dedicated_free(95) + (24 - 8) = 111 -> min(driver_free 95, 111) = 95 GiB (never exceeds driver_free)
        if (cap_carve != 95 * GiB) {
            std::fprintf(stderr, "Carve-out cap mismatch: got %llu\n", (unsigned long long) cap_carve);
            std::exit(1);
        }
        ++checks;
    }
    std::printf("RAM availability: %d fixture checks passed\n", checks);
}
'''


@unittest.skipUnless(sys.platform != "win32" and shutil.which("c++"), "host C++ compiler required")
class RamAvailableTests(unittest.TestCase):
    def test_arc_and_cgroup_limits(self):
        source = (Path(__file__).resolve().parents[1] / "src/ds4/ds4_model.cu").read_text()
        helpers = re.findall(r"^uint64_t (?:zfs_arc_reclaimable|ram_avail)\(\) \{.*?^\}", source, re.M | re.S)
        self.assertEqual(len(helpers), 2, "expected the engine's ARC and RAM helpers")
        with tempfile.TemporaryDirectory() as d:
            cpp, exe = Path(d) / "ram_avail.cpp", Path(d) / "ram_avail"
            cpp.write_text(FIXTURE.replace("HELPERS", "\n".join(helpers)))
            inc = str(Path(__file__).resolve().parents[1] / "src/ds4")
            build = subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", inc, str(cpp), "-o", str(exe)],
                                   capture_output=True, text=True, timeout=120)
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("31 fixture checks passed", run.stdout)


if __name__ == "__main__":
    unittest.main()
