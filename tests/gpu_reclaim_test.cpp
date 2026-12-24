// (Kestrel) Unit tests for the shared GPUReclaim accounting (include/maya/platform/gpu_reclaim.hpp)
// as maya-ik2 and the other engines use it: the env gate's per-engine default, the strict parsing,
// the bounded credit and every conservative fallback - the same production code nc_gpu_reclaim.h
// wraps for nemochonk (tests/nemochonk/test_gpu_reclaim.cpp covers that wrapper and the UMA plan
// decisions; this file pins the shared half directly, so ik2's opt-in gate is CPU-covered too).
//
// Snapshots mirror the phase 16B/16C/16D measurements on the 128 GB Strix Halo rig: after one
// DeepSeek shutdown 21.6 GiB avail / 96.7 GiB pool / 0 live GTT; DeepSeek serving 23.2 GiB avail /
// 87.2 GiB pool / 87.2 GiB live GTT.

#include "maya/platform/gpu_reclaim.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

using maya::reclaim::gpu_reclaim_account;
using maya::reclaim::gpu_reclaim_enabled;
using maya::reclaim::gpu_reclaim_inputs;
using maya::reclaim::gpu_reclaim_result;
using maya::reclaim::parse_meminfo;
using maya::reclaim::parse_meminfo_kib;
using maya::reclaim::sat_add;
using maya::reclaim::sat_sub;

static int failures = 0;
static int checks   = 0;
static void check(bool ok, const char * what) {
    ++checks;
    if (!ok) { ++failures; std::printf("FAIL: %s\n", what); }
}

static const char * kRigAfterDeepSeek =
    "MemTotal:       131641344 kB\n"
    "MemFree:         3000000 kB\n"
    "MemAvailable:   22649241 kB\n"      // 21.6 GiB
    "AnonPages:       8000000 kB\n"
    "Shmem:           1000000 kB\n"
    "SUnreclaim:      1200000 kB\n"
    "KernelStack:       20000 kB\n"
    "PageTables:       300000 kB\n"
    "Unevictable:           0 kB\n"
    "Percpu:            10000 kB\n"
    "VmallocUsed:      200000 kB\n"
    "Zswap:                 0 kB\n"
    "GPUReclaim:      101394432 kB\n";   // 96.7 GiB

static gpu_reclaim_inputs rig_inputs(uint64_t gtt = 0) {
    gpu_reclaim_inputs in;
    in.meminfo   = kRigAfterDeepSeek;
    in.gtt_used  = gtt;
    return in;
}

int main() {
    // the env gate: each engine's default, the explicit off words, and unparseable values
    check(gpu_reclaim_enabled(nullptr, true), "unset takes the engine default (on)");
    check(gpu_reclaim_enabled("", true), "empty takes the engine default (on)");
    check(!gpu_reclaim_enabled(nullptr, false), "unset takes the engine default (off)");
    check(!gpu_reclaim_enabled("0", true), "0 opts out even where the default is on");
    check(!gpu_reclaim_enabled("off", true), "off opts out");
    check(!gpu_reclaim_enabled("false", true), "false opts out");
    check(!gpu_reclaim_enabled("0", false), "0 opts out where the default is off");
    check(gpu_reclaim_enabled("1", false), "1 opts in where the default is off");
    check(gpu_reclaim_enabled("on", false), "on opts in");
    check(gpu_reclaim_enabled("true", false), "true opts in");
    check(gpu_reclaim_enabled("yes", false), "an unparseable value is not an explicit opt-out");
    check(gpu_reclaim_enabled("yes", true), "an unparseable value keeps the accounting");

    // saturation: a hostile counter never turns a sum small (or a difference negative)
    check(sat_add(UINT64_MAX, 1) == UINT64_MAX, "sat_add saturates");
    check(sat_sub(5, 9) == 0, "sat_sub floors at 0");

    // the rig snapshot: the pool is credited, bounded by the room no meminfo line accounts for
    {
        const gpu_reclaim_result r = gpu_reclaim_account(true, 22649241ull * 1024ull, rig_inputs());
        check(r.enabled && r.applied, "the retained pool is credited");
        check(r.pool == 101394432ull * 1024ull, "the pool is what GPUReclaim reported");
        check(r.credit > 0 && r.credit <= r.room, "the credit never passes the room");
        check(r.effective == r.raw_avail + r.credit, "the effective figure is raw plus credit");
        check(r.effective < 131641344ull * 1024ull, "the effective figure stays under MemTotal");
        // held (Anon+Shmem+SUnreclaim+... = 10730000 kB) and the raw avail leave a room of
        // 131641344 - 22649241 - 10730000 = 98432103 kB < the pool: the room, not the pool, binds.
        check(r.room == (131641344ull - 22649241ull - 10730000ull) * 1024ull, "the room is the bound");
        check(r.credit == r.room, "the credit is the room when the pool is larger");
    }

    // every fallback returns exactly the raw availability the caller read
    const uint64_t raw = 22649241ull * 1024ull;
    {
        const gpu_reclaim_result off = gpu_reclaim_account(false, raw, rig_inputs());
        check(!off.enabled && !off.applied && off.effective == raw, "disabled: the old behavior");

        gpu_reclaim_inputs empty;                       // unreadable /proc/meminfo
        check(gpu_reclaim_account(true, raw, empty).effective == raw, "unreadable meminfo: no credit");

        std::string no_pool = kRigAfterDeepSeek;        // a kernel without the GPUReclaim line
        no_pool = no_pool.substr(0, no_pool.find("GPUReclaim:"));
        gpu_reclaim_inputs in1; in1.meminfo = no_pool;
        check(gpu_reclaim_account(true, raw, in1).effective == raw, "no GPUReclaim line: no credit");

        gpu_reclaim_inputs in2 = rig_inputs();
        in2.meminfo = "MemTotal: 131641344 kB\nMemAvailable: -5 kB\nGPUReclaim: 1 kB\n";
        check(gpu_reclaim_account(true, raw, in2).effective == raw, "malformed line: no credit");

        gpu_reclaim_inputs in3 = rig_inputs();
        in3.meminfo = "MemTotal: 131641344 kB\nMemAvailable: 22649241\nGPUReclaim: 101394432 kB\n";
        check(gpu_reclaim_account(true, raw, in3).effective == raw, "a kB line without its unit: no credit");

        gpu_reclaim_inputs in4 = rig_inputs(std::numeric_limits<uint64_t>::max());
        check(gpu_reclaim_account(true, raw, in4).effective == raw, "unknown live GTT: no credit");

        gpu_reclaim_inputs in5 = rig_inputs(101394432ull * 1024ull);   // the pool is another process's live GTT
        check(gpu_reclaim_account(true, raw, in5).effective == raw, "live GTT as large as the pool: no credit");

        gpu_reclaim_inputs in6 = rig_inputs();
        in6.cgroup_room = raw;   // the cgroup room the availability already sits at
        check(gpu_reclaim_account(true, raw, in6).effective == raw, "a binding cgroup limit: no credit");

        gpu_reclaim_inputs in7 = rig_inputs();
        const uint64_t room7 = (131641344ull - 22649241ull - 10730000ull) * 1024ull;
        in7.cgroup_room = raw + room7 / 2;
        const gpu_reclaim_result c7 = gpu_reclaim_account(true, raw, in7);
        check(c7.applied && c7.credit == room7 / 2, "the cgroup room caps the credit");
    }

    // the strict line parser: exact shape only
    {
        bool ok = false;
        check(parse_meminfo_kib("MemTotal: 1024 kB", &ok) == 1024ull * 1024ull && ok, "a good kB line");
        parse_meminfo_kib("MemTotal: -1 kB", &ok);   check(!ok, "a sign is malformed");
        parse_meminfo_kib("MemTotal: 1 kB extra", &ok); check(!ok, "trailing text is malformed");
        parse_meminfo_kib("MemTotal: 1", &ok);       check(!ok, "a missing unit is malformed");
        parse_meminfo_kib("MemTotal: 1 MB", &ok);    check(!ok, "another unit is malformed");
        parse_meminfo_kib("MemTotal: 99999999999999999999 kB", &ok); check(!ok, "an overflowing value is malformed");

        const auto s = parse_meminfo("HugePages_Total:      16\nHugepagesize:       2048 kB\n");
        check(!s.malformed && s.huge_n == 16 && s.huge_kb == 2048ull * 1024ull, "the unitless count line");
        check(s.held == 16 * 2048ull * 1024ull, "reserved huge pages count as held");
    }

    std::printf("gpu_reclaim_test: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
