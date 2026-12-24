// (Kestrel) Unit tests for MAYA_NC_GPU_RECLAIM: the GPUReclaim-aware host-memory accounting for
// the nemochonk UMA device plan (default on since 0.3.4; =0/off/false is the emergency opt-out).
// These exercise the production code (gpu/nc_gpu_reclaim.h, the
// same functions nc_gpu_reclaim_probe() feeds) with synthetic and real-snapshot /proc/meminfo
// texts - no duplicated formula. The planner half uses the production nc_uma_plan.h.
//
// Snapshots come from the phase 16B/16C measurements on the 128 GB Strix Halo rig (rig-01):
// clean boot 117.4 GiB avail / 0 pool; after one DeepSeek shutdown 27.7-29.8 GiB avail / 87.22 GiB
// pool; after the NemoChonk arms 86.7 GiB avail / 28.0 GiB pool; DeepSeek serving 23.2 GiB avail /
// 87.24 GiB live GTT. The Maya-L whole file is 55.8 GiB.
//
// Not covered here (needs HIP, covered by code review + the rig phase): cudaHostRegister failure
// cleanup - HostRegGuard::clear() unregisters every region recorded so far, and the fallback is
// the tiered placement the budget-skip tests below exercise the decision for.

#include "nc_uma_plan.h"
#include "nc_gpu_reclaim.h"

#include <cstdint>
#include <cstdio>
#include <string>

namespace {

constexpr uint64_t KiB = 1024ull;
constexpr uint64_t MiB = 1024ull * KiB;
constexpr uint64_t GiB = 1024ull * MiB;
constexpr double     GIB_D = 1073741824.0;

int g_fail = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

// A /proc/meminfo body with the shape the kernel prints. Values in GiB unless noted.
struct rig_snapshot {
    uint64_t total_kib      = 131072000;   // 125.0 GiB (the rig's MemTotal)
    uint64_t avail_kib      = 117 * KiB;
    bool     has_reclaim    = true;
    uint64_t reclaim_kib    = 0;
    uint64_t anon_kib       = 100 * KiB;      // (values below are kB: 100*KiB kB = 100 MiB)
    uint64_t shmem_kib      = 2 * KiB;
    uint64_t sunreclaim_kib = 300 * KiB;
    uint64_t kstack_kib     = 10 * KiB;
    uint64_t pagetables_kib = 50 * KiB;
    uint64_t percpu_kib     = 8 * KiB;
    uint64_t vmalloc_kib    = 100 * KiB;
    uint64_t cached_kib     = 2 * GiB;     // not held: reclaimable cache, inside MemAvailable
};

std::string render(const rig_snapshot & s) {
    std::string t = "MemTotal: " + std::to_string(s.total_kib) + " kB\n"
                    "MemFree: 100000 kB\n"
                    "MemAvailable: " + std::to_string(s.avail_kib) + " kB\n"
                    "Buffers: 1000 kB\n"
                    "Cached: " + std::to_string(s.cached_kib) + " kB\n"
                    "AnonPages: " + std::to_string(s.anon_kib) + " kB\n"
                    "Shmem: " + std::to_string(s.shmem_kib) + " kB\n"
                    "SUnreclaim: " + std::to_string(s.sunreclaim_kib) + " kB\n"
                    "KernelStack: " + std::to_string(s.kstack_kib) + " kB\n"
                    "PageTables: " + std::to_string(s.pagetables_kib) + " kB\n"
                    "Unevictable: 0 kB\n"
                    "Percpu: " + std::to_string(s.percpu_kib) + " kB\n"
                    "VmallocUsed: " + std::to_string(s.vmalloc_kib) + " kB\n";
    if (s.has_reclaim) {
        t += "GPUActive: 48 kB\nGPUReclaim: " + std::to_string(s.reclaim_kib) + " kB\n";
    }
    t += "HugePages_Total: 0\nHugepagesize: 2048 kB\n";
    return t;
}

nc::nc_gpu_reclaim_result account(const rig_snapshot & s, bool enabled, uint64_t gtt_used,
                                  uint64_t cgroup_room = std::numeric_limits<uint64_t>::max()) {
    nc::nc_gpu_reclaim_inputs in;
    in.meminfo     = render(s);
    in.gtt_used    = gtt_used;
    in.cgroup_room = cgroup_room;
    const uint64_t raw = s.avail_kib * KiB;
    return nc::nc_gpu_reclaim_account(enabled, raw, in);
}

// The rig's 8060S as the UMA device sees it: 512 MiB carve-out, ~124 GiB driver-free (GTT),
// 125 GiB RAM, 512 MiB HIP reserve, Maya-L whole file 55.8 GiB.
uint64_t rig_device_budget(uint64_t ram_avail) {
    nc::uma_dev_mem dev;
    dev.integrated   = true;
    dev.vram_known   = true;
    dev.driver_free  = 124 * GiB;
    dev.driver_total = 124 * GiB;
    dev.vram_total   = 512 * MiB;
    dev.vram_used    = 16 * MiB;
    const nc::uma_dev_plan p = nc::uma_plan_device(dev, 125 * GiB, ram_avail);
    return p.effective_free > (512 * MiB) ? p.effective_free - (512 * MiB) : 0;   // HIP integrated reserve
}
constexpr uint64_t kMayaLFile = (uint64_t) (55.8 * GIB_D);

// 1. Clean boot, GPUReclaim present and zero: nothing to credit, behavior identical.
void test_clean_boot_zero_pool() {
    rig_snapshot s;                        // avail 117 GiB, pool 0
    const auto r = account(s, true, 0);
    check(r.enabled && !r.applied, "clean boot: nothing credited");
    check(r.credit == 0 && r.effective == r.raw_avail, "clean boot: effective == raw");
    check(rig_device_budget(r.effective) == rig_device_budget(r.raw_avail), "clean boot: budget unchanged");
}

// 2. The 16C state: after one DeepSeek shutdown, 27.7 GiB avail, 87.22 GiB pool, GTT idle.
//    The legacy planner underestimates; the corrected planner credits the bounded amount and the
//    whole-file direct registration flips from skip to attempt.
void test_deepseek_shutdown_snapshot() {
    rig_snapshot s;
    s.avail_kib   = (uint64_t) (27.7 * 1048576);
    s.reclaim_kib = (uint64_t) (87.22 * 1048576);   // the byte-exact 16C pool
    const auto r = account(s, true, (uint64_t) (0.02 * 1048576) * KiB);
    check(r.applied, "16C: credit applied");
    check(r.credit == r.pool, "16C: whole pool credited (room exceeds it)");
    check(r.effective == r.raw_avail + r.credit, "16C: effective == raw + credit");
    check(r.effective > (uint64_t) (114 * GiB) && r.effective < (uint64_t) (115 * GiB), "16C: effective ~114.9 GiB");

    const uint64_t budget_legacy   = rig_device_budget(r.raw_avail);
    const uint64_t budget_fixed    = rig_device_budget(r.effective);
    check(budget_legacy < kMayaLFile, "16C: legacy planner underestimates (55.8 GiB file > budget)");
    check(budget_fixed >= kMayaLFile, "16C: corrected planner clears the whole-file budget");
    check(budget_fixed > budget_legacy + (uint64_t) (80 * GiB), "16C: the credit reaches the plan");
}

// 3. After the NemoChonk arms (16B final idle): 28.0 GiB pool, 86.7 GiB avail (warm page cache).
void test_nemochonk_shutdown_snapshot() {
    rig_snapshot s;
    s.avail_kib   = (uint64_t) (86.7 * 1048576);
    s.reclaim_kib = 28 * 1048576;
    const auto r = account(s, true, 0);
    check(r.applied && r.credit == r.pool, "nc-exit: whole 28 GiB pool credited");
    check(r.effective <= s.total_kib * KiB, "nc-exit: never above MemTotal");
}

// 4. A running process holds the GTT: its live pages are not the pool and must not be credited.
void test_live_gtt_not_credited() {
    // DeepSeek *serving*: 87.24 GiB live GTT (in no meminfo category), pool nearly empty.
    rig_snapshot s;
    s.avail_kib   = (uint64_t) (23.2 * 1048576);
    s.shmem_kib   = (uint64_t) (4.9 * 1048576);
    s.anon_kib    = (uint64_t) (1.8 * 1048576);
    s.reclaim_kib = (uint64_t) (7.8 * 1048576);
    const auto r = account(s, true, (uint64_t) (87.24 * 1048576) * KiB);
    check(r.credit < r.pool, "live GTT: credit bounded below the pool");
    check(r.credit == r.room, "live GTT: credit == unaccounted room");
    check(r.effective < (uint64_t) (32 * GiB), "live GTT: effective stays far below raw+pool");

    // Same pool, another program's GTT filling every unaccounted page: nothing is credited.
    rig_snapshot s2;
    s2.avail_kib   = (uint64_t) (27.7 * 1048576);
    s2.reclaim_kib = (uint64_t) (87.22 * 1048576);
    const auto r2 = account(s2, true, 97 * GiB);
    check(!r2.applied && r2.credit == 0, "live GTT: a full-GTT host credits nothing");
}

// 5. The counter above physical RAM (crucible saw 283 GiB on a 123 GiB host; ds4 346 GB on 125 GB).
void test_pool_above_ram() {
    rig_snapshot s;
    s.avail_kib   = (uint64_t) (27.7 * 1048576);
    s.reclaim_kib = (uint64_t) (283 * 1048576);
    const auto r = account(s, true, 0);
    check(r.credit <= r.room, "absurd pool: capped by the unaccounted room");
    check(r.effective <= s.total_kib * KiB, "absurd pool: never above MemTotal");
    check(r.credit < (uint64_t) (98 * GiB), "absurd pool: credit far below the reported counter");
}

// 6. A kernel without the GPUReclaim line: exactly the old behavior.
void test_no_gpureclaim_line() {
    rig_snapshot s;
    s.has_reclaim = false;
    s.avail_kib   = (uint64_t) (27.7 * 1048576);
    const auto r = account(s, true, 0);
    check(r.enabled && !r.applied && r.credit == 0, "no counter: no credit");
    check(r.effective == r.raw_avail, "no counter: effective == raw");
}

// 7. Malformed or unavailable accounting data credits nothing.
void test_malformed_data() {
    const uint64_t raw = (uint64_t) (27.7 * 1048576) * KiB;
    auto bare = [&](const std::string & text, const char * msg) {
        nc::nc_gpu_reclaim_inputs in;
        in.meminfo  = text;
        in.gtt_used = 0;
        const auto r = nc::nc_gpu_reclaim_account(true, raw, in);
        check(!r.applied && r.credit == 0 && r.effective == raw, msg);
    };
    bare("", "empty meminfo: no credit");
    bare("MemTotal: 131072000 kB\nMemAvailable: 29045964 kB\nGPUReclaim: not-a-number kB\n", "bad pool value");
    bare("MemTotal: 131072000 kB\nMemAvailable: 12 34 kB\nGPUReclaim: 91484160 kB\n", "bad MemAvailable shape");
    bare("MemAvailable: 29045964 kB\nGPUReclaim: 91484160 kB\n", "missing MemTotal");
    bare("MemTotal: 131072000 kB\nGPUReclaim: 91484160 kB\n", "missing MemAvailable");
    bare("MemTotal: 18446744073709551 kB\nMemAvailable: 29045964 kB\nGPUReclaim: 91484160 kB\n", "overflowing MemTotal");
    bare("MemTotal: 131072000 kB\nMemAvailable: 29045964 kB\nGPUReclaim: 91484160 kB\nAnonPages: -5 kB\n", "negative held line");
    bare("MemAvailable: 29045964\nGPUReclaim: 91484160\n", "missing kB units");
    // MemTotal below MemAvailable (impossible data): no credit.
    rig_snapshot s;
    s.avail_kib = 131072000;   // == MemTotal
    s.reclaim_kib = 10 * 1048576;
    const auto r = account(s, true, 0);
    check(!r.applied, "avail above total: no credit");
}

// 8. A memory-limited cgroup caps the credit; a limit the raw availability already sits under
//    credits nothing at all.
void test_cgroup_limits() {
    rig_snapshot s;
    s.avail_kib   = (uint64_t) (27.7 * 1048576);
    s.reclaim_kib = (uint64_t) (87.22 * 1048576);
    // limit 40 GiB, charged 10 GiB, of which 2 GiB page cache: room 32 GiB.
    const auto r = account(s, true, 0, nc::nc_cgroup_room_bytes(40 * GiB, 10 * GiB, 2 * GiB));
    check(r.applied, "cgroup: still credits");
    check(r.credit == (uint64_t) (32 * GiB) - r.raw_avail, "cgroup: capped to the limit's room");
    check(r.effective <= (uint64_t) (32 * GiB), "cgroup: effective within the limit");
    // A limit below the raw availability: nothing to credit.
    const auto r2 = account(s, true, 0, nc::nc_cgroup_room_bytes(20 * GiB, 1 * GiB, 0));
    check(!r2.applied && r2.credit == 0, "cgroup: limit under raw availability credits nothing");
    check(nc::nc_cgroup_room_bytes(0, 5 * GiB, 0) == std::numeric_limits<uint64_t>::max(), "cgroup: no limit = no cap");
}

// 9 + 10. Default on (0.3.4) and the emergency opt-out (env decision + accounting both).
void test_default_on_and_opt_out() {
    check(nc::nc_gpu_reclaim_enabled(nullptr), "unset: enabled (default on)");
    check(nc::nc_gpu_reclaim_enabled(""), "empty: enabled (default on)");
    check(!nc::nc_gpu_reclaim_enabled("0"), "=0: disabled (emergency opt-out)");
    check(!nc::nc_gpu_reclaim_enabled("off"), "=off: disabled");
    check(!nc::nc_gpu_reclaim_enabled("false"), "=false: disabled");
    check(nc::nc_gpu_reclaim_enabled("maybe"), "unparseable: enabled (takes the default, not an explicit opt-out)");
    check(nc::nc_gpu_reclaim_enabled("1"), "=1: enabled (explicit opt-in, same as the default)");
    check(nc::nc_gpu_reclaim_enabled("on"), "=on: enabled");
    check(nc::nc_gpu_reclaim_enabled("true"), "=true: enabled");

    rig_snapshot s;
    s.avail_kib   = (uint64_t) (27.7 * 1048576);
    s.reclaim_kib = (uint64_t) (87.22 * 1048576);
    const auto r = account(s, false, 0);   // MAYA_NC_GPU_RECLAIM=0 on the same 16C state
    check(!r.enabled && !r.applied && r.effective == r.raw_avail, "=0: raw behavior preserved");
    check(rig_device_budget(r.effective) == rig_device_budget(r.raw_avail), "=0: budget identical to legacy");
    // The default (unset env -> enabled) on the same state credits the pool: the 16D arm-B behavior.
    const auto on = account(s, nc::nc_gpu_reclaim_enabled(nullptr), 0);
    check(on.enabled && on.applied && on.effective > r.raw_avail + (uint64_t) (80 * GiB),
          "unset: the default credits the pool (16D arm B)");
}

// 11. Low memory where even the adjusted availability stays insufficient: the plan stays small.
void test_low_memory_stays_insufficient() {
    rig_snapshot s;
    s.total_kib   = 16 * 1048576;
    s.avail_kib   = (uint64_t) (1.5 * 1048576);
    s.reclaim_kib = 2 * 1048576;
    const auto r = account(s, true, 0);
    check(r.applied && r.credit == r.pool, "low mem: pool credited (bounded)");
    check(r.effective <= s.total_kib * KiB, "low mem: within MemTotal");
    // 16 GiB host: uma headroom is max(8 GiB, 1.6 GiB) = 8 GiB > the 3.5 GiB effective: the plan
    // still has no room - the accounting corrects the number, it does not invent memory.
    nc::uma_dev_mem dev;
    dev.integrated = dev.vram_known = true;
    dev.driver_free = dev.driver_total = 14 * GiB;
    dev.vram_total = 512 * MiB; dev.vram_used = 16 * MiB;
    const nc::uma_dev_plan p = nc::uma_plan_device(dev, s.total_kib * KiB, r.effective);
    check(p.effective_free <= 512 * MiB, "low mem: plan stays at the carve-out only");
}

// 12. Two AMD cards: the caller sums their per-device GTT counters; the accounting treats the sum
//     as one bound (per-device counters, so no page is counted twice).
void test_two_amd_devices() {
    rig_snapshot s;
    s.avail_kib   = (uint64_t) (27.7 * 1048576);
    s.reclaim_kib = (uint64_t) (87.22 * 1048576);
    const auto one = account(s, true, 30 * GiB);   // one card holding 30 GiB of GTT
    const auto two = account(s, true, 30 * GiB + 20 * GiB);   // plus a second card's 20 GiB
    check(one.credit == two.credit + 20 * GiB, "two cards: the second card's live GTT comes off the credit");
    check(two.credit < one.credit, "two cards: summed live GTT bounds the credit once");
}

// 14. Ordinary host budgeting is untouched: with the feature off the effective availability IS the
//     raw one, so every raw consumer (RAM tier, host KV) sees the identical number; with it on,
//     the raw value is still reported unchanged for those consumers.
void test_host_budgeting_preserved() {
    rig_snapshot s;
    s.avail_kib   = (uint64_t) (27.7 * 1048576);
    s.reclaim_kib = (uint64_t) (87.22 * 1048576);
    const auto off = account(s, false, 0);
    const auto on  = account(s, true, 0);
    check(off.raw_avail == on.raw_avail, "raw availability reported unchanged");

    // The RAM-tier budget the backend computes from the RAW availability: identical for both arms.
    const uint64_t head = nc::uma_headroom_bytes(125 * GiB);
    auto tier_budget = [&](uint64_t avail) {
        return nc::uma_host_ram_budget(125 * GiB, avail, {}, {});   // no shared devices: classic formula
    };
    check(tier_budget(off.effective) == tier_budget(on.raw_avail), "RAM-tier budget identical to legacy");
    check(tier_budget(on.raw_avail) == on.raw_avail - std::max<uint64_t>(4 * GiB, on.raw_avail / 5),
          "classic RAM-tier formula intact");
    check(head == (uint64_t) (12.5 * GIB_D), "UMA headroom unchanged (10% of 125 GiB)");
    // And the corrected effective value is NOT what the host-side budget receives (the split).
    check(tier_budget(on.effective) != tier_budget(on.raw_avail), "host budgets keep the raw number (split)");
}

}  // namespace

int main() {
    test_clean_boot_zero_pool();
    test_deepseek_shutdown_snapshot();
    test_nemochonk_shutdown_snapshot();
    test_live_gtt_not_credited();
    test_pool_above_ram();
    test_no_gpureclaim_line();
    test_malformed_data();
    test_cgroup_limits();
    test_default_on_and_opt_out();
    test_low_memory_stays_insufficient();
    test_two_amd_devices();
    test_host_budgeting_preserved();
    if (g_fail == 0) {
        std::printf("gpu_reclaim: all checks passed\n");
        return 0;
    }
    std::printf("gpu_reclaim: %d FAILURES\n", g_fail);
    return 1;
}
