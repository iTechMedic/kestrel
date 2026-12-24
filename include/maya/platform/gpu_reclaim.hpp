// (Kestrel) GPUReclaim-aware host-memory accounting, shared by the engines that budget an
// integrated AMD device's memory against the host's RAM.
//
// The GPU driver's page pool (TTM: amdgpu's freed GTT / system pages, /proc/meminfo's GPUReclaim on
// kernels 6.13+/7.x) keeps what an engine that ended gave back - on the 128 GB Strix Halo rig, one
// DeepSeek run leaves ~87 GiB there (validation phase 16C). The kernel's shrinker frees those pages
// under pressure and the next GPU allocation takes them from the pool first, but MemAvailable
// deliberately leaves them out (mm/show_mem.c), so an engine that starts right after another GPU
// engine exits budgets its integrated device against a RAM figure that is far too small and spills
// whole tiers of experts into the slow paths. Kestrel's ds4/hy4/GLM engines already count the pool
// (their own ram_avail()/gpu_pool_reclaimable()); nemochonk's gpu/nc_gpu_reclaim.h is this file's
// wrapper (default on since 0.3.4, validated on the reference rig in phase 16D); maya-ik2 credits it
// with MAYA_IK2_GPU_RECLAIM=1 (opt-in until that engine is rig-validated). maya-qwen4moe cannot use
// this header - its clean-room rules forbid including the legacy tree - and keeps its own accounting.
//
// The credit is bounded by the memory that no other /proc/meminfo line accounts for:
//
//     room   = MemTotal - MemAvailable - held - live_gtt
//     credit = min(GPUReclaim, room)          (then capped by the tightest cgroup limit, if any)
//
// held = AnonPages + Shmem + SUnreclaim + KernelStack + PageTables + Unevictable + Percpu +
//        VmallocUsed + Zswap + HugePages_Total * Hugepagesize   (what processes and the kernel
//        hold that MemAvailable also leaves out; over-counting mlocked pages errs low on purpose)
// live_gtt = sum of /sys/class/drm/card*/device/mem_info_gtt_used - GTT a *running* process holds.
//        Those pages are in no meminfo category either (they would land in the room), so they come
//        off too: another program's live GTT is not this engine's pool to credit. The counters are
//        per DRM device, so summing AMD cards cannot double-count one card's pages.
//
// The GPUReclaim counter can read above the RAM itself (346 GB on a 125 GB PC was seen by ds4;
// 283 GiB on a 123 GiB host by crucible) - the room bound caps it. Missing, malformed or
// unreadable accounting data credits nothing: the effective availability then equals the raw
// MemAvailable the engine used before. Windows, CUDA and SYCL builds never call probe_linux().
//
// Safety split (why the credit goes to integrated-GPU budgets and nowhere else): a GPU allocation
// on the integrated device (hipMalloc -> GTT) reuses pool pages today - measured, phase 16C: a
// reload took ~79 GiB of pool pages straight from the pool. A *host* allocation (RAM-tier pinned
// experts, host KV, pinned buffers) is only reclaimable-under-pressure, not proven reusable, so
// those budgets keep reading the raw MemAvailable; the caller passes it there. The whole-file
// direct registration rides the device budget because its pages are file-cache pages the kernel
// can source by shrinking the pool - the property phase 16D measured.
//
// Pure C++ (no CUDA/HIP, no filesystem) in parse_meminfo()/gpu_reclaim_account(); probe_linux() is
// the Linux-only reader of the same texts and counters. tests/gpu_reclaim_test.cpp and
// tests/nemochonk/test_gpu_reclaim.cpp exercise this same production code with snapshots.

#pragma once

#include <charconv>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>

#if defined(__linux__)   // probe_linux()'s readers (file scope: never include the standard library in a namespace)
#include <algorithm>
#include <cstdlib>
#include <fstream>
#endif

namespace maya {
namespace reclaim {

// uint64_t arithmetic that saturates instead of wrapping: a hostile or buggy counter can never
// turn a sum into a small number (which would read as "plenty of room") nor into a huge one.
inline uint64_t sat_add(uint64_t a, uint64_t b) {
    return b > std::numeric_limits<uint64_t>::max() - a ? std::numeric_limits<uint64_t>::max() : a + b;
}
inline uint64_t sat_sub(uint64_t a, uint64_t b) {
    return a > b ? a - b : 0;
}

// The engine's *_GPU_RECLAIM env value's decision, from the value and the engine's own default.
// Only the explicit off words "0"/"off"/"false" keep the raw MemAvailable - the emergency
// opt-out.  Unset takes the engine's default (nemochonk: on since 0.3.4, after the phase 16D rig
// validation; ik2: off until that engine is rig-validated).  "1"/"on"/"true" and anything
// unparseable use the accounting: an unparseable value is not an explicit opt-out, and the
// accounting itself stays conservative whenever the telemetry cannot be proven (see
// gpu_reclaim_account).
inline bool gpu_reclaim_enabled(const char * env_value, bool default_on) {
    if (!env_value || !*env_value) { return default_on; }
    return !(std::strcmp(env_value, "0") == 0 || std::strcmp(env_value, "off") == 0 ||
             std::strcmp(env_value, "false") == 0);
}

// One "Key: <digits> kB" line of /proc/meminfo, in bytes. Strict: digits only (no sign, no
// space), the kB unit present and nothing after it, the value must fit in bytes. nullopt: the
// line is malformed. (HugePages_Total is the one unitless count line; parse_meminfo appends
// the unit for it and divides the count back out.)
inline uint64_t parse_meminfo_kib(const std::string & line, bool * ok) {
    *ok = false;
    const size_t colon = line.find(':');
    if (colon == std::string::npos) { return 0; }
    std::istringstream rest(line.substr(colon + 1));
    std::string digits, unit, extra;
    if (!(rest >> digits)) { return 0; }
    for (char c : digits) {
        if (c < '0' || c > '9') { return 0; }
    }
    if (!(rest >> unit) || unit != "kB" || (rest >> extra)) { return 0; }   // exact shape only
    uint64_t kib = 0;
    const auto [end, err] = std::from_chars(digits.data(), digits.data() + digits.size(), kib);
    if (err != std::errc() || end != digits.data() + digits.size() || kib > std::numeric_limits<uint64_t>::max() / 1024ull) {
        return 0;
    }
    *ok = true;
    return kib * 1024ull;   // fits: checked above
}

// What one pass over /proc/meminfo yields for this accounting. A key seen twice keeps the last
// line (the kernel prints each key once; a duplicate is malformed data either way - the values
// are taken, the room bound still caps the result). A line we consume that does not parse marks
// the snapshot malformed: the credit then stays 0.
struct meminfo_snapshot {
    bool     readable       = false;  // any line parsed at all
    bool     malformed      = false;  // a line we consume failed to parse
    bool     have_total     = false;
    bool     have_avail     = false;
    bool     have_reclaim   = false;  // false: a kernel without the GPUReclaim line -> no credit, old behavior
    uint64_t mem_total      = 0;
    uint64_t mem_available  = 0;
    uint64_t gpu_reclaim    = 0;
    uint64_t held           = 0;
    uint64_t huge_n         = 0;      // HugePages_Total (a count, not kB)
    uint64_t huge_kb        = 0;      // Hugepagesize
};

inline meminfo_snapshot parse_meminfo(const std::string & text) {
    meminfo_snapshot s;
    std::istringstream mi(text);
    for (std::string line; std::getline(mi, line);) {
        const size_t colon = line.find(':');
        if (colon == std::string::npos) { continue; }
        const std::string key = line.substr(0, colon + 1);   // keeps the colon: keys compare as "MemTotal:"
        bool consume = true;
        if (key != "MemTotal:" && key != "MemAvailable:" && key != "GPUReclaim:" &&
            key != "AnonPages:" && key != "Shmem:" && key != "SUnreclaim:" && key != "KernelStack:" &&
            key != "PageTables:" && key != "Unevictable:" && key != "Percpu:" && key != "VmallocUsed:" &&
            key != "Zswap:" && key != "HugePages_Total:" && key != "Hugepagesize:") {
            consume = false;
        }
        if (!consume) { continue; }
        // HugePages_Total carries no unit: it is a page count, not kB.
        std::string probe = line;
        if (key == "HugePages_Total:") { probe = line + " kB"; }
        bool ok = false;
        const uint64_t bytes = parse_meminfo_kib(probe, &ok);
        if (!ok) { s.malformed = true; continue; }
        s.readable = true;
        if (key == "MemTotal:") { s.mem_total = bytes; s.have_total = true; }
        else if (key == "MemAvailable:") { s.mem_available = bytes; s.have_avail = true; }
        else if (key == "GPUReclaim:") { s.gpu_reclaim = bytes; s.have_reclaim = true; }
        else if (key == "HugePages_Total:") { s.huge_n = bytes / 1024ull; }   // the appended kB, divided back out
        else if (key == "Hugepagesize:") { s.huge_kb = bytes; }
        else { s.held = sat_add(s.held, bytes); }
    }
    // Reserved huge pages: neither free nor anyone's anon (the kB value is already bytes here).
    if (s.huge_n > 0 && s.huge_kb > 0 && s.huge_n <= std::numeric_limits<uint64_t>::max() / s.huge_kb) {
        s.held = sat_add(s.held, s.huge_n * s.huge_kb);
    }
    return s;
}

// The room a cgroup leaves its processes: limit less what is charged, the page cache counted as
// free (the kernel takes it back) - the same rule ds4's ram_avail() applies. Inputs already in
// bytes; limit_bytes 0 means "no limit here".
inline uint64_t cgroup_room_bytes(uint64_t limit_bytes, uint64_t current_bytes, uint64_t file_bytes) {
    if (limit_bytes == 0) { return std::numeric_limits<uint64_t>::max(); }
    const uint64_t used = current_bytes > file_bytes ? current_bytes - file_bytes : 0;
    return limit_bytes > used ? limit_bytes - used : 0;
}

struct gpu_reclaim_inputs {
    std::string meminfo;              // the text of /proc/meminfo (empty: unreadable)
    uint64_t    gtt_used     = 0;     // live GTT bytes summed over the DRM cards (~0: unknown)
    uint64_t    cgroup_room  = std::numeric_limits<uint64_t>::max();   // tightest limit's room; max: no limit
};

struct gpu_reclaim_result {
    bool     enabled   = false;   // the accounting ran (the engine's default; =0/off/false keeps this false)
    bool     applied   = false;   // credit > 0 was added to the raw availability
    uint64_t raw_avail = 0;       // what the caller read as MemAvailable (its own fallback if unreadable)
    uint64_t pool      = 0;       // GPUReclaim as reported (0: absent or zero)
    uint64_t gtt_used  = 0;       // live GTT credited against (0 when unknown was passed as 0)
    uint64_t room      = 0;       // unaccounted room the credit was capped by
    uint64_t credit    = 0;       // what was actually added, after every cap
    uint64_t effective = 0;       // raw_avail + credit, never above MemTotal; == raw_avail when not applied
};

// The accounting. raw_avail is what the caller's MemAvailable read returned (kept as the fallback:
// when this returns, effective == raw_avail unless the credit could be proven bounded). gtt_used
// ~0 (unknown) is treated as 0 credit headroom: with a running GPU process whose GTT cannot be
// read, crediting the pool risks counting its pages twice, so nothing is credited.
inline gpu_reclaim_result gpu_reclaim_account(bool enabled, uint64_t raw_avail,
                                              const gpu_reclaim_inputs & in) {
    gpu_reclaim_result r;
    r.enabled   = enabled;
    r.raw_avail = raw_avail;
    r.effective = raw_avail;                       // the old behavior until proven otherwise
    if (!enabled) { return r; }

    const meminfo_snapshot s = parse_meminfo(in.meminfo);
    r.pool = s.have_reclaim ? s.gpu_reclaim : 0;
    if (!s.readable || s.malformed || !s.have_total || !s.have_avail || !s.have_reclaim ||
        s.gpu_reclaim == 0 || s.mem_total == 0 || s.mem_total < s.mem_available) {
        return r;                                  // no counter, bad data, or nothing in the pool
    }
    const bool gtt_unknown = in.gtt_used == std::numeric_limits<uint64_t>::max();
    if (gtt_unknown) { return r; }                 // cannot bound the room without the live GTT
    r.gtt_used = in.gtt_used;

    // MemAvailable may have moved between the caller's read and this snapshot; take the larger
    // (the smaller room) so the bound holds for both readings.
    const uint64_t avail = raw_avail > s.mem_available ? raw_avail : s.mem_available;
    const uint64_t off   = sat_add(s.held, in.gtt_used);
    if (s.mem_total <= sat_add(avail, off)) { return r; }   // no unaccounted room at all
    r.room = s.mem_total - sat_add(avail, off);
    uint64_t credit = s.gpu_reclaim < r.room ? s.gpu_reclaim : r.room;
    // A cgroup limit the raw availability already sits under leaves nothing to credit.
    if (in.cgroup_room != std::numeric_limits<uint64_t>::max()) {
        credit = credit < sat_sub(in.cgroup_room, avail) ? credit : sat_sub(in.cgroup_room, avail);
    }
    if (credit == 0) { return r; }
    // Never more than physically possible: credit <= room <= MemTotal - avail, so the sum cannot
    // pass MemTotal; clamp anyway against a racy MemTotal.
    uint64_t eff = sat_add(avail, credit);
    if (eff > s.mem_total) { eff = s.mem_total; credit = sat_sub(s.mem_total, avail); }
    if (credit == 0 || eff <= raw_avail) { return r; }
    r.applied   = true;
    r.credit    = credit;
    r.effective = eff;
    return r;
}

#if defined(__linux__)
// The Linux reader: /proc/meminfo, the live per-DRM-card GTT counters and the cgroup v2 limits,
// fed to gpu_reclaim_account(). The caller has already decided the engine's gate; the enabled
// flag only records it in the result. This is the telemetry half that nemochonk's
// nc_gpu_reclaim_probe() and maya-ik2's hip_apu_mem_room() share, so the bounds are proven once.
inline gpu_reclaim_result probe_linux(uint64_t raw_avail, bool enabled = true) {
    gpu_reclaim_inputs in;
    {
        std::ifstream f("/proc/meminfo");
        in.meminfo.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    }
    in.gtt_used = 0;
    for (int i = 0; i < 64; ++i) {   // (the DRM cards by number; one that is not there reads as nothing)
        std::ifstream g("/sys/class/drm/card" + std::to_string(i) + "/device/mem_info_gtt_used");
        unsigned long long v = 0;
        if ((g >> v) && v > 0) { in.gtt_used = sat_add(in.gtt_used, static_cast<uint64_t>(v)); }
    }
    // The tightest cgroup v2 limit on the way to the root (ds4's ram_avail() rule): the limit less
    // what is charged, the page cache counted as free (the kernel takes it back).
    in.cgroup_room = std::numeric_limits<uint64_t>::max();
    {
        std::string cg;
        {
            std::ifstream f("/proc/self/cgroup");   // "0::/user.slice/..."
            std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            const size_t at = all.find("0::");
            if (at != std::string::npos) {
                cg = all.substr(at + 3);
                cg = cg.substr(0, cg.find('\n'));
            }
        }
        const bool have_cg = !cg.empty();   // "0::/..." found ("/" included); else no v2 path: no limit known
        if (have_cg) {
            for (;;) {
                const std::string dir = "/sys/fs/cgroup" + (cg == "/" ? std::string() : cg);
                uint64_t lim = 0, cur = 0, file = 0;
                {
                    std::ifstream f(dir + "/memory.max");
                    std::string mx;
                    if ((f >> mx) && mx.compare(0, 3, "max") != 0) { lim = std::strtoull(mx.c_str(), nullptr, 10); }
                }
                { std::ifstream f(dir + "/memory.current"); f >> cur; }
                { std::ifstream st(dir + "/memory.stat"); std::string k; uint64_t v = 0;
                  while (st >> k >> v) { if (k == "file") { file = v; } } }
                in.cgroup_room = std::min(in.cgroup_room, cgroup_room_bytes(lim, cur, file));
                if (cg.empty() || cg == "/") { break; }
                const size_t sl = cg.rfind('/');
                cg = (sl == 0 || sl == std::string::npos) ? "/" : cg.substr(0, sl);
            }
        }
    }
    return gpu_reclaim_account(enabled, raw_avail, in);
}
#endif   // __linux__

}   // namespace reclaim
}   // namespace maya
