// Project Maya - nemochonk
//
// (Kestrel) GPUReclaim-aware host-memory accounting for the UMA *device* plan.
//
// The accounting itself lives in include/maya/platform/gpu_reclaim.hpp (namespace maya::reclaim),
// shared with maya-ik2 so the bounds are proven once; this header is the nemochonk wrapper: the
// engine's names, its default (on since 0.3.4) and its safety split.
//
// Why nemochonk needs it: the GPU driver's page pool (TTM: amdgpu's freed GTT / system pages,
// /proc/meminfo's GPUReclaim on kernels 6.13+/7.x) keeps what an engine that ended gave back - on
// the 128 GB Strix Halo rig, one DeepSeek run leaves ~87 GiB there (validation phase 16C). The
// kernel's shrinker frees those pages under pressure and the next GPU allocation takes them from
// the pool first, but MemAvailable deliberately leaves them out (mm/show_mem.c), so a NemoChonk
// start right after another engine exits budgets ~10 GiB instead of ~100 GiB, skips whole-file UMA
// direct registration, and spills thousands of experts into the slow tiers. Kestrel's ds4/hy4/GLM
// engines already count the pool (ds4 ram_avail(), glmfast::gpu_pool_reclaimable(), hy4); this is
// the same accounting for nemochonk.  On Linux with a HIP build it is the default since 0.3.4
// (validated on the reference rig, phase 16D: decode 11.6 -> 69.7 tok/s starting after a DeepSeek
// run, no reboot): unset uses it, and MAYA_NC_GPU_RECLAIM=0 is the emergency opt-out back to the
// raw MemAvailable, exactly the old behavior.  =1 is the explicit opt-in, the same as the default.
//
// The bounds, the strict parsing and the fallbacks are the shared header's: the credit is bounded
// by the room no other /proc/meminfo line accounts for (MemTotal less MemAvailable, held and live
// GTT), capped by the tightest cgroup limit, and missing, malformed or unreadable telemetry
// credits nothing - the effective availability then equals the raw MemAvailable the engine used
// before.  Windows, CUDA and SYCL builds never call the reader.
//
// Safety split (why the credit goes to the UMA device plan and nowhere else): a GPU allocation on
// the integrated device (hipMalloc -> GTT) reuses pool pages today - measured, phase 16C: a reload
// took ~79 GiB of pool pages straight from the pool. A *host* allocation (RAM-tier pinned experts,
// host KV) is only reclaimable-under-pressure, not proven reusable, so those budgets keep reading
// the raw MemAvailable; the caller passes it there (uma_host_ram_budget, host_kv_cap, the RAM-tier
// Linux budget). The whole-file direct registration rides the device budget because its pages are
// file-cache pages the kernel can source by shrinking the pool - the property this phase measures.
//
// Pure C++ (no CUDA/HIP, no filesystem): the backend feeds it the texts and counters it read, and
// tests/nemochonk/test_gpu_reclaim.cpp exercises this same production code with snapshots.

#pragma once

#include "maya/platform/gpu_reclaim.hpp"

#include <cstdint>
#include <string>

namespace nc {

// uint64_t arithmetic that saturates instead of wrapping (the shared header's).
inline uint64_t nc_sat_add(uint64_t a, uint64_t b) { return maya::reclaim::sat_add(a, b); }
inline uint64_t nc_sat_sub(uint64_t a, uint64_t b) { return maya::reclaim::sat_sub(a, b); }

// MAYA_NC_GPU_RECLAIM's decision, from the env value.  Nemochonk's default is on (0.3.4, after the
// phase 16D rig validation): only the engine's explicit off words "0"/"off"/"false" keep the raw
// MemAvailable - the emergency opt-out.  Unset, empty, "1"/"on"/"true" and anything unparseable
// use the accounting: an unparseable value is not an explicit opt-out, and the accounting itself
// stays conservative whenever the telemetry cannot be proven (see nc_gpu_reclaim_account).
inline bool nc_gpu_reclaim_enabled(const char * env_value) {
    return maya::reclaim::gpu_reclaim_enabled(env_value, /*default_on=*/true);
}

// One "Key: <digits> kB" line of /proc/meminfo, in bytes (strict; see the shared header).
inline uint64_t nc_parse_meminfo_kib(const std::string & line, bool * ok) {
    return maya::reclaim::parse_meminfo_kib(line, ok);
}

using nc_meminfo_snapshot = maya::reclaim::meminfo_snapshot;

inline nc_meminfo_snapshot nc_parse_meminfo(const std::string & text) {
    return maya::reclaim::parse_meminfo(text);
}

// The room a cgroup leaves its processes (ds4's ram_avail() rule; see the shared header).
inline uint64_t nc_cgroup_room_bytes(uint64_t limit_bytes, uint64_t current_bytes, uint64_t file_bytes) {
    return maya::reclaim::cgroup_room_bytes(limit_bytes, current_bytes, file_bytes);
}

using nc_gpu_reclaim_inputs = maya::reclaim::gpu_reclaim_inputs;
using nc_gpu_reclaim_result = maya::reclaim::gpu_reclaim_result;

// The accounting (shared; see the shared header).
inline nc_gpu_reclaim_result nc_gpu_reclaim_account(bool enabled, uint64_t raw_avail,
                                                    const nc_gpu_reclaim_inputs & in) {
    return maya::reclaim::gpu_reclaim_account(enabled, raw_avail, in);
}

}  // namespace nc
