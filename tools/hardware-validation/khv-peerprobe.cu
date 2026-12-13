// Standalone OCuLink peer-access probe for the Strix Halo (gfx1151) + R9700 (gfx1201) rig.
// Not part of the engine. It answers what the GLM runs could not, because the MAYA_GLM_P2P hop
// (src/core/glm_window.cu:1504,1772) sits on the fast-window chain that an MTP-drafted
// configuration never builds.
//
//   1. do the two GPUs have PCIe peer access, both ways, under this driver?
//   2. what does a peer copy cost versus the pinned-host staging the engine uses today, measured
//      in both directions, with the payload verified on the far device?
//
// The first version summed with a u64 atomicAdd and reported 0 on the 8060S for every buffer,
// including one written by an ordinary H2D copy - so the verification, not the copy, was wrong.
// Partial sums are per block now (no atomics), every launch is error-checked, and the first 16
// bytes of each buffer are printed as read back, so a bad copy cannot hide behind a bad kernel.
//
// build: /opt/rocm-10.1/bin/hipcc -O2 -o khv-peerprobe khv-peerprobe.cu
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <algorithm>

#define CK(x)                                                                                                  \
    do {                                                                                                       \
        hipError_t e_ = (x);                                                                                   \
        if (e_ != hipSuccess) {                                                                                \
            std::printf("FAIL %s -> %d %s\n", #x, (int) e_, hipGetErrorString(e_));                            \
            return hipErrorUnknown;                                                                                          \
        }                                                                                                      \
    } while (0)

// a launch is not an API call: check it separately, or a kernel that never ran reads as zeros
#define CL()                                                                                                   \
    do {                                                                                                       \
        hipError_t e_ = hipGetLastError();                                                                     \
        if (e_ != hipSuccess) {                                                                                \
            int dev = -1;                                                                                      \
            (void) hipGetDevice(&dev);                                                                         \
            std::printf("LAUNCH-FAIL on dev %d: %s\n", dev, hipGetErrorString(e_));                             \
            return hipErrorUnknown;                                                                                          \
        }                                                                                                      \
    } while (0)

static constexpr size_t kBytes = 512ull << 20;      // 512 MiB, like a fat window hop
static constexpr int kIters = 5;
static constexpr int kBlocks = 1024, kThreads = 256;

// value per 16-byte word derived only from its index, so any device can re-derive the checksum
__global__ void fill_k(uint4* p, size_t words, unsigned seed) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < words;
         i += (size_t) blockDim.x * gridDim.x) {
        const unsigned k = (unsigned) (i * 2654435761u) ^ seed;
        p[i] = make_uint4(k, k ^ 0x9e3779b9u, (unsigned) i, (unsigned) (i >> 32) ^ 0x5bf03635u);
    }
}

__global__ void part_k(const uint4* p, size_t words, unsigned long long* out) {
    unsigned long long s = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < words;
         i += (size_t) blockDim.x * gridDim.x) {
        const uint4 v = p[i];
        s += (unsigned long long) v.x + v.y + v.z + v.w;
    }
    out[blockIdx.x] = s;                                  // no atomics: RDNA u64 atomicAdd is the suspect
}

static double gbps(size_t bytes, float ms) { return ms > 0.f ? (double) bytes / (ms * 1e6) : 0.0; }

// Checksum of a device buffer, summed by the CPU after an ordinary read-back. A device-side sum
// was tried first and its own total moved between runs of the same untouched buffer, so it could
// not certify anything; reading every byte back over the normal path is deterministic and is the
// same path for the peer and the staged case, which is what makes the comparison fair.
static void* g_pin = nullptr;                                    // one pinned 512 MiB read-back buffer
static hipError_t checksum(int dev, const uint4* p, unsigned long long* /*unused*/, unsigned long long* out) {
    CK(hipSetDevice(dev));
    // one whole-buffer copy: the same call, same size, that the staging leg measures successfully
    CK(hipMemcpy(g_pin, p, kBytes, hipMemcpyDeviceToHost));
    const uint4* v = (const uint4*) g_pin;
    unsigned long long s = 0;
    for (size_t i = 0; i < kBytes / sizeof(uint4); ++i)
        s += (unsigned long long) v[i].x + v[i].y + v[i].z + v[i].w;
    *out = s;
    return hipSuccess;
}

static hipError_t head(int dev, const uint4* p, const char* what) {
    uint4 v{};
    CK(hipSetDevice(dev));
    CK(hipMemcpy(&v, p, sizeof(v), hipMemcpyDeviceToHost));
    std::printf("  head %-14s dev%d = %08x %08x %08x %08x\n", what, dev, v.x, v.y, v.z, v.w);
    return hipSuccess;
}

static hipError_t timed(int run_dev, const char* label, size_t bytes, int mode, uint4* dst, int dst_dev,
                 const uint4* src, int src_dev, void* pin, float* best_ms) {
    *best_ms = 1e30f;
    for (int it = 0; it < kIters; ++it) {
        hipEvent_t t0, t1;
        CK(hipSetDevice(run_dev));
        CK(hipEventCreate(&t0));
        CK(hipEventCreate(&t1));
        CK(hipEventRecord(t0));
        if (mode == 0) {
            CK(hipMemcpyPeer(dst, dst_dev, src, src_dev, bytes));
        } else if (mode == 3) {                   // device-local copy: the timer's own sanity bound
            CK(hipSetDevice(run_dev));
            CK(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToDevice));
        } else if (mode == 4) {                   // GPU -> pinned host, alone
            CK(hipSetDevice(src_dev));
            CK(hipMemcpy(pin, src, bytes, hipMemcpyDeviceToHost));
        } else if (mode == 5) {                   // pinned host -> GPU, alone
            CK(hipSetDevice(dst_dev));
            CK(hipMemcpy(dst, pin, bytes, hipMemcpyHostToDevice));
            CK(hipSetDevice(run_dev));
        } else if (mode == 1) {
            CK(hipMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, 0));
            CK(hipDeviceSynchronize());
        } else {
            CK(hipSetDevice(src_dev));
            CK(hipMemcpy(pin, src, bytes, hipMemcpyDeviceToHost));
            CK(hipSetDevice(dst_dev));
            CK(hipMemcpy(dst, pin, bytes, hipMemcpyHostToDevice));
            CK(hipSetDevice(run_dev));
        }
        CK(hipEventRecord(t1));
        CK(hipEventSynchronize(t1));
        float ms = 0.f;
        CK(hipEventElapsedTime(&ms, t0, t1));
        *best_ms = std::min(*best_ms, ms);
        CK(hipEventDestroy(t0));
        CK(hipEventDestroy(t1));
    }
    std::printf("%-26s best %8.2f ms = %6.2f GB/s\n", label, *best_ms, gbps(bytes, *best_ms));
    return hipSuccess;
}

int main() {
    int n = 0;
    CK(hipGetDeviceCount(&n));
    std::printf("devices=%d\n", n);
    if (n < 2) { std::printf("RESULT needs two GPUs\n"); return 1; }

    for (int d = 0; d < n; ++d) {
        hipDeviceProp_t p{};
        CK(hipGetDeviceProperties(&p, d));
        int dom = 0;
        (void) hipDeviceGetAttribute(&dom, hipDeviceAttributePciDomainID, d);
        std::printf("dev %d name=%s arch=%s bus=%04x:%02x:0 vram=%.1f GB\n", d, p.name, p.gcnArchName, dom,
                    p.pciBusID, (double) p.totalGlobalMem / (1024.0 * 1024 * 1024.0));
    }

    const int a = 0, b = 1;                            // a = R9700 lead, b = 8060S helper
    int ab = 0, ba = 0;
    CK(hipDeviceCanAccessPeer(&ab, a, b));
    CK(hipDeviceCanAccessPeer(&ba, b, a));
    std::printf("canAccessPeer %d->%d = %d ; %d->%d = %d\n", a, b, ab, b, a, ba);

    const size_t words = kBytes / sizeof(uint4);
    CK(hipHostAlloc(&g_pin, kBytes, hipHostAllocDefault));
    uint4 *pa = nullptr, *pb = nullptr, *pa2 = nullptr, *pb2 = nullptr;
    unsigned long long *part_a = nullptr, *part_b = nullptr;
    CK(hipSetDevice(a));
    CK(hipMalloc((void**) &pa, kBytes));
    CK(hipMalloc((void**) &pa2, kBytes));
    CK(hipMalloc((void**) &part_a, kBlocks * sizeof(unsigned long long)));
    CK(hipSetDevice(b));
    CK(hipMalloc((void**) &pb, kBytes));
    CK(hipMalloc((void**) &pb2, kBytes));
    // partials live on the device that computes them: summing on b into a's buffer over the peer
    // link returned stale block totals, which showed up as a few-million-off checksum delta
    CK(hipMalloc((void**) &part_b, kBlocks * sizeof(unsigned long long)));

    CK(hipSetDevice(a));
    fill_k<<<kBlocks, kThreads>>>(pa, words, 0xa5a5a5a5u);
    CL();
    CK(hipDeviceSynchronize());

    unsigned long long expect = 0, got = 0;
    checksum(a, pa, part_a, &expect);
    head(a, pa, "pa(filled)");
    std::printf("checksum on dev%d = %llu\n", a, expect);

    // zero the destination so a copy that silently does nothing cannot pass
    CK(hipSetDevice(b));
    CK(hipMemset(pb, 0, kBytes));
    CK(hipDeviceSynchronize());
    head(b, pb, "pb(before)");

    bool peer_ran = false;
    float ms_sync = 0.f, ms_async = 0.f, ms_rev = 0.f, ms_stage = 0.f;
    float ms_local_a = 0.f, ms_local_b = 0.f, ms_leg_d2h = 0.f, ms_leg_h2d = 0.f;
    if (ab && ba) {
        hipError_t ea, eb;
        CK(hipSetDevice(a));
        ea = hipDeviceEnablePeerAccess(b, 0);
        CK(hipSetDevice(b));
        eb = hipDeviceEnablePeerAccess(a, 0);
        std::printf("enablePeerAccess a->b rc=%d b->a rc=%d\n", (int) ea, (int) eb);
        if (ea == hipSuccess || ea == hipErrorPeerAccessAlreadyEnabled) {
            peer_ran = true;
            CK(timed(a, "PEER sync  R9700->APU", kBytes, 0, pb, b, pa, a, nullptr, &ms_sync));
            head(b, pb, "pb(after p2p)");
            checksum(b, pb, part_b, &got);
            std::printf("  payload R9700->APU: expect %llu got %llu %s\n", expect, got,
                        got == expect ? "MATCH" : "MISMATCH");

            CK(hipSetDevice(a));
            CK(hipMemset(pa, 0, kBytes));
            CK(hipDeviceSynchronize());
            CK(timed(b, "PEER sync  APU->R9700", kBytes, 0, pa, a, pb, b, nullptr, &ms_rev));
            head(a, pa, "pa(after p2p)");
            checksum(a, pa, part_a, &got);
            std::printf("  payload APU->R9700: expect %llu got %llu %s\n", expect, got,
                        got == expect ? "MATCH" : "MISMATCH");

            CK(timed(a, "PEER async R9700->APU", kBytes, 1, pb, b, pa, a, nullptr, &ms_async));
        }
    }

    // what the engine does today: device -> pinned host -> device, same payload
    void* pin = g_pin;                                           // reuse the read-back buffer
    CK(hipSetDevice(b));
    CK(hipMemset(pb, 0, kBytes));
    CK(hipDeviceSynchronize());
    CK(timed(a, "STAGED R9700->host->APU", kBytes, 2, pb, b, pa, a, pin, &ms_stage));
    head(b, pb, "pb(staged)");
    checksum(b, pb, part_b, &got);
    std::printf("  payload staged: expect %llu got %llu %s\n", expect, got, got == expect ? "MATCH" : "MISMATCH");

    // the timer's sanity bounds and the two staging legs on their own
    CK(timed(a, "LOCAL  R9700 (D2D)", kBytes, 3, pa2, a, pa, a, nullptr, &ms_local_a));
    CK(timed(b, "LOCAL  APU (D2D)", kBytes, 3, pb2, b, pb, b, nullptr, &ms_local_b));
    CK(timed(a, "LEG    R9700->host", kBytes, 4, nullptr, b, pa, a, pin, &ms_leg_d2h));
    CK(timed(b, "LEG    host->APU", kBytes, 5, pb, b, nullptr, a, pin, &ms_leg_h2d));

    std::printf("RESULT peer=%d p2p_fwd=%.2f ms p2p_rev=%.2f ms p2p_async=%.2f ms staged=%.2f ms "
                "local_r9700=%.2f ms local_apu=%.2f ms leg_d2h=%.2f ms leg_h2d=%.2f ms "
                "(link: root port 00:03.1 16.0 GT/s x4 = ~7.9 GB/s)\n",
                peer_ran ? 1 : 0, ms_sync, ms_rev, ms_async, ms_stage, ms_local_a, ms_local_b, ms_leg_d2h,
                ms_leg_h2d);
    CK(hipFreeHost(pin));
    return 0;
}
