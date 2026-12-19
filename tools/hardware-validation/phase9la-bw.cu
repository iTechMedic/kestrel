// Phase 9L-A experiment A: what transfer bandwidth does the expert-streaming path actually have here?
//
// Diagnostic only: it loads no model, touches no engine, enables no peer access (the can-access question is
// queried, never enabled), and writes nothing outside its output lines.  The point is to separate three
// numbers the phases kept in one bag: the physical link's throughput (a synthetic ceiling), the throughput
// of the engine's actual memory path (host pool -> single-threaded memcpy into pinned staging -> DMA into
// the R9700, the flow_push helper branch), and the effective expert-streaming rate of ~4.8 GB/s the phases
// measured inside the engine (bytes / wall, compute and synchronisation included).
//
// build:  hipcc -O2 -o phase9la-bw phase9la-bw.cu
// run:    ./phase9la-bw            (a few tens of seconds; every line is one measurement)
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "hip: %s @%d\n", \
    hipGetErrorString(e_), __LINE__); return 1; } } while (0)

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void row(const char* test, double mib, double gbs) {
    std::printf("BW %-18s %8.0f MiB %8.2f GB/s\n", test, mib, gbs);
    std::fflush(stdout);
}

int main() {
    int nd = 0;
    CK(hipGetDeviceCount(&nd));
    int lane = -1, helper = -1;
    for (int i = 0; i < nd; ++i) {
        hipDeviceProp_t p{};
        CK(hipGetDeviceProperties(&p, i));
        std::printf("DEV %d %s  l2=%d MiB  hostRegister=%d\n", i, p.name, (int)(p.l2CacheSize >> 20),
                    (int)p.canMapHostMemory);
        if (std::strstr(p.name, "R9700") != nullptr) lane = i;         // the engine's GPU lane
        else if (helper < 0 && i != lane) helper = i;
    }
    if (lane < 0) { std::fprintf(stderr, "no R9700: the lane device is not present\n"); return 1; }
    if (helper >= 0) {                                                  // query only: nothing is enabled
        int p2p = 0;
        CK(hipDeviceCanAccessPeer(&p2p, lane, helper));
        std::printf("PEER can-access lane<-other dev %d: %d (queried, never enabled)\n", helper, p2p);
    }
    CK(hipSetDevice(lane));

    auto bench = [&](const char* test, size_t bytes, auto once) {
        once();                                                        // warm the path, uncounted
        const int iters = bytes >= (size_t)1 << 30 ? 2 : 4;
        double t0 = now_s();
        for (int i = 0; i < iters; ++i) once();
        CK(hipDeviceSynchronize());
        double dt = (now_s() - t0) / iters;
        row(test, bytes / 1048576.0, (double)bytes / dt / 1e9);
    };

    const size_t M = 1u << 20;
    for (size_t sz : {64 * M, 256 * M, 1024 * M}) {
        // the two host-memory kinds, both directions: what a bare DMA can do on this link
        std::vector<char> page(sz, 0x5a);
        void* d = nullptr;
        CK(hipMalloc(&d, sz));
        bench("h2d-pageable", sz, [&] { CK(hipMemcpy(d, page.data(), sz, hipMemcpyHostToDevice)); });
        bench("d2h-pageable", sz, [&] { CK(hipMemcpy(page.data(), d, sz, hipMemcpyDeviceToHost)); });
        char* pin = nullptr;
        CK(hipHostMalloc(&pin, sz, hipHostMallocDefault));
        std::memset(pin, 0xa5, sz);
        bench("h2d-pinned", sz, [&] { CK(hipMemcpy(d, pin, sz, hipMemcpyHostToDevice)); });
        bench("d2h-pinned", sz, [&] { CK(hipMemcpy(pin, d, sz, hipMemcpyDeviceToHost)); });
        // the same pinned bytes, several transfers in flight: the link's pipelined ceiling
        if (sz >= 256 * M) {
            size_t part = sz / 4;
            hipStream_t s; CK(hipStreamCreate(&s));
            bench("h2d-pinned-x4", sz, [&] {
                for (size_t o = 0; o < sz; o += part)
                    CK(hipMemcpyAsync((char*)d + o, pin + o, part, hipMemcpyHostToDevice, s));
                CK(hipStreamSynchronize(s));
            });
            CK(hipStreamDestroy(s));
        }
        CK(hipFree(d));
        CK(hipHostFree(pin));
    }

    // the engine's helper branch, leg by leg: the pool is host RAM, the io thread memcpys a blob into
    // pinned staging, the DMA follows - serialized per item today, and pipelined as the counterfactual
    {
        const size_t item = 8 * M, stage = 16 * M, pool = 512 * M;
        char* poolp = nullptr; CK(hipHostMalloc(&poolp, pool, hipHostMallocDefault));
        std::memset(poolp, 0x3c, pool);
        char* st = nullptr; CK(hipHostMalloc(&st, 2 * stage, hipHostMallocDefault));
        void* d = nullptr; CK(hipMalloc(&d, 2 * stage));
        const int n = (int)(pool / item);
        double t0 = now_s();
        for (int i = 0; i < n; ++i) std::memcpy(st, poolp + (size_t)i * item, item);   // the io leg alone
        row("memcpy-1thread", item, (double)item * n / (now_s() - t0) / 1e9);
        {   // the same leg on four cores: is one io thread the limit, or the memory itself?
            auto mt = [&](const char* name, int th) {
                std::vector<std::thread> ts;
                double t = now_s();
                for (int k = 0; k < th; ++k)
                    ts.emplace_back([&, k] {
                        for (int i = k; i < n; i += th)
                            std::memcpy(st + (size_t)(k % 2) * stage, poolp + (size_t)i * item, item);
                    });
                for (auto& x : ts) x.join();
                row(name, item, (double)item * n / (now_s() - t) / 1e9);
            };
            mt("memcpy-4thread", 4);
        }
        t0 = now_s();
        for (int i = 0; i < n; ++i) CK(hipMemcpy(d, st, item, hipMemcpyHostToDevice));  // the DMA leg alone
        row("dma-8Mib-sync", item, (double)item * n / (now_s() - t0) / 1e9);
        t0 = now_s();
        for (int i = 0; i < n; ++i) {                                                  // as the engine runs it
            std::memcpy(st, poolp + (size_t)i * item, item);
            CK(hipMemcpy(d, st, item, hipMemcpyHostToDevice));
        }
        row("path-serialized", item, (double)item * n / (now_s() - t0) / 1e9);
        {   // double-buffered: copy item i+1 while item i's DMA is in flight; a slot may be rewritten only
            // after the DMA that read from it finished, so each slot carries its own event
            hipStream_t s; CK(hipStreamCreate(&s));
            hipEvent_t ev[2]; CK(hipEventCreateWithFlags(&ev[0], hipEventDisableTiming));
            CK(hipEventCreateWithFlags(&ev[1], hipEventDisableTiming));
            t0 = now_s();
            std::memcpy(st, poolp, item);
            CK(hipMemcpyAsync(d, st, item, hipMemcpyHostToDevice, s));
            CK(hipEventRecord(ev[0], s));
            for (int i = 1; i < n; ++i) {
                const int slot = i % 2;
                char* nb = st + (size_t)slot * stage;
                if (i >= 2) CK(hipEventSynchronize(ev[slot]));        // this slot's DMA (item i-2) done
                std::memcpy(nb, poolp + (size_t)i * item, item);      // overlaps the other slot's DMA
                CK(hipMemcpyAsync((char*)d + (size_t)slot * stage, nb, item, hipMemcpyHostToDevice, s));
                CK(hipEventRecord(ev[slot], s));
            }
            CK(hipStreamSynchronize(s));
            row("path-double-buf", item, (double)item * n / (now_s() - t0) / 1e9);
            CK(hipEventDestroy(ev[0]));
            CK(hipEventDestroy(ev[1]));
            CK(hipStreamDestroy(s));
        }
        CK(hipFree(d));
        CK(hipHostFree(st));
        CK(hipHostFree(poolp));
    }
    std::printf("DONE\n");
    return 0;
}
