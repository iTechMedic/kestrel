// Phase 9L-A experiment A: what transfer bandwidth does the expert-streaming path actually have here?
//
// Diagnostic only: loads no model, touches no engine, enables no peer access (the can-access question is
// queried, never enabled).  It separates three numbers the phases kept in one bag: the physical link's
// throughput (a synthetic ceiling), the throughput of the engine's actual memory path (host pool ->
// single-threaded memcpy into pinned staging -> DMA into the R9700, the flow_push helper branch), and the
// effective expert-streaming rate of ~4.8 GB/s the phases measured inside the engine (bytes / wall).
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

static int fails = 0;
static hipError_t step(const char* what, hipError_t e, int line) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIPFAIL %s -> %d (%s) @%d\n", what, (int)e, hipGetErrorName(e), line);
        std::fflush(stderr);
        ++fails;
    }
    return e;
}
#define CK(x) step(#x, (x), __LINE__)

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void row(const char* test, double mib, double gbs) {
    std::printf("BW %-18s %8.0f MiB %8.2f GB/s\n", test, mib, gbs);
    std::fflush(stdout);
}
static void timed(const char* test, size_t bytes, int iters, void (*once)(void*), void* ctx) {
    once(ctx);                                        // warm the path, uncounted
    double t0 = now_s();
    for (int i = 0; i < iters; ++i) once(ctx);
    CK(hipDeviceSynchronize());
    double dt = (now_s() - t0) / iters;
    row(test, bytes / 1048576.0, (double)bytes / dt / 1e9);
}

struct Copy { void* dst; const void* src; size_t n; hipMemcpyKind kind; };
static void do_copy(void* p) { auto* c = (Copy*)p; CK(hipMemcpy(c->dst, c->src, c->n, c->kind)); }
static void do_null(void*) {}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int nd = 0;
    CK(hipGetDeviceCount(&nd));
    int lane = -1;
    for (int i = 0; i < nd; ++i) {
        hipDeviceProp_t p{};
        CK(hipGetDeviceProperties(&p, i));
        std::printf("DEV %d %s\n", i, p.name);
        if (std::strstr(p.name, "R9700") != nullptr) lane = i;
    }
    if (lane < 0) { std::fprintf(stderr, "no R9700 present\n"); return 1; }
    for (int i = 0; i < nd; ++i)                       // query only: nothing is enabled
        if (i != lane) {
            int p2p = 0;
            CK(hipDeviceCanAccessPeer(&p2p, lane, i));
            std::printf("PEER can-access lane<-dev%d: %d (queried, never enabled)\n", i, p2p);
        }
    CK(hipSetDevice(lane));

    const size_t M = 1u << 20;
    for (size_t sz : {64 * M, 256 * M, 1024 * M}) {
        std::printf("-- size %zu MiB\n", sz / M);
        std::vector<char> page(sz, 0x5a);
        std::printf("   alloc pageable done\n");
        void* d = nullptr;
        CK(hipMalloc(&d, sz));
        Copy cp{d, page.data(), sz, hipMemcpyHostToDevice};
        timed("h2d-pageable", sz, 4, do_copy, &cp);
        cp.kind = hipMemcpyDeviceToHost;
        timed("d2h-pageable", sz, 4, do_copy, &cp);
        char* pin = nullptr;
        hipError_t e = hipHostMalloc(&pin, sz, hipHostMallocDefault);
        std::printf("   hostMalloc(%zu MiB) -> %d (%s)\n", sz / M, (int)e, hipGetErrorName(e));
        if (e != hipSuccess || pin == nullptr) { ++fails; CK(hipFree(d)); continue; }
        std::memset(pin, 0xa5, sz);
        cp.src = pin;
        cp.kind = hipMemcpyHostToDevice;
        timed("h2d-pinned", sz, 4, do_copy, &cp);
        cp.kind = hipMemcpyDeviceToHost;
        timed("d2h-pinned", sz, 4, do_copy, &cp);
        if (sz >= 256 * M) {                           // the link's pipelined ceiling
            struct Multi { void* d; char* pin; size_t sz, part; hipStream_t s; } mu{d, pin, sz, sz / 4, nullptr};
            CK(hipStreamCreate(&mu.s));
            auto multi = [](void* p) {
                auto* m = (Multi*)p;
                for (size_t o = 0; o < m->sz; o += m->part)
                    CK(hipMemcpyAsync((char*)m->d + o, m->pin + o, m->part, hipMemcpyHostToDevice, m->s));
                CK(hipStreamSynchronize(m->s));
            };
            multi(&mu);
            double t0 = now_s();
            for (int i = 0; i < 4; ++i) multi(&mu);
            row("h2d-pinned-x4", sz / 1048576.0, (double)sz * 4 / (now_s() - t0) / 1e9);
            CK(hipStreamDestroy(mu.s));
        }
        CK(hipFree(d));
        CK(hipHostFree(pin));
    }

    // the engine's helper branch, leg by leg: the pool is host RAM; the io thread memcpys a blob into
    // pinned staging and the DMA follows - serialized per item today, and pipelined as the counterfactual
    {
        std::printf("-- the helper branch: pool (pinned host) -> 1-thread memcpy -> pinned staging -> DMA\n");
        const size_t item = 8 * M, stage = 16 * M, pool = 512 * M;
        char* poolp = nullptr;
        CK(hipHostMalloc(&poolp, pool, hipHostMallocDefault));
        std::memset(poolp, 0x3c, pool);
        char* st = nullptr;
        CK(hipHostMalloc(&st, 2 * stage, hipHostMallocDefault));
        void* d = nullptr;
        CK(hipMalloc(&d, 2 * stage));
        const int n = (int)(pool / item);
        double t0 = now_s();
        for (int i = 0; i < n; ++i) std::memcpy(st, poolp + (size_t)i * item, item);   // the io leg alone
        row("memcpy-1thread", item, (double)item * n / (now_s() - t0) / 1e9);
        {   // the same leg on four cores: is one io thread the limit, or the memory itself?
            struct MT { char* st; const char* poolp; int n, th; size_t item, stage; } mt{st, poolp, n, 4, item, stage};
            t0 = now_s();
            std::vector<std::thread> ts;
            for (int k = 0; k < mt.th; ++k)
                ts.emplace_back([&mt, k] {
                    for (int i = k; i < mt.n; i += mt.th)
                        std::memcpy(mt.st + (size_t)(k % 2) * mt.stage, mt.poolp + (size_t)i * mt.item, mt.item);
                });
            for (auto& x : ts) x.join();
            row("memcpy-4thread", item, (double)item * n / (now_s() - t0) / 1e9);
        }
        Copy cp{d, st, item, hipMemcpyHostToDevice};
        t0 = now_s();
        for (int i = 0; i < n; ++i) do_copy(&cp);                                     // the DMA leg alone
        row("dma-8Mib-sync", item, (double)item * n / (now_s() - t0) / 1e9);
        t0 = now_s();
        for (int i = 0; i < n; ++i) {                                                  // as the engine runs it
            std::memcpy(st, poolp + (size_t)i * item, item);
            do_copy(&cp);
        }
        row("path-serialized", item, (double)item * n / (now_s() - t0) / 1e9);
        {   // double-buffered: a slot may be rewritten only after the DMA that read from it finished
            hipStream_t s;
            CK(hipStreamCreate(&s));
            hipEvent_t ev[2];
            CK(hipEventCreateWithFlags(&ev[0], hipEventDisableTiming));
            CK(hipEventCreateWithFlags(&ev[1], hipEventDisableTiming));
            t0 = now_s();
            std::memcpy(st, poolp, item);
            CK(hipMemcpyAsync(d, st, item, hipMemcpyHostToDevice, s));
            CK(hipEventRecord(ev[0], s));
            for (int i = 1; i < n; ++i) {
                const int slot = i % 2;
                char* nb = st + (size_t)slot * stage;
                if (i >= 2) CK(hipEventSynchronize(ev[slot]));     // this slot's DMA (item i-2) done
                std::memcpy(nb, poolp + (size_t)i * item, item);   // overlaps the other slot's DMA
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
    std::printf("DONE fails=%d\n", fails);
    return fails ? 2 : 0;
}
