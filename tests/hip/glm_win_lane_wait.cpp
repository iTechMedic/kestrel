// tests/hip/glm_win_lane_wait.cpp - the GLM speculative window's CPU-lane answer waits, over a live peer
// mailbox, driven through the window's own dispatch (maya::core::glm_win_wait_token / glm_win_wait_group,
// include/maya/core/glm_win_wait.hpp) exactly as src/core/glm_window.cu's lane_wait calls them.  One GPU, two
// streams: the second stream replays the helper's wait_setup + signal_done per layer, as
// tests/hip/glm_peer_mailbox.cpp does for the launchers themselves.
//
// What this pins: a peer route whose token the helper had no expert for publishes that token's seq word with
// glm_hip_mb::kSeqNoAddBit (glm_hip_mailbox.cu:203), while the helper's ack is always the plain seq
// (peer_signal_done_kernel, glm_hip_mailbox.cu:305).  The seq word only matches that ack once the bit is masked
// off.  Fed to the generic gf::moe_cpu_wait / moe_cpu_wait_rows - what the window's scalar arm did before the
// reader choice was factored out - it never matches: the wait spins ~30 s, gives up (wait_diag code 2), and
// adds the answer part the helper never wrote.  Stalled turn, wrong token, no error anywhere.
//
// Cases (each in both arms: a wait a token, and the one rows launch the window takes when the helper's prompt
// exchange is ready or MAYA_GLM_WIN_WAIT_ROWS=1):
//   peer/flagged-no-add - every token pne == 0: nothing added, no give-up
//   peer/answer-adds    - every token pne >  0: the helper's answer added once a layer
//   peer/mixed-tokens   - a flagged token and a working token in one group (the decode shape)
//   cpu-lane            - no peer: the host CPU lane's own answer through the generic readers, and the seq word
//                         0 / null seq slot that must launch nothing
//
// The two lanes share this one GPU, and the helper's spin budget is HALF the lead's (1 << 35 in
// peer_wait_setup_kernel against 1 << 36 in the wait readers): when another process has the device, the helper
// gives up first, its acks then run past what the lead is waiting for, and every later wait of the case spins
// out.  That is a scheduling failure, not the product's, so such a case ends as 77 (a ctest skip) instead of an
// hour of spinning - but ONLY on evidence taken from outside the mailbox (device_contention), because a helper
// that gives up with the device otherwise idle is what a wrong reader looks like from here too.  ctest holds the
// case alone (RUN_SERIAL) so no co-runner is expected; without evidence a give-up FAILS.
//
// A failed case is one of two classes, and only one of them can ever become that skip (lane_wait_verdict):
//   confirmed - a row that is not what the case says for a token whose wait was ANSWERED, or a seq word that
//     broke the protocol.  The route produced an answer that is wrong; whoever else happened to hold the device
//     is no defence, so it FAILS with evidence and without it.
//   stalled - a wait that gave up (wait_diag) and whatever that token's row then carries.  Undetermined: the
//     readers never got to say anything, so with independent evidence it is the scheduler's, and without it a FAIL.
// LW_SKIP_POLICY=1 (ctest hip_glm_win_lane_wait_skip_policy) runs the rule against injected failures, so the
// distinction is covered by a test and not only by this comment.
//
// The defect itself is covered by a case of its own, LW_UNMASKED=1 (ctest hip_glm_win_lane_wait_unmasked): the
// window's scalar arm fed the generic unmasked reader, as it was before the reader choice was factored out.  It
// waits out one whole spin budget (~30 s on the rig) and passes BY GIVING UP, which is why it is not in the fast
// run - and it fails if the mailbox ever stops flagging a no-add token, since then the fast cases would silently
// stop covering the defect.
#include "maya/core/glm_win_wait.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <dirent.h>
#include <unistd.h>
#endif

namespace mb = maya::kernels::glm_hip_mb;
namespace gf = maya::kernels::glmf;

using maya::core::glm_win_wait_group;
using maya::core::glm_win_wait_rows;
using maya::core::glm_win_wait_rows_env;
using maya::core::glm_win_wait_token;

#define CK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int) _e, cudaGetErrorString(_e), __FILE__, __LINE__); \
        return 1; \
    } \
} while (0)

namespace {

constexpr int E = 256;        // n_embd: a multiple of 4, the HIP reader adds float4s
constexpr int NE = 32;        // n_expert
constexpr int K = 8;          // experts routed a token
constexpr int kT = 3;         // the window group's tokens (> 1: what the peer window requires)
// a case's shape, argv[1] and argv[2] (a wrong lane reader stalls ~30 s a token a layer, so a demonstration of
// one runs "1 1"; the shape a normal run uses stays 4 x 6, which is 24 answered rounds an arm)
int g_layers = 4;
int g_iters = 6;
constexpr float kPoison = 999.0f;   // ans[t].part when the helper wrote nothing

int g_fails = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fails;
    }
}

/// An env switch as the cases read it: present, and not "0".
bool env_on(const char* key) {
    const char* v = std::getenv(key);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

void set_rows_env(const char* v) {
#if defined(_WIN32)
    _putenv_s("MAYA_GLM_WIN_WAIT_ROWS", v != nullptr ? v : "");
#else
    if (v != nullptr) setenv("MAYA_GLM_WIN_WAIT_ROWS", v, 1);
    else unsetenv("MAYA_GLM_WIN_WAIT_ROWS");
#endif
}

/// MAYA_GLM_WIN_WAIT_ROWS and the rows/scalar choice the window makes from it.
int check_rows_choice() {
    expect(glm_win_wait_rows(-1, true, 4, true), "unset with a prompt exchange: the rows launch");
    expect(!glm_win_wait_rows(-1, false, 4, true), "unset with none: a wait a token (the D1 arm)");
    expect(!glm_win_wait_rows(0, true, 4, true), "MAYA_GLM_WIN_WAIT_ROWS=0: a wait a token");
    expect(glm_win_wait_rows(1, false, 4, true), "MAYA_GLM_WIN_WAIT_ROWS=1: the rows launch");
    expect(!glm_win_wait_rows(1, true, 1, true), "one token: no rows launch");
    expect(!glm_win_wait_rows(1, true, 4, false), "no seq word: no rows launch");
    expect(!glm_win_wait_rows(1, true, gf::kMaxMvNt + 1, true), "beyond kMaxMvNt: a wait a token");

    set_rows_env(nullptr);
    expect(glm_win_wait_rows_env() == -1, "unset MAYA_GLM_WIN_WAIT_ROWS reads as -1");
    set_rows_env("");
    expect(glm_win_wait_rows_env() == -1, "an empty MAYA_GLM_WIN_WAIT_ROWS reads as -1");
    set_rows_env("0");
    expect(glm_win_wait_rows_env() == 0, "MAYA_GLM_WIN_WAIT_ROWS=0 reads as 0");
    set_rows_env("1");
    expect(glm_win_wait_rows_env() == 1, "MAYA_GLM_WIN_WAIT_ROWS=1 reads as 1");
    set_rows_env(nullptr);
    return g_fails == 0 ? 0 : 1;
}

// ---- is this device actually ours? ----------------------------------------------------------------------
//
// device_contention's two signals come from the driver, not from the mailbox: another process holding the card's
// DRM render node (the two lanes live in this process and this process only), or amdgpu's own busy figure still
// moving with BOTH of our streams synced.  Either one makes a helper give-up a scheduling skip; neither does, the
// case fails.  Without /sys readable nothing can be evidenced and a give-up fails too - run this on the host, as
// the HIP tests do anyway.
constexpr int kIdleBusyPct = 20;   // (amdgpu reports 0 idle; a co-runner's kernels report near 100)

struct Contention {
    bool other_process = false;
    int max_busy = 0;
    long other_pid = 0;
    char node[32] = "no /sys drm node";
    char why[160] = "nothing else had this device and it reported itself idle";
    bool evidence() const { return other_process || max_busy >= kIdleBusyPct; }
};

// A failed case's two classes (the header): a row the route confirmed wrong, and a wait that never got an answer.
constexpr int kInjectData = 1;    // a row off by one with every wait answered
constexpr int kInjectStall = 2;   // a wait that reports it gave up, and the row it then added
int g_inject = 0;                 // (only check_skip_policy sets these two: no ordinary run can fake a verdict)
int g_force_evidence = 0;
int g_stalled_at_setup = 0;       // (run_case's last verdict: 77 given before any row or seq word was read at all)

/// check_skip_policy's stand-in for a device another process holds - the shape device_contention reports, with why
/// naming the hook, so a line it produces can never be read as the driver's own word.
Contention forced_contention() {
    Contention c;
    c.other_process = true;
    c.other_pid = 1;
    std::snprintf(c.node, sizeof c.node, "forced");
    std::snprintf(c.why, sizeof c.why, "%s", "LW_SKIP_POLICY's own hook: no process was actually seen");
    return c;
}

/// What a failed case means.  A confirmed wrong row outranks a give-up in the same case: the route did answer that
/// token and still got it wrong.  Only a case whose failure is nothing but give-ups can be somebody else's doing,
/// and then only on a signal taken from outside the mailbox - never on the mailbox's own word.
int lane_wait_verdict(int confirmed, int stalled, const Contention& c) {
    if (confirmed != 0) return 1;
    if (stalled == 0) return 0;
    return c.evidence() ? 77 : 1;
}

#if defined(__linux__)
/// A directory entry's name into one of these buffers (a dirent's d_name is 256 bytes long, which snprintf would
/// warn about for a 32-byte node name; a DRM node name is "card1" or "renderD128").
void copy_name(char* to, size_t n, const char* from) {
    size_t i = 0;
    for (; i + 1 < n && from[i] != '\0'; ++i) to[i] = from[i];
    to[i] = '\0';
}

/// The card a HIP device sits on, by PCI bus id: its DRM card name and render node (the same route
/// src/ds4/ds4_model.cu's hip_vram_info takes to read the APU's carve-out).
bool drm_nodes(int dev, char* card, size_t ncard, char* render, size_t nrender) {
    char bus[64] = {0};
    if (cudaDeviceGetPCIBusId(bus, (int) sizeof bus, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    for (char* c = bus; *c != '\0'; ++c) *c = (char) std::tolower((unsigned char) *c);
    DIR* d = opendir((std::string("/sys/bus/pci/devices/") + bus + "/drm").c_str());
    if (d == nullptr) return false;
    struct dirent* e = nullptr;
    bool found = false;
    while ((e = readdir(d)) != nullptr) {
        const char* n = e->d_name;
        if (std::strncmp(n, "card", 4) == 0 && n[4] >= '0' && n[4] <= '9') {
            const char* p = n + 4;
            for (; *p >= '0' && *p <= '9'; ++p) {}
            if (*p == '\0' && card != nullptr && card[0] == '\0') {   // (card1, not card1-HDMI-A-1)
                copy_name(card, ncard, n);
                found = true;
            }
        } else if (std::strncmp(n, "renderD", 7) == 0 && render != nullptr && render[0] == '\0') {
            copy_name(render, nrender, n);
        }
    }
    closedir(d);
    return found;
}
#endif

/// Sample the device with our own work drained.  Call it only with both streams synced: work still queued on
/// either lane reads as busy, and on the peer stream that is exactly what a stranded helper looks like.
Contention device_contention() {
    Contention c;
    if (g_force_evidence != 0) return forced_contention();   // (check_skip_policy's rule check, and nothing else)
#if defined(__linux__)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return c;
    }
    char card[32] = {0}, render[32] = {0};
    const bool known = drm_nodes(dev, card, sizeof card, render, sizeof render);
    if (render[0] != '\0') copy_name(c.node, sizeof c.node, render);
    if (render[0] != '\0') {
        DIR* proc = opendir("/proc");
        if (proc != nullptr) {
            char link[256];
            struct dirent* e = nullptr;
            while ((e = readdir(proc)) != nullptr) {
                long pid = 0;
                for (const char* p = e->d_name; *p != '\0'; ++p) {
                    if (*p < '0' || *p > '9') { pid = -1; break; }
                    pid = pid * 10 + (*p - '0');
                }
                if (pid <= 0 || pid == (long) getpid()) continue;
                const std::string fds = "/proc/" + std::string(e->d_name) + "/fd";
                DIR* dir = opendir(fds.c_str());
                if (dir == nullptr) continue;   // (another user's process: its fds are not readable here)
                struct dirent* fe = nullptr;
                while ((fe = readdir(dir)) != nullptr) {
                    if (fe->d_name[0] == '.') continue;
                    const std::string lp = fds + "/" + fe->d_name;
                    const ssize_t n = readlink(lp.c_str(), link, sizeof link - 1);
                    if (n <= 0) continue;
                    link[n] = '\0';
                    const char* base = std::strrchr(link, '/');
                    if (std::strcmp(base != nullptr ? base + 1 : link, render) == 0) {
                        c.other_process = true;
                        c.other_pid = pid;
                        break;
                    }
                }
                closedir(dir);
                if (c.other_process) break;
            }
            closedir(proc);
        }
    }
    if (card[0] != '\0') {
        const std::string bp = std::string("/sys/class/drm/") + card + "/device/gpu_busy_percent";
        std::this_thread::sleep_for(std::chrono::milliseconds(150));   // (let the driver's sample window clear)
        for (int i = 0; i < 8; ++i) {
            std::ifstream f(bp);
            int v = 0;
            if (f >> v) c.max_busy = std::max(c.max_busy, v);
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }
    if (c.other_process)
        std::snprintf(c.why, sizeof c.why, "process %ld held %s", c.other_pid, c.node);
    else if (c.max_busy >= kIdleBusyPct)
        std::snprintf(c.why, sizeof c.why, "%s still %d%% busy after both lanes drained", c.node, c.max_busy);
    else if (!known)
        std::snprintf(c.why, sizeof c.why, "the device's /sys drm node is not readable, so nothing could be evidenced");
#endif
    return c;
}

/// The window's lane_wait against a live peer mailbox.  The seq counter runs across every case: a stale ack
/// must never satisfy a later need.
struct Peer {
    cudaStream_t lead_s = nullptr, peer_s = nullptr;
    mb::PeerMailbox* mb_h = nullptr;   // host
    mb::PeerMailbox* mb_d = nullptr;   // ... and as the devices see it
    uint32_t* lead_base_d = nullptr;
    uint32_t* peer_base_d = nullptr;
    float* logits_d = nullptr;
    float* out_d = nullptr;            // the lead's FFN rows: what the waits add into
    float* src_d = nullptr;            // the helper's expert rows: what it publishes as ans[t].part
    uint8_t* xq_d = nullptr;
    uint8_t* peer_xq_d = nullptr;
    unsigned long long* tab_d = nullptr;
    unsigned long long* hptr_d = nullptr;
    unsigned long long* plan_ptr_d = nullptr;
    float* plan_w_d = nullptr;
    int* plan_id_d = nullptr;
    uint64_t* peer_ptr_d = nullptr;
    float* peer_w_d = nullptr;
    int* skip_d = nullptr;
    unsigned int* seq_d = nullptr;     // [kT] the window's per-token cpu_seq words
    unsigned int* diag_d = nullptr;    // [kT][16] MoeDev::wait_diag, a slot a token
    int* err_h = nullptr;              // the route kernel's host-mapped route_error
    cudaGraphExec_t helper = nullptr;
    uint32_t seq_h = 0;
};

int peer_open(Peer& p) {
    CK(cudaStreamCreateWithFlags(&p.lead_s, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&p.peer_s, cudaStreamNonBlocking));
    void* host_p = nullptr;
    if (hipHostMalloc(&host_p, sizeof(mb::PeerMailbox),
                      hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) {
        std::fprintf(stderr, "hipHostMalloc PeerMailbox failed\n");
        return 1;
    }
    std::memset(host_p, 0, sizeof(mb::PeerMailbox));
    p.mb_h = (mb::PeerMailbox*) host_p;
    void* dev_p = nullptr;
    CK(cudaHostGetDevicePointer(&dev_p, host_p, 0));
    p.mb_d = (mb::PeerMailbox*) dev_p;

    const int xq_bytes = (E / 32) * 36;
    CK(cudaMalloc(&p.lead_base_d, sizeof(uint32_t)));
    CK(cudaMalloc(&p.peer_base_d, sizeof(uint32_t)));
    CK(cudaMalloc(&p.logits_d, (size_t) kT * NE * sizeof(float)));
    CK(cudaMalloc(&p.out_d, (size_t) kT * E * sizeof(float)));
    CK(cudaMalloc(&p.src_d, (size_t) g_layers * kT * E * sizeof(float)));   // a distinct row a layer
    CK(cudaMalloc(&p.xq_d, (size_t) kT * xq_bytes));
    CK(cudaMalloc(&p.peer_xq_d, (size_t) kT * xq_bytes));
    CK(cudaMalloc(&p.tab_d, (size_t) g_layers * NE * sizeof(unsigned long long)));
    CK(cudaMalloc(&p.hptr_d, (size_t) g_layers * NE * sizeof(unsigned long long)));
    CK(cudaMalloc(&p.plan_ptr_d, (size_t) kT * 8 * sizeof(unsigned long long)));
    CK(cudaMalloc(&p.plan_w_d, (size_t) kT * 8 * sizeof(float)));
    CK(cudaMalloc(&p.plan_id_d, (size_t) kT * 8 * sizeof(int)));
    CK(cudaMalloc(&p.peer_ptr_d, (size_t) kT * 8 * sizeof(uint64_t)));
    CK(cudaMalloc(&p.peer_w_d, (size_t) kT * 8 * sizeof(float)));
    CK(cudaMalloc(&p.skip_d, sizeof(int)));
    CK(cudaMalloc(&p.seq_d, (size_t) kT * sizeof(unsigned int)));
    CK(cudaMalloc(&p.diag_d, (size_t) kT * 16 * sizeof(unsigned int)));
    if (cudaHostAlloc((void**) &p.err_h, sizeof(int), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
        std::fprintf(stderr, "cudaHostAlloc route_error failed\n");
        return 1;
    }

    std::vector<float> logits((size_t) kT * NE, -10.0f);
    for (int t = 0; t < kT; ++t)
        for (int j = 0; j < K; ++j) logits[(size_t) t * NE + (t * K + j) % NE] = 5.0f - 0.1f * (float) j;
    CK(cudaMemcpy(p.logits_d, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<unsigned long long> hptr((size_t) g_layers * NE, 0x2000ull);   // every expert the helper knows
    CK(cudaMemcpy(p.hptr_d, hptr.data(), hptr.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    // the helper's rows, a value a layer: token t's answer from layer l carries (t + 1) << l, so the row the
    // group ends up with decodes WHICH layers' answers landed (a missing add is a missing bit, not a fudge factor)
    std::vector<float> src((size_t) g_layers * kT * E);
    for (int l = 0; l < g_layers; ++l)
        for (int t = 0; t < kT; ++t)
            for (int i = 0; i < E; ++i) src[((size_t) l * kT + t) * E + i] = (float) ((t + 1) << l);
    CK(cudaMemcpy(p.src_d, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemset(p.xq_d, 0, (size_t) kT * xq_bytes));

    cudaGraph_t graph = nullptr;
    CK(cudaStreamBeginCapture(p.peer_s, cudaStreamCaptureModeThreadLocal));
    for (int l = 0; l < g_layers; ++l) {
        mb::launch_wait_setup(p.mb_d, p.peer_base_d, l, kT, xq_bytes, p.peer_ptr_d, p.peer_w_d, p.peer_xq_d,
                              p.skip_d, p.peer_s);
        mb::launch_signal_done(p.mb_d, p.peer_base_d, l, kT, p.src_d + (size_t) l * kT * E, E, p.peer_s);
    }
    CK(cudaStreamEndCapture(p.peer_s, &graph));
    CK(cudaGraphInstantiate(&p.helper, graph, nullptr, nullptr, 0));
    CK(cudaGraphDestroy(graph));
    return 0;
}

void peer_close(Peer& p) {   // (what is being released is gone either way: the statuses are not worth a line each)
    if (p.helper != nullptr) (void) cudaGraphExecDestroy(p.helper);
    (void) cudaFree(p.lead_base_d); (void) cudaFree(p.peer_base_d); (void) cudaFree(p.logits_d);
    (void) cudaFree(p.out_d); (void) cudaFree(p.src_d); (void) cudaFree(p.xq_d); (void) cudaFree(p.peer_xq_d);
    (void) cudaFree(p.tab_d); (void) cudaFree(p.hptr_d); (void) cudaFree(p.plan_ptr_d); (void) cudaFree(p.plan_w_d);
    (void) cudaFree(p.plan_id_d); (void) cudaFree(p.peer_ptr_d); (void) cudaFree(p.peer_w_d); (void) cudaFree(p.skip_d);
    (void) cudaFree(p.seq_d); (void) cudaFree(p.diag_d);
    if (p.err_h != nullptr) (void) cudaFreeHost(p.err_h);
    if (p.mb_h != nullptr) (void) cudaFreeHost(p.mb_h);
    (void) cudaStreamDestroy(p.lead_s); (void) cudaStreamDestroy(p.peer_s);
}

/// One case: `helper_mask` bit t set = the helper owns token t's experts (its answer is published), clear = the
/// route flags that token with kSeqNoAddBit and the helper writes no part.  `rows` picks the arm.  0 passed, 1
/// failed, 77 the device was not ours to hold.
int run_case(Peer& p, int helper_mask, bool rows, const char* name) {
    g_stalled_at_setup = 0;
    // token t's experts are in the lead's table when its bit is clear (pne == 0), in the helper's when set
    std::vector<unsigned long long> tab((size_t) g_layers * NE, 0x1000ull);
    for (int l = 0; l < g_layers; ++l)
        for (int t = 0; t < kT; ++t)
            if ((helper_mask & (1 << t)) != 0)
                for (int j = 0; j < K; ++j) tab[(size_t) l * NE + (t * K + j) % NE] = 0ull;
    CK(cudaMemcpy(p.tab_d, tab.data(), tab.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    // (the lanes run on non-blocking streams: the legacy stream orders nothing against them, so these resets
    //  go on the lead's own stream or they can land on top of the case's first route)
    CK(cudaMemsetAsync(p.out_d, 0, (size_t) kT * E * sizeof(float), p.lead_s));
    CK(cudaMemsetAsync(p.diag_d, 0, (size_t) kT * 16 * sizeof(unsigned int), p.lead_s));
    CK(cudaMemsetAsync(p.seq_d, 0, (size_t) kT * sizeof(unsigned int), p.lead_s));
    *p.err_h = 0;
    for (int t = 0; t < kT; ++t)
        for (int i = 0; i < E; ++i) p.mb_h->ans[t].part[i] = kPoison;   // never written: never added

    const int xq_bytes = (E / 32) * 36;
    const auto started = std::chrono::steady_clock::now();
    for (int it = 0; it < g_iters; ++it) {
        const uint32_t base = p.seq_h + 1u;
        p.seq_h += (uint32_t) (g_layers * kT);
        mb::launch_set_base(p.peer_base_d, base, p.peer_s);
        CK(cudaGraphLaunch(p.helper, p.peer_s));
        mb::launch_set_base(p.lead_base_d, base, p.lead_s);
        for (int l = 0; l < g_layers; ++l) {
            mb::PeerRouteArgs pa{};
            pa.mb_lead = p.mb_d;
            pa.base_seq_d = p.lead_base_d;
            pa.layer = l;
            pa.layer_idx = l;
            pa.T = kT;
            pa.n_expert = NE;
            pa.k = K;
            pa.n_embd = E;
            pa.norm_w = 1;
            pa.norm_hf = 1;
            pa.w_scale = 1.0f;
            pa.logits = p.logits_d;
            pa.xq = p.xq_d;
            pa.xq_bytes = xq_bytes;
            pa.tab = p.tab_d;
            pa.helper_ptr = p.hptr_d;
            pa.plan_ptr = p.plan_ptr_d;
            pa.plan_w = p.plan_w_d;
            pa.plan_id = p.plan_id_d;
            for (int t = 0; t < kT; ++t) pa.cpu_seq[t] = p.seq_d + t;
            pa.route_error = p.err_h;
            mb::launch_peer_route(pa, p.lead_s);
            gf::MoeDev tok[kT];
            gf::CpuWaitRows cw{};
            for (int t = 0; t < kT; ++t) {
                tok[t] = gf::MoeDev{};
                tok[t].cpu_seq = p.seq_d + t;
                tok[t].cpu_ans = &p.mb_d->ans[t];
                tok[t].wait_diag = p.diag_d + t * 16;
                cw.seq[t] = tok[t].cpu_seq;
                cw.ans[t] = tok[t].cpu_ans;
                cw.out[t] = p.out_d + (size_t) t * E;
            }
            if (rows) glm_win_wait_group(cw, kT, E, true, p.lead_s);
            else for (int t = 0; t < kT; ++t) glm_win_wait_token(tok[t], p.out_d + (size_t) t * E, E, true, p.lead_s);
        }
        if (it == 0 && helper_mask != 0) {   // (the first iteration is over: both streams reached their end)
            // skip_d reads 1 both when the helper gave up and when it genuinely had nothing to do, so only a case
            // whose tokens DO have helper experts can tell the two apart - which is why the answered cases run first
            CK(cudaStreamSynchronize(p.lead_s));
            CK(cudaStreamSynchronize(p.peer_s));
            int skipped = 0;
            CK(cudaMemcpy(&skipped, p.skip_d, sizeof(skipped), cudaMemcpyDeviceToHost));
            if (skipped != 0) {
                const Contention c = device_contention();   // (both lanes are synced above)
                if (c.evidence()) {
                    std::fprintf(stderr,
                                 "SKIP: %s - the helper lane gave up waiting its route while %s: the two lanes lost "
                                 "their lockstep to someone else, so this run says nothing about the readers\n",
                                 name, c.why);
                    g_stalled_at_setup = 1;   // (nothing of the case was ever read: not a verdict about anything)
                    return 77;
                }
                std::fprintf(stderr,
                             "FAIL: %s - the helper lane gave up waiting its route and %s: that is the mailbox or a "
                             "reader, not the scheduler\n",
                             name, c.why);
                return 1;
            }
        }
    }
    CK(cudaStreamSynchronize(p.lead_s));
    CK(cudaStreamSynchronize(p.peer_s));
    // the whole case's GPU work: a wait that read its seq word unmasked spent ~30 s of it
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();

    std::vector<float> got((size_t) kT * E);
    CK(cudaMemcpy(got.data(), p.out_d, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<unsigned int> diag((size_t) kT * 16);
    CK(cudaMemcpy(diag.data(), p.diag_d, diag.size() * sizeof(unsigned int), cudaMemcpyDeviceToHost));
    // check_skip_policy's two shapes of failure, on the host's copies of what this case observed: the GPU work is
    // the same, only the verdict's inputs change.  Each one is named in the log, so an injected line cannot be
    // mistaken for a measurement - and no ordinary run reaches here with g_inject set.
    // (the two land on different tokens on purpose: their combination is one of the rule's cases, and a give-up on
    //  the token whose row is wrong would swallow that row)
    if ((g_inject & kInjectData) != 0) {
        std::fprintf(stderr, "INJECT %s: token 1 row 0 off by one, its wait answered (the verdict rule, not the "
                             "readers)\n", name);
        got[E] += 1.0f;
    }
    if ((g_inject & kInjectStall) != 0) {
        std::fprintf(stderr, "INJECT %s: token 0 reports its wait gave up (the verdict rule, not the readers)\n", name);
        diag[0] = 1u;
        diag[1] = 2u;   // kind 2: the CPU-lane answer never matched
    }

    // every layer of every iteration adds its own value: (t + 1) * (2^g_layers - 1), a helper token at all
    float want[kT] = {};
    const float layers_bits = (float) ((1 << g_layers) - 1);
    for (int t = 0; t < kT; ++t)
        want[t] = (helper_mask & (1 << t)) != 0 ? (float) g_iters * (float) (t + 1) * layers_bits : 0.0f;
    // two classes, and only one of them is ever a skip: a row whose wait was ANSWERED and is still wrong is the
    // product's (confirmed), a row whose wait gave up proved nothing either way (stalled).  A token that gave up
    // cannot also convict the readers with the row it added after giving up, so its mismatches are not confirmed.
    int confirmed = 0, stalled = 0;
    for (int t = 0; t < kT; ++t) {
        const bool gave_up = diag[t * 16] != 0u;   // kind 2 = the CPU-lane answer never matched
        if (gave_up) {
            std::fprintf(stderr, "GAVE UP %s: token %d kind %u need %u saw %u\n", name, t, diag[t * 16 + 1],
                         diag[t * 16 + 2], diag[t * 16 + 3]);
            ++stalled;
        }
        int bad = 0;
        for (int i = 0; i < E; ++i) {
            const float v = got[(size_t) t * E + i];
            if (std::fabs(v - want[t]) > 1e-4f) {
                if (!gave_up && confirmed < 3)
                    std::fprintf(stderr, "MISMATCH %s: token %d row %d got %.4f want %.4f\n", name, t, i, v, want[t]);
                ++bad;
            }
        }
        if (!gave_up) confirmed += bad;
    }
    // the case's shape only exists if the route flagged what the case says it flagged: the seq word of a token the
    // helper has no experts for carries kSeqNoAddBit, and the helper's ack never does. Were either side to change,
    // peer/flagged-no-add would pass through ANY reader and this file would stop covering the defect it is for.
    unsigned int seq_after[kT] = {};
    CK(cudaMemcpy(seq_after, p.seq_d, sizeof(seq_after), cudaMemcpyDeviceToHost));
    for (int t = 0; t < kT; ++t) {
        const bool flagged = (helper_mask & (1 << t)) == 0;
        const bool bit = (seq_after[t] & mb::kSeqNoAddBit) != 0u;
        const unsigned int ack = p.mb_h->ans[t].seq;   // (the last layer of the last iteration)
        if (bit != flagged || (ack & mb::kSeqNoAddBit) != 0u || ack != (seq_after[t] & ~mb::kSeqNoAddBit)) {
            if (confirmed < 3)
                std::fprintf(stderr, "PROTOCOL %s: token %d seq=%08x flags no-add %d (case says %d), ack=%08x\n",
                             name, t, seq_after[t], (int) bit, (int) flagged, ack);
            ++confirmed;   // (the mailbox's contract, not a scheduling question: always the product's)
        }
    }
    std::printf("%-34s %-7s mask=0x%x adds=%d bad=%d %.1f ms\n", name, rows ? "rows" : "scalar", helper_mask,
                g_layers * g_iters, confirmed + stalled, ms);
    if (confirmed == 0 && stalled == 0) return 0;
    // the protocol's own words: what each token waited for, what answered it, which layers landed
    std::fprintf(stderr, "CASE %s (%d confirmed, %d stalled) - route_error=%d, layers %d x %d iterations, want %s\n",
                 name, confirmed, stalled, *p.err_h, g_layers, g_iters,
                 helper_mask == 0 ? "no add" : "every layer's answer");
    for (int t = 0; t < kT; ++t) {
        const int landed = (helper_mask & (1 << t)) != 0 && want[t] > 0.0f
                               ? (int) lroundf(got[(size_t) t * E] / ((float) g_iters * (float) (t + 1)))
                               : -1;   // -1: nothing expected from the helper for this token
        std::fprintf(stderr, "  token %d: seq=%08x ack=%08x sum=%.4f layers landed=%04x\n", t, seq_after[t],
                     (unsigned) p.mb_h->ans[t].seq, got[(size_t) t * E], landed);
    }
    // a confirmed wrong row is answered before the driver is even asked; only a case that failed with nothing but
    // give-ups can be somebody else's use of the device, and only what the driver itself reports says so
    const Contention c = confirmed != 0 ? Contention{} : device_contention();   // (both lanes are synced above)
    const int verdict = lane_wait_verdict(confirmed, stalled, c);
    if (verdict == 77) {
        std::fprintf(stderr, "SKIP: %s - %s, so this verdict is not the readers'\n", name, c.why);
        return 77;
    }
    if (confirmed != 0)
        std::fprintf(stderr, "FAIL: %s - %d row(s) wrong with the waits answered: a wrong answer stays a failure "
                             "however the device is scheduled (%s)\n", name, confirmed, c.why);
    else
        std::fprintf(stderr, "FAIL: %s - %d wait(s) gave up and %s: that is the mailbox or a reader, not the "
                             "scheduler\n", name, stalled, c.why);
    return 1;
}

/// The defect, on purpose: the window's scalar arm fed the GENERIC unmasked reader (gf::moe_cpu_wait) on tokens
/// the helper flagged, which is what src/core/glm_window.cu did before the reader choice moved into
/// glm_win_wait.hpp. The ack is the plain seq, so it can never match the flagged word: the wait has to give up
/// (wait_diag kind 2) and then add the answer part nobody wrote - the poisoned row, which is the silent half of
/// the bug. It costs the whole spin budget a wait (~30 s a layer on the rig), so it runs as its own ctest case at
/// 1 layer x 1 iteration (LW_UNMASKED=1). A wait that MATCHES here means the mailbox stopped flagging no-add
/// tokens: the fast cases would then pass through any reader, and this case fails to say so.
int run_unmasked_negative(Peer& p) {
    const char* name = "peer/flagged-no-add/unmasked-reader";
    std::vector<unsigned long long> tab((size_t) g_layers * NE, 0x1000ull);   // every token the lead's: pne == 0
    CK(cudaMemcpy(p.tab_d, tab.data(), tab.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CK(cudaMemsetAsync(p.out_d, 0, (size_t) kT * E * sizeof(float), p.lead_s));
    CK(cudaMemsetAsync(p.diag_d, 0, (size_t) kT * 16 * sizeof(unsigned int), p.lead_s));
    CK(cudaMemsetAsync(p.seq_d, 0, (size_t) kT * sizeof(unsigned int), p.lead_s));
    *p.err_h = 0;
    for (int t = 0; t < kT; ++t)
        for (int i = 0; i < E; ++i) p.mb_h->ans[t].part[i] = kPoison;   // the row the helper will not write
    const int xq_bytes = (E / 32) * 36;
    const uint32_t base = p.seq_h + 1u;
    p.seq_h += (uint32_t) (g_layers * kT);
    mb::launch_set_base(p.peer_base_d, base, p.peer_s);
    CK(cudaGraphLaunch(p.helper, p.peer_s));
    mb::launch_set_base(p.lead_base_d, base, p.lead_s);
    const auto started = std::chrono::steady_clock::now();
    for (int l = 0; l < g_layers; ++l) {
        mb::PeerRouteArgs pa{};
        pa.mb_lead = p.mb_d;
        pa.base_seq_d = p.lead_base_d;
        pa.layer = l;
        pa.layer_idx = l;
        pa.T = kT;
        pa.n_expert = NE;
        pa.k = K;
        pa.n_embd = E;
        pa.norm_w = 1;
        pa.norm_hf = 1;
        pa.w_scale = 1.0f;
        pa.logits = p.logits_d;
        pa.xq = p.xq_d;
        pa.xq_bytes = xq_bytes;
        pa.tab = p.tab_d;
        pa.helper_ptr = p.hptr_d;
        pa.plan_ptr = p.plan_ptr_d;
        pa.plan_w = p.plan_w_d;
        pa.plan_id = p.plan_id_d;
        for (int t = 0; t < kT; ++t) pa.cpu_seq[t] = p.seq_d + t;
        pa.route_error = p.err_h;
        mb::launch_peer_route(pa, p.lead_s);
        gf::MoeDev tok = gf::MoeDev{};   // token 0, waited for the way the window did before the fix
        tok.cpu_seq = p.seq_d;
        tok.cpu_ans = &p.mb_h->ans[0];
        tok.wait_diag = p.diag_d;
        gf::moe_cpu_wait(tok, E, p.out_d, p.lead_s);
    }
    CK(cudaStreamSynchronize(p.lead_s));
    CK(cudaStreamSynchronize(p.peer_s));
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    unsigned int diag[16] = {};
    unsigned int seq_now = 0;
    float got = 0.0f;
    CK(cudaMemcpy(diag, p.diag_d, sizeof diag, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&seq_now, p.seq_d, sizeof seq_now, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&got, p.out_d, sizeof got, cudaMemcpyDeviceToHost));
    const bool flagged = (seq_now & mb::kSeqNoAddBit) != 0u;      // the route flagged the token it should
    const bool gave_up = diag[0] != 0u && diag[1] == 2u;          // the unmasked wait could not match it
    const bool fabricated = std::fabs(got - kPoison) < 1e-4f;     // and wrote the unwritten row anyway
    std::printf("%-34s seq=%08x ack=%08x diag=%u/%u got=%.4f %.0f ms\n", name, seq_now,
                (unsigned) p.mb_h->ans[0].seq, diag[0], diag[1], got, ms);
    int bad = 0;
    if (!flagged)
        std::fprintf(stderr,
                     "FAIL: %s - a no-add token's seq word (%08x) carries no flag any more: the fast cases would pass "
                     "through any reader, so this file no longer covers the defect\n", name, seq_now);
    if (flagged && !gave_up)
        std::fprintf(stderr, "FAIL: %s - the unmasked reader matched a flagged seq word (diag %u/%u): nothing here "
                             "shows why the masked reader is needed\n", name, diag[0], diag[1]);
    if (flagged && gave_up && !fabricated)
        std::fprintf(stderr, "FAIL: %s - the give-up added %.4f, not the %.0f row the helper never wrote: what does "
                             "it add now?\n", name, got, kPoison);
    if (!flagged || !gave_up || !fabricated) bad = 1;
    else std::printf("%-34s gave up over the whole spin budget and fabricated the row: the masked reader is "
                     "load-bearing\n", name);
    return bad;
}

/// The verdict rule on its own (LW_SKIP_POLICY=1, ctest hip_glm_win_lane_wait_skip_policy): contention must never be
/// able to wash away an answer that is provably wrong.  Every run here is an ordinary answered case on the GPU;
/// what changes is only what the verdict is handed, and each injection says so in the log.
int check_skip_policy(Peer& p) {
    struct Want {
        int inject;
        int evidence;
        int rc;
        const char* name;
        const char* what;
    };
    const Want wants[] = {
        {kInjectData, 1, 1, "policy/confirmed+evidence",
         "a row the route confirmed wrong FAILS with the device admittedly shared"},
        {kInjectData, 0, 1, "policy/confirmed", "a row the route confirmed wrong FAILS with the device idle"},
        {kInjectData | kInjectStall, 1, 1, "policy/confirmed+stalled+evidence",
         "a confirmed wrong row outranks a give-up in the same case"},
        {kInjectStall, 1, 77, "policy/stalled+evidence",
         "a case that lost nothing but waits skips on the driver's word that someone else had the device"},
        {kInjectStall, 0, 1, "policy/stalled", "a case that lost nothing but waits FAILS with nothing to show"},
    };
    for (const Want& w : wants) {
        g_inject = w.inject;
        g_force_evidence = w.evidence;
        const int rc = run_case(p, (1 << kT) - 1, false, w.name);
        g_inject = 0;
        g_force_evidence = 0;
        // a 77 that arrives before any verdict (the helper lane lost its route to a real co-runner) says nothing
        // about this rule and skips the whole case; a 77 from the verdict path when a FAIL is wanted is exactly the
        // regression this case exists to catch, so it is judged and not excused
        if (rc == 77 && w.rc != 77 && g_stalled_at_setup != 0) {
            std::fprintf(stderr, "SKIP: %s - the device was not ours to hold while the verdict rule ran\n", w.name);
            return 77;
        }
        std::printf("%-34s verdict=%d want=%d %s\n", w.name, rc, w.rc, rc == w.rc ? "ok" : "WRONG");
        expect(rc == w.rc, w.what);
    }
    return g_fails == 0 ? 0 : 1;
}

/// No peer: the host CPU lane's own answer through the same dispatch, and the two answers that must not be
/// waited for at all (a seq word 0, a null seq slot).  The generic readers' behaviour, unchanged.
int run_cpu_lane(bool rows) {
    const char* name = rows ? "cpu-lane/rows" : "cpu-lane/scalar";
    float* out_d = nullptr;
    unsigned int* seq_d = nullptr;
    gf::CpuAnswer* ans_h = nullptr;
    gf::CpuAnswer* ans_d = nullptr;
    CK(cudaMalloc(&out_d, (size_t) kT * E * sizeof(float)));
    CK(cudaMalloc(&seq_d, (size_t) kT * sizeof(unsigned int)));
    if (cudaHostAlloc((void**) &ans_h, (size_t) kT * sizeof(gf::CpuAnswer),
                      cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
        std::fprintf(stderr, "cudaHostAlloc CpuAnswer failed\n");
        return 1;
    }
    CK(cudaHostGetDevicePointer((void**) &ans_d, ans_h, 0));
    CK(cudaMemset(out_d, 0, (size_t) kT * E * sizeof(float)));
    // token kT-1: no answer this route (seq word 0); the others: seq 7, published by the host before the wait
    const unsigned int seqv[kT] = {7u, 7u, 0u};
    CK(cudaMemcpy(seq_d, seqv, sizeof(seqv), cudaMemcpyHostToDevice));
    for (int t = 0; t < kT; ++t) {
        for (int i = 0; i < E; ++i) ans_h[t].part[i] = (t == kT - 1) ? kPoison : 0.25f * (float) (t + 1);
        ans_h[t].seq = seqv[t];   // published before the launch, as the CPU lane's answer host does
    }

    gf::MoeDev tok[kT];
    gf::CpuWaitRows cw{};
    for (int t = 0; t < kT; ++t) {
        tok[t] = gf::MoeDev{};
        tok[t].cpu_seq = seq_d + t;
        tok[t].cpu_ans = &ans_d[t];
        cw.seq[t] = tok[t].cpu_seq;
        cw.ans[t] = tok[t].cpu_ans;
        cw.out[t] = out_d + (size_t) t * E;
    }
    if (rows) glm_win_wait_group(cw, kT, E, false, nullptr);
    else for (int t = 0; t < kT; ++t) glm_win_wait_token(tok[t], out_d + (size_t) t * E, E, false, nullptr);
    // a token with no seq word at all launches nothing (the HIP reader has no null check of its own)
    gf::MoeDev none = gf::MoeDev{};
    none.cpu_ans = &ans_d[0];
    glm_win_wait_token(none, out_d, E, true, nullptr);
    glm_win_wait_token(none, out_d, E, false, nullptr);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(nullptr));

    std::vector<float> got((size_t) kT * E);
    CK(cudaMemcpy(got.data(), out_d, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int t = 0; t < kT; ++t) {
        const float want = (t == kT - 1) ? 0.0f : 0.25f * (float) (t + 1);
        for (int i = 0; i < E; ++i) {
            if (std::fabs(got[(size_t) t * E + i] - want) > 1e-4f) {
                if (bad < 3)
                    std::fprintf(stderr, "MISMATCH %s: token %d row %d got %.4f want %.4f\n", name, t, i,
                                 got[(size_t) t * E + i], want);
                ++bad;
            }
        }
    }
    std::printf("%-34s cpu lane adds=1 bad=%d\n", name, bad);
    (void) cudaFree(out_d); (void) cudaFree(seq_d); (void) cudaFreeHost(ans_h);
    return bad == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1) g_layers = std::atoi(argv[1]);
    if (argc > 2) g_iters = std::atoi(argv[2]);
    if (g_layers < 1 || g_layers > 8 || g_iters < 1 || g_iters > 32) {
        std::fprintf(stderr, "usage: %s [layers 1..8] [iterations 1..32]   (default 4 6)\n", argv[0]);
        return 2;
    }
    if (check_rows_choice() != 0) return 1;
    Peer p;
    if (peer_open(p) != 0) return 1;
    {   // what the driver says about this device before any kernel of ours has run: the same probe a skip needs
        // evidence from, so a run that skips names the process that took the device in its log and not in a guess
        const Contention c0 = device_contention();
        std::printf("%-34s %s\n", "device/baseline", c0.evidence() ? c0.why : "ours, and idle");
    }
    if (env_on("LW_SKIP_POLICY")) {   // the verdict rule, not the readers: its own ctest case, no cases run
        const int rc = check_skip_policy(p);
        peer_close(p);
        if (rc != 0) return rc;
        std::printf("ALL GLM WINDOW LANE-WAIT VERDICT-RULE CHECKS PASSED\n");
        return 0;
    }
    // the cases the helper has work for come first: they double as the proof that this run has the device to
    // itself (see run_case), and only then the flagged one - a wrong reader turns that into a ~30 s stall a token,
    // so a regression spends its time on the case that names the defect instead of on six of them
#define CASE(mask, rows, label)                           \
    do {                                                  \
        const int rc_ = run_case(p, mask, rows, label);    \
        if (rc_ == 77) return 77;                         \
        if (rc_ != 0) return rc_;                         \
    } while (0)
    CASE((1 << kT) - 1, false, "peer/answer-adds/scalar");
    CASE((1 << kT) - 1, true, "peer/answer-adds/rows");
    CASE(1 << 1, false, "peer/mixed-tokens/scalar");
    CASE(1 << 1, true, "peer/mixed-tokens/rows");
    CASE(0, false, "peer/flagged-no-add/scalar");
    CASE(0, true, "peer/flagged-no-add/rows");
#undef CASE
    // LW_UNMASKED=1 (its own ctest case): the defect on purpose, at one whole spin budget a layer
    int rc = env_on("LW_UNMASKED") ? run_unmasked_negative(p) : 0;   // its own ctest case, at one spin budget a layer
    peer_close(p);
    if (rc != 0) return rc;
    if (run_cpu_lane(false) != 0) return 1;
    if (run_cpu_lane(true) != 0) return 1;
    if (g_fails != 0) return 1;
    std::printf("ALL GLM WINDOW LANE-WAIT TESTS PASSED\n");
    return 0;
}
