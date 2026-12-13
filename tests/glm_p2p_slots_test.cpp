// Host-only unit tests for P2pSlotTable teardown safety and unified producer/consumer transport.
// Exercises failure injection (failed set_device, device_sync, malloc, free) without needing GPUs:
// the fail-closed drain matrix, quarantine (no reuse, no double free, bounded retention), the
// allocation accounting under repeated failure, and the transport metadata's host-staging defaults.
#include "maya/core/glm_p2p_slots.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using maya::core::P2pRuntimeOps;
using maya::core::P2pSlotTable;
using maya::core::PipeSlotTransport;

namespace {

int g_fails = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fails;
    }
}

struct MockRuntime {
    int cur_dev = 0;
    int fail_get_dev = 0;
    int fail_set_dev = -1;            // if >= 0, set_device(fail_set_dev) fails
    int fail_set_dev_rc = 101;
    int fail_sync_on_dev = -1;        // if >= 0, device_sync() fails when cur_dev == fail_sync_on_dev
    bool fail_sync_always = false;    // if true, every device_sync() fails
    int fail_sync_rc = 102;
    int fail_malloc_once = 0;         // if > 0, next N malloc calls fail
    int fail_free_once = 0;           // if > 0, next N free calls fail

    int clear_calls = 0;
    int alloc_calls = 0;              // successful device allocations (retention accounting)
    int sync_calls = 0;               // driver sync attempts, successful or not
    std::vector<int> synced_devs;
    std::vector<void*> freed_ptrs;
    std::vector<void*> alloc_ptrs;
    std::vector<std::string> logs;

    void reset() {
        for (void* p : alloc_ptrs) std::free(p);
        *this = MockRuntime{};
    }

    bool was_freed(void* p) const {
        for (void* f : freed_ptrs)
            if (f == p) return true;
        return false;
    }
};

MockRuntime* g_rt = nullptr;

int mock_get_device(int* d) {
    if (g_rt->fail_get_dev) return 99;
    *d = g_rt->cur_dev;
    return 0;
}

int mock_set_device(int d) {
    if (g_rt->fail_set_dev == d) return g_rt->fail_set_dev_rc;
    g_rt->cur_dev = d;
    return 0;
}

int mock_device_sync() {
    ++g_rt->sync_calls;
    if (g_rt->fail_sync_always || g_rt->fail_sync_on_dev == g_rt->cur_dev) return g_rt->fail_sync_rc;
    g_rt->synced_devs.push_back(g_rt->cur_dev);
    return 0;
}

int mock_malloc_dev(void** ptr, size_t bytes) {
    if (g_rt->fail_malloc_once > 0) {
        --g_rt->fail_malloc_once;
        *ptr = nullptr;
        return 2;
    }
    void* p = std::malloc(bytes);
    if (!p) return 2;
    ++g_rt->alloc_calls;
    std::memset(p, 0xA5, bytes);   // poison pattern to detect unwritten reads
    g_rt->alloc_ptrs.push_back(p);
    *ptr = p;
    return 0;
}

int mock_free_dev(void* ptr) {
    if (g_rt->fail_free_once > 0) {
        --g_rt->fail_free_once;
        return 3;
    }
    g_rt->freed_ptrs.push_back(ptr);
    return 0;
}

void mock_clear_last_error() {
    ++g_rt->clear_calls;
}

void mock_log_error(const char* op, int src, int dst, int code) {
    g_rt->logs.push_back(std::string(op) + ":" + std::to_string(src) + "->" + std::to_string(dst) + "=" +
                         std::to_string(code));
}

P2pRuntimeOps make_ops() {
    return P2pRuntimeOps{
        mock_get_device,
        mock_set_device,
        mock_device_sync,
        mock_malloc_dev,
        mock_free_dev,
        mock_clear_last_error,
        mock_log_error,
    };
}

// Test 1: Normal acquire + teardown drains dst before src, frees buffer, clears slot, restores device.
void test_normal_acquire_and_teardown() {
    MockRuntime rt;
    g_rt = &rt;
    const auto ops = make_ops();
    P2pSlotTable tab;

    rt.cur_dev = 3;
    float* buf = tab.acquire(0, 1, 1024, ops);
    expect(buf != nullptr, "normal acquire returns buffer");
    expect(rt.cur_dev == 3, "acquire restores caller device");

    const bool ok = tab.free_owned(0, ops);
    expect(ok, "normal free_owned succeeds");
    expect(rt.was_freed(buf), "normal free_owned frees allocated buffer");
    expect(rt.synced_devs.size() == 2 && rt.synced_devs[0] == 1 && rt.synced_devs[1] == 0,
           "normal free_owned syncs dst(1) then src(0)");
    expect(rt.cur_dev == 3, "normal free_owned restores caller device");
    auto st = tab.inspect_for_test(0, 1);
    expect(st.buf == nullptr && st.bytes == 0 && !st.quarantined, "freed slot cleared and not quarantined");
    rt.reset();
}

// Test 2: Failed dst set_device during teardown MUST NOT free the buffer and must quarantine the slot.
void test_teardown_dst_set_device_failure_does_not_free() {
    MockRuntime rt;
    g_rt = &rt;
    const auto ops = make_ops();
    P2pSlotTable tab;

    float* buf01 = tab.acquire(0, 1, 512, ops);
    float* buf02 = tab.acquire(0, 2, 512, ops);
    expect(buf01 != nullptr && buf02 != nullptr, "acquire both peer slots");

    rt.fail_set_dev = 1;   // dst=1 cannot be selected
    const bool ok = tab.free_owned(0, ops);
    expect(!ok, "free_owned reports failure when dst set_device fails");
    expect(!rt.was_freed(buf01), "slot with failed dst set_device is NEVER freed");
    expect(rt.was_freed(buf02), "other drained slot (0->2) is still safely freed");
    auto st01 = tab.inspect_for_test(0, 1);
    expect(st01.buf == buf01 && st01.quarantined, "failed slot retained as quarantined");
    expect(!rt.logs.empty(), "error logged on dst set_device failure");

    rt.fail_set_dev = -1;
    expect(tab.acquire(0, 1, 512, ops) == nullptr, "quarantined slot is never reused (falls back to host)");
    rt.reset();
}

// Test 3: Failed dst device_sync during teardown MUST NOT free the buffer.
void test_teardown_dst_sync_failure_does_not_free() {
    MockRuntime rt;
    g_rt = &rt;
    const auto ops = make_ops();
    P2pSlotTable tab;

    float* buf = tab.acquire(0, 1, 512, ops);
    expect(buf != nullptr, "acquire slot 0->1");

    rt.fail_sync_on_dev = 1;
    const bool ok = tab.free_owned(0, ops);
    expect(!ok, "free_owned returns false on dst sync failure");
    expect(!rt.was_freed(buf), "buffer with failed dst sync is NEVER freed");
    auto st = tab.inspect_for_test(0, 1);
    expect(st.buf == buf && st.quarantined, "slot quarantined after dst sync failure");
    rt.reset();
}

// Test 4: Failed src (owner) set_device or sync during teardown MUST NOT free ANY slot owned by src.
void test_teardown_src_failure_does_not_free_any_slot() {
    for (int mode = 0; mode < 2; ++mode) {
        MockRuntime rt;
        g_rt = &rt;
        const auto ops = make_ops();
        P2pSlotTable tab;

        float* buf01 = tab.acquire(0, 1, 512, ops);
        float* buf02 = tab.acquire(0, 2, 512, ops);
        expect(buf01 != nullptr && buf02 != nullptr, "acquire two slots for src failure test");

        if (mode == 0) {
            rt.fail_set_dev = 0;   // owner set_device fails
        } else {
            rt.fail_sync_on_dev = 0;   // owner sync fails
        }
        const bool ok = tab.free_owned(0, ops);
        expect(!ok, "free_owned returns false on owner drain failure");
        expect(!rt.was_freed(buf01) && !rt.was_freed(buf02), "no slot freed when owner drain fails");
        expect(tab.inspect_for_test(0, 1).quarantined && tab.inspect_for_test(0, 2).quarantined,
               "all owned slots quarantined on owner drain failure");
        rt.reset();
    }
}

// Test 5: Failed free_dev retains pointer as quarantined rather than clearing bookkeeping.
void test_teardown_free_failure_quarantines() {
    MockRuntime rt;
    g_rt = &rt;
    const auto ops = make_ops();
    P2pSlotTable tab;

    float* buf = tab.acquire(0, 1, 512, ops);
    rt.fail_free_once = 1;
    const bool ok = tab.free_owned(0, ops);
    expect(!ok, "free_owned returns false when cudaFree fails");
    auto st = tab.inspect_for_test(0, 1);
    expect(st.buf == buf && st.quarantined, "failed cudaFree retains pointer and quarantines slot");
    expect(tab.acquire(0, 1, 512, ops) == nullptr, "quarantined slot refuses reuse after free failure");
    rt.reset();
}

// Test 6: Grow path with drain failure MUST NOT free and must quarantine.
void test_grow_drain_failure_quarantines_without_free() {
    MockRuntime rt;
    g_rt = &rt;
    const auto ops = make_ops();
    P2pSlotTable tab;

    float* small = tab.acquire(0, 1, 256, ops);
    expect(small != nullptr, "initial small acquire succeeds");
    rt.fail_sync_on_dev = 1;
    float* grown = tab.acquire(0, 1, 1024, ops);
    expect(grown == nullptr, "grow returns nullptr when dst sync fails");
    expect(!rt.was_freed(small), "grow drain failure never frees active small buffer");
    expect(tab.inspect_for_test(0, 1).quarantined, "grow drain failure quarantines slot");
    rt.reset();
}

// Test 7: Producer-consumer transport decision remains unified across one-sided allocation failure + recovery.
// Previously, producer failed malloc -> wrote hop_h, while consumer called get_p2p_buf() independently ->
// succeeded malloc -> read the newly allocated (unwritten/poisoned) GPU buffer instead of hop_h.
void test_producer_fallback_consumer_reads_same_transport() {
    MockRuntime rt;
    g_rt = &rt;
    const auto ops = make_ops();
    P2pSlotTable tab;

    constexpr int kSlots = 4;
    constexpr int kElems = 8;
    float hop_h[kSlots * kElems] = {};
    PipeSlotTransport hop_tr[kSlots] = {};
    float producer_out[kElems] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};

    // Token slot 0: producer malloc fails once -> must fall back to host staging hop_h and publish p2p_buf=nullptr.
    rt.fail_malloc_once = 1;
    const int sl0 = 0;
    {
        float* pbuf = tab.acquire(0, 1, kSlots * kElems * sizeof(float), ops);
        expect(pbuf == nullptr, "producer slot 0 malloc fails as injected");
        hop_tr[sl0] = {pbuf, pbuf != nullptr ? 0 : -1};
        if (pbuf != nullptr) {
            std::memcpy(pbuf + sl0 * kElems, producer_out, sizeof(producer_out));
        } else {
            std::memcpy(hop_h + sl0 * kElems, producer_out, sizeof(producer_out));
        }
    }

    // Consumer for slot 0 consumes hop_tr[sl0] directly (even though a subsequent acquire would now succeed).
    {
        float consumer_in[kElems] = {};
        const PipeSlotTransport tr = hop_tr[sl0];
        expect(tr.p2p_buf == nullptr, "consumer observes producer's host-fallback transport for slot 0");
        if (tr.p2p_buf != nullptr) {
            std::memcpy(consumer_in, tr.p2p_buf + sl0 * kElems, sizeof(consumer_in));
        } else {
            std::memcpy(consumer_in, hop_h + sl0 * kElems, sizeof(consumer_in));
        }
        expect(std::memcmp(consumer_in, producer_out, sizeof(producer_out)) == 0,
               "consumer reads exact producer payload from hop_h, never an unwritten GPU buffer");
    }

    // Token slot 1: next handoff recovers (malloc now succeeds) -> both producer and consumer use peer GPU buffer.
    const int sl1 = 1;
    float producer_out1[kElems] = {11.f, 12.f, 13.f, 14.f, 15.f, 16.f, 17.f, 18.f};
    {
        float* pbuf = tab.acquire(0, 1, kSlots * kElems * sizeof(float), ops);
        expect(pbuf != nullptr, "producer slot 1 recovers peer allocation");
        hop_tr[sl1] = {pbuf, pbuf != nullptr ? 0 : -1};
        std::memcpy(pbuf + sl1 * kElems, producer_out1, sizeof(producer_out1));
    }
    {
        float consumer_in[kElems] = {};
        const PipeSlotTransport tr = hop_tr[sl1];
        expect(tr.p2p_buf != nullptr && tr.src_dev == 0, "consumer observes recovered P2P transport for slot 1");
        std::memcpy(consumer_in, tr.p2p_buf + sl1 * kElems, sizeof(consumer_in));
        expect(std::memcmp(consumer_in, producer_out1, sizeof(producer_out1)) == 0,
               "consumer reads exact producer payload from peer slot 1");
    }

    expect(tab.free_owned(0, ops), "cleanup succeeds after recovery test");
    rt.reset();
}

// Test 8: Repeated failures under a permanently failing driver neither accumulate allocations nor
// re-issue frees or syncs (the quarantine stress properties from the validation report, finding F2).
void test_repeated_failures_do_not_accumulate_or_double_free() {
    MockRuntime rt;
    g_rt = &rt;
    const auto ops = make_ops();
    P2pSlotTable tab;

    rt.fail_sync_always = true;
    for (int i = 0; i < 200; ++i) {
        float* buf = tab.acquire(0, 1, 4096, ops);
        expect(i == 0 ? buf != nullptr : buf == nullptr, "only the first acquire allocates under permanent sync failure");
        (void) tab.free_owned(0, ops);
    }
    expect(rt.alloc_calls == 1, "200 failing teardown cycles retain exactly one buffer (bounded, not a growing leak)");
    expect(rt.freed_ptrs.empty(), "a buffer whose readers were never proven quiescent is never freed");
    expect(rt.sync_calls == 2, "repeated teardown stops touching the driver once the pair is quarantined");

    for (int i = 0; i < 50; ++i) (void) tab.free_owned(0, ops);
    expect(rt.freed_ptrs.empty() && rt.sync_calls == 2, "free_owned on a quarantined table is idempotent (no double free)");
    expect(tab.free_owned(1, ops), "an unrelated source device is unaffected by another pair's quarantine");
    rt.reset();
}

// Test 9: An acquire whose set_device(src) fails must not allocate (no orphaned buffer behind a
// nullptr return), so a driver that refuses device selection cannot drift memory.
void test_failed_acquire_allocates_nothing() {
    for (int mode = 0; mode < 2; ++mode) {
        MockRuntime rt;
        g_rt = &rt;
        const auto ops = make_ops();
        P2pSlotTable tab;

        if (mode == 0) rt.fail_set_dev = 3;      // the owner device cannot be selected
        else rt.fail_malloc_once = 5;            // every allocation attempt is refused
        for (int i = 0; i < 5; ++i) {
            expect(tab.acquire(3, 4, 2048, ops) == nullptr,
                   "acquire reports host fallback when the owner device or its allocation is refused");
        }
        expect(rt.alloc_calls == 0, "a refused acquire leaves no orphaned buffer behind");
        expect(rt.freed_ptrs.empty(), "a refused acquire frees nothing");
        expect(!tab.inspect_for_test(3, 4).quarantined, "a refused selection is not a completion failure: the pair stays reusable");
        rt.reset();
    }
}

// Test 10: Empty-aggregate transport metadata must mean "host staging" (src_dev == -1), so the
// win_alloc()/win_free() resets and the producer's error resets can never read device 0's slot.
void test_transport_defaults_are_host_staging() {
    const PipeSlotTransport zero{};
    expect(zero.p2p_buf == nullptr && zero.src_dev == -1, "PipeSlotTransport{} means host staging, not device 0");
    PipeSlotTransport arr[4] = {};
    for (int i = 0; i < 4; ++i) {
        expect(arr[i].p2p_buf == nullptr && arr[i].src_dev == -1, "a value-initialized hop_tr slot means host staging");
    }
    PipeSlotTransport tr{reinterpret_cast<float*>(0x1000), 2};
    tr = {};
    expect(tr.p2p_buf == nullptr && tr.src_dev == -1, "the producer's error reset of a published slot yields host staging");
}

}   // namespace

int main() {
    test_normal_acquire_and_teardown();
    test_teardown_dst_set_device_failure_does_not_free();
    test_teardown_dst_sync_failure_does_not_free();
    test_teardown_src_failure_does_not_free_any_slot();
    test_teardown_free_failure_quarantines();
    test_grow_drain_failure_quarantines_without_free();
    test_producer_fallback_consumer_reads_same_transport();
    test_repeated_failures_do_not_accumulate_or_double_free();
    test_failed_acquire_allocates_nothing();
    test_transport_defaults_are_host_staging();
    if (g_fails != 0) {
        std::fprintf(stderr, "glm_p2p_slots_test: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("glm_p2p_slots_test: all 10 tests passed\n");
    return 0;
}
