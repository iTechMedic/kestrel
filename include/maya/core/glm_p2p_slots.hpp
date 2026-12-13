#pragma once

#include <array>
#include <cstddef>
#include <cstdio>
#include <mutex>

namespace maya {
namespace core {

// Per-handoff transport recorded by the producer before recording ev_tok[sl], and consumed by the
// next pipeline stage after waiting on ev_tok[sl]. Ensures producer and consumer always use the
// exact same buffer (peer GPU slot or host pinned hop_h) for a given token slot.
struct PipeSlotTransport {
    float* p2p_buf = nullptr;   // non-null => producer wrote p2p_buf + sl * hcE on src_dev
    int src_dev = -1;           // device owning p2p_buf when p2p_buf != nullptr
};

// Ops interface injected by glm_window.cu (CUDA/HIP runtime) or by host unit tests (mocked failures).
// All device operations return 0 on success and non-zero on error.
struct P2pRuntimeOps {
    int (*get_device)(int* dev) = nullptr;
    int (*set_device)(int dev) = nullptr;
    int (*device_sync)() = nullptr;
    int (*malloc_dev)(void** ptr, size_t bytes) = nullptr;
    int (*free_dev)(void* ptr) = nullptr;
    void (*clear_last_error)() = nullptr;
    void (*log_error)(const char* op, int dev, int dst, int code) = nullptr;
};

// Process-wide [src_dev][dst_dev] P2P slot buffer table with fail-closed completion checks.
//
// Invariants:
// - Allocations are owned by src_dev, written on src_dev's stream, and read by dst_dev via
//   cudaMemcpyPeerAsync on dst_dev's stream.
// - A buffer is NEVER freed unless both dst_dev and src_dev have been selected and synchronized
//   with zero errors.
// - If completion cannot be established (failed set_device or device_sync) or free_dev fails,
//   the slot is quarantined (`quarantined[src][dst] = true`) so it is neither freed prematurely
//   nor reused, and acquire() falls back to host staging (nullptr) for the lifetime of the process.
class P2pSlotTable {
public:
    static constexpr int kMaxDevs = 16;

    struct Slot {
        float* buf = nullptr;
        size_t bytes = 0;
        bool quarantined = false;
    };

    float* acquire(int src_dev, int dst_dev, size_t needed_bytes, const P2pRuntimeOps& ops) {
        if (src_dev < 0 || src_dev >= kMaxDevs || dst_dev < 0 || dst_dev >= kMaxDevs || src_dev == dst_dev ||
            needed_bytes == 0) {
            return nullptr;
        }
        std::lock_guard<std::mutex> lk(mu_);
        Slot& slot = slots_[src_dev][dst_dev];
        if (slot.quarantined) return nullptr;

        if (slot.buf != nullptr && slot.bytes >= needed_bytes) {
            return slot.buf;
        }

        int cur = 0;
        const bool have_cur = ops.get_device(&cur) == 0;
        if (!have_cur) ops.clear_last_error();

        if (slot.buf != nullptr) {
            // Growing an existing allocation requires proving both dst_dev and src_dev are idle.
            if (!drain_and_free_locked(src_dev, dst_dev, slot, ops)) {
                restore_device(have_cur, cur, ops);
                return nullptr;
            }
        }

        const int set_rc = ops.set_device(src_dev);
        if (set_rc != 0) {
            ops.clear_last_error();
            report(ops, "acquire:set_device(src)", src_dev, dst_dev, set_rc);
            restore_device(have_cur, cur, ops);
            return nullptr;
        }

        void* raw = nullptr;
        const int alloc_rc = ops.malloc_dev(&raw, needed_bytes);
        if (alloc_rc != 0 || raw == nullptr) {
            ops.clear_last_error();
            report(ops, "acquire:malloc", src_dev, dst_dev, alloc_rc);
            restore_device(have_cur, cur, ops);
            return nullptr;
        }

        slot.buf = static_cast<float*>(raw);
        slot.bytes = needed_bytes;
        restore_device(have_cur, cur, ops);
        return slot.buf;
    }

    // Drains all peer readers and src_dev before freeing every slot owned by src_dev.
    // Returns true if every owned slot was safely freed (or none were allocated); returns false
    // if any drain or free failed (in which case affected slots are quarantined, never freed
    // without proven completion).
    bool free_owned(int src_dev, const P2pRuntimeOps& ops) {
        if (src_dev < 0 || src_dev >= kMaxDevs) return true;
        std::lock_guard<std::mutex> lk(mu_);

        bool has_any = false;
        for (int dst = 0; dst < kMaxDevs; ++dst) {
            if (slots_[src_dev][dst].buf != nullptr && !slots_[src_dev][dst].quarantined) {
                has_any = true;
                break;
            }
        }
        if (!has_any) return true;

        int cur = 0;
        const bool have_cur = ops.get_device(&cur) == 0;
        if (!have_cur) ops.clear_last_error();

        // Step 1: Drain every destination device that may have an in-flight peer read from src_dev.
        std::array<bool, kMaxDevs> dst_drained{};
        bool all_ok = true;
        for (int dst = 0; dst < kMaxDevs; ++dst) {
            Slot& slot = slots_[src_dev][dst];
            if (slot.buf == nullptr || slot.quarantined) continue;
            if (!sync_device(dst, "free_owned:dst", src_dev, dst, ops)) {
                slot.quarantined = true;
                all_ok = false;
            } else {
                dst_drained[dst] = true;
            }
        }

        // Step 2: Drain the owner (src_dev) once before freeing any drained slots.
        const bool src_drained = sync_device(src_dev, "free_owned:src", src_dev, -1, ops);
        if (!src_drained) {
            for (int dst = 0; dst < kMaxDevs; ++dst) {
                Slot& slot = slots_[src_dev][dst];
                if (slot.buf != nullptr && !slot.quarantined) {
                    slot.quarantined = true;
                }
            }
            restore_device(have_cur, cur, ops);
            return false;
        }

        // Step 3: Free only slots whose dst_dev AND src_dev were proven idle.
        for (int dst = 0; dst < kMaxDevs; ++dst) {
            Slot& slot = slots_[src_dev][dst];
            if (slot.buf == nullptr || slot.quarantined || !dst_drained[dst]) continue;
            const int free_rc = ops.free_dev(slot.buf);
            if (free_rc == 0) {
                slot.buf = nullptr;
                slot.bytes = 0;
            } else {
                ops.clear_last_error();
                report(ops, "free_owned:free", src_dev, dst, free_rc);
                slot.quarantined = true;
                all_ok = false;
            }
        }

        restore_device(have_cur, cur, ops);
        return all_ok;
    }

    Slot inspect_for_test(int src_dev, int dst_dev) const {
        std::lock_guard<std::mutex> lk(mu_);
        return slots_[src_dev][dst_dev];
    }

private:
    static void report(const P2pRuntimeOps& ops, const char* op, int dev, int dst, int code) {
        if (ops.log_error != nullptr) {
            ops.log_error(op, dev, dst, code);
        } else {
            std::fprintf(stderr, "glm_window: p2p %s failed (src=%d dst=%d rc=%d)\n", op, dev, dst, code);
        }
    }

    static bool sync_device(int dev, const char* tag, int src_dev, int dst_dev, const P2pRuntimeOps& ops) {
        const int set_rc = ops.set_device(dev);
        if (set_rc != 0) {
            ops.clear_last_error();
            report(ops, tag, src_dev, dst_dev, set_rc);
            return false;
        }
        const int sync_rc = ops.device_sync();
        if (sync_rc != 0) {
            ops.clear_last_error();
            report(ops, tag, src_dev, dst_dev, sync_rc);
            return false;
        }
        return true;
    }

    static void restore_device(bool have_cur, int cur, const P2pRuntimeOps& ops) {
        if (!have_cur) return;
        if (ops.set_device(cur) != 0) {
            ops.clear_last_error();
        }
    }

    static bool drain_and_free_locked(int src_dev, int dst_dev, Slot& slot, const P2pRuntimeOps& ops) {
        if (!sync_device(dst_dev, "grow:dst", src_dev, dst_dev, ops)) {
            slot.quarantined = true;
            return false;
        }
        if (!sync_device(src_dev, "grow:src", src_dev, dst_dev, ops)) {
            slot.quarantined = true;
            return false;
        }
        const int free_rc = ops.free_dev(slot.buf);
        if (free_rc != 0) {
            ops.clear_last_error();
            report(ops, "grow:free", src_dev, dst_dev, free_rc);
            slot.quarantined = true;
            return false;
        }
        slot.buf = nullptr;
        slot.bytes = 0;
        return true;
    }

    mutable std::mutex mu_;
    Slot slots_[kMaxDevs][kMaxDevs]{};
};

}   // namespace core
}   // namespace maya
