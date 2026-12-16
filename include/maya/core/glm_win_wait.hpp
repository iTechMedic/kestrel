// include/maya/core/glm_win_wait.hpp - a speculative window group's CPU-lane answer waits.
//
// The window's lane_wait (src/core/glm_window.cu) reduced to its two dispatch decisions, so
// tests/hip/glm_win_lane_wait.cpp drives the real dispatch without a model:
//   - one rows launch or a wait a token (MAYA_GLM_WIN_WAIT_ROWS, else the helper's prompt exchange), and
//   - which reader the group's answer source needs: the HIP peer mailbox's or the host CPU lane's.
// The reader is the one that matters: a peer mailbox route whose token the helper had no expert for
// publishes its seq word with kSeqNoAddBit set (glm_hip_mailbox.cu), while the helper's ack is always the
// plain seq (peer_signal_done_kernel).  The generic moe_cpu_wait / moe_cpu_wait_rows compare the unmasked
// word, so they would spin for an ack that cannot match, give up after ~30 s, and then add the answer the
// helper never wrote.  glm_fast_path.cu's single-token wait gates on md.peer_req the same way.
#pragma once

#include "maya/kernels/glm_fast.hpp"
#include "maya/kernels/glm_hip_mailbox.hpp"

#include <cuda_runtime.h>

#include <cstdlib>

namespace maya::core {

/// MAYA_GLM_WIN_WAIT_ROWS as the window reads it: -1 unset (follow the helper), 1 the rows launch,
/// 0 a wait a token.
inline int glm_win_wait_rows_env() {
    const char* v = std::getenv("MAYA_GLM_WIN_WAIT_ROWS");
    return v == nullptr || v[0] == '\0' ? -1 : std::atoi(v) != 0 ? 1 : 0;
}

/// Whether a group's answers go out as one rows launch (a block a token): the environment's forced choice
/// when it names one, else the helper's prompt exchange.  The rows form needs a seq word per token and
/// 1..gf::kMaxMvNt tokens.
inline bool glm_win_wait_rows(int wait_rows_env, bool pf_ready, int T, bool have_seq) {
    return (wait_rows_env >= 0 ? wait_rows_env == 1 : pf_ready) && T > 1 &&
           T <= maya::kernels::glmf::kMaxMvNt && have_seq;
}

/// One token's CPU-lane answer, added to `out` once it is there.  `peer_active` says the answer came over
/// the HIP peer mailbox: its seq word needs the kSeqNoAddBit mask, so it takes the HIP wait reader and
/// nothing else (this is glm_fast_path.cu's fast-path gate, applied to the window's per-token arm).  A
/// token with no seq word has no CPU-lane answer at all: nothing is launched, as in gf::moe_cpu_wait.
inline void glm_win_wait_token(const maya::kernels::glmf::MoeDev& tok, float* out, int n_embd, bool peer_active,
                               cudaStream_t s) {
    if (tok.cpu_seq == nullptr) return;
#if defined(MAYA_USE_HIP)
    if (peer_active) {
        maya::kernels::glm_hip_mb::launch_wait_add_one(tok.cpu_seq, (const maya::kernels::glmf::CpuAnswer*) tok.cpu_ans,
                                                       out, n_embd, s);
        return;
    }
#endif
    maya::kernels::glmf::moe_cpu_wait(tok, n_embd, out, s);
}

/// A window group's answers in one launch, a block a row (`cw` filled by the caller, T rows).  Same reader
/// choice as glm_win_wait_token; the rows arm already gated on the peer, this is the scalar arm's half.
inline void glm_win_wait_group(const maya::kernels::glmf::CpuWaitRows& cw, int T, int n_embd, bool peer_active,
                               cudaStream_t s) {
#if defined(MAYA_USE_HIP)
    if (peer_active) {
        maya::kernels::glm_hip_mb::launch_wait_add_rows(cw, T, n_embd, s);
        return;
    }
#endif
    maya::kernels::glmf::moe_cpu_wait_rows(cw, T, n_embd, s);
}

} // namespace maya::core
