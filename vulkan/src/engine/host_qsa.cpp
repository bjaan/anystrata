// vulkan/src/engine/host_qsa.cpp — entry points that need NO GPU at all: pure host arithmetic transcribed
// verbatim from the CUDA tree, so trapping them would halt a run that could have completed.
//
// qsa_step_fill (src/kernels/cuda/qsa.cu:699) writes four int32s into a HOST buffer derived from one position.
// prefill.cpp:2634 calls it unconditionally for every token, so a trap there ends the process before any kernel
// runs — and there is no device work to skip. The same rule as native_mmvq_supported and the byte queries in
// missing.cpp: host arithmetic belongs here, not behind a trap.
#include "strata/kernels/qsa.hpp"

#include <cstdint>

namespace strata::kernels {

void qsa_step_fill(int32_t* host_step, int64_t pos, const QsaShapes& s) {
    if (host_step == nullptr) return;
    if (pos < 0) return;   // CUDA's fail() exits; here the caller's guard has already rejected a negative pos
    // ONE PLACE COMPUTES ALL FOUR (qsa.cu:702): n_kv, n_bid and width are DERIVED from pos, so a caller filling
    // them itself could fill them inconsistently. Verbatim from :709-713.
    const int64_t n_kv = pos + 1;
    host_step[kStepPos] = (int32_t) pos;
    host_step[kStepNKv] = (int32_t) n_kv;
    host_step[kStepNBid] = (int32_t) (n_kv / s.idx_block);
    host_step[kStepWidth] = (int32_t) qsa_selection_width(n_kv, s);
}

}  // namespace strata::kernels
