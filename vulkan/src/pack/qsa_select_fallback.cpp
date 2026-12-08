// vulkan/src/pack/qsa_select_fallback.cpp — qsa_block_scores_tc on Vulkan: NOT PORTED, and the caller has a
// fallback for it.
//
// The tensor-core scorer (src/kernels/cuda/qsa_select.cu:1824) needs WMMA, which gfx1013 does not have. CUDA
// handles exactly this case by returning false on every non-NVIDIA target — qsa_select.cu:1828-1840 says "any HIP
// card ... the default keeps the warp kernel" — and prefill.cpp:3157 is then written
//
//     if (old_sel || !qsa_block_scores_tc(...)) qsa_block_scores(...);
//
// so returning false IS the designed path, not a workaround. The trap this replaces called missing(), which
// _Exit(86)s — the process died at the first call and the warp kernel never ran.
//
// The name is still logged once, so an unported path stays observable rather than silently succeeding.
#include "strata/kernels/qsa_select.hpp"

namespace strata::vk_engine { void missing_with_fallback(const char* name); }

namespace strata::kernels {

bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream,
                         int64_t active_blocks) {
    (void) pooled; (void) dead; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) s; (void) scores;
    (void) stream; (void) active_blocks;
    // CUDA's own contract: true means "I wrote scores", false means "use your other kernel". nq <= 0 returns true
    // on CUDA too (qsa_select.cu:1826) — nothing to do is not a failure.
    if (nq <= 0) return true;
    strata::vk_engine::missing_with_fallback("strata::kernels::qsa_block_scores_tc");
    return false;
}

}  // namespace strata::kernels
