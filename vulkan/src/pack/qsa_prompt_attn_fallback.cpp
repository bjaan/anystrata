// vulkan/src/pack/qsa_prompt_attn_fallback.cpp — qsa_prompt_attn_batch on Vulkan: NOT PORTED, and the caller
// has a fallback for it.
//
// The tensor-core prompt kernel (src/kernels/cuda/qsa_prompt_attn.cu) needs mma.sync, which gfx1013 does not
// have — RDNA1 predates matrix cores by two generations.  CUDA handles exactly this case the same way: for
// gfx906 it returns false with "the tensor-core and WMMA kernels are not for it; the FP32 kernel runs"
// (qsa_prompt_attn.cu:2263).  prefill.cpp:3265 is then written
//
//     if (old_attn || !qsa_prompt_attn_batch(...))
//         for (...) qsa_decode_attn_batch(...);
//
// so returning false IS the designed path for a device without tensor cores, not a workaround.  The trap this
// replaces called missing(), which _Exit(86)s — the process died at the first call and the fallback never ran.
//
// The name is still logged once, so an unported path stays observable rather than silently succeeding: that is
// the port's law, and missing_with_fallback keeps it while letting the caller answer.
#include "strata/kernels/qsa_prompt_attn.hpp"

#include <cstdio>

namespace strata::vk_engine { void missing_with_fallback(const char* name); }

namespace strata::kernels {

bool qsa_prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) attn; (void) n_q; (void) stream;
    // CUDA's own contract: true means "I wrote attn", false means "use your other kernel".  n_q <= 0 returns
    // true on CUDA too (qsa_prompt_attn.cu:2256) — nothing to do is not a failure.
    if (n_q <= 0) return true;
    strata::vk_engine::missing_with_fallback("strata::kernels::qsa_prompt_attn_batch");
    return false;
}

}  // namespace strata::kernels
