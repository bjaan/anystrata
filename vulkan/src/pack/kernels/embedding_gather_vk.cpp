// vulkan/src/pack/kernels/embedding_gather_vk.cpp — the Vulkan launcher for strata::kernels::embedding_gather_dev
// (the CUDA body is src/kernels/cuda/verify_kernels.cu:556, launched at :1498).
//
// WHY THIS IS REQUIRED: Qwen4-35B-A3B's token_embd.weight is IQ4_NL (measured from its GGUF header), so
// prefill.cpp:2555 takes the QUANTIZED branch and calls this for every token. It was trapped, which ended the run.
//
// dim3(ceil(n/256), n_tok) flattened into x; the shader derives both dimensions.
#include "strata/kernels/verify_kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::kernels {
namespace {
#include "embedding_gather.spv.h"

const vk::Kernel& pl_embedding_gather() {
    static const vk::Kernel k =
        vk::kernel_load("embedding_gather", embedding_gather_spv, embedding_gather_spv_len, 5, 32, 256, false);
    return k;
}
}  // namespace

void embedding_gather_dev(const uint8_t* codes, const float* scales, const float* offsets, const int32_t* tokens,
                          int n_tok, int64_t n, int code_bits, int code_bias, int group_elems, uint64_t row_codes,
                          uint64_t row_groups, float* out, void* stream) {
    (void) stream;
    if (n_tok <= 0 || n <= 0) return;

    const uint64_t co = strata_vk_compat::off(codes), so = strata_vk_compat::off(scales);
    // The offsets are OPTIONAL: bind the scales in their place when absent, and say so in the push constant.
    const uint64_t oo = offsets ? strata_vk_compat::off(offsets) : so;
    const uint64_t to = strata_vk_compat::off(tokens), yo = strata_vk_compat::off(out);
    const uint64_t bufs[5] = {co, so, oo, to, yo};

    // The codes are a byte array bound as uints, so the span rounds up to a word.
    const uint64_t s_codes = ((uint64_t) n_tok * row_codes + 3u) & ~(uint64_t) 3u;
    const uint64_t sizes[5] = {s_codes, (uint64_t) n_tok * row_groups * 4, (uint64_t) n_tok * row_groups * 4,
                               (uint64_t) n_tok * 4, (uint64_t) n_tok * (uint64_t) n * 4};

    // dim3(ceil(n/256), n_tok), flattened.
    const uint32_t groups = (uint32_t) (((n + 255) / 256) * (uint64_t) n_tok);

    uint32_t pc[8];
    pc[0] = (uint32_t) n;
    pc[1] = (uint32_t) n_tok;
    pc[2] = (uint32_t) code_bits;
    pc[3] = (uint32_t) code_bias;
    pc[4] = (uint32_t) group_elems;
    pc[5] = (uint32_t) row_codes;
    pc[6] = (uint32_t) row_groups;
    pc[7] = offsets ? 1u : 0u;

    vk::kernel_launch_sized_rw(pl_embedding_gather(), groups, bufs, sizes, 1u << 4, 5, pc);   // writes OUT only
}

}  // namespace strata::kernels
