// vulkan/src/pack/kernels/split_q_vk.cpp — the Vulkan launcher for strata::prefill::split_q
// (the CUDA body is src/prefill/kernels.cu:2024 split_q_kernel, launched at :2762).
//
// blocks_for(T*24*256) sizes the grid exactly — no cap, no grid-stride loop, matching gate_attn's shape.
// 24 heads and 256 dims are hardcoded in CUDA (as in gate_attn_kernel), so they are not parameters here.
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::prefill {
namespace {
#include "split_q.spv.h"

const vk::Kernel& pl_split_q() {
    static const vk::Kernel k =
        vk::kernel_load("split_q", split_q_spv, split_q_spv_len, 2, 8, 256, false);
    return k;
}
}  // namespace

void split_q(const float* q_full, float* q, int64_t T, void* stream) {
    if (T <= 0) return;
    (void) stream;
    const int64_t n = T * 24 * 256;
    const uint64_t qo = strata_vk_compat::off(q_full), qo_out = strata_vk_compat::off(q);
    const uint64_t bufs[2] = {qo, qo_out};
    // QF is the UNSPLIT query [T][24][512]; Q is the dense first half [T][24][256].
    const uint64_t sizes[2] = {(uint64_t) T * 24 * 512 * 4, (uint64_t) n * 4};
    const uint32_t groups = (uint32_t) ((n + 255) / 256);
    const uint32_t pc[1] = {(uint32_t) T};
    vk::kernel_launch_sized_rw(pl_split_q(), groups, bufs, sizes, 1u << 1, 2, pc);   // writes Q only
}

}  // namespace strata::prefill
