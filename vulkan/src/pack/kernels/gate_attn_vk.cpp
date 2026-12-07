// vulkan/src/pack/kernels/gate_attn_vk.cpp — the Vulkan launcher for strata::prefill::gate_attn
// (the CUDA body is src/prefill/kernels.cu:2030 gate_attn_kernel, launched at :2766).
//
// blocks_for(T*24*256) sizes the grid exactly — no cap, no grid-stride loop.  The header's ld16 = 0
// default becomes 24*256 here, matching kernels.cu:2768 (`ld16 > 0 ? ld16 : 24 * 256`).
//
// 24 heads and 256 dims are hardcoded in the CUDA kernel (as in its sibling split_q_kernel), so they
// are not parameters here either; only T and the output stride vary.
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::prefill {
namespace {
#include "gate_attn.spv.h"

const vk::Kernel& pl_gate_attn() {
    static const vk::Kernel k =
        vk::kernel_load("gate_attn", gate_attn_spv, gate_attn_spv_len, 3, 12, 256, false);
    return k;
}
}  // namespace

void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream, int64_t ld16) {
    if (T <= 0) return;
    (void) stream;
    const int64_t n = T * 24 * 256;
    const uint64_t ao = strata_vk_compat::off(attn), qo = strata_vk_compat::off(q_full), oo = strata_vk_compat::off(out16);
    const uint64_t bufs[3] = {ao, qo, oo};
    // A is [T][24][256] floats; QF is the UNSPLIT query [T][24][512] — twice A's width per token.
    const uint64_t sizes[3] = {(uint64_t) n * 4, (uint64_t) T * 24 * 512 * 4, (uint64_t) T * (ld16 > 0 ? ld16 : 24 * 256) * 4};
    const uint32_t groups = (uint32_t) ((n + 255) / 256);
    const uint32_t pc[2] = {(uint32_t) T, (uint32_t) (ld16 > 0 ? ld16 : 24 * 256)};
    vk::kernel_launch_sized_rw(pl_gate_attn(), groups, bufs, sizes, 1u << 2, 3, pc);   // writes O only
}

}  // namespace strata::prefill
