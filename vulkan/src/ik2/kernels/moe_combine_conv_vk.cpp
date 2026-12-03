// vulkan/src/ik2/kernels/moe_combine_conv_vk.cpp — the launcher for ik2::k::moe_combine_conv
// (contract ik2_kernels.cuh:203; CUDA ik2_kernels.cu:5365: ceil(C/128) x 128, one column a
// thread: the combine + one conv step + the history roll in one launch — the fast-token
// path's fused MoE tail). Spans exact from the signature (y: K rows of C, inv/wt: K, hist
// 3*C, w: C*4, res/out: C).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace ik2::k {
namespace {
#include "ik2_moe_combine_conv.spv.h"

const strata::vk::Kernel& pl() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("ik2_moe_combine_conv", ik2_moe_combine_conv_spv,
                                                                ik2_moe_combine_conv_spv_len, 7, 12, 128, false);
    return k;
}
}  // namespace

void moe_combine_conv(const float* y, const int* inv, const float* wt, int K, int C, float* hist, const float* w,
                      const float* res, float* out, cudaStream_t s) {
    if (K <= 0 || C <= 0) return;
    (void) s;
    const uint64_t yo = strata_vk_compat::off((void*) y), ro = res ? strata_vk_compat::off((void*) res) : yo;
    const uint64_t bufs[7] = {yo, strata_vk_compat::off((void*) inv), strata_vk_compat::off((void*) wt),
                              strata_vk_compat::off(hist), strata_vk_compat::off((void*) w), ro,
                              strata_vk_compat::off(out)};
    const uint64_t sizes[7] = {(uint64_t) K * C * 4, (uint64_t) K * 4, (uint64_t) K * 4, (uint64_t) 3 * C * 4,
                               (uint64_t) C * 4 * 4, res ? (uint64_t) C * 4 : 4, (uint64_t) C * 4};
    struct { uint32_t C, K, has_res; } pc{(uint32_t) C, (uint32_t) K, (uint32_t) (res != nullptr)};
    strata::vk::kernel_launch_sized_rw(pl(), (C + 127) / 128, bufs, sizes, (1u << 3) | (1u << 6), 7, &pc);
}

}  // namespace ik2::k
