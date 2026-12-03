// vulkan/src/ik2/kernels/moe_combine16_cha_vk.cpp — the launchers for ik2::k::moe_combine
// (f16 y; contract ik2_kernels.cuh:199; CUDA ik2_kernels.cu:5346: grid(T*C, 256)) and
// ik2::k::conv_hist_after (contract :375; CUDA :5465: grid(C, 256)). One .comp, two shapes
// (the loop_gates / elem5 precedent). The add arm rides pc.T != 0 (the .comp's note).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace ik2::k {
namespace {
#include "ik2_moe_combine16_cha.spv.h"

const strata::vk::Kernel& pl() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("ik2_moe_combine16_cha",
                                                                ik2_moe_combine16_cha_spv,
                                                                ik2_moe_combine16_cha_spv_len, 5, 20, 256, false);
    return k;
}
}  // namespace

void moe_combine(const uint16_t* y, const int* inv, const float* wt, int T, int K, int C, float* out, bool add,
                 cudaStream_t s) {
    if (T <= 0) return;
    (void) s;
    const uint64_t yo = strata_vk_compat::off((void*) y);
    const struct { uint32_t TC, K, C, shape, Tadd; } pc{
        (uint32_t) ((uint64_t) T * C), (uint32_t) K, (uint32_t) C, 0u, add ? 1u : 0u};
    const uint64_t bufs[5] = {yo, yo, strata_vk_compat::off((void*) wt), strata_vk_compat::off((void*) inv),
                              strata_vk_compat::off(out)};
    const uint64_t sizes[5] = {(uint64_t) T * K * C * 2, (uint64_t) T * K * C * 2,   // y's real span: T*K rows of C f16
                               (uint64_t) T * K * 4, (uint64_t) T * K * 4,
                               (uint64_t) T * C * 4};
    strata::vk::kernel_launch_sized_rw(pl(), (int) (((uint64_t) T * C + 255) / 256), bufs, sizes, 1u << 4, 5, &pc);
}

void conv_hist_after(const float* old, const float* x, int T, int C, float* hist, cudaStream_t s) {
    if (T <= 0) return;
    (void) s;
    const struct { uint32_t TC, K, C, shape, T0; } pc{0u, 0u, (uint32_t) C, 1u, (uint32_t) T};
    const uint64_t oo = strata_vk_compat::off((void*) old);
    const uint64_t bufs[5] = {oo, oo, strata_vk_compat::off((void*) x), oo, strata_vk_compat::off(hist)};
    const uint64_t sizes[5] = {(uint64_t) 3 * C * 4, (uint64_t) 3 * C * 4, (uint64_t) T * C * 4, 4,
                               (uint64_t) 3 * C * 4};
    strata::vk::kernel_launch_sized_rw(pl(), (C + 255) / 256, bufs, sizes, 1u << 4, 5, &pc);
}

}  // namespace ik2::k
