// vulkan/src/ik2/kernels/swiglu_cap_vk.cpp — the launchers for ik2::k::swiglu_cap and
// swiglu_cap_f32 (src/ik2/ik2_kernels.cuh:114/120; the CUDA wrappers pick the f16/f32 gu
// kernel — one .comp here, the shape word). gu is [n][2F], h [n][F] (F even: the model's
// 18432/1024-style expert widths; the launcher refuses an odd n*F by name — CUDA's per-
// element u16 stores have no packed-word law, ours does).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <stdexcept>

namespace ik2::k {
namespace {
#include "ik2_swiglu_cap.spv.h"

const strata::vk::Kernel& pl_swiglu() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("ik2_swiglu_cap", ik2_swiglu_cap_spv,
                                                                ik2_swiglu_cap_spv_len, 5, 24, 256, false);
    return k;
}

void launch(const void* gu, int n, int F, const float* sg, const float* su, float gcap, float ucap,
            uint16_t* h, cudaStream_t s, uint32_t shape) {
    if (n <= 0) return;
    if (F & 1) throw std::invalid_argument("swiglu_cap: odd F breaks the packed-word pairing");
    (void) s;
    const uint64_t guo = strata_vk_compat::off((void*) gu), ho = strata_vk_compat::off(h);
    const uint64_t bufs[5] = {guo, guo, strata_vk_compat::off(sg), strata_vk_compat::off(su), ho};
    const uint64_t gu_sz = (uint64_t) n * 2 * F * (shape == 1u ? 4 : 2);
    const uint64_t sizes[5] = {gu_sz, gu_sz, (uint64_t) n * 4, (uint64_t) n * 4, (uint64_t) n * F * 2};
    struct { uint32_t nf, F, shape; float gcap, ucap; } pc{(uint32_t) n * (uint32_t) F, (uint32_t) F, shape, gcap, ucap};
    strata::vk::kernel_launch_sized_rw(pl_swiglu(), (int) (((uint64_t) n * F / 2 + 255) / 256), bufs, sizes, 1u << 4, 5, &pc);
}
}  // namespace

void swiglu_cap(const uint16_t* gu, int n, int F, const float* sg, const float* su, float gcap, float ucap,
                uint16_t* h, cudaStream_t s) {
    launch(gu, n, F, sg, su, gcap, ucap, h, s, 0u);
}

void swiglu_cap_f32(const float* gu, int n, int F, const float* sg, const float* su, float gcap, float ucap,
                    uint16_t* h, cudaStream_t s) {
    launch(gu, n, F, sg, su, gcap, ucap, h, s, 1u);
}

}  // namespace ik2::k
