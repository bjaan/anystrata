// vulkan/src/pack/kernels/gr_norm_qwen4_vk.cpp — Qwen4-35B-A3B variant of gr_norm
//
// Same shader as gr_norm.comp, but the launcher accepts N (n_embd) and HC as parameters
// instead of hardcoding them. This allows the same kernel to work with both Flash-Next
// (N=2560) and Qwen4-35B-A3B (N=2048).
//
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <cstring>

namespace strata::prefill {
namespace {
#include "gr_norm.spv.h"

const vk::Kernel& pl_gr_norm() {
    static const vk::Kernel k =
        vk::kernel_load("gr_norm", gr_norm_spv, gr_norm_spv_len, 5, 20, 256, false);
    return k;
}
}  // namespace

void gr_norm_qwen4(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, 
                   int64_t T, int64_t N, int64_t HC, void* stream, uint16_t* xn16_lo, bool f16img) {
    if (T <= 0 || N <= 0 || HC <= 0) return;
    (void) stream;
    
    const int64_t rows = T * HC;

    const uint64_t ro = strata_vk_compat::off(R), wo = strata_vk_compat::off(w_norm);
    const uint64_t xo = strata_vk_compat::off(xn), ho = strata_vk_compat::off(xn16);
    // XN16_LO is optional: bind R in its place when null, the dummy-binding rule.
    const bool has_lo = xn16_lo != nullptr;
    const uint64_t lo_o = has_lo ? strata_vk_compat::off(xn16_lo) : ro;

    const uint64_t bufs[5] = {ro, wo, xo, ho, lo_o};
    // XN16 and XN16_LO are bound as uints: one uint per element, the image in its low 16 bits.
    const uint64_t sizes[5] = {(uint64_t) rows * N * 4, (uint64_t) HC * N * 4, (uint64_t) rows * N * 4,
                               (uint64_t) rows * N * 4, has_lo ? (uint64_t) rows * N * 4 : (uint64_t) rows * N * 4};

    const uint32_t groups = (uint32_t) rows;   // ONE BLOCK PER ROW
    uint32_t pc[5];
    uint32_t eps_bits;
    std::memcpy(&eps_bits, &eps, 4);
    pc[0] = (uint32_t) N;
    pc[1] = (uint32_t) HC;
    pc[2] = eps_bits;
    pc[3] = f16img ? 1u : 0u;
    pc[4] = has_lo ? 1u : 0u;

    // Writes XN always, XN16 always, and XN16_LO only when present.
    const uint32_t rw = (1u << 2) | (1u << 3) | (has_lo ? (1u << 4) : 0u);
    vk::kernel_launch_sized_rw(pl_gr_norm(), groups, bufs, sizes, rw, 5, pc);
}

}  // namespace strata::prefill