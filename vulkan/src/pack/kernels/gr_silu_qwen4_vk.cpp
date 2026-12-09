// vulkan/src/pack/kernels/gr_silu_qwen4_vk.cpp — Qwen4-35B-A3B variant of gr_silu
//
// Same shader as gr_silu.comp, but the launcher accepts LR (low-rank width) as a parameter
// instead of hardcoding it to 320. This allows the same kernel to work with both Flash-Next
// (LR=320) and Qwen4-35B-A3B (LR=256).
//
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::prefill {
namespace {
#include "gr_silu.spv.h"

const vk::Kernel& pl_gr_silu() {
    static const vk::Kernel k =
        vk::kernel_load("gr_silu", gr_silu_spv, gr_silu_spv_len, 3, 8, 256, false);
    return k;
}
}  // namespace

void gr_silu_qwen4(const float* lo, uint16_t* lo16, int64_t T, int64_t LR, void* stream, uint16_t* lo16_lo) {
    if (T <= 0 || LR <= 0) return;
    (void) stream;
    
    const int64_t n = T * LR;
    const uint64_t lo_o = strata_vk_compat::off(lo), h_o = strata_vk_compat::off(lo16);
    // LO16_LO is optional: bind LO in its place when null, the dummy-binding rule.
    const bool has_lo = lo16_lo != nullptr;
    const uint64_t lo_o2 = has_lo ? strata_vk_compat::off(lo16_lo) : lo_o;
    const uint64_t bufs[3] = {lo_o, h_o, lo_o2};
    // LO and LO16 are bound as uints: one uint per element, the image in its low 16 bits.
    const uint64_t sizes[3] = {(uint64_t) n * 4, (uint64_t) n * 4, has_lo ? (uint64_t) n * 4 : (uint64_t) n * 4};
    const uint32_t groups = (uint32_t) ((n + 255) / 256);
    const uint32_t pc[2] = {(uint32_t) n, (uint32_t) (has_lo ? 1 : 0)};
    // Writes LO16 always, and LO16_LO only when present.
    const uint32_t rw = (1u << 1) | (has_lo ? (1u << 2) : 0u);
    vk::kernel_launch_sized_rw(pl_gr_silu(), groups, bufs, sizes, rw, 3, pc);
}

}  // namespace strata::prefill