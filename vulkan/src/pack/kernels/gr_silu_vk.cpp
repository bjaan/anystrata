// vulkan/src/pack/kernels/gr_silu_vk.cpp — the Vulkan launcher for strata::prefill::gr_silu
// (the CUDA body is src/prefill/kernels.cu:267 gr_silu_kernel, launched at :2435).
//
// blocks_for(T*LR) sizes the grid exactly — no cap, no grid-stride loop.  LR = 320 is Flash-Next's
// low-rank width, hardcoded in CUDA; Qwen4-35B-A3B uses a different one, so this does not fit that
// model's width.  Ported verbatim rather than retuned — see the .comp header.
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

void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo) {
    if (T <= 0) return;
    (void) stream;
    // CUDA's constant, not a parameter: kernels.cu:22 declares LR = 320.
    constexpr int64_t LR = 320;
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
