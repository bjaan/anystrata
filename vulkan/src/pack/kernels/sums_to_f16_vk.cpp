// vulkan/src/pack/kernels/sums_to_f16_vk.cpp — the Vulkan launcher for strata::prefill::sums_to_f16
// (the CUDA body is src/prefill/kernels.cu:2674 sums_to_f16_kernel, launched at :2701).
//
// blocks_for(n) sizes the grid exactly with NO cap — unlike to_f16/round_f16/to_bf16, which clamp at
// 4096 blocks and run a grid-stride loop.  This is one index per thread with an early return, the
// f16_to_f32_wide shape.  Getting the cap wrong here would be harmless for the result but would not be
// the launch shape the contract describes.
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::prefill {
namespace {
#include "sums_to_f16.spv.h"

const vk::Kernel& pl_sums_to_f16() {
    static const vk::Kernel k =
        vk::kernel_load("sums_to_f16", sums_to_f16_spv, sums_to_f16_spv_len, 2, 8, 256, false);
    return k;
}
}  // namespace

void sums_to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    (void) stream;
    const uint64_t xo = strata_vk_compat::off(x), yo = strata_vk_compat::off(y);
    const uint64_t bufs[2] = {xo, yo};
    // Y is bound as uints: one uint per element, the f16 image in its low 16 bits.
    const uint64_t sizes[2] = {(uint64_t) n * 4, (uint64_t) n * 4};
    const uint32_t groups = (uint32_t) ((n + 255) / 256);   // blocks_for(n): no cap
    const uint32_t pc[1] = {(uint32_t) n};
    vk::kernel_launch_sized_rw(pl_sums_to_f16(), groups, bufs, sizes, 1u << 1, 2, pc);   // writes Y only
}

}  // namespace strata::prefill
