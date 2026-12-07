// vulkan/src/pack/kernels/round_f16_vk.cpp — the Vulkan launcher for strata::prefill::round_f16
// (the CUDA body is src/prefill/kernels.cu:2091 round_f16_kernel, launched at :2362).
//
// Same capped-at-4096-blocks grid-stride shape as to_f16: the group count and stride are both
// reproduced so each thread's element sequence matches CUDA's.
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::prefill {
namespace {
#include "round_f16.spv.h"

const vk::Kernel& pl_round_f16() {
    static const vk::Kernel k =
        vk::kernel_load("round_f16", round_f16_spv, round_f16_spv_len, 2, 12, 256, false);
    return k;
}
}  // namespace

void round_f16(const float* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    (void) stream;
    const uint64_t xo = strata_vk_compat::off(x), yo = strata_vk_compat::off(y);
    const uint64_t bufs[2] = {xo, yo};
    const uint64_t sizes[2] = {(uint64_t) n * 4, (uint64_t) n * 4};
    const uint32_t groups = (uint32_t) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096);
    const uint32_t pc[2] = {(uint32_t) n, groups * 256u};
    vk::kernel_launch_sized_rw(pl_round_f16(), groups, bufs, sizes, 1u << 1, 2, pc);   // writes Y only
}

}  // namespace strata::prefill
