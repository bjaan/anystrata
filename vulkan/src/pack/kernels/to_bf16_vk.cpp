// vulkan/src/pack/kernels/to_bf16_vk.cpp — the Vulkan launcher for strata::prefill::to_bf16
// (the CUDA body is src/prefill/kernels.cu:2095 to_bf16_kernel, launched at :2367).
//
// Same capped-at-4096-blocks grid-stride shape as to_f16.  YLO is optional in the CUDA signature; when
// it is null the .comp must still have a legal third binding, so X is bound in its place with
// has_ylo = 0 (the store_f16 dummy-binding precedent).
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::prefill {
namespace {
#include "to_bf16.spv.h"

const vk::Kernel& pl_to_bf16() {
    static const vk::Kernel k =
        vk::kernel_load("to_bf16", to_bf16_spv, to_bf16_spv_len, 3, 16, 256, false);
    return k;
}
}  // namespace

void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo) {
    if (n <= 0) return;
    (void) stream;
    const uint64_t xo = strata_vk_compat::off(x), yo = strata_vk_compat::off(y);
    const bool has_ylo = ylo != nullptr;
    const uint64_t lo = has_ylo ? strata_vk_compat::off(ylo) : xo;
    const uint64_t bufs[3] = {xo, yo, lo};
    // Y and YLO are bound as uints: one uint per element, the image in its low 16 bits.
    const uint64_t sizes[3] = {(uint64_t) n * 4, (uint64_t) n * 4, has_ylo ? (uint64_t) n * 4 : (uint64_t) n * 4};
    const uint32_t groups = (uint32_t) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096);
    const uint32_t pc[3] = {(uint32_t) n, groups * 256u, (uint32_t) (has_ylo ? 1 : 0)};
    // Writes Y always, and YLO only when present: bit 1, plus bit 2 when has_ylo.
    const uint32_t rw = (1u << 1) | (has_ylo ? (1u << 2) : 0u);
    vk::kernel_launch_sized_rw(pl_to_bf16(), groups, bufs, sizes, rw, 3, pc);
}

}  // namespace strata::prefill
