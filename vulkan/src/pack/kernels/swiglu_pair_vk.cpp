// vulkan/src/pack/kernels/swiglu_pair_vk.cpp — the Vulkan launcher for strata::prefill::swiglu_pair
// (the CUDA body is src/prefill/kernels.cu:1926 swiglu_pair_kernel, launched at :2585).
//
// blocks_for(n*640) sizes the grid exactly — no cap, no grid-stride loop.  The 640 is Flash-Next's
// expert_feed_forward_length, hardcoded in CUDA; Qwen4-35B-A3B uses 512 and this kernel does not fit
// that width.  Ported verbatim rather than retuned: see the .comp header.
#include "strata/prefill/kernels.hpp"
#include "strata/core/geometry.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::prefill {
namespace {
#include "swiglu_pair.spv.h"

const vk::Kernel& pl_swiglu_pair() {
    static const vk::Kernel k =
        vk::kernel_load("swiglu_pair", swiglu_pair_spv, swiglu_pair_spv_len, 3, 12, 256, false);
    return k;
}
}  // namespace

void swiglu_pair(const float* g, const float* u, uint16_t* h16, int64_t n, void* stream) {
    if (n <= 0) return;
    (void) stream;
    const int64_t total = n * 640;
    const uint64_t go = strata_vk_compat::off(g), uo = strata_vk_compat::off(u), ho = strata_vk_compat::off(h16);
    const uint64_t bufs[3] = {go, uo, ho};
    // H is bound as uints: one uint per element, the f16 image in its low 16 bits.
    const uint64_t sizes[3] = {(uint64_t) total * 4, (uint64_t) total * 4, (uint64_t) total * 4};
    const uint32_t groups = (uint32_t) ((total + 255) / 256);
    // n_ff is CUDA's hardcoded 640 (Flash-Next's expert_feed_forward_length); Qwen4-35B-A3B uses 512.  It is
    // passed rather than left in the shader so one build can serve either model.
    constexpr uint32_t N_FF = 640;
    // Tied to the compiled geometry: a change there must break this build.
    static_assert(N_FF == strata::core::kCompiledGeometry.n_ff,
                  "this launcher is compiled for core/geometry.hpp");
    const uint32_t pc[2] = {(uint32_t) n, N_FF};
    vk::kernel_launch_sized_rw(pl_swiglu_pair(), groups, bufs, sizes, 1u << 2, 3, pc);   // writes H only
}

}  // namespace strata::prefill
