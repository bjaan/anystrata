// vulkan/src/pack/kernels/swiglu_interleaved_vk.cpp — the Vulkan launcher for strata::prefill::swiglu_interleaved
// (the CUDA body is src/prefill/kernels.cu:1919 swiglu_il_kernel, launched at :2580).
//
// blocks_for(n*640) sizes the grid exactly — no cap, no grid-stride loop.  The 640 is Flash-Next's
// expert_feed_forward_length, hardcoded in CUDA; Qwen4-35B-A3B uses 512, so this kernel does not fit that
// model's width.  Ported verbatim rather than retuned: see the .comp header.
//
// The input is ONE interleaved buffer [n][1280] — gate at 2k, up at 2k+1 — where swiglu_pair takes two
// separate [n][640] buffers.  That layout difference is the whole reason this kernel exists alongside it.
#include "strata/prefill/kernels.hpp"
#include "strata/core/geometry.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::prefill {
namespace {
#include "swiglu_interleaved.spv.h"

const vk::Kernel& pl_swiglu_interleaved() {
    static const vk::Kernel k =
        vk::kernel_load("swiglu_interleaved", swiglu_interleaved_spv, swiglu_interleaved_spv_len, 2, 12, 256, false);
    return k;
}
}  // namespace

void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream) {
    if (n <= 0) return;
    (void) stream;
    const int64_t total = n * 640;   // OUTPUT elements; the input row is twice this wide
    const uint64_t guo = strata_vk_compat::off(gu), ho = strata_vk_compat::off(h16);
    const uint64_t bufs[2] = {guo, ho};
    // GU is [n][1280] floats; H16 is bound as uints: one uint per element, the image in its low 16 bits.
    const uint64_t sizes[2] = {(uint64_t) n * 1280 * 4, (uint64_t) total * 4};
    const uint32_t groups = (uint32_t) ((total + 255) / 256);
    // n_ff is CUDA's hardcoded 640 (Flash-Next's expert_feed_forward_length); Qwen4-35B-A3B uses 512.  The
    // interleaved layout needs it for BOTH the guard (n*n_ff) and the row stride (2*n_ff).
    constexpr uint32_t N_FF = 640;
    // Tied to the compiled geometry: a change there must break this build.
    static_assert(N_FF == strata::core::kCompiledGeometry.n_ff,
                  "this launcher is compiled for core/geometry.hpp");
    const uint32_t pc[2] = {(uint32_t) n, N_FF};
    vk::kernel_launch_sized_rw(pl_swiglu_interleaved(), groups, bufs, sizes, 1u << 1, 2, pc);   // writes H16 only
}

}  // namespace strata::prefill
