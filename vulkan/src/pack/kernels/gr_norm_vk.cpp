// vulkan/src/pack/kernels/gr_norm_vk.cpp — the Vulkan launcher for strata::prefill::gr_norm
// (the CUDA body is src/prefill/kernels.cu:107 gr_norm_kernel, launched at :2373).
//
// ONE BLOCK PER ROW (t*HC+c) with 256 threads striding over N columns — the grid is T*HC, not an element
// count.  N = 2560 and HC = 4 are Flash-Next's constants (kernels.cu:22); Qwen4-35B-A3B differs, so this
// does not fit that model's width.  Ported verbatim rather than retuned — see the .comp header.
//
// eps travels as BITS (eps_bits) so the shader sees exactly the float CUDA passes; a double->float
// conversion on either side could differ in the last bit and shift every normalised value.
#include "strata/prefill/kernels.hpp"
#include "strata/core/geometry.hpp"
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

void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T,
             void* stream, uint16_t* xn16_lo, bool f16img) {
    if (T <= 0) return;
    (void) stream;
    // CUDA's constants, not parameters: kernels.cu:22 declares N = 2560 and HC = 4.
    constexpr uint32_t N = 2048, HC = 4;
    // Tied to the compiled geometry the way 11 CUDA files do: a change there must break
    // this build rather than leave the kernel computing the wrong extent.
    static_assert(N == strata::core::kCompiledGeometry.n_embd && HC == strata::core::kCompiledGeometry.hc, "this launcher is compiled for core/geometry.hpp");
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
    pc[0] = N;
    pc[1] = HC;
    pc[2] = eps_bits;
    pc[3] = f16img ? 1u : 0u;
    pc[4] = has_lo ? 1u : 0u;

    // Writes XN always, XN16 always, and XN16_LO only when present.
    const uint32_t rw = (1u << 2) | (1u << 3) | (has_lo ? (1u << 4) : 0u);
    vk::kernel_launch_sized_rw(pl_gr_norm(), groups, bufs, sizes, rw, 5, pc);
}

}  // namespace strata::prefill
