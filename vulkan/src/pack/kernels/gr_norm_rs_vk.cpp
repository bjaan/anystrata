// vulkan/src/pack/kernels/gr_norm_rs_vk.cpp — the Vulkan launcher for strata::prefill::gr_norm_rs
// (the CUDA body is src/prefill/kernels.cu:127 gr_norm_rs_kernel, launched at :2378).
//
// ONE BLOCK PER ROW (t*HC+c) with 256 threads striding over N — the grid is T*HC.  N = 2560 and HC = 4 are
// Flash-Next's constants (kernels.cu:22); Qwen4-35B-A3B differs, so this does not fit that model's width.
// Ported verbatim rather than retuned — see the .comp header.
//
// ldx is the IMAGE's token stride and defaults to D when the caller passes 0 (kernels.cu:2381); it is NOT
// the same as R's row stride, which is N.  Passing it through rather than assuming is the whole reason this
// launcher exists separately from gr_norm's.
#include "strata/prefill/kernels.hpp"
#include "strata/core/geometry.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <cstring>

namespace strata::prefill {
namespace {
#include "gr_norm_rs.spv.h"

const vk::Kernel& pl_gr_norm_rs() {
    static const vk::Kernel k =
        vk::kernel_load("gr_norm_rs", gr_norm_rs_spv, gr_norm_rs_spv_len, 5, 24, 256, false);
    return k;
}
}  // namespace

void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T,
                void* stream, uint16_t* xn16_lo, int64_t ldx, bool f16img) {
    if (T <= 0) return;
    (void) stream;
    // CUDA's constants, not parameters: kernels.cu:22 declares N = 2560 and HC = 4.
    constexpr uint32_t N = 2048, HC = 4;
    // Tied to the compiled geometry: a change there must break this build.
    static_assert(N == strata::core::kCompiledGeometry.n_embd && HC == strata::core::kCompiledGeometry.hc, "this launcher is compiled for core/geometry.hpp");
    constexpr uint32_t D = N * HC;
    const int64_t rows = T * HC;
    // The launcher's own default: ldx > 0 ? ldx : D (kernels.cu:2381).
    const uint32_t stride = ldx > 0 ? (uint32_t) ldx : D;

    const uint64_t ro = strata_vk_compat::off(R), wo = strata_vk_compat::off(w_norm);
    const uint64_t rso = strata_vk_compat::off(rs), ho = strata_vk_compat::off(xn16);
    // XN16_LO is optional: bind R in its place when null, the dummy-binding rule.
    const bool has_lo = xn16_lo != nullptr;
    const uint64_t lo_o = has_lo ? strata_vk_compat::off(xn16_lo) : ro;

    const uint64_t bufs[5] = {ro, wo, rso, ho, lo_o};
    // R is [T*HC][N]; the images are indexed by TOKEN at stride `stride`, so their span covers T*stride.
    // The image spans T*stride elements, indexed by token at `stride` then by stream.  It is bound as a
    // uint buffer — one uint PER ELEMENT, the image in its low 16 bits — so the span is *4 bytes, not *2.
    // Sizing it *2 declared half the range the kernel writes and the runtime clamped the tail: tokens
    // 2..T-1 came back as the fill pattern.  Same rule as every other image output in this port (to_f16,
    // gr_silu, gr_norm).
    const uint64_t s_img = (uint64_t) T * stride * 4;
    const uint64_t sizes[5] = {(uint64_t) rows * N * 4, (uint64_t) HC * N * 4, (uint64_t) rows * 4,
                               s_img,                    has_lo ? s_img : s_img};

    const uint32_t groups = (uint32_t) rows;   // ONE BLOCK PER ROW
    uint32_t pc[6];
    uint32_t eps_bits;
    std::memcpy(&eps_bits, &eps, 4);
    pc[0] = N;
    pc[1] = HC;
    pc[2] = eps_bits;
    pc[3] = stride;
    pc[4] = f16img ? 1u : 0u;
    pc[5] = has_lo ? 1u : 0u;

    // Writes RS and XN16 always, and XN16_LO only when present.  NO FP32 output: that is the variant's point.
    const uint32_t rw = (1u << 2) | (1u << 3) | (has_lo ? (1u << 4) : 0u);
    vk::kernel_launch_sized_rw(pl_gr_norm_rs(), groups, bufs, sizes, rw, 5, pc);
}

}  // namespace strata::prefill
