// vulkan/src/pack/kernels/gr_write_norm_rs_vk.cpp — the Vulkan launcher for strata::prefill::gr_write_norm_rs
// (the CUDA body is src/prefill/kernels.cu:172 gr_write_norm_rs_kernel, launched at :2421).
//
// ONE BLOCK PER ROW (t*HC+c) with 256 threads striding over N — the grid is T*HC.  N = 2560 and HC = 4 are
// Flash-Next's constants (kernels.cu:22); Qwen4-35B-A3B differs, so this does not fit that model's width.
// Ported verbatim rather than retuned — see the .comp header.
//
// TWO runtime strides, both passed through rather than assumed: inj_ld (the injection's row stride; both
// callers pass HC = 4) and ldx (the IMAGE's token stride, defaulted to D when the caller passes 0).
#include "strata/prefill/kernels.hpp"
#include "strata/core/geometry.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <cstring>

namespace strata::prefill {
namespace {
#include "gr_write_norm_rs.spv.h"

const vk::Kernel& pl_gr_write_norm_rs() {
    static const vk::Kernel k =
        vk::kernel_load("gr_write_norm_rs", gr_write_norm_rs_spv, gr_write_norm_rs_spv_len, 7, 28, 256, false);
    return k;
}
}  // namespace

void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next,
                      float eps, float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo,
                      int64_t ldx, bool f16img) {
    if (T <= 0) return;
    (void) stream;
    // CUDA's constants, not parameters: kernels.cu:22 declares N = 2560 and HC = 4.
    constexpr uint32_t N = 2560, HC = 4;
    // Tied to the compiled geometry: a change there must break this build.
    static_assert(N == strata::core::kCompiledGeometry.n_embd && HC == strata::core::kCompiledGeometry.hc, "this launcher is compiled for core/geometry.hpp");
    constexpr uint32_t D = N * HC;
    const int64_t rows = T * HC;
    // The launcher's own defaults: ldx > 0 ? ldx : D (kernels.cu:2424).
    const uint32_t stride = ldx > 0 ? (uint32_t) ldx : D;

    const uint64_t ro = strata_vk_compat::off(R), boo = strata_vk_compat::off(bo);
    const uint64_t ino = strata_vk_compat::off(inj), wo = strata_vk_compat::off(w_norm_next);
    const uint64_t rso = strata_vk_compat::off(rs), ho = strata_vk_compat::off(xn16);
    // XN16_LO is optional: bind R in its place when null, the dummy-binding rule.
    const bool has_lo = xn16_lo != nullptr;
    const uint64_t lo_o = has_lo ? strata_vk_compat::off(xn16_lo) : ro;

    const uint64_t bufs[7] = {ro, boo, ino, wo, rso, ho, lo_o};
    // R is [T*HC][N] and is READ as well as written (the FMA lands on the existing value); BO is [T][N];
    // INJ is [T][inj_ld]; W is [HC][N]; RS is one float per row; the images are indexed by token at `stride`.
    const uint64_t s_img = (uint64_t) T * stride * 4;   // bound as uints: one uint per element
    const uint64_t sizes[7] = {(uint64_t) rows * N * 4, (uint64_t) T * N * 4,
                               (uint64_t) T * (uint64_t) inj_ld * 4, (uint64_t) HC * N * 4,
                               (uint64_t) rows * 4, s_img, has_lo ? s_img : s_img};

    const uint32_t groups = (uint32_t) rows;   // ONE BLOCK PER ROW
    uint32_t pc[7];
    uint32_t eps_bits;
    std::memcpy(&eps_bits, &eps, 4);
    pc[0] = N;
    pc[1] = HC;
    pc[2] = (uint32_t) inj_ld;
    pc[3] = stride;
    pc[4] = eps_bits;
    pc[5] = f16img ? 1u : 0u;
    pc[6] = has_lo ? 1u : 0u;

    // Writes R, RS and XN16 always, and XN16_LO only when present.
    const uint32_t rw = (1u << 0) | (1u << 4) | (1u << 5) | (has_lo ? (1u << 6) : 0u);
    vk::kernel_launch_sized_rw(pl_gr_write_norm_rs(), groups, bufs, sizes, rw, 7, pc);
}

}  // namespace strata::prefill
