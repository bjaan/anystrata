// vulkan/src/pack/kernels/gr_mix_r_vk.cpp — the Vulkan launcher for strata::prefill::gr_mix_r
// (the CUDA body is src/prefill/kernels.cu:146 gr_mix_r_kernel, launched at :2384).
//
// blocks_for(T*N) sizes the grid exactly — no cap, no grid-stride loop.  N = 2560 and HC = 4 are Flash-Next's
// constants (kernels.cu:22); Qwen4-35B-A3B differs, so this does not fit that model's width.  Ported verbatim
// rather than retuned — see the .comp header.
//
// THREE optional outputs, each independently null in CUDA (mixed16, mixed_h, mixed16_lo).  Each absent one
// binds R in its place with a flag clearing the write.
#include "strata/prefill/kernels.hpp"
#include "strata/core/geometry.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::prefill {
namespace {
#include "gr_mix_r.spv.h"

const vk::Kernel& pl_gr_mix_r() {
    static const vk::Kernel k =
        vk::kernel_load("gr_mix_r", gr_mix_r_spv, gr_mix_r_spv_len, 8, 24, 256, false);
    return k;
}
}  // namespace

void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed,
              uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    if (T <= 0) return;
    (void) stream;
    // CUDA's constants, not parameters: kernels.cu:22 declares N = 2560 and HC = 4.
    constexpr uint32_t N = 2048, HC = 4;
    // Tied to the compiled geometry the way 11 CUDA files do: a change there must break
    // this build rather than leave the kernel computing the wrong extent.
    static_assert(N == strata::core::kCompiledGeometry.n_embd && HC == strata::core::kCompiledGeometry.hc, "this launcher is compiled for core/geometry.hpp");
    const int64_t n = T * N;

    const uint64_t ro = strata_vk_compat::off(R), rso = strata_vk_compat::off(rs);
    const uint64_t wo = strata_vk_compat::off(w_norm), go = strata_vk_compat::off(gated);
    const uint64_t mo = strata_vk_compat::off(mixed);
    // Each optional output binds R when null; the flags below gate the writes.
    const bool has_16 = mixed16 != nullptr, has_h = mixed_h != nullptr, has_lo = mixed16_lo != nullptr;
    const uint64_t b16 = has_16 ? strata_vk_compat::off(mixed16) : ro;
    const uint64_t bh = has_h ? strata_vk_compat::off(mixed_h) : ro;
    const uint64_t blo = has_lo ? strata_vk_compat::off(mixed16_lo) : ro;

    const uint64_t bufs[8] = {ro, rso, wo, go, mo, b16, bh, blo};
    // R and GATED are [T][D] with D = N*HC; RS is [T][HC]; W is [HC][N]; MIXED is [T][N].  The images are
    // bound as uints: one uint per element.
    const uint64_t sizes[8] = {(uint64_t) T * N * HC * 4, (uint64_t) T * HC * 4, (uint64_t) HC * N * 4,
                               (uint64_t) T * N * HC * 4, (uint64_t) n * 4,
                               (uint64_t) n * 4,          (uint64_t) n * 4,
                               (uint64_t) n * 4};

    const uint32_t groups = (uint32_t) ((n + 255) / 256);
    const uint32_t pc[6] = {(uint32_t) T, N, HC,
                            has_16 ? 1u : 0u, has_h ? 1u : 0u, has_lo ? 1u : 0u};

    // Writes MIXED always; each image only when present.
    uint32_t rw = 1u << 4;
    if (has_16) rw |= 1u << 5;
    if (has_h) rw |= 1u << 6;
    if (has_lo) rw |= 1u << 7;
    vk::kernel_launch_sized_rw(pl_gr_mix_r(), groups, bufs, sizes, rw, 8, pc);
}

}  // namespace strata::prefill
