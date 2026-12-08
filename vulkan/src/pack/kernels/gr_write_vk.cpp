// vulkan/src/pack/kernels/gr_write_vk.cpp — the Vulkan launcher for strata::prefill::gr_write
// (the CUDA body is src/prefill/kernels.cu:298 gr_write_kernel, launched at :2444).
//
// blocks_for(T*D) sizes the grid exactly — no cap, no grid-stride loop.  N = 2560, HC = 4 and D = N*HC are
// Flash-Next's constants (kernels.cu:22); Qwen4-35B-A3B differs, so this does not fit that model's width.
// Ported verbatim rather than retuned — see the .comp header.
//
// inj_ld is passed through as a parameter, NOT assumed to be D or HC: both current callers pass HC = 4
// (prefill.cpp:4534 and :4565), but the CUDA signature takes it from the caller and so does this one.
#include "strata/prefill/kernels.hpp"
#include "strata/core/geometry.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::prefill {
namespace {
#include "gr_write.spv.h"

const vk::Kernel& pl_gr_write() {
    static const vk::Kernel k =
        vk::kernel_load("gr_write", gr_write_spv, gr_write_spv_len, 3, 20, 256, false);
    return k;
}
}  // namespace

void gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream) {
    if (T <= 0) return;
    (void) stream;
    // CUDA's constants, not parameters: kernels.cu:22 declares N = 2560 and HC = 4.
    constexpr uint32_t N = 2560, HC = 4;
    // Tied to the compiled geometry: a change there must break this build.
    static_assert(N == strata::core::kCompiledGeometry.n_embd && HC == strata::core::kCompiledGeometry.hc, "this launcher is compiled for core/geometry.hpp");
    constexpr uint32_t D = N * HC;

    const uint64_t ro = strata_vk_compat::off(R), boo = strata_vk_compat::off(bo), ino = strata_vk_compat::off(inj);
    const uint64_t bufs[3] = {ro, boo, ino};
    // R is [T][D] and is READ as well as written (the update is an FMA onto the existing value), so its
    // span must cover the whole buffer; BO is [T][N]; INJ is [T][inj_ld].
    const uint64_t sizes[3] = {(uint64_t) T * D * 4, (uint64_t) T * N * 4, (uint64_t) T * (uint64_t) inj_ld * 4};

    const int64_t total = T * (int64_t) D;
    const uint32_t groups = (uint32_t) ((total + 255) / 256);
    const uint32_t pc[5] = {(uint32_t) T, N, D, HC, (uint32_t) inj_ld};
    // Writes R only.
    vk::kernel_launch_sized_rw(pl_gr_write(), groups, bufs, sizes, 1u << 0, 3, pc);
}

}  // namespace strata::prefill
