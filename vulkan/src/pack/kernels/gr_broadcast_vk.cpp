// vulkan/src/pack/kernels/gr_broadcast_vk.cpp — the Vulkan launcher for strata::prefill::gr_broadcast
// (the CUDA body is src/prefill/kernels.cu:305 gr_broadcast_kernel, launched at :2448).
//
// blocks_for(T*D) sizes the grid exactly — no cap, no grid-stride loop.  N = 2560, HC = 4 and D = N*HC
// are Flash-Next's constants (kernels.cu:22); Qwen4-35B-A3B differs, so this does not fit that model's
// width.  Ported verbatim rather than retuned — see the .comp header.
#include "strata/prefill/kernels.hpp"
#include "strata/core/geometry.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::prefill {
namespace {
#include "gr_broadcast.spv.h"

const vk::Kernel& pl_gr_broadcast() {
    static const vk::Kernel k =
        vk::kernel_load("gr_broadcast", gr_broadcast_spv, gr_broadcast_spv_len, 2, 12, 256, false);
    return k;
}
}  // namespace

void gr_broadcast(const float* e, float* R, int64_t T, void* stream) {
    if (T <= 0) return;
    (void) stream;
    // CUDA's constants, not parameters: kernels.cu:22 declares N = 2560 and HC = 4, so D = N*HC.
    constexpr uint32_t N = 2560, HC = 4;
    // Tied to the compiled geometry the way 11 CUDA files do: a change there must break
    // this build rather than leave the kernel computing the wrong extent.
    static_assert(N == strata::core::kCompiledGeometry.n_embd && HC == strata::core::kCompiledGeometry.hc, "this launcher is compiled for core/geometry.hpp");
    constexpr uint32_t D = N * HC;

    const uint64_t eo = strata_vk_compat::off(e), ro = strata_vk_compat::off(R);
    const uint64_t bufs[2] = {eo, ro};
    // E is [T][N]; R is [T][D], four times wider.
    const uint64_t sizes[2] = {(uint64_t) T * N * 4, (uint64_t) T * D * 4};

    const int64_t total = T * (int64_t) D;
    const uint32_t groups = (uint32_t) ((total + 255) / 256);
    const uint32_t pc[3] = {(uint32_t) T, N, D};
    vk::kernel_launch_sized_rw(pl_gr_broadcast(), groups, bufs, sizes, 1u << 1, 2, pc);   // writes R only
}

}  // namespace strata::prefill
