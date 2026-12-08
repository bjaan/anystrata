// vulkan/src/pack/kernels/ple_history_vk.cpp — the Vulkan launcher for strata::kernels::ple_history_advance
// (the CUDA body is src/kernels/cuda/ple.cu:46 history_advance_kernel, launched at :204).
//
// blocks of 256 threads (ple.cu:36 THREADS), exact grid, no cap and no stride loop.
//
// NG_HC_DIM and NG_HIST come from ngram.hpp and are GEOMETRY-DEPENDENT: NG_HC_DIM = NG_HC * NG_N_EMBD is
// 10240 for Flash-Next and 8192 for Qwen4-35B-A3B.  The static_assert below ties them to kCompiledGeometry so
// a geometry change breaks this build rather than leaving the kernel shifting the wrong number of channels.
#include "strata/kernels/ple.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <stdexcept>

namespace strata::kernels {
namespace {
#include "ple_history.spv.h"

const vk::Kernel& pl_ple_history() {
    static const vk::Kernel k =
        vk::kernel_load("ple_history", ple_history_spv, ple_history_spv_len, 2, 8, 256, false);
    return k;
}
}  // namespace

void ple_history_advance(float* hist, const float* normalized, void* stream) {
    (void) stream;
    if (hist == nullptr || normalized == nullptr)
        throw std::invalid_argument("ple_history_advance: null history or normalized input");

    // CUDA's overlap check (ple.cu:207): an in-place shift with overlapping buffers would read values it has
    // already overwritten.  Reproduced rather than dropped, since the failure mode is silent.
    const uintptr_t a = reinterpret_cast<uintptr_t>(hist), b = reinterpret_cast<uintptr_t>(normalized);
    const size_t na = (size_t) NG_HC_DIM * NG_HIST * sizeof(float), nb = (size_t) NG_HC_DIM * sizeof(float);
    if ((a < b + nb && b < a + na))
        throw std::invalid_argument("ple_history_advance: history and normalized input overlap");

    // Tied to the compiled geometry the way the prefill launchers are.
    static_assert(NG_HC_DIM == strata::core::kCompiledGeometry.hc_dim(),
                  "ple_history is compiled for core/geometry.hpp");

    const uint64_t ho = strata_vk_compat::off(hist), no = strata_vk_compat::off(normalized);
    const uint64_t bufs[2] = {ho, no};
    const uint64_t sizes[2] = {(uint64_t) NG_HC_DIM * NG_HIST * 4, (uint64_t) NG_HC_DIM * 4};

    const uint32_t groups = (uint32_t) ((NG_HC_DIM + 255) / 256);
    const uint32_t pc[2] = {(uint32_t) NG_HC_DIM, (uint32_t) NG_HIST};
    vk::kernel_launch_sized_rw(pl_ple_history(), groups, bufs, sizes, 1u << 0, 2, pc);   // writes HIST only
}

}  // namespace strata::kernels
