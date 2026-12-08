// vulkan/src/pack/kernels/gdn_conv_vk.cpp — the Vulkan launcher for strata::prefill::gdn_conv
// (the CUDA bodies are src/prefill/kernels.cu:324 gdn_conv_kernel and :410 gdn_l2_kernel, with the
// launcher at :2456).
//
// TWO LAUNCHES OF ONE SHADER, selected by pc.mode: the conv writes `h`, then the norm reads and rescales
// it.  They cannot fuse without a barrier across channels that belong to different blocks, so this is
// the same shape as CUDA's two-kernel sequence rather than a shortcut.
//
// The serial arm is what gets ported: CUDA picks gdn_conv_kernel when T <= CONV_TILE=64 or
// STRATA_GDN_CONV_SERIAL is set (kernels.cu:2458).  The tiled and fused arms are opt-in paths for long
// prompts; they produce the same bits by construction (the source says so at :337) but are not ported,
// so a caller with T > 64 gets the serial arm here — correct, just not the fast one.
//
// C = 10240 and S = 128 are Flash-Next's constants (kernels.cu:23); Qwen4-35B-A3B uses different ones,
// so this does not fit that model's width.  Ported verbatim rather than retuned — see the .comp header.
#include "strata/prefill/kernels.hpp"
#include "strata/core/geometry.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::prefill {
namespace {
#include "gdn_conv.spv.h"

const vk::Kernel& pl_gdn_conv() {
    static const vk::Kernel k =
        vk::kernel_load("gdn_conv", gdn_conv_spv, gdn_conv_spv_len, 4, 20, 128, false);
    return k;
}
}  // namespace

void gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps,
              void* stream) {
    if (T <= 0) return;
    (void) stream;
    // CUDA's constants, not parameters: kernels.cu:23 declares C = 10240 and S = 128.
    constexpr uint32_t C = 10240, S = 128;
    // Tied to the compiled geometry: a change there must break this build.
    static_assert(C == strata::core::kCompiledGeometry.ssm_conv_channels && S == strata::core::kCompiledGeometry.ssm_state_size, "this launcher is compiled for core/geometry.hpp");

    const uint64_t ho = strata_vk_compat::off(history), qo = strata_vk_compat::off(qkv);
    const uint64_t wo = strata_vk_compat::off(conv_w), hho = strata_vk_compat::off(h);
    const uint64_t bufs[4] = {ho, qo, wo, hho};

    // --- the conv arm: one thread per channel, walking all T tokens; writes h AND the history back ---
    {
        const uint64_t sizes[4] = {(uint64_t) C * 3 * 4, (uint64_t) T * C * 4, (uint64_t) C * 4 * 4,
                                   (uint64_t) T * C * 4};
        const uint32_t groups = C / 128;   // kernels.cu:2459: <<<C/128, 128>>>
        const uint32_t pc[5] = {(uint32_t) T, C, S, 0u, 0u};
        std::memcpy(const_cast<uint32_t*>(&pc[4]), &eps, 4);
        // Writes H and HIST (the window slides out for the next call).
        vk::kernel_launch_sized_rw(pl_gdn_conv(), groups, bufs, sizes, (1u << 0) | (1u << 3), 4, pc);
    }

    // --- the norm arm: one block per (token, q/k head) over S channels.  The grid is dim3(2*HK, T),
    // so only the first 32 blocks' worth of heads are normalised; the v heads are never touched. ---
    {
        const uint64_t sizes[4] = {(uint64_t) C * 3 * 4, (uint64_t) T * C * 4, (uint64_t) C * 4 * 4,
                                   (uint64_t) T * C * 4};
        const uint32_t pc[5] = {(uint32_t) T, C, S, 1u, 0u};
        std::memcpy(const_cast<uint32_t*>(&pc[4]), &eps, 4);
        // Writes H only.
        // The grid is flattened: 2*HK blocks per token, T tokens — attend_batch_group.comp's pattern,
        // since vk::kernel_launch_sized_rw takes a single x dimension.
        const uint32_t groups_norm = (uint32_t) (2 * 16 * T);
        vk::kernel_launch_sized_rw(pl_gdn_conv(), groups_norm, bufs, sizes, 1u << 3, 4, pc);
    }
}

}  // namespace strata::prefill
