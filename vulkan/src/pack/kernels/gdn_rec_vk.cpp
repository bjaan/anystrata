// vulkan/src/pack/kernels/gdn_rec_vk.cpp — the Vulkan launcher for strata::prefill::gdn_recurrence
// (the CUDA bodies are src/prefill/kernels.cu:485 gdn_rec_cols_kernel and :1837 gdn_out_norm_kernel, with the
// launcher's selection at :2533-2551).
//
// TWO LAUNCHES OF ONE SHADER selected by pc.mode: the recurrence writes `y`, then the norm reads it and writes
// the f16 image.  They cannot fuse — the norm reduces across a head's S columns, which span several blocks of
// the recurrence's column-split grid.
//
// The recurrence is dim3(HV*NCB, dim3(CB, RG)) = (192, (32,4)): 192 blocks of 128 threads.  vk's launch API is
// 1-D, so the grid is flattened and the shader derives head/cb from it — attend_batch_group.comp's pattern.
// The norm is dim3(T, HV) with S=128 threads, likewise flattened into x.
//
// This ports gdn_rec_cols_kernel, the plainest of the three arms the launcher can choose between (kh / cols_pipe
// / cols).  All are documented "the same bits"; STRATA_GDN_PIPELINE defaults on, so CUDA would take cols_pipe —
// a software-pipelined variant that preloads the next token's inputs.  The RESULT is identical either way, which
// is what the parity test checks; the pipeline is a speed optimisation, not a numerical one.
//
// S = 128, HK = 16, HV = 48, C = 10240 are Flash-Next's constants (kernels.cu:23); Qwen4-35B-A3B differs, so
// this does not fit that model's width.  Ported verbatim rather than retuned — see the .comp header.
#include "strata/prefill/kernels.hpp"
#include "strata/core/geometry.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::prefill {
namespace {
#include "gdn_rec.spv.h"

const vk::Kernel& pl_gdn_rec() {
    // 8 bindings; the push constant is 12 fields (11 uints + a float).
    static const vk::Kernel k =
        vk::kernel_load("gdn_rec", gdn_rec_spv, gdn_rec_spv_len, 8, 48, 32, false);
    return k;
}
}  // namespace

void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                    const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream,
                    int64_t ld16) {
    if (T <= 0) return;
    (void) stream;
    // CUDA's constants, not parameters: kernels.cu:23 declares S=128, HK=16, HV=48, C=10240.
    constexpr uint32_t S = 128, HK = 16, HV = 48, C = 10240;
    // Tied to the compiled geometry: a change there must break this build.
    static_assert(S == strata::core::kCompiledGeometry.ssm_state_size && HK == strata::core::kCompiledGeometry.ssm_k_heads && HV == strata::core::kCompiledGeometry.ssm_v_heads && C == strata::core::kCompiledGeometry.ssm_conv_channels, "this launcher is compiled for core/geometry.hpp");
    constexpr uint32_t CB = 32, RG = 4;             // kernels.cu:423, :484
    constexpr uint32_t NCB = S / CB;                // 4
    constexpr uint32_t RPG = S / RG;                // 32
    const uint32_t stride16 = ld16 > 0 ? (uint32_t) ld16 : HV * S;

    const uint64_t st = strata_vk_compat::off(state), ho = strata_vk_compat::off(h);
    const uint64_t go = strata_vk_compat::off(gate), bo = strata_vk_compat::off(beta);
    const uint64_t zo = strata_vk_compat::off(z), gmo = strata_vk_compat::off(gamma);
    const uint64_t yo = strata_vk_compat::off(y), y16o = strata_vk_compat::off(y16);
    const uint64_t bufs[8] = {st, ho, go, bo, zo, gmo, yo, y16o};

    // STATE is [RG*RPG][HV][S] floats; H is [T][C]; Z and Y are [T][HV*S]; GAMMA is [S]; Y16 is one uint
    // per element at row stride ld16.
    const uint64_t sizes[8] = {(uint64_t) RG * RPG * HV * S * 4, (uint64_t) T * C * 4,
                               (uint64_t) T * HV * 4,            (uint64_t) T * HV * 4,
                               (uint64_t) T * HV * S * 4,        (uint64_t) S * 4,
                               (uint64_t) T * HV * S * 4,        (uint64_t) T * stride16 * 4};

    // --- the recurrence: HV*NCB blocks of dim3(CB, RG) ---
    {
        const uint32_t groups = HV * NCB;
        uint32_t pc[12];
        pc[0] = (uint32_t) T;
        pc[1] = 0u;   // mode: the recurrence
        pc[2] = S;
        pc[3] = HK;
        pc[4] = HV;
        pc[5] = C;
        pc[6] = CB;
        pc[7] = NCB;
        pc[8] = RG;
        pc[9] = RPG;
        pc[10] = stride16;
        std::memcpy(&pc[11], &eps, 4);
        // Writes STATE (the write-back) and Y.
        vk::kernel_launch_sized_rw(pl_gdn_rec(), groups, bufs, sizes, (1u << 0) | (1u << 6), 8, pc);
    }

    // --- the norm: T*HV blocks of S threads, flattened into x ---
    {
        const uint32_t groups = T * HV;
        uint32_t pc[12];
        pc[0] = (uint32_t) T;
        pc[1] = 1u;   // mode: the output norm
        pc[2] = S;
        pc[3] = HK;
        pc[4] = HV;
        pc[5] = C;
        pc[6] = CB;
        pc[7] = NCB;
        pc[8] = RG;
        pc[9] = RPG;
        pc[10] = stride16;
        std::memcpy(&pc[11], &eps, 4);
        // Writes Y16 only.
        vk::kernel_launch_sized_rw(pl_gdn_rec(), groups, bufs, sizes, 1u << 7, 8, pc);
    }
}

}  // namespace strata::prefill
