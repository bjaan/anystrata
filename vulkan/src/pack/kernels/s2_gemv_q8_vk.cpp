// vulkan/src/pack/kernels/s2_gemv_q8_vk.cpp — the Vulkan launchers for strata::kernels::s2_gemv_q8 and
// quantize_q8_0 (src/kernels/cuda/s2_gemv_q8.cu:77 and quantize_act.cu:259).
//
// They ship together because ple_block calls them in sequence: quantize_q8_0 produces the Q8_0 activation blocks
// s2_gemv_q8 consumes. Both are selected by pc.mode in one shader.
//
// WHY THESE MATTER: ple_block's key projection takes this branch when the PLE key is quantized rather than bf16 or
// native — which is Qwen4-35B-A3B's case, since its GGUF ships IQ quants (generate.cpp:3899 sets key_codes and
// key_scales for a quantized weight). Neither was ported, so ple_block could not run.
#include "strata/kernels/s2_gemv_q8.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <cstdio>

namespace strata::kernels {
namespace {
#include "s2_gemv_q8.spv.h"

constexpr int QK_S2 = 64, QK8_0 = 32;   // s2_gemv_q8.cu:30-31

const vk::Kernel& pl_s2_gemv() {
    // Eight push-constant fields: n_in, n_out, threads_per_row, mode.
    static const vk::Kernel k = vk::kernel_load("s2_gemv_q8", s2_gemv_q8_spv, s2_gemv_q8_spv_len, 6, 16, 64, false);
    return k;
}
}  // namespace

void s2_gemv_q8(const uint8_t* act, const uint8_t* codes, const float* scales, float* y, int64_t n_in, int64_t n_out,
                int threads_per_row, void* stream) {
    (void) stream;
    if (n_in <= 0 || n_out <= 0) return;
    // CUDA's own check (:81), reproduced.
    if (n_in % QK8_0 != 0 || n_in % QK_S2 != 0) {
        std::fprintf(stderr, "s2_gemv_q8: n_in %lld must be a multiple of %d\n", (long long) n_in, QK_S2);
        return;
    }

    const uint64_t ao = strata_vk_compat::off(act), co = strata_vk_compat::off(codes);
    const uint64_t so = strata_vk_compat::off(scales), yo = strata_vk_compat::off(y);
    // Five bindings: the shader declares a float view of the input for quantize_q8_0. The GEMV never reads it, so
    // it binds the scales buffer in its place — already sized for a float read.
    const uint64_t bufs[6] = {ao, co, so, yo, so, yo};   // binding 5 is the GEMV's float output
    // The activation is Q8_0: 34 bytes per 32-element block. The codes are one byte per quad of weights.
    const uint64_t sizes[6] = {(uint64_t) (n_in / QK8_0) * 34, (uint64_t) n_out * (n_in / 4),
                               (uint64_t) n_out * (n_in / QK_S2) * 4, (uint64_t) n_out * 4,
                               (uint64_t) n_out * (n_in / QK_S2) * 4,   // binding 4 mirrors the scales
                               (uint64_t) n_out * 4};

    uint32_t pc[4];
    pc[0] = (uint32_t) n_in;
    pc[1] = (uint32_t) n_out;
    pc[2] = (uint32_t) threads_per_row;
    pc[3] = 0u;   // the GEMV
    // One block per output row, threads_per_row threads each. The shader's workgroup is fixed at 64, so a caller
    // asking for fewer threads still gets a correct reduction: the tree halves from threads_per_row down.
    vk::kernel_launch_sized_rw(pl_s2_gemv(), (uint32_t) n_out, bufs, sizes, 1u << 3 | 1u << 5, 6, pc);
}

void quantize_q8_0(const float* x, uint8_t* blocks, int64_t n, void* stream) {
    (void) stream;
    if (n <= 0) return;
    // CUDA's own check (:261), reproduced.
    if (n % QK8_0 != 0) {
        std::fprintf(stderr, "quantize_q8_0: n %lld is not a multiple of %d\n", (long long) n, QK8_0);
        return;
    }

    const uint64_t xo = strata_vk_compat::off(x), bo = strata_vk_compat::off(blocks);
    // Six bindings: the input serves both the byte view (unused here) and the float view; binding 5 is the GEMV's
    // output, unused by this mode.
    const uint64_t bufs[6] = {xo, xo, xo, bo, xo, xo};
    const int64_t nb = n / QK8_0;
    const uint64_t sizes[6] = {(uint64_t) n * 4, 4, 4, (uint64_t) nb * 34, (uint64_t) n * 4, (uint64_t) n * 4};

    // One thread per BLOCK. The shader's workgroup is 64, so the grid covers ceil(nb/64).
    uint32_t pc[4];
    pc[0] = (uint32_t) n;
    pc[1] = (uint32_t) nb;   // n_out carries the BLOCK count for this mode
    pc[2] = 64u;
    pc[3] = 1u;              // quantize_q8_0
    vk::kernel_launch_sized_rw(pl_s2_gemv(), (uint32_t) ((nb + 63) / 64), bufs, sizes, 1u << 3, 6, pc);
}

}  // namespace strata::kernels
