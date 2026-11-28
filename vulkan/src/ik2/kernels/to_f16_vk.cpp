// vulkan/src/ik2/kernels/to_f16_vk.cpp — the Vulkan launcher for ik2::k::to_f16
// (src/ik2/ik2_kernels.cuh:199; the CUDA body is ik2_kernels.cu:1806-1809 + the wrapper at
// 5375-5378: grid(n, kBlk=256) x 256, y[i] = f2h(x[i]) — RNE f32->f16). The first real kernel
// the Inkling model demands (Phase 7.4 rung 2: the Q lanes of attention's qkv prep). Two
// elements per thread through one packed u32 (the ushort-std430 law: glslc has no 16-bit SSBO
// element arrays, quantize_q8_1 precedent); the RNE encode is f16_rn_bits, proven there against
// CUDA's __float2half — packHalf2x16 truncates on RADV.
//
// n odd would need CUDA's exact byte-granular last write (the CUDA kernel writes one u16, this
// one one u32); every ik2 shape is even (C = 4608, H*D, F...), and the launcher refuses an odd
// n by name rather than scribble the neighbor's bytes.
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <stdexcept>

namespace ik2::k {
namespace {
#include "ik2_to_f16.spv.h"

const strata::vk::Kernel& pl_to_f16() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("to_f16", ik2_to_f16_spv, ik2_to_f16_spv_len,
                                                                2, 4, 256, false);
    return k;
}
}  // namespace

void to_f16(const float* x, size_t n, uint16_t* y, cudaStream_t s) {
    if (n == 0) return;
    if (n & 1) throw std::invalid_argument("to_f16: odd n would overwrite the neighbor's bytes (port the tail arm)");
    if ((strata_vk_compat::off(x)) % 4 || (strata_vk_compat::off(y)) % 4)
        throw std::invalid_argument("to_f16: the arena offsets must be word-aligned");
    (void) s;   // one queue (the bf16_to_f32 precedent)
    const uint32_t n32 = (uint32_t) n;
    const uint64_t bufs[2] = {strata_vk_compat::off(x), strata_vk_compat::off(y)};
    const uint64_t sizes[2] = {n * 4, n * 2};
    // x read-only, y written: the rw mask says "buffer 1 writes" for the barrier elision.
    strata::vk::kernel_launch_sized_rw(pl_to_f16(), (int) ((n / 2 + 255) / 256), bufs, sizes, 2u, 2, &n32);
}

}  // namespace ik2::k
