// vulkan/src/ik2/kernels/gate_mul_vk.cpp — the launchers for ik2::k::gate_mul and
// gate_mul_f16 (src/ik2/ik2_kernels.cuh:101/103; the CUDA wrappers ik2_kernels.cu:1808-1816
// pick the <WRITE_F16,WRITE_F32> template arm — one .comp here, the flags word selects).
// The arena is always 16-byte aligned, so the vec4 arm plus its tail is the complete story
// (the CUDA scalar-fallback branch cannot be reached from this backend; documented in the
// .comp). o is written in place when write_f32: the rw mask marks buffer 0 dirty.
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace ik2::k {
namespace {
#include "ik2_gate_mul.spv.h"

const strata::vk::Kernel& pl_gate_mul() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("ik2_gate_mul", ik2_gate_mul_spv,
                                                                ik2_gate_mul_spv_len, 3, 8, 256, false);
    return k;
}

void launch(float* o, const float* g, size_t n, uint16_t* o16, bool write_f32) {
    const uint64_t oo = strata_vk_compat::off(o), go = strata_vk_compat::off(g);
    const uint32_t flags = (write_f32 ? 1u : 0u) | (o16 ? 2u : 0u);
    const uint32_t pc[2] = {(uint32_t) n, flags};
    const uint64_t bufs[3] = {oo, go, o16 ? strata_vk_compat::off(o16) : oo};
    const uint64_t sizes[3] = {n * 4, n * 4, o16 ? (n + 1) / 2 * 4 : 4};
    uint32_t rw = write_f32 ? 1u : 0u;
    if (o16) rw |= 4u;
    const int groups = (int) ((((n >> 2) + (n & 3 ? 1u : 0u)) + 255) / 256);
    strata::vk::kernel_launch_sized_rw(pl_gate_mul(), groups, bufs, sizes, rw, 3, pc);
}
}  // namespace

void gate_mul(float* o, const float* g, size_t n, cudaStream_t s) {
    if (!n) return;
    (void) s;
    launch(o, g, n, nullptr, true);
}

void gate_mul_f16(float* o, const float* g, size_t n, uint16_t* o16, bool write_f32, cudaStream_t s) {
    if (!n) return;
    (void) s;
    launch(o, g, n, o16, write_f32);
}

}  // namespace ik2::k
