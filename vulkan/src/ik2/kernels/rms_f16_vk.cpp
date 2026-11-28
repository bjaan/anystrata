// vulkan/src/ik2/kernels/rms_f16_vk.cpp — the Vulkan launcher for ik2::k::rms_f16
// (src/ik2/ik2_kernels.cuh:27; the CUDA body is ik2_kernels.cu:5116-5122: rms_impl_kernel
// <WRITE_F16,WRITE_F32> chosen by which outputs are non-null — the same .comp as rms_vk.cpp,
// the flags push word selects the arms). Same vec4-only law as rms: D % 4, word alignment,
// refusals by name. The rw mask states the exact write set (the barrier-elision law):
// buffer 2 is written only when y32 is given, buffer 3 only when y16 is.
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <stdexcept>

namespace ik2::k {
namespace {
#include "ik2_rms.spv.h"

const strata::vk::Kernel& pl_rms_f16() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("rms", ik2_rms_spv, ik2_rms_spv_len,
                                                                4, 16, 256, false);
    return k;
}
}  // namespace

void rms_f16(const float* x, const float* w, int rows, int D, float eps, uint16_t* y16, float* y32, cudaStream_t s) {
    if (rows <= 0) return;
    if (!y16 && !y32) return;                       // CUDA: no launch (rms_impl_kernel<false,false> is not emitted)
    if (D <= 0 || (D & 3)) throw std::invalid_argument("rms_f16: D % 4 != 0 — the scalar arm is not ported");
    const uint64_t xo = strata_vk_compat::off(x);
    if (xo % 16) throw std::invalid_argument("rms_f16: the x arena offset must be 16-byte aligned (the vec4 arm)");
    if (y32 && strata_vk_compat::off(y32) % 16) throw std::invalid_argument("rms_f16: the y32 arena offset must be 16-byte aligned");
    if (y16 && strata_vk_compat::off(y16) % 16) throw std::invalid_argument("rms_f16: the y16 arena offset must be 16-byte aligned");
    const bool has_w = w != nullptr;
    if (has_w && strata_vk_compat::off(w) % 16) throw std::invalid_argument("rms_f16: the w arena offset must be 16-byte aligned");
    (void) s;
    const uint32_t flags = (y32 ? 1u : 0u) | (y16 ? 2u : 0u);
    struct { uint32_t D; float eps; uint32_t has_w, f; } pc{(uint32_t) D, eps, (uint32_t) (has_w ? 1 : 0), flags};
    const uint64_t row = (uint64_t) rows * D * 4;
    const uint64_t yo32 = y32 ? strata_vk_compat::off(y32) : xo;
    const uint64_t yo16 = y16 ? strata_vk_compat::off(y16) : xo;
    const uint64_t bufs[4] = {xo, has_w ? strata_vk_compat::off(w) : xo, yo32, yo16};
    const uint64_t sizes[4] = {row, has_w ? (uint64_t) D * 4 : 4, row, y16 ? row / 2 : 4};
    uint32_t rw = 0;
    if (y32) rw |= 4u;                              // buffer 2
    if (y16) rw |= 8u;                              // buffer 3
    strata::vk::kernel_launch_sized_rw(pl_rms_f16(), rows, bufs, sizes, rw, 4, &pc);
}

}  // namespace ik2::k
