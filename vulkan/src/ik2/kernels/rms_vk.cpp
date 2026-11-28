// vulkan/src/ik2/kernels/rms_vk.cpp — the Vulkan launcher for ik2::k::rms (and the shape
// shared with rms_f16_vk.cpp against the same .comp; see that file for the f16 arms).
// (src/ik2/ik2_kernels.cuh:18; the CUDA body is ik2_kernels.cu:2010: rms_impl_kernel<false,true>
// <<<rows, kBlk=256>>>. The first COMPUTE kernel the model demands after the load completes.)
// One workgroup a row; the vec4 arm only: the engine's rows are D = 4608 / 128 / 2304 (all %4),
// and the arena hands word-aligned offsets — anything else is refused by name, never averaged
// through a different rounding than the CUDA kernel's scalar arm would give.
// w == nullptr: CUDA binds no weight vector; the .comp takes the has_w flag with a dummy
// binding (positional bindings — the dummy span is never read when has_w = 0).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <stdexcept>

namespace ik2::k {
namespace {
#include "ik2_rms.spv.h"

const strata::vk::Kernel& pl_rms() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("rms", ik2_rms_spv, ik2_rms_spv_len,
                                                                4, 16, 256, false);
    return k;
}
}  // namespace

void rms(const float* x, const float* w, int rows, int D, float eps, float* y, cudaStream_t s) {
    if (rows <= 0) return;
    if (D <= 0 || (D & 3)) throw std::invalid_argument("rms: D % 4 != 0 — the scalar arm is not ported (port the tail)");
    const uint64_t xo = strata_vk_compat::off(x), yo = strata_vk_compat::off(y);
    if (xo % 16 || yo % 16) throw std::invalid_argument("rms: x/y arena offsets must be 16-byte aligned (the vec4 arm)");
    const bool has_w = w != nullptr;
    if (has_w && strata_vk_compat::off(w) % 16)
        throw std::invalid_argument("rms: the w arena offset must be 16-byte aligned (the vec4 arm)");
    (void) s;   // one queue (the to_f16 precedent)
    struct { uint32_t D; float eps; uint32_t has_w, flags; } pc{
        (uint32_t) D, eps, (uint32_t) (has_w ? 1 : 0), 1u};   // flags: write_f32 only
    const uint64_t row = (uint64_t) rows * D * 4;
    const uint64_t bufs[4] = {xo, has_w ? strata_vk_compat::off(w) : xo, yo, yo};
    const uint64_t sizes[4] = {row, has_w ? (uint64_t) D * 4 : 4, row, 4};   // last: the y16 dummy (unread)
    strata::vk::kernel_launch_sized_rw(pl_rms(), rows, bufs, sizes, 4u, 4, &pc);   // rw mask 4: buffer 2 (y) is the only write in this shape
}

}  // namespace ik2::k
