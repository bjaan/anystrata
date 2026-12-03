// vulkan/src/ik2/kernels/rms_multi_vk.cpp — the launcher for ik2::k::rms_multi
// (contract ik2_kernels.cuh:25; CUDA wrapper ik2_kernels.cu:5107: rms_multi_kernel<<<n, kBlk
// x 256>>> — one block a vector, jobs.x[i]/w[i]/y[i]). The CUDA body is rms_impl_kernel's
// per-row shape with the row base taken from the job table: SAME vec4 fold, SAME bsum tree.
// The CUDA test's law (tests/ik2_kernels_test.cu:1228-1235) pins rms_multi's values BIT-
// EXACT to three rms calls — so this launcher IS three rms launches of one row each against
// the already-parity-green rms .comp: bit-exactness by construction, no new rounding.
// n > 3: CUDA aborts (the job arrays are [3]); the same abort shape here.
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

void rms_multi(const RmsJobs& jobs, int n, int D, float eps, cudaStream_t s) {
    if (n <= 0) return;
    if (n > 3) throw std::runtime_error("ik2::k::rms_multi: " + std::to_string(n) + " vectors (CUDA aborts too)");
    if (D <= 0 || (D & 3)) throw std::invalid_argument("rms_multi: D % 4 != 0 — the scalar arm is not ported (port the tail)");
    (void) s;
    for (int i = 0; i < n; ++i) {
        const uint64_t xo = strata_vk_compat::off((void*) jobs.x[i]), yo = strata_vk_compat::off(jobs.y[i]);
        if (xo % 16 || yo % 16)
            throw std::invalid_argument("rms_multi: x/y arena offsets must be 16-byte aligned (the vec4 arm)");
        const bool has_w = jobs.w[i] != nullptr;
        if (has_w && strata_vk_compat::off((void*) jobs.w[i]) % 16)
            throw std::invalid_argument("rms_multi: the w arena offset must be 16-byte aligned (the vec4 arm)");
        struct { uint32_t D; float eps; uint32_t has_w, flags; } pc{
            (uint32_t) D, eps, (uint32_t) (has_w ? 1 : 0), 1u};   // flags: write_f32 only
        const uint64_t row = (uint64_t) D * 4;
        const uint64_t bufs[4] = {xo, has_w ? strata_vk_compat::off((void*) jobs.w[i]) : xo, yo, yo};
        const uint64_t sizes[4] = {row, has_w ? row : 4, row, 4};   // w spans its own row (one vector here)
        strata::vk::kernel_launch_sized_rw(pl_rms(), 1, bufs, sizes, 4u, 4, &pc);   // rw mask 4: buffer 2 (y) is written
    }
}

}  // namespace ik2::k
