// vulkan/src/ik2/kernels/mix_rms_vk.cpp — the launcher for ik2::k::mix_rms
// (contract ik2_kernels.cuh:373; CUDA ik2_kernels.cu:5474: rows x kBlk=256). The drafter's
// tap mix: x is [n_tap][rows][C] strided by tap_stride (the taps table), alpha the n_tap
// per-layer weights, w the row norm. n_tap <= 8 (ik2_draft.cu: d->taps = 8) — the CUDA
// kernel loops t < n_tap with no bound; the .comp keeps alpha in push-constant-free
// binding, so the refusal is the launcher's contract check, not a kernel limit.
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <stdexcept>

namespace ik2::k {
namespace {
#include "ik2_mix_rms.spv.h"

const strata::vk::Kernel& pl_mix() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("ik2_mix_rms", ik2_mix_rms_spv,
                                                                ik2_mix_rms_spv_len, 4, 20, 256, false);
    return k;
}
}  // namespace

void mix_rms(const float* x, int n_tap, size_t tap_stride, int rows, int C, const float* alpha, const float* w,
             float eps, float* out, cudaStream_t s) {
    if (rows <= 0) return;
    if (n_tap < 1 || n_tap > 8)
        throw std::runtime_error("ik2::k::mix_rms: n_tap " + std::to_string(n_tap) + " (the drafter's taps are 8)");
    if (C <= 0 || (C & 3)) throw std::invalid_argument("ik2::k::mix_rms: C % 4 != 0");
    (void) s;
    const uint64_t xo = strata_vk_compat::off((void*) x);
    const uint64_t span = (uint64_t) (n_tap - 1) * tap_stride + (uint64_t) rows * C;   // the farthest read
    const uint64_t bufs[4] = {xo, strata_vk_compat::off((void*) alpha), strata_vk_compat::off((void*) w),
                              strata_vk_compat::off(out)};
    const uint64_t sizes[4] = {span * 4, (uint64_t) n_tap * 4, (uint64_t) C * 4, (uint64_t) rows * C * 4};
    struct { uint32_t C, rows, n_tap, tap_stride; float eps; } pc{
        (uint32_t) C, (uint32_t) rows, (uint32_t) n_tap, (uint32_t) tap_stride, eps};
    strata::vk::kernel_launch_sized_rw(pl_mix(), rows, bufs, sizes, 1u << 3, 4, &pc);   // OUT written
}

}  // namespace ik2::k
