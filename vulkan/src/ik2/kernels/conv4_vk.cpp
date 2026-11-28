// vulkan/src/ik2/kernels/conv4_vk.cpp — the launchers for ik2::k::conv4 / conv4_res /
// conv4_hist (src/ik2/ik2_kernels.cuh:39/42; the CUDA bodies ik2_kernels.cu:530-551 +
// :427-500: fused arm for T <= 16, tiled+hist for larger — the choice and the hist follow-up
// reproduced here exactly as the CUDA launcher sequences its two launches).
// Dummies for the optional bindings (positional): size-4 spans the kernel never touches when
// the has_* flag is 0 (the unpack_segments precedent). The rw mask states each arm's exact
// write set (the barrier-elision law): fused writes Y|HIST, tiled writes Y, hist writes HIST.
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <stdexcept>

namespace ik2::k {
namespace {
#include "ik2_conv4.spv.h"

const strata::vk::Kernel& pl_conv4() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("ik2_conv4", ik2_conv4_spv,
                                                                ik2_conv4_spv_len, 6, 24, 128, false);
    return k;
}

void launch(int arm, const float* x, float* hist, const float* w, const float* dyn, int heads,
            int T, int C, const float* residual, float* y) {
    if (T <= 0) return;
    const uint64_t xo = strata_vk_compat::off(x);
    const uint64_t bufs[6] = {
        xo,
        hist ? strata_vk_compat::off(hist) : xo,
        strata_vk_compat::off(w),
        dyn ? strata_vk_compat::off(dyn) : xo,
        residual ? strata_vk_compat::off(residual) : xo,
        y ? strata_vk_compat::off(y) : xo,
    };
    const uint64_t x_sz = (uint64_t) T * C * 4;
    const uint64_t sizes[6] = {
        x_sz,
        hist ? 3 * (uint64_t) C * 4 : 4,
        (uint64_t) C * 16,                                  // w: 4 floats a channel
        dyn ? (uint64_t) T * heads * 16 : 4,
        residual ? x_sz : 4,
        y ? x_sz : 4,
    };
    struct { uint32_t T, C, heads, arm, has_dyn, has_res; } pc{
        (uint32_t) T, (uint32_t) C, (uint32_t) heads, (uint32_t) arm,
        (uint32_t) (dyn ? 1 : 0), (uint32_t) (residual ? 1 : 0)};
    uint32_t rw = 0u;
    if (arm == 0) rw = (1u << 1) | (y ? 1u << 5 : 0u);      // fused: hist + y
    if (arm == 1) rw = y ? 1u << 5 : 0u;                    // tiled: y only
    if (arm == 2) rw = 1u << 1;                             // hist: hist only
    const int groups = arm == 1 ? (int) (((uint64_t) C * (T + 15) / 16 + 127) / 128) : (int) ((C + 127) / 128);
    strata::vk::kernel_launch_sized_rw(pl_conv4(), groups, bufs, sizes, rw, 6, &pc);
}
}  // namespace

void conv4_res(const float* x, float* hist, const float* w, const float* dyn, int heads, int T, int C,
               const float* residual, float* y, cudaStream_t s) {
    if (T <= 0) return;
    if ((C & 3) || (strata_vk_compat::off(x) & 15))
        throw std::invalid_argument("conv4: C % 4 and x alignment are the vec-free contract (port the scalar lane)");
    (void) s;
    if (T <= 16) { launch(0, x, hist, w, dyn, heads, T, C, residual, y); return; }   // kConvFusedMaxT
    launch(1, x, hist, w, dyn, heads, T, C, residual, y);
    launch(2, x, hist, w, dyn, heads, T, C, nullptr, nullptr);                        // conv4_hist
}

void conv4(const float* x, float* hist, const float* w, const float* dyn, int heads, int T, int C, float* y,
           cudaStream_t s) {
    conv4_res(x, hist, w, dyn, heads, T, C, nullptr, y, s);
}

}  // namespace ik2::k
