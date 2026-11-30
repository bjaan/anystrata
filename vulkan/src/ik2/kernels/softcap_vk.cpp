// vulkan/src/ik2/kernels/softcap_vk.cpp — the launcher for ik2::k::softcap
// (src/ik2/ik2_kernels.cuh:141; the CUDA wrapper ik2_kernels.cu:5377-5381: grid(n, kBlk=256),
// in place). x is read AND written: the rw mask marks buffer 0.
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace ik2::k {
namespace {
#include "ik2_softcap.spv.h"

const strata::vk::Kernel& pl_softcap() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("ik2_softcap", ik2_softcap_spv,
                                                                ik2_softcap_spv_len, 1, 8, 256, false);
    return k;
}
}  // namespace

void softcap(float* x, size_t n, float cap, cudaStream_t s) {
    if (!n) return;
    (void) s;
    const uint64_t xo = strata_vk_compat::off(x);
    const uint64_t bufs[1] = {xo};
    const uint64_t sizes[1] = {n * 4};
    const uint32_t pc[2]{(uint32_t) n, 0};
    struct { uint32_t n; float cap; } pcx{(uint32_t) n, cap};
    (void) pc;
    strata::vk::kernel_launch_sized_rw(pl_softcap(), (int) ((n + 255) / 256), bufs, sizes, 1u, 1, &pcx);
}

}  // namespace ik2::k
