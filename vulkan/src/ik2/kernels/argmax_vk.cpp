// vulkan/src/ik2/kernels/argmax_vk.cpp — the launcher for ik2::k::argmax_sum
// (src/ik2/ik2_kernels.cuh:243; the CUDA wrapper :5527-5539: B = min(256, max(1, (n+1023)/1024))
// blocks of 256, single-block fast path, else part + final over the __device__ partials
// g_argmax_v/g_argmax_i). This backend has no device-global image: the partials ride in a
// static arena allocation (one per process — the same lifetime CUDA's global holds; the
// kArgmaxMaxPartials = 1024 bound: 256 blocks x (f32 value + i32 index) = 2 KiB).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <algorithm>
#include <cstdint>

namespace ik2::k {
namespace {
#include "ik2_argmax.spv.h"

constexpr int kArgmaxMaxPartials = 1024;   // ik2_kernels.cu:4064

const strata::vk::Kernel& pl_argmax() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("ik2_argmax", ik2_argmax_spv,
                                                                ik2_argmax_spv_len, 5, 20, 256, true);
    return k;
}

uint64_t partials_arena() {   // the CUDA __device__ globals' twin: process-lifetime arena block
    static const uint64_t d = strata::vk::Arena::instance().alloc(
        (uint64_t) kArgmaxMaxPartials * 8);
    return d;
}
}  // namespace

void argmax_sum(const float* a, const float* b, const float* c, int n, int* out, cudaStream_t s) {
    if (n <= 0) return;
    (void) s;
    const int B = std::min(256, std::max(1, (n + 1023) / 1024));
    const uint64_t ao = strata_vk_compat::off(a), oo = strata_vk_compat::off(out);
    const uint64_t bufs[5] = {ao, b ? strata_vk_compat::off(b) : ao, c ? strata_vk_compat::off(c) : ao,
                              oo, partials_arena()};
    const uint64_t n_sz = (uint64_t) n * 4;
    const uint64_t sizes[5] = {n_sz, b ? n_sz : 4, c ? n_sz : 4, 4, (uint64_t) B * 8};
    const uint32_t flags0 = (b ? 1u : 0u) | (c ? 2u : 0u) | (B == 1 ? 4u : 0u);
    {
        const uint32_t pc[5]{0u, (uint32_t) n, (uint32_t) B, flags0, 0u};
        strata::vk::kernel_launch_sized_rw(pl_argmax(), B, bufs, sizes, B == 1 ? 8u : 16u, 5, pc);
        if (B == 1) return;
    }
    {
        const uint32_t pc[5]{1u, (uint32_t) B, (uint32_t) B, 0u, 0u};
        const uint64_t fsizes[5] = {4, 4, 4, 4, (uint64_t) B * 8};
        strata::vk::kernel_launch_sized_rw(pl_argmax(), 1, bufs, fsizes, 8u, 5, pc);
    }
}

}  // namespace ik2::k
