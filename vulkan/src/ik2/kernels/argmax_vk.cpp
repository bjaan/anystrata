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

// ik2::k::argmax_rows (contract ik2_kernels.cuh:247; CUDA ik2_kernels.cu:5540-5553):
// each of n_rows rows of n_cols (ld apart) gets its argmax index. CUDA's launcher:
// B = min(max(1, kArgmaxMaxPartials/n_rows), min(256, max(1, (n_cols+1023)/1024)));
// B == 1: one part launch (SINGLE_BLOCK); else part (grid dim3(B, rows)) + final per row.
// Arm 2 of the argmax .comp carries the part shape (partials at slot = the flat group id,
// the index block at groups = B*rows); arm 1's final reads stride = groups. The partials
// arena is sized for the CUDA bound (kArgmaxMaxPartials pairs = rows*B <= 1024 by the
// launcher's own max_b clamp).
void argmax_rows(const float* x, int ld, int n_rows, int n_cols, int* out, cudaStream_t s) {
    if (n_rows <= 0 || n_cols <= 0) return;
    (void) s;
    const int max_b = std::max(1, kArgmaxMaxPartials / n_rows);
    const int B = std::min(max_b, std::min(256, std::max(1, (n_cols + 1023) / 1024)));
    const uint64_t xo = strata_vk_compat::off(x), oo = strata_vk_compat::off(out);
    const uint64_t pa = partials_arena();
    const uint64_t groups = (uint64_t) B * n_rows;
    const uint64_t xsz = (uint64_t) (ld * (n_rows - 1) + n_cols) * 4;
    const uint64_t bufs[5] = {xo, xo, xo, oo, pa};
    const uint64_t sizes[5] = {xsz, 4, 4, (uint64_t) n_rows * 4, groups * 8};   // values [0,groups), indices [groups,2*groups)
    if (B == 1) {
        const uint32_t pc[5]{2u, 1u, (uint32_t) ld, (uint32_t) n_cols | 0x1000000u, 0u};
        strata::vk::kernel_launch_sized_rw(pl_argmax(), n_rows, bufs, sizes, 8u, 5, pc);   // OUT written
        return;
    }
    {
        const uint32_t pc[5]{2u, (uint32_t) B, (uint32_t) ld, (uint32_t) n_cols, 0u};
        strata::vk::kernel_launch_sized_rw(pl_argmax(), (int) groups, bufs, sizes, 16u, 5, pc);   // PART written
    }
    {   // final per row: arm 1, n = B partials, stride = B (arm 1's ibase = B*n_rows + r*B:
        // the layout arm 2 wrote — values at g, indices at groups + g)
        const uint32_t pc[5]{1u, (uint32_t) B, (uint32_t) B, 0u, 0u};
        const uint64_t fsizes[5] = {4, 4, 4, (uint64_t) n_rows * 4, groups * 8};
        strata::vk::kernel_launch_sized_rw(pl_argmax(), n_rows, bufs, fsizes, 8u, 5, pc);
    }
}

}  // namespace ik2::k
