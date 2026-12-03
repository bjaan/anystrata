// vulkan/src/ik2/kernels/cand_topk_vk.cpp — the launcher for ik2::k::cand_topk (contract
// ik2_kernels.cuh:163; CUDA ik2_kernels.cu:5437-5446: three kernels — hist (n_part =
// ceil(n/kCandPer) x 256), threshold (1 x 1024), gather (ceil(n/256) x 256)). One .comp,
// three shapes; the hist arm runs 1024 threads a part (the counts are order-free atomics:
// the same histogram), the gather arm 1024 a group. inv_w = kCandBins/(hi-lo) exactly as
// CUDA computes it. scratch: cand_scratch(n) ints = n_part*1024 (the contract's note); the
// out buffer is [2 + 2*cap] ints: head[0]=count, head[1]=threshold bin, idx at 2, val (as
// f32 bits) at 2+cap. The gather's slot order is a race in CUDA too (the test pins
// membership and values, never order).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace ik2::k {
namespace {
#include "ik2_cand_topk.spv.h"

constexpr int kCandPer = 8192;   // ik2_kernels.cu:5435

const strata::vk::Kernel& pl() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("ik2_cand_topk", ik2_cand_topk_spv,
                                                                ik2_cand_topk_spv_len, 5, 32, 1024, true);
    return k;
}
}  // namespace

// cand_scratch(n) lives in host_queries.cpp (the HOST_ARMED roster); the launcher only
// needs the same kCandPer = 8192 the CUDA wrapper uses.

void cand_topk(const float* x, int n, float lo, float hi, int K, int cap, int* scratch, int* out, cudaStream_t s) {
    if (n <= 0) return;
    (void) s;
    const float inv_w = (float) 1024.0 / (hi - lo);
    const int n_part = (n + kCandPer - 1) / kCandPer;
    const uint64_t xo = strata_vk_compat::off(x), so = strata_vk_compat::off(scratch);
    const uint64_t oo = strata_vk_compat::off(out);
    const uint64_t io = strata_vk_compat::off(out + 2);
    const uint64_t vo = strata_vk_compat::off(out + 2 + cap);
    const uint64_t xsz = (uint64_t) n * 4, ssz = (uint64_t) n_part * 1024 * 4;
    const uint64_t osz = (uint64_t) (2 + 2 * cap) * 4;
    struct { uint32_t shape, n, per, n_part; float lo, inv_w; uint32_t K, cap; } pc{
        0u, (uint32_t) n, (uint32_t) kCandPer, (uint32_t) n_part, lo, inv_w, (uint32_t) K, (uint32_t) cap};
    const uint64_t b5[5] = {xo, so, oo, io, vo};
    const uint64_t s5[5] = {xsz, ssz, osz, (uint64_t) cap * 4, (uint64_t) cap * 4};
    {   // hist
        strata::vk::kernel_launch_sized_rw(pl(), n_part, b5, s5, 1u << 1, 5, &pc);
    }
    {   // threshold
        pc.shape = 1u;
        const uint64_t b[5] = {xo, so, oo, io, vo};
        const uint64_t sz[5] = {4, ssz, osz, 4, 4};
        strata::vk::kernel_launch_sized_rw(pl(), 1, b, sz, 1u << 2, 5, &pc);
    }
    {   // gather
        pc.shape = 2u;
        strata::vk::kernel_launch_sized_rw(pl(), (n + 1023) / 1024, b5, s5,
                                           (1u << 2) | (1u << 3) | (1u << 4), 5, &pc);
    }
}

}  // namespace ik2::k
